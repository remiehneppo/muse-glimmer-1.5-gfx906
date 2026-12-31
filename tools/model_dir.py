"""Resolve local or Hugging Face model directories for MI50 inference tools."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
HF_REV_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = REPO_ROOT / "build-native-hip/muse-run"
ADAPTER_MANIFEST = REPO_ROOT / "docs/results/p7-adapters.json"
AUTO_PATH = "auto"
_HASH_CHUNK = 1 << 20


@dataclasses.dataclass(frozen=True)
class ResolvedModelPaths:
    root: Path
    model: Path
    tokenizer: Path
    chat_template: Path
    assistant: Path | None
    vision: Path | None
    adapters_dir: Path
    hf_repo: str | None = None


def model_dir(base_dir: Path | None = None) -> Path:
    if root := os.environ.get("MUSE_MODEL_DIR"):
        return Path(root)
    root_base = REPO_ROOT if base_dir is None else base_dir
    config = root_base / ".local/model-dir"
    if config.is_file():
        root = config.read_text(encoding="utf-8").strip()
        if root:
            return Path(root)
    return root_base / ".local"


def parse_optional_auto_path(value: str) -> Path | str:
    if value.strip().lower() == AUTO_PATH:
        return AUTO_PATH
    return Path(value)


def parse_hf_repo(spec: str) -> tuple[str, str | None]:
    raw = spec.strip()
    if raw.startswith("hf://"):
        raw = raw[len("hf://") :]
    if not raw or raw.count("@") > 1:
        raise ValueError(
            f"invalid Hugging Face repo spec {spec!r}: expected user/repo or user/repo@revision"
        )
    if "@" in raw:
        repo_id, revision = raw.split("@", 1)
    else:
        repo_id, revision = raw, None
    if not HF_REPO_RE.fullmatch(repo_id) or ".." in repo_id.split("/"):
        raise ValueError(
            f"invalid Hugging Face repo ID {repo_id!r}: expected user/repo"
        )
    if revision is not None:
        if (
            not revision
            or not HF_REV_RE.fullmatch(revision)
            or revision.startswith("/")
            or revision.endswith("/")
            or ".." in revision.split("/")
        ):
            raise ValueError(f"invalid Hugging Face revision {revision!r}")
    return repo_id, revision


def hf_allow_patterns(
    *, include_assistant: bool = True, include_vision: bool = True
) -> list[str]:
    patterns = [
        "glimmer-target.mi50",
        "target/tokenizer.json",
        "target/tokenizer_config.json",
        "target/chat_template.jinja",
        "target/config.json",
        "target/generation_config.json",
        "target/packed_quant_config.json",
        "target/qat_quantization_spec.json",
        "tokenizer.json",
        "chat_template.jinja",
        "SHA256SUMS.txt",
    ]
    if include_assistant:
        patterns.extend(["glimmer-assistant.mi50", "assistant/*.json"])
    if include_vision:
        patterns.append("glimmer-vision.mi50")
    return patterns


def download_hf_model(
    repo_spec: str,
    *,
    include_assistant: bool = True,
    include_vision: bool = True,
    cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> Path:
    repo_id, revision = parse_hf_repo(repo_spec)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --hf-repo/-hf; install it in the active Python environment"
        ) from exc
    allow_patterns = hf_allow_patterns(
        include_assistant=include_assistant,
        include_vision=include_vision,
    )
    with contextlib.redirect_stdout(sys.stderr):
        snapshot_path = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=allow_patterns,
            cache_dir=str(cache_dir) if cache_dir else None,
            local_files_only=local_files_only,
        )
    return Path(snapshot_path)


def _pick_layout_file(root: Path, nested: str, flat: str) -> Path:
    nested_path = root / nested
    flat_path = root / flat
    if not nested_path.exists() and flat_path.exists():
        return flat_path
    return nested_path


def load_adapter_pins() -> dict[str, dict]:
    entries = json.loads(ADAPTER_MANIFEST.read_text(encoding="utf-8"))
    return {pin["repo"].split("/")[0]: pin for pin in entries}


def default_adapters_cache_dir() -> Path:
    if custom := os.environ.get("MUSE_ADAPTERS_CACHE"):
        return Path(custom).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / "muse-glimmer" / "adapters"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_adapter_dir(adapters_dir: Path, name: str, pin: dict) -> bool:
    target = adapters_dir / name
    for filename, spec in pin["files"].items():
        path = target / filename
        if not path.is_file():
            return False
        if path.stat().st_size != spec["bytes"]:
            return False
        if _sha256_file(path) != spec["sha256"]:
            return False
    return True


def _url_origin(url: str) -> tuple[str, str, int | None]:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else (80 if scheme == "http" else None)
    return (scheme, host, port)


class _SameOriginAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and _url_origin(newurl) != _url_origin(req.full_url):
            for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                for key in list(hdr_map.keys()):
                    if key.lower() == "authorization":
                        hdr_map.pop(key, None)
        return new_req


def _download_pinned_file(
    url: str, dest: Path, expected_bytes: int, expected_sha256: str
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers: dict[str, str] = {}
    if token := os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_SameOriginAuthRedirectHandler())
    digest = hashlib.sha256()
    received = 0
    part_path: Path | None = None
    try:
        print(f"Downloading {dest.name} from {url}...", file=sys.stderr, flush=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".part",
            delete=False,
        ) as out:
            part_path = Path(out.name)
            with opener.open(req, timeout=120) as resp:
                while chunk := resp.read(_HASH_CHUNK):
                    received += len(chunk)
                    if received > expected_bytes:
                        raise ValueError(
                            f"downloaded {dest.name} exceeded expected size ({expected_bytes} bytes)"
                        )
                    digest.update(chunk)
                    out.write(chunk)
        if received != expected_bytes:
            raise ValueError(
                f"size mismatch for {dest.name}: got {received}, expected {expected_bytes}"
            )
        actual_sha = digest.hexdigest()
        if actual_sha != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: got {actual_sha}, expected {expected_sha256}"
            )
        os.replace(part_path, dest)
        part_path = None
    finally:
        if part_path is not None:
            part_path.unlink(missing_ok=True)


def ensure_adapter(
    name: str,
    adapters_dir: Path | None = None,
    *,
    cache_root: Path | None = None,
    offline: bool = False,
) -> Path:
    pins = load_adapter_pins()
    if name not in pins:
        valid = ", ".join(sorted(pins))
        raise ValueError(f"unknown adapter {name!r}; expected one of: {valid}")
    pin = pins[name]
    resolved_cache = (
        cache_root if cache_root is not None else default_adapters_cache_dir()
    )
    candidates: list[Path] = []
    for cand in (adapters_dir, model_dir() / "adapters", resolved_cache):
        if cand is not None and cand not in candidates:
            candidates.append(cand)
    for cand in candidates:
        if _verify_adapter_dir(cand, name, pin):
            return cand
    if offline or os.environ.get("HF_HUB_OFFLINE") == "1":
        raise FileNotFoundError(
            f"adapter {name!r} not found locally and offline mode is enabled"
        )
    target_dir = resolved_cache / name
    for filename, spec in pin["files"].items():
        dest = target_dir / filename
        if (
            dest.is_file()
            and dest.stat().st_size == spec["bytes"]
            and _sha256_file(dest) == spec["sha256"]
        ):
            continue
        url = (
            f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{filename}"
        )
        _download_pinned_file(url, dest, spec["bytes"], spec["sha256"])
    return resolved_cache


def resolve_model_paths(
    *,
    model: str | Path | None = None,
    hf_repo: str | None = None,
    tokenizer: Path | None = None,
    chat_template: Path | None = None,
    assistant: str | Path | None = None,
    vision: str | Path | None = None,
    adapters_dir: Path | None = None,
    adapter: str | None = None,
    include_assistant: bool = True,
    include_vision: bool = True,
    hf_cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> ResolvedModelPaths:
    if model is not None and str(model) and hf_repo is not None and str(hf_repo):
        raise ValueError("specify either --model/-m or --hf-repo/-hf, not both")
    want_assistant = include_assistant or (
        isinstance(assistant, str) and assistant == AUTO_PATH
    )
    want_vision = include_vision or (
        isinstance(vision, str) and vision == AUTO_PATH
    )
    normalized_hf: str | None = None
    if hf_repo is not None and str(hf_repo):
        repo_id, revision = parse_hf_repo(str(hf_repo))
        normalized_hf = f"{repo_id}@{revision}" if revision else repo_id
        root = download_hf_model(
            normalized_hf,
            include_assistant=want_assistant,
            include_vision=want_vision,
            cache_dir=hf_cache_dir,
            local_files_only=local_files_only,
        )
        model_path = root / "glimmer-target.mi50"
    elif model is not None and str(model):
        p = Path(model).expanduser()
        if p.is_dir() or (not p.exists() and p.suffix != ".mi50"):
            root = p
            model_path = p / "glimmer-target.mi50"
        else:
            model_path = p
            root = p.parent
    else:
        root = model_dir()
        model_path = root / "glimmer-target.mi50"

    resolved_tokenizer = (
        tokenizer
        if tokenizer is not None
        else _pick_layout_file(root, "target/tokenizer.json", "tokenizer.json")
    )
    resolved_template = (
        chat_template
        if chat_template is not None
        else _pick_layout_file(root, "target/chat_template.jinja", "chat_template.jinja")
    )
    if isinstance(assistant, str) and assistant == AUTO_PATH:
        resolved_assistant: Path | None = root / "glimmer-assistant.mi50"
    elif assistant is not None:
        resolved_assistant = Path(assistant).expanduser()
    else:
        resolved_assistant = None

    if isinstance(vision, str) and vision == AUTO_PATH:
        resolved_vision: Path | None = root / "glimmer-vision.mi50"
    elif vision is not None:
        resolved_vision = Path(vision).expanduser()
    else:
        resolved_vision = None

    resolved_adapters = adapters_dir if adapters_dir is not None else root / "adapters"
    if adapter:
        resolved_adapters = ensure_adapter(
            adapter,
            resolved_adapters,
            offline=local_files_only,
        )
    return ResolvedModelPaths(
        root=root,
        model=model_path,
        tokenizer=resolved_tokenizer,
        chat_template=resolved_template,
        assistant=resolved_assistant,
        vision=resolved_vision,
        adapters_dir=resolved_adapters,
        hf_repo=normalized_hf,
    )


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        print(model_dir())
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", default=None, help="Local model directory or .mi50 file")
    parser.add_argument("-hf", "--hf-repo", default=None, help="Hugging Face repo ID (user/repo or user/repo@rev)")
    parser.add_argument("--no-assistant", action="store_true")
    parser.add_argument("--no-vision", action="store_true")
    parser.add_argument("--adapter", default=None, help="Ensure pinned LoRA adapter exists and verify SHA-256")
    parser.add_argument("--adapters-dir", type=Path, default=None, help="Preferred local directory for LoRA adapters")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(raw_argv)
    try:
        if args.adapter and not args.model and not args.hf_repo:
            print(
                ensure_adapter(
                    args.adapter,
                    args.adapters_dir,
                    offline=args.local_files_only,
                )
            )
            return 0
        resolved = resolve_model_paths(
            model=args.model,
            hf_repo=args.hf_repo,
            adapters_dir=args.adapters_dir,
            adapter=args.adapter,
            include_assistant=not args.no_assistant,
            include_vision=not args.no_vision,
            local_files_only=args.local_files_only,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(resolved.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
