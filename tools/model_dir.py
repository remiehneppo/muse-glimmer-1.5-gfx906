"""Resolve local or Hugging Face model directories for MI50 inference tools."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import re
import sys
from pathlib import Path

HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
HF_REV_RE = re.compile(r"^[A-Za-z0-9._/-]+$")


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


def model_dir() -> Path:
    if root := os.environ.get("MUSE_MODEL_DIR"):
        return Path(root)
    config = Path(".local/model-dir")
    if config.is_file():
        root = config.read_text(encoding="utf-8").strip()
        if root:
            return Path(root)
    return Path(".local")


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


def resolve_model_paths(
    *,
    model: str | Path | None = None,
    hf_repo: str | None = None,
    tokenizer: Path | None = None,
    chat_template: Path | None = None,
    assistant: Path | None = None,
    vision: Path | None = None,
    adapters_dir: Path | None = None,
    include_assistant: bool = True,
    include_vision: bool = True,
    hf_cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> ResolvedModelPaths:
    if model is not None and str(model) and hf_repo is not None and str(hf_repo):
        raise ValueError("specify either --model/-m or --hf-repo/-hf, not both")
    normalized_hf: str | None = None
    if hf_repo is not None and str(hf_repo):
        repo_id, revision = parse_hf_repo(str(hf_repo))
        normalized_hf = f"{repo_id}@{revision}" if revision else repo_id
        root = download_hf_model(
            normalized_hf,
            include_assistant=include_assistant,
            include_vision=include_vision,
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
    resolved_adapters = adapters_dir if adapters_dir is not None else root / "adapters"
    return ResolvedModelPaths(
        root=root,
        model=model_path,
        tokenizer=resolved_tokenizer,
        chat_template=resolved_template,
        assistant=assistant,
        vision=vision,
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
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(raw_argv)
    try:
        resolved = resolve_model_paths(
            model=args.model,
            hf_repo=args.hf_repo,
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
