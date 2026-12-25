"""Optional PEFT CPU oracle, invoked with a separate Python interpreter."""

import sys
from pathlib import Path

import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from safetensors.torch import load_file


class ZeroBase(torch.nn.Linear):
    """Only the adapter contribution is measured."""

    def forward(self, x):
        return x.new_zeros(x.shape[0], self.out_features)


@torch.no_grad()
def main(folder):
    torch.set_num_threads(1)
    config = LoraConfig.from_pretrained(str(folder), local_files_only=True)
    weights = load_file(folder / "adapter_model.safetensors", device="cpu")
    for i in range(52):
        for op, k in (("self_attn.o_proj", 4096), ("mlp.down_proj", 19968)):
            base = ZeroBase(k, 6656, bias=False, device="meta")
            base.weight = torch.nn.Parameter(
                torch.zeros(1).expand(6656, k), requires_grad=False
            )
            module = Linear(
                base,
                "ref",
                r=config.r,
                lora_alpha=config.lora_alpha,
                config=config,
            )
            key = f"base_model.model.model.language_model.layers.{i}.{op}"
            module.lora_A["ref"].weight.copy_(weights[key + ".lora_A.weight"])
            module.lora_B["ref"].weight.copy_(weights[key + ".lora_B.weight"])
            module.set_scale("ref", 0.75)
            module.eval()
            x = ((torch.arange(k) * 37 % 251) - 125).float() / 128
            sys.stdout.buffer.write(module(x[None]).numpy().tobytes())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
