"""Write the Qwen4-35B-A3B serve copy that both vLLM and the trainer load.

The released checkpoint (Qwen/Qwen4-35B-A3B) is a `qwen4_moe` model. The vLLM nightly this recipe pins serves the
architecture natively, with runtime LoRA, but registers it as `qwen4_exp` (`Qwen4ExpForConditionalGeneration`), as does
its transformers (5.24.1; `qwen4_moe` arrived in 5.26). The trainer loads it as `qwen4_exp` too, with the same module
names, the model TRL tree-packs (huggingface/trl#8604). The serve copy therefore keeps the released weights and changes
only metadata:

  - the SafeTensors shards, their index, generation_config.json and README.md: symlinks to the checkpoint
  - config.json: `qwen4_moe*` model types and `Qwen4Moe*` architectures renamed to their `qwen4_exp` names
  - the tokenizer: the checkpoint's `tokenizer-compat/` (a `tokenizer.json` with a Jinja chat template), not its
    tiktoken tokenizer, which needs `trust_remote_code` and cannot return assistant masks
  - the image and video processor configs: `Qwen3VLProcessor`, without the `auto_map` to the checkpoint's own code

No code from the checkpoint is copied, so nothing loads with `trust_remote_code`. The trainer loads this copy too, so the
adapter it publishes after every step names the modules vLLM has.

On HF Jobs, prepare_and_launch.py runs it on the job:

    python prepare_model.py /path/to/Qwen4-35B-A3B /tmp/Qwen4-35B-A3B
"""

import argparse
import json
import os
import pathlib
import shutil


RENAMES = {
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
    "qwen4_moe_vision": "qwen4_exp_vision",
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
}
LINKED = ("model.safetensors.index.json", "generation_config.json", "README.md")
PROCESSOR_CONFIGS = ("preprocessor_config.json", "video_preprocessor_config.json")


def renamed(value):
    """`value` with every `qwen4_moe` model type and architecture name replaced by its `qwen4_exp` one."""
    if isinstance(value, dict):
        return {key: renamed(item) for key, item in value.items()}
    if isinstance(value, list):
        return [renamed(item) for item in value]
    return RENAMES.get(value, value) if isinstance(value, str) else value


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=pathlib.Path, help="a local copy of Qwen/Qwen4-35B-A3B (qwen4_moe)")
    p.add_argument("out", type=pathlib.Path, help="where to write the serve copy")
    p.add_argument("--force", action="store_true", help="replace an existing serve copy")
    args = p.parse_args()
    src, out = args.checkpoint.resolve(), args.out

    config = json.loads((src / "config.json").read_text())
    if config.get("model_type") != "qwen4_moe":
        raise SystemExit(f"{src}/config.json has model_type {config.get('model_type')!r}, expected 'qwen4_moe'")
    shards = sorted(set(json.loads((src / "model.safetensors.index.json").read_text())["weight_map"].values()))
    missing = [name for name in shards if not (src / name).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(shards)} shards missing from {src}, e.g. {missing[0]}")
    compat = src / "tokenizer-compat"
    if not (compat / "tokenizer.json").is_file():
        raise SystemExit(f"{compat}/tokenizer.json not found: the checkpoint ships no compatibility tokenizer")

    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; pass --force to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for name in [*shards, *LINKED]:
        if (src / name).exists():
            os.symlink(src / name, out / name)
    (out / "config.json").write_text(json.dumps(renamed(config), indent=2) + "\n")
    for f in sorted(compat.iterdir()):
        if f.is_file():
            shutil.copy2(f, out / f.name)
    for name in PROCESSOR_CONFIGS:
        if (src / name).is_file():
            processor = json.loads((src / name).read_text())
            processor.pop("auto_map", None)
            processor["processor_class"] = "Qwen3VLProcessor"
            (out / name).write_text(json.dumps(processor, indent=2) + "\n")

    print(f"{out}: {len(shards)} shards linked from {src}, config {config['model_type']} -> qwen4_exp, tokenizer from {compat}")


if __name__ == "__main__":
    main()
