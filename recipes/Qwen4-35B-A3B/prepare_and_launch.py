# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=1.22"]
# ///
"""HF Jobs entry point of the Qwen4-35B-A3B recipe: prepare the model and the tasks on the job, then run a shared launcher.

The shared launchers take `--model` and a local `--split` as given, and this recipe needs both prepared first. So on the
job, this script (run by train_hf_jobs.sh and eval_hf_jobs.sh):

1. downloads Qwen/Qwen4-35B-A3B at `--revision` into the Hugging Face cache on the job's local disk;
2. runs `<scripts>/prepare_model.py` to write the serve copy vLLM and the trainer load to `--serve-dir` (a `qwen4_exp`
   config and the compatibility tokenizer over the checkpoint's own weights);
3. for training, runs `<scripts>/prepare_data.py` to write UltraTerminal's trainable tasks to `--data-dir`, as Harbor
   task folders (the job has no Harbor of its own, so their task.toml files are patched but not parsed here);
4. runs `<scripts>/launcher_<train|eval>.py` with `uv run`, in its own PEP 723 environment as `hf jobs uv run` would, with
   `--model <serve-dir>`, for training `--split <data-dir>`, and the URL of the script the launcher fetches
   (`--train-script-url` or `--eval-script-url`). Those two are passed here because `hf jobs uv run` refuses an argument
   ending in `.py` that is not a local file.

Every other argument is the launcher's. `<scripts>` is the folder of the mounted bucket the submit scripts copy to, as
Inkling-2-Mini/eval_listener_hf.py runs launcher_eval.py from the bucket.
"""

import argparse
import os
import pathlib
import subprocess
import sys

from huggingface_hub import snapshot_download


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scripts", required=True, help="the folder holding prepare_*.py, the launchers and their scripts")
    p.add_argument("--launcher", required=True, choices=("train", "eval"))
    p.add_argument("--revision", required=True, help="the Qwen/Qwen4-35B-A3B commit to serve")
    p.add_argument("--serve-dir", default="/tmp/Qwen4-35B-A3B")
    p.add_argument("--data-dir", default="/tmp/ultraterminal")
    args, launcher_args = p.parse_known_args()
    scripts = pathlib.Path(args.scripts)

    checkpoint = snapshot_download("Qwen/Qwen4-35B-A3B", revision=args.revision)
    if not (pathlib.Path(args.serve_dir) / "config.json").exists():
        subprocess.run([sys.executable, "-I", str(scripts / "prepare_model.py"), checkpoint, args.serve_dir], check=True)

    if args.launcher == "train":
        if not (pathlib.Path(args.data_dir) / "manifest.json").exists():
            subprocess.run([sys.executable, "-I", str(scripts / "prepare_data.py"), "--out", args.data_dir], check=True)
        prepared = ["--split", args.data_dir, "--train-script-url", f"file://{scripts / 'async_grpo_harbor.py'}"]
    else:
        prepared = ["--eval-script-url", f"file://{scripts / 'evaluate_harbor.py'}"]
    cmd = ["uv", "run", str(scripts / f"launcher_{args.launcher}.py"), *launcher_args, *prepared, "--model", args.serve_dir]
    print("[prepare-and-launch] " + " ".join(cmd), flush=True)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
