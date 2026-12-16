"""Write launcher_train_fsdp.py next to launcher_train.py: the same launcher, with a trainer on several GPUs started as one
process per GPU (torch.distributed.run), which the Flash-Next training script loads with FSDP2.

    python make_launcher_fsdp.py "$ROOT/scripts/launcher_train.py"

Only the multi-GPU trainer launch changes; launcher_train.py itself is not modified.
"""

import pathlib
import sys


source = pathlib.Path(sys.argv[1])
text = source.read_text()
edits = [
    # The trainer's whole --train-device list, not its first GPU (without --run there is one trainer)
    (
        '"train_device": devices[i],',
        '"train_device": devices[i] if args.run else args.train_device,',
    ),
    # Count every GPU of a comma-separated list
    (
        "needed = 1 if args.eval_checkpoints else len({args.vllm_device, *(run.train_device for run in runs)})",
        "train_gpus = {gpu for run in runs for gpu in run.train_device.split(\",\")}\n"
        "    needed = 1 if args.eval_checkpoints else len({*args.vllm_device.split(\",\"), *train_gpus})",
    ),
    # Several trainer GPUs: one process per GPU; the training script loads the model with FSDP2 when WORLD_SIZE > 1
    (
        '        cmd = [\n            sys.executable, str(script),\n            "--server", f"http://127.0.0.1:{run.server_port}",',
        '        gpus = run.train_device.split(",")\n'
        "        launch = [sys.executable] if len(gpus) == 1 else [\n"
        '            sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(len(gpus))\n'
        "        ]\n"
        '        cmd = [\n            *launch, str(script),\n            "--server", f"http://127.0.0.1:{run.server_port}",',
    ),
]
for old, new in edits:
    if new in text:
        continue
    if text.count(old) != 1:
        sys.exit(f"anchor found {text.count(old)} times, expected once: {old.splitlines()[0]!r}")
    text = text.replace(old, new)
target = source.with_name("launcher_train_fsdp.py")
target.write_text(text)
print(f"wrote {target}")
