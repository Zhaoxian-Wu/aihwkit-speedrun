"""Resume the measured Tiny candidate for one update in a separate directory."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from audit_tiny_capacity import load, same_bits, tile_states, WEIGHT
from measure_tiny import idle_status


def next_command(arm, output, options):
    command = json.loads((arm / "command.json").read_text())
    if "--initial-snapshot" in command:
        snapshot = command.index("--initial-snapshot")
        del command[snapshot:snapshot + 2]
    experiment, = (arg for arg in command if arg.startswith("--experiment_protocol_id="))
    start_mode, = (arg for arg in command if arg.startswith("--init_from="))
    replacements = {
        start_mode: "--init_from=resume",
        f"--max_iters={options.from_step}": f"--max_iters={options.from_step + 1}",
        experiment: experiment + "-resume",
    }
    directories = (("--checkpoint_dir", "checkpoints"), ("--memory_profile_dir", "memory"))
    for option, location in directories:
        flag = option + "="
        source, = (arg for arg in command if arg.startswith(flag))
        replacements[source] = f"{flag}{output / location}"
    if not replacements.keys() <= set(command):
        raise ValueError("The recorded Tiny command does not match this checkpoint experiment")
    if options.profile_stages and "--profile-stages" not in command:
        hook, = (idx for idx, entry in enumerate(command)
                 if Path(entry).name == "dense_head_capacity.py")
        command.insert(hook + 1, "--profile-stages")
    return [replacements.get(arg, arg) for arg in command]


def resume(command, gpu_uuid, logfile):
    env = os.environ | {"CUDA_VISIBLE_DEVICES": gpu_uuid, "WANDB_MODE": "offline"}
    with logfile.open("w") as log:
        with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            while process.poll() is None:
                _, pids = idle_status(gpu_uuid)
                if any(pid != str(process.pid) for pid in pids):
                    process.terminate()
                    raise RuntimeError("GPU became occupied during Tiny resume")
                time.sleep(1)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--from-step", type=int, default=14)
    parser.add_argument("--profile-stages", action="store_true")
    parser.add_argument("--show-command", action="store_true")
    args = parser.parse_args()
    arm, output = args.arm.resolve(), args.output.resolve()
    command = next_command(arm, output, args)
    if args.show_command:
        print(json.dumps(command, indent=2))
        return

    gpu_uuid, processes = idle_status(args.gpu)
    if processes:
        raise RuntimeError(f"GPU {gpu_uuid} already runs CUDA workloads")
    source = arm / "checkpoints" / "ckpt.pt"
    checkpoint = output / "checkpoints" / "ckpt.pt"
    output.mkdir(parents=True, exist_ok=False)
    checkpoint.parent.mkdir()
    shutil.copy2(source, checkpoint)
    (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    resume(command, gpu_uuid, output / "train.log")

    sys.path.insert(0, str(args.trainer.resolve()))
    before, after = load(source), load(checkpoint)
    end = args.from_step + 1
    assert before["iter_num"] == args.from_step and after["iter_num"] == end
    assert before["execution_state"] == after["execution_state"]
    prev, now = tile_states(before["model"]), tile_states(after["model"])
    assert prev.keys() == now.keys()
    changed = sum(not same_bits(tile[WEIGHT], now[key][WEIGHT]) for key, tile in prev.items())
    assert changed > 0
    counts = Counter(int(state["mp_transfer_steps"])
                     for state in after["optimizer"]["state"].values()
                     if "mp_transfer_steps" in state)
    assert counts == {end: len(now)}
    prefix = "RPU_STUDY_STAGE "
    log = (output / "train.log").read_text()
    stages = [json.loads(line[len(prefix):]) for line in log.splitlines()
              if line.startswith(prefix)]
    result = dict(resumed_from=args.from_step, final_step=end, physical_tiles=len(now),
                  changed=changed, stages=stages)
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
