"""Generate isolated training directories from the Practicum checkout."""
import argparse
import shutil
import subprocess
from pathlib import Path

REV = "70ea0fe0e039846126bd0f87f38738b710a0d515"
EXPERIMENTS = {
    "baseline": None,
    "max_iters_500": None,
    "box_target_strong": ("box_target", 40.0),
    "qpos_strong": ("robot_target_qpos", 30.0),
    "box_target_half": ("box_target", 4.0),
}


def prepare(source, root):
    actual = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if actual != REV:
        raise ValueError(f"Expected Practicum revision {REV}, got {actual}")
    for name, change in EXPERIMENTS.items():
        dest = root / name
        dest.mkdir(exist_ok=True, parents=True)
        for file in ("inference.py", "config.py", "device_utils.py"):
            shutil.copyfile(source / file, dest / file)
        code = (source / "train.py").read_text()
        # The course passes seed to JAX, but the PPO network uses the Torch RNG.
        code = code.replace("    args = parse_args()", "    args = parse_args()\n    torch.manual_seed(args.seed)")
        if change:
            key, value = change
            marker = "    raw_env = registry.load("
            assert code.count(marker) == 1
            code = code.replace(marker, f"    env_cfg.reward_config.scales.{key} = {value}\n" + marker)
        (dest / "train.py").write_text(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.root)
