"""Measure movement relative to the starting position from recorded joint poses."""
import csv
from pathlib import Path
import numpy as np
from prepare import EXPERIMENTS


def measure(folder):
    with (folder / "episodes.csv").open() as f:
        episodes = list(csv.DictReader(f))
    rows = []
    with np.load(folder / "poses.npz") as poses:
        for episode in episodes:
            seed = episode["seed"]
            q = poses[f"qpos_{seed}"].astype(float)
            target = poses[f"target_{seed}"].flatten()
            cube = q[:, 9:12]
            errors = np.linalg.norm(cube - target, axis=1)
            rows.append(dict(experiment=folder.name, seed=int(seed),
                        start_error_cm=errors[0]*100, final_error_cm=errors[-1]*100,
                        improvement_cm=(errors[0]-errors[-1])*100,
                        max_displacement_cm=np.linalg.norm(cube - cube[0], axis=1).max()*100,
                        min_gripper_distance_cm=float(episode["min_gripper_distance_m"])*100,
                        max_joint_deviation_rad=np.linalg.norm(q[:, :7]-q[0, :7], axis=1).max()))
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = []
    for name in EXPERIMENTS:
        run = measure(args.root / name)
        rows.extend(run)
        print(name, {k: round(float(np.mean([r[k] for r in run])), 3)
                     for k in list(run[0])[2:]})
    with (args.root / "behavior.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 6) if k not in ("experiment", "seed") else v
                             for k, v in row.items()})
