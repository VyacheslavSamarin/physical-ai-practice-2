"""Export TensorBoard scalars without hostnames or personal filesystem paths."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from prepare import EXPERIMENTS

TAGS = ["Train/mean_reward", "Train/mean_episode_length", "Episode/box_target",
        "Episode/gripper_box", "Episode/no_floor_collision", "Episode/robot_target_qpos",
        "Episode/out_of_bounds", "Loss/learning_rate"]


def export(run, out, name):
    logs = run / "logs" / name
    config = json.loads((logs / "config.json").read_text())
    last = config["max_iterations"] - 1
    assert last == (499 if name == "max_iters_500" else 1000)
    assert (logs / f"model_{last}.pt").is_file()
    assert len(list(logs.glob("events.out.tfevents.*"))) == 1
    events = EventAccumulator(str(logs), size_guidance={"scalars": 0}).Reload()
    columns = {t: {event.step: event.value for event in events.Scalars(t)} for t in TAGS}
    reward = columns[TAGS[0]]
    assert max(reward) == last and len(reward) == last - min(reward) + 1
    assert all(np.isfinite(v) for series in columns.values() for v in series.values())
    text = (run / "train.log").read_text()
    seconds = int(re.search(r"Обучение завершено за (\d+) с", text)[1])
    final = float(re.findall(r"Mean reward:\s+([-\d.]+)", text)[-1])
    assert abs(final - reward[last]) < .0051
    device = re.search(r"Устройство:\s+(\S+)", text)[1]
    num_envs = int(re.search(r"Параллельных сред:\s+(\d+)", text)[1])
    meta = dict(experiment=name, device=device, num_envs=num_envs, seed=config["seed"],
                iterations=last+1, steps_per_env=config["num_steps_per_env"],
                elapsed_seconds=seconds, checkpoint=f"model_{last}.pt",
                final_mean_reward=reward[last])
    weights = dict(gripper_box=4.0, box_target=8.0, no_floor_collision=.25, robot_target_qpos=.3)
    if EXPERIMENTS[name]:
        key, value = EXPERIMENTS[name]
        assert f"env_cfg.reward_config.scales.{key} = {value}" in (run/"train.py").read_text()
        weights[key] = value
    meta["scales"] = weights
    meta["runner"] = config
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (out / "train.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["iteration", *TAGS])
        for i in range(last+1):
            writer.writerow([i, *(columns[tag].get(i, "") for tag in TAGS)])
    print(name, last, reward[last], seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    for name in args.names or EXPERIMENTS:
        export(args.root/name, args.output/name, name)
