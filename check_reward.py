"""Reconstruct the ten initial scenes and verify experiments 3 and 5 without training."""
import argparse
import ast
import csv
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import jax
import mujoco
import numpy as np
from mujoco_playground import registry

from prepare import prepare
from report import ROOT, evaluate, read_rows


WEIGHTS = {"baseline": 8., "box_target_strong": 40., "box_target_half": 4.}


def check_code(course, runs):
    prepare(course, runs)
    base = (runs / "baseline/train.py").read_text()
    for name, weight in WEIGHTS.items():
        text = (runs / name / "train.py").read_text()
        if name != "baseline":
            edit = f"    env_cfg.reward_config.scales.box_target = {weight}\n"
            assert text.count(edit) == 1 and text.index(edit) < text.index("raw_env = registry.load(")
            assert text.replace(edit, "") == base
        assert (runs / name / "inference.py").read_bytes() == (course / "inference.py").read_bytes()
        evaluate(name)
    for book in ("Practice_2_GPU.ipynb", "Practice_2_Hypothesis.ipynb"):
        notebook = json.loads((ROOT.parent / book).read_text())
        setup = ast.parse("".join(notebook["cells"][4]["source"]))
        files = {}
        for node in setup.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if getattr(call.func, "attr", None) == "write_text":
                    files[call.func.value.args[0].value] = call.args[0].value
        for filename in ("prepare.py", "evaluate.py", "export.py"):
            assert files[filename] == (ROOT.parent / filename).read_text()


def scene_checks():
    rows = {name: read_rows(ROOT / name / "episodes.csv") for name in WEIGHTS}
    envs = {}
    for name, weight in WEIGHTS.items():
        cfg = registry.get_default_config("PandaPickCube")
        cfg.reward_config.scales.box_target = weight
        envs[name] = registry.load("PandaPickCube", config=cfg)
        assert envs[name]._config.reward_config.scales.box_target == weight

    env = envs["baseline"]
    assert env._obj_qposadr == 9
    for i, seed in enumerate(range(42, 52)):
        state = env.reset(jax.random.PRNGKey(seed))
        target = np.asarray(state.info["target_pos"]).reshape(3)
        pos = np.asarray(state.data.qpos[9:12])
        assert all(int(rows[name][i]["seed"]) == seed for name in WEIGHTS)
        observed = [rows[name][i] for name in ("box_target_strong", "box_target_half")]
        assert float(rows["baseline"][i]["final_error_m"]) < .05
        assert observed[0]["min_gripper_distance_m"] != observed[1]["min_gripper_distance_m"]
        assert observed[0]["reward"] != observed[1]["reward"]
        result = dict(seed=seed, target_z_m=round(float(target[2]), 7))
        for weight, row in zip((40, 4), observed):
            # Preserve the measured final height, allowing for the cube settling on the table.
            still = np.array([pos[0], pos[1], float(row["end_z_m"])])
            distance = np.linalg.norm(target - still)
            delta = abs(float(row["final_error_m"]) - distance)
            assert delta < 1e-6 and float(row["max_z_m"]) <= .03
            assert float(row["min_gripper_distance_m"]) < .012
            assert target[2] - float(row["max_z_m"]) > .05
            result[f"error_{weight}_m"] = row["final_error_m"]
            result[f"residual_{weight}_m"] = f"{delta:.9f}"

        # Counterfactual only: same initial pose, different value of the reached_box latch.
        d = mujoco.MjData(env._mj_model)
        d.qpos[:] = state.data.qpos
        d.mocap_pos[:] = state.data.mocap_pos
        d.mocap_quat[:] = state.data.mocap_quat
        mujoco.mj_forward(env._mj_model, d)
        for name, weight in WEIGHTS.items():
            model = envs[name]
            before = model._get_reward(d, dict(state.info, reached_box=0.))["box_target"]
            after = model._get_reward(d, dict(state.info, reached_box=1.))["box_target"]
            assert float(before) == 0 and float(after) > 0
            result[f"bonus_{int(weight)}"] = round(float(after) * weight, 6)
        yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("course", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check_code(args.course, Path(tmp))
    checks = list(scene_checks())
    with (ROOT / "reward_check.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(checks)
    print("Smallest target z", min(r["target_z_m"] for r in checks))
    for w in (4, 8, 40):
        v = [r[f"bonus_{w}"] for r in checks]
        print(w, min(v), mean(v), max(v))
