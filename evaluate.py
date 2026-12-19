"""Run the course inference.py in record mode, saving metrics in place of frames."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path, help="directory with the original inference.py")
    parser.add_argument("output", type=Path)
    args, rest = parser.parse_known_args()
    sys.path.insert(0, str(args.project.resolve()))
    import inference as inf

    def record_metrics(env, policy, cfg, env_cfg, is_dict_obs, record_path):
        reset, step = inf.jax.jit(env.reset), inf.jax.jit(env.step)
        rows = []
        paths = []
        poses = {}
        for n in range(cfg.episodes):
            seed = cfg.seed + n
            states, reward, grasp, success, err = inf.rollout_single_episode(
                env, policy, inf.jax.random.PRNGKey(seed), env_cfg.episode_length,
                is_dict_obs, reset, step, cube_x=cfg.cube_x, cube_y=cfg.cube_y,
                obs_noise=cfg.obs_noise)
            poses[f"qpos_{seed}"] = np.stack([np.asarray(s.data.qpos) for s in states])
            poses[f"target_{seed}"] = np.asarray(states[0].data.mocap_pos)
            cube = np.stack([inf._box_pos(s) for s in states])
            target = inf._target_pos(states[0])
            assert success == (np.linalg.norm(cube[-1] - target) < inf.SUCCESS_THRESHOLD)
            assert grasp == (cube[:, 2].max() > inf.GRASP_Z_THRESHOLD)
            hand = np.stack([np.asarray(s.data.site_xpos[env._gripper_site]) for s in states[1:]])
            delta = np.linalg.norm(np.stack([np.asarray(s.data.xpos[env._obj_body])
                                             for s in states[1:]]) - hand, axis=1)
            assert np.isfinite([reward, err, delta.min(), cube[:, 2].max()]).all()
            row = dict(seed=seed, steps=len(states)-1, reward=round(reward, 5),
                       reached=int(states[-1].info["reached_box"]), lifted=int(grasp),
                       success=int(success), final_error_m=round(err, 7),
                       min_gripper_distance_m=round(float(delta.min()), 7),
                       max_z_m=round(cube[:, 2].max(), 7),
                       end_z_m=round(cube[-1, 2], 7))
            rows.append(row)
            print(row)
            for i, xyz in enumerate(cube):
                if i % 5 == 0 or i == len(cube)-1:
                    paths.append([seed, i, *xyz, *target])
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output / "poses.npz", **poses)
        with (args.output / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        with (args.output / "trajectories.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["seed", "step", "x", "y", "z", "tx", "ty", "tz"])
            writer.writerows([r[0], r[1], *(f"{x:.8f}" for x in r[2:])] for r in paths)
        print(f"success rate = {sum(row['success'] for row in rows)}/{len(rows)}")

    inf.run_record = record_metrics
    sys.argv = ["inference.py", *rest, "--record", "metrics"]
    inf.main()


if __name__ == "__main__":
    main()
