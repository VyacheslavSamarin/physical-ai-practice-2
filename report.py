"""Recalculate the observation table from the exported Colab readings."""
import csv
import json
from pathlib import Path
from statistics import mean

from prepare import EXPERIMENTS

ROOT = Path(__file__).parent / "results"


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_episodes(eps):
    assert [int(r["seed"]) for r in eps] == list(range(42, 52))
    assert all(int(r["steps"]) == 150 for r in eps)
    for row in eps:
        assert int(row["success"]) == (float(row["final_error_m"]) < .05)
        assert int(row["lifted"]) == (float(row["max_z_m"]) > .20)
        assert int(row["reached"]) == (float(row["min_gripper_distance_m"]) < .012)


def evaluate(name, cpu=False):
    folder = (ROOT / "cpu" if cpu else ROOT) / name
    meta = json.loads((folder / "metrics.json").read_text())
    eps = read_rows(folder / "episodes.csv")
    curve = read_rows(folder / "progress.csv")
    check_episodes(eps)
    device, count = ("cpu", 64) if cpu else ("cuda:0", 4096)
    assert meta["device"] == device and meta["num_envs"] == count
    assert meta["steps_per_env"] == 40 and meta["elapsed_seconds"] > 0
    assert meta["seed"] == 1 and meta["experiment"] == name
    n = 500 if name == "max_iters_500" else 1001
    assert meta["iterations"] == n and meta["checkpoint"] == f"model_{n-1}.pt"
    assert [int(r["iteration"]) for r in curve] == sorted(set(range(50, n, 50)) | {n-1})
    assert abs(float(curve[-1]["mean_reward"]) - meta["final_mean_reward"]) <= .0051
    change = EXPERIMENTS[name]
    expected = dict(gripper_box=4., box_target=8., no_floor_collision=.25, robot_target_qpos=.3)
    if change:
        expected[change[0]] = change[1]
    assert expected == meta["scales"]
    cmd = f"python train.py --device {device} --num_envs {count} --exp_name {name}"
    if n == 500:
        cmd += " --max_iters 500"
    return dict(name=name, code=f"env_cfg.reward_config.scales.{change[0]} = {change[1]}" if change else "—",
                command=cmd, reward=round(meta["final_mean_reward"], 2), time=meta["elapsed_seconds"],
                sr=sum(int(r["success"]) for r in eps), reached=sum(int(r["reached"]) for r in eps),
                lifted=sum(int(r["lifted"]) for r in eps),
                error_cm=round(100*mean(float(r["final_error_m"]) for r in eps), 3),
                max_z_cm=round(100*mean(float(r["max_z_m"]) for r in eps), 3))


def interim_rows():
    name = "box_target_half"
    folder = ROOT / name
    meta = json.loads((folder / "interim.json").read_text())
    curve = read_rows(folder / "progress_interrupted.csv")
    assert meta["status"] == "interrupted" and meta["experiment"] == name
    assert [int(r["iteration"]) for r in curve] == list(range(50, meta["last_logged_iteration"]+1, 50))
    rewards = {int(r["iteration"]): float(r["mean_reward"]) for r in curve}
    assert [m["iteration"] for m in meta["evaluations"]] == [350, 500]
    for m in meta["evaluations"]:
        i = m["iteration"]
        assert m["checkpoint"] == f"model_{i}.pt" and i < meta["target_iterations"]
        eps = read_rows(folder / f"episodes_{i}.csv")
        check_episodes(eps)
        yield dict(iteration=i, reward=rewards[i], time=m["elapsed_seconds"],
                   sr=sum(int(r["success"]) for r in eps),
                   reached=sum(int(r["reached"]) for r in eps),
                   lifted=sum(int(r["lifted"]) for r in eps),
                   error_cm=100*mean(float(r["final_error_m"]) for r in eps),
                   max_z_cm=100*mean(float(r["max_z_m"]) for r in eps))


if __name__ == "__main__":
    rows = [evaluate(name) for name in EXPERIMENTS]
    cpu_rows = [evaluate(name, cpu=True) for name in ("baseline", "box_target_half")] if (ROOT / "cpu" / "baseline" / "metrics.json").exists() else []
    base = rows[0]
    with (ROOT / "observations.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["Эксперимент","Изменения в коде","Команда запуска","mean_reward","SR",
                    "Δ mean_reward","Δ SR, п. п.","Время, с","Подходы","Подъёмы",
                    "Средняя ошибка, см","Средняя максимальная высота, см","Поведение"])
        for r in rows:
            comment = (ROOT / r["name"] / "observation.txt").read_text().strip()
            w.writerow([r["name"], r["code"], r["command"], r["reward"], f'{r["sr"]}/10',
                        round(r["reward"]-base["reward"],2), 10*(r["sr"]-base["sr"]),
                        r["time"], r["reached"], r["lifted"], r["error_cm"], r["max_z_cm"], comment])
            print(r["name"], r["reward"], f'SR {r["sr"]}/10', r["error_cm"], "см")

        for r in interim_rows():
            i = r["iteration"]
            w.writerow([f"box_target_half (первый запуск, шаг {i})",
                        "env_cfg.reward_config.scales.box_target = 4.0",
                        "python train.py --device cuda:0 --num_envs 4096 --exp_name box_target_half",
                        r["reward"], f'{r["sr"]}/10', round(r["reward"]-base["reward"],2),
                        10*(r["sr"]-base["sr"]), r["time"], r["reached"], r["lifted"],
                        round(r["error_cm"],3), round(r["max_z_cm"],3),
                        "Захват дошёл до кубика во всех тестах. Подъёмов нет. Сравнение с финальным baseline при разном бюджете."])
            print("box_target_half", i, r["reward"], f'SR {r["sr"]}/10', "(interim)")

        for r in cpu_rows:
            control = cpu_rows[0]
            comment = (ROOT / "cpu" / r["name"] / "observation.txt").read_text().strip()
            w.writerow([r["name"] + " (CPU)", r["code"], r["command"], r["reward"], f'{r["sr"]}/10',
                        round(r["reward"]-control["reward"],2), 10*(r["sr"]-control["sr"]),
                        r["time"], r["reached"], r["lifted"], r["error_cm"], r["max_z_cm"], comment])
            print(r["name"], "CPU", r["reward"], f'SR {r["sr"]}/10', r["error_cm"], "см")
