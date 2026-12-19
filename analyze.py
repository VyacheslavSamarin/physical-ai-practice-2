"""Recompute the summary and figures, checking the evaluation against saved poses."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from prepare import EXPERIMENTS

COLORS = ["#2457a5", "#e28821", "#098273", "#a03868", "#7852b3"]
NAMES = list(EXPERIMENTS)


def read(root, name):
    folder = root / name
    meta = json.loads((folder / "run.json").read_text())
    with (folder / "train.csv").open() as f:
        rows = list(csv.DictReader(f))
    x = np.array([int(r["iteration"]) for r in rows])
    y = np.array([float(r["Train/mean_reward"] or "nan") for r in rows])
    assert np.array_equal(x, np.arange(meta["iterations"]))
    assert y[-1] == meta["final_mean_reward"] and np.all(np.isfinite(y[3:]))
    with (folder / "episodes.csv").open() as f:
        eps = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in eps] == list(range(42, 52))
    starts = []
    with np.load(folder / "poses.npz") as poses:
        for r in eps:
            seed = r["seed"]
            q = poses[f"qpos_{seed}"]
            target = poses[f"target_{seed}"].flatten()
            assert np.isfinite(q).all() and len(q) == int(r["steps"])+1
            err = np.linalg.norm(q[-1, 9:12].astype(float) - target)
            assert abs(float(r["final_error_m"])-err) <= 1e-6
            assert int(r["success"]) == (err < .05)
            assert int(r["lifted"]) == (q[:, 11].max() > .2)
            assert int(r["reached"]) == (float(r["min_gripper_distance_m"]) < .012)
            starts.append(np.r_[q[0], target])
    return meta, y, eps, np.array(starts)


def summary(dataset, output):
    base_reward = dataset[0][1][-1]
    base_sr = sum(int(e["success"]) for e in dataset[0][2])
    table = []
    for meta, y, eps, starts in dataset:
        assert np.array_equal(starts, dataset[0][3])
        sr = sum(int(e["success"]) for e in eps)
        row = dict(experiment=meta["experiment"], mean_reward=round(y[-1], 3),
                   delta_reward=round(y[-1]-base_reward, 3), successes=sr, episodes=len(eps),
                   delta_sr_pp=(sr-base_sr)*10, seconds=meta["elapsed_seconds"],
                   reached=sum(int(e["reached"]) for e in eps),
                   lifted=sum(int(e["lifted"]) for e in eps),
                   mean_final_error_cm=round(np.mean([100*float(e["final_error_m"]) for e in eps]), 2),
                   mean_max_z_cm=round(np.mean([100*float(e["max_z_m"]) for e in eps]), 2))
        table.append(row)
        print(row)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_facecolor("#f4f7fb")
    ax.grid(axis="y", color="#dce4ef", linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def plot(dataset, output):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":"#19354a",
                         "axes.labelcolor":"#19354a", "axes.titleweight":"bold",
                         "xtick.color":"#42596e", "ytick.color":"#42596e"})
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.7), height_ratios=[2.1, 1])
    fig.subplots_adjust(left=.085, right=.97, top=.86, bottom=.105, hspace=.45)
    fig.text(.085,.936,"Как менялась награда во время обучения", fontsize=20, weight="bold")
    fig.text(.085,.895,"Тонкая линия — Train/mean_reward, жирная — среднее за 25 итераций. У панелей разные шкалы.", fontsize=11)
    for ax, indices in zip(axes, [[0, 1, 2, 4], [3]]):
        style(ax)
        for i in indices:
            y = dataset[i][1]
            x = np.arange(len(y))
            ax.plot(x, y, linewidth=1, color=COLORS[i], alpha=.22)
            smooth = np.convolve(y, np.ones(25)/25, mode="valid")
            ax.plot(x[24:], smooth, color=COLORS[i], label=NAMES[i],
                    linestyle="--" if i==1 else "-", linewidth=2.2)
            ax.scatter(x[-1], y[-1], s=41, color=COLORS[i], zorder=5, clip_on=False)
        ax.legend(loc="lower right", ncol=2, fontsize=10, framealpha=.93, edgecolor="none")
        ax.set_xlim(0,1000)
        ax.set_xticks(np.arange(0,1001,100))
        ax.set_ylabel("Награда")
    axes[0].axvline(499, linestyle=":", color="#6e7c89", lw=1.2)
    axes[1].set_xlabel("Итерация PPO", labelpad=9)
    fig.savefig(output / "training.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11,5.1))
    fig.subplots_adjust(left=.22, right=.965, top=.77, bottom=.19)
    fig.text(.035,.89,"Расстояние от кубика до цели в конце эпизода", fontsize=19, weight="bold")
    fig.text(.035,.81,"Каждая точка — один эпизод. Зелёная зона — успех, чёрная черта — медиана.", fontsize=11)
    style(ax)
    ax.axvspan(0,5, color="#c9eddc")
    ax.axvline(5, color="#098273", linestyle="--", linewidth=1)
    for i, (_, _, eps, _) in enumerate(dataset):
        errors = np.array([100*float(e["final_error_m"]) for e in eps])
        ax.scatter(errors, i+np.linspace(-.20,.20,10), s=50, edgecolors="white", linewidths=.6, color=COLORS[i])
        ax.vlines(np.median(errors), i-.29, i+.29, lw=2, color="#102736")
    ax.set_xlim(left=0)
    ax.set_yticks(range(5), NAMES)
    ax.set_ylim(4.5,-.5)
    ax.set_xlabel("Ошибка, см", labelpad=10)
    fig.savefig(output / "errors.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path("results"))
    args = parser.parse_args()
    dataset = [read(args.root, n) for n in NAMES]
    print("Matching learning curves through iteration 499:",
          np.array_equal(dataset[0][1][:500], dataset[1][1], equal_nan=True))
    summary(dataset, args.root)
    plot(dataset, args.root)
