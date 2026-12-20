"""Plot the measured checkpoints and held-out episodes. Requires matplotlib."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from report import ROOT, evaluate, read_rows

LABELS = {
    "baseline": ("Базовая модель", "#1857B7"),
    "max_iters_500": ("500 итераций", "#E18115"),
    "box_target_strong": ("box_target = 40", "#B53F59"),
    "qpos_strong": ("robot_target_qpos = 30", "#7251A3"),
    "box_target_half": ("box_target = 4", "#048476"),
}
INK = "#162E46"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#CED7DF",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0})


def curves(names):
    split = "qpos_strong" in names
    fig, panels = plt.subplots(1, 2 if split else 1, figsize=(12, 4.9), squeeze=False,
                               gridspec_kw={"width_ratios": [1.7, 1]} if split else None)
    fig.subplots_adjust(left=.07, bottom=.16, top=.73, right=.97, wspace=.2)
    fig.text(.025, .9, "Средняя награда при обучении", size=19, weight="bold")
    fig.text(.025, .83, "По оси Y — Train/mean_reward. Показаны замеры каждые 50 итераций и последний шаг.", color="#516880")
    for name in names:
        ax = panels[0, int(name == "qpos_strong")]
        label, color = LABELS[name]
        rows = read_rows(ROOT / name / "progress.csv")
        x = [int(r["iteration"]) for r in rows]
        y = [float(r["mean_reward"]) for r in rows]
        short = name == "max_iters_500"
        ax.plot(x, y, color=color, lw=2 if short else 2.5, ls="--" if short else "-",
                marker="o" if not short else "s", markersize=3 if not short else 4, label=label)
    for i, ax in enumerate(panels[0]):
        ax.set(xlim=(0, 1020), xticks=range(0, 1001, 200))
        ax.set_xlabel("Итерация", labelpad=9)
        ax.tick_params(pad=6, labelsize=10)
        ax.grid(axis="y", color="#E0E7EE")
        ax.yaxis.set_major_locator(MaxNLocator(6))
        if not i:
            ax.set_ylim(0, 1530)
        ax.legend(loc="lower right", ncol=1 if i else 2, framealpha=.95,
                  edgecolor="none", fontsize=10)
    fig.savefig(ROOT / "training.png", dpi=160)
    plt.close(fig)


def performance(names):
    fig, ax = plt.subplots(figsize=(12, 1.85 + .91 * len(names)))
    fig.subplots_adjust(left=.218, right=.81, bottom=.14, top=1-1.55/fig.get_figheight())
    fig.text(.025, .905, "Расстояние от кубика до цели в конце эпизода", size=18, weight="bold")
    fig.text(.025, .807, "Каждая точка — один эпизод. Успех засчитывается при ошибке меньше 5 см.", color="#516880")
    ax.axvspan(0, 5, color="#E5F5EF")
    ax.axvline(5, color="#217359", lw=1.5, ls="--")
    right = ax.get_yaxis_transform()
    ax.text(1.055, 1.035, "Среднее", ha="center", transform=ax.transAxes, weight="bold")
    ax.text(1.17, 1.035, "Успехи", ha="center", transform=ax.transAxes, weight="bold")
    for i, name in enumerate(names):
        rows = read_rows(ROOT / name / "episodes.csv")
        errors = sorted(100*float(r["final_error_m"]) for r in rows)
        # Stack neighbouring points so all ten tests remain visible.
        levels = [v for k in range(5) for v in (-.045-.09*k, .045+.09*k)]
        last = {}
        for x in errors:
            level = next(j for j in levels if x - last.get(j, -10) > .67)
            last[level] = x
            ax.scatter(x, i+level, color=LABELS[name][1], s=24,
                       edgecolor="white", linewidth=.6, zorder=3)
        info = evaluate(name)
        ax.text(1.055, i, f'{sum(errors)/len(errors):.2f} см'.replace(".", ","), transform=right,
                ha="center", va="center")
        ax.text(1.17, i, f'{info["sr"]}/10', transform=right, va="center", ha="center", weight="bold")
    ax.set_yticks(range(len(names)), labels=[LABELS[k][0] for k in names])
    ax.set_ylim(len(names)-.5, -.5)
    ax.set_xlim(-.5, max(50, ax.get_xlim()[1]))
    ax.set_xlabel("Ошибка, см", labelpad=6)
    ax.tick_params(pad=5)
    ax.grid(axis="y", color="#E0E7EE")
    fig.savefig(ROOT / "evaluation.png", dpi=160)
    plt.close(fig)


def cpu_pair():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios":[1.25, 1]})
    fig.subplots_adjust(left=.075, right=.97, bottom=.16, top=.7, wspace=.28)
    fig.text(.025, .9, "Проверка гипотезы на CPU", size=19, weight="bold")
    fig.text(.025, .82, "Две модели, 64 среды, 1001 итерация. Одинаковые условия для десяти пар эпизодов.", color="#516880")
    left, right = axes
    for name, label, offset in [("baseline", "Вес 8", -.11), ("box_target_half", "Вес 4", .11)]:
        folder = ROOT / "cpu" / name
        color = LABELS[name][1]
        rows = read_rows(folder / "progress.csv")
        left.plot([int(r["iteration"]) for r in rows], [float(r["mean_reward"]) for r in rows],
                  marker="o", markersize=3.5, lw=2, color=color, label=label)
        eps = read_rows(folder / "episodes.csv")
        right.scatter([int(r["seed"])+offset for r in eps], [100*float(r["final_error_m"]) for r in eps],
                      s=32, color=color, label=label, zorder=3)
    left.set(xlabel="Итерация",xlim=(0,1020),xticks=range(0,1001,200))
    left.set_title("Награда при обучении", loc="left", fontsize=12, pad=10, color=INK)
    right.set_title("Ошибка в конце эпизода, см", loc="left", fontsize=12, pad=10, color=INK)
    right.axhspan(0, 5, color="#E5F5EF")
    right.axhline(5, color="#217359", lw=1.5, ls="--")
    right.set(xticks=range(42,52), xlabel="Seed эпизода", ylim=(0,None))
    for ax in axes:
        ax.grid(axis="y",color="#E0E7EE")
        ax.tick_params(pad=6, labelsize=10)
        ax.xaxis.labelpad=9
    left.legend(ncol=2,fontsize=10,framealpha=.9,edgecolor="none")
    fig.savefig(ROOT / "cpu" / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    curves(list(LABELS))
    performance(list(LABELS))
    if (ROOT / "cpu" / "baseline" / "metrics.json").exists():
        cpu_pair()
