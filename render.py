"""Render three poses per policy from the actual MuJoCo replay, no retraining."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from mujoco_playground import registry
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from prepare import EXPERIMENTS


def render(root, seed, output):
    env = registry.load("PandaPickCube")
    model = env.mj_model
    model.vis.quality.shadowsize = 2048
    model.vis.global_.offwidth = 560
    model.vis.global_.offheight = 400
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [.46, 0, .34]
    cam.distance, cam.azimuth, cam.elevation = 1.48, 123, -21
    names = list(EXPERIMENTS)
    width, height = 480, 328
    page = Image.new("RGB", (width*3+80, 120+len(names)*(height+62)), "#f7f9fc")
    draw = ImageDraw.Draw(page)

    def label(x, y, txt, size, weight="normal", color="#163250"):
        font = font_manager.FontProperties(family="DejaVu Sans", weight=weight)
        draw.text((x, y), txt, font=ImageFont.truetype(font_manager.findfont(font), size), fill=color)

    label(32, 15, f"Перенос кубика  /  seed {seed}", 34, "bold")
    label(32, 66, "Зелёный кубик — объект, полупрозрачная красная метка — цель. Время указано от начала эпизода.", 23)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for i, name in enumerate(names):
            with np.load(root / name / "poses.npz") as poses:
                qpos = poses[f"qpos_{seed}"]
                target = poses[f"target_{seed}"]
            error = np.linalg.norm(qpos[-1, 9:12] - target.flatten())
            y = 110 + (height+62)*i
            label(32, y, name, 25, "bold")
            label(32+width+8, y+1, f"Макс. высота {100*qpos[:,11].max():.1f} см", 23)
            label(32+2*(width+8), y+1, f"Ошибка в конце {100*error:.1f} см", 23)
            for col, idx in enumerate([min(25, len(qpos)-1), min(75, len(qpos)-1), len(qpos)-1]):
                data.qpos[:] = qpos[idx]
                data.mocap_pos[:] = target
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                x = 32 + col*(width+8)
                page.paste(Image.fromarray(renderer.render()), (x, y+39))
                draw.rectangle((x, y+39, x+95, y+75), fill="#123255")
                label(x+12, y+44, f"{idx*env.dt:.2f} с", 20, color="white")
    page.save(output, quality=91)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="replay.jpg")
    args = parser.parse_args()
    render(args.root, args.seed, args.output)
