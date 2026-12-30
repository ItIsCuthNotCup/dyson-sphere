"""CPU storyboard for Dyson sphere. Run from any directory with Python, NumPy,
SciPy and Pillow >= 10.1. Samples the shot's camera and rigid transforms.
Uses depth-sorted, simplified hulls and illustrative light. This provides
a blocking reference with approximate occlusion and brightness.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

import foundry
import trajectory as tr


BEATS = (
    (4.0, "Solar pullback"), (10.25, "First arrivals"), (16.5, "Far side fills"),
    (21.0, "Near pass"), (26.5, "Final approach"), (31.25, "Last iris"),
    (36.0, "Totality"), (40.5, "First light"), (47.5, "Outlets open"),
)
W, H = 640, 360
ICE, STEEL, GOLD = "#7edfd8", "#8fa8c3", "#ffb569"
INK, WHITE, MUTED = "#0c121c", "#f3f1e9", "#b0becd"


def project(points, camera):
    """Perspective divide, then invert the shot's radial lens mapping."""
    depth = camera[0] - points[..., 2:]
    uv = camera[3:5] + points[..., :2] * camera[7] / np.maximum(depth, .01)
    uv = uv.clip(-2, 2)
    xy = uv
    for _ in range(6):
        r2 = (xy ** 2).sum(axis=-1, keepdims=True)
        xy = uv / (1 + r2 * (.091 + .013 * r2))
    return np.rint(xy * [2 * H, -2 * H] + [W, H]).astype(int)


def sunlight(camera):
    """A flat color key with a bright limb, on the same lens as the hulls."""
    y, x = np.ogrid[H:-H:-1, -W:W]
    u, v = x / (2 * H), y / (2 * H)
    r2 = u * u + v * v
    lens = 1 + r2 * (.091 + .013 * r2)
    radius = np.hypot(u * lens - camera[3], v * lens - camera[4]) / camera[6]
    levels = [0, .68, .94, .994, 1, 1.02, 1.20]
    colors = [(255, 224, 150), (255, 165, 79), (247, 105, 41),
              (255, 181, 80), (255, 249, 204), (184, 74, 28), (41, 16, 10)]
    rgb = np.stack([np.interp(radius, levels, channel)
                    for channel in zip(*colors)], axis=-1)
    sun = Image.fromarray(rgb.astype('uint8'))
    mask = np.clip(1 - np.maximum(radius - 1, 0) * 5, 0, 1)
    return sun, Image.fromarray((mask ** 3 * 255).astype('uint8'))


def panel(t):
    camera = tr.params(t)
    transforms, _, count = tr.deploy(t)
    body = transforms[0]
    # Three ring contours in the hull's local deck plane. Use the first
    # solid of the real shutter mesh for its rotating triangular footprint.
    rings = np.stack([foundry.poly(s) for s in (1., .91, .675)])
    vertices = body[:, None, :3, 3:4] + body[:, None, :3, :2] @ rings.transpose(0, 2, 1)
    vertices = vertices.swapaxes(-1, -2)
    leaf = foundry.Forge(0)
    leaf.leaf()
    footprint = np.array(leaf.faces[:6:2])[:, 0, :3]
    hinges = transforms[1:4, :, :3]
    blades = hinges[..., 3:] + hinges[..., :3] @ footprint.T
    shutter = project(blades.swapaxes(-1, -2), camera)
    hull = project(vertices, camera)
    centers = vertices[:, 0].mean(axis=1)
    normals = tr.unit(body[:, :3, 2])
    diffuse = np.clip(.55 + normals @ [-.40, .54, .18], .12, 1)
    docked = t >= tr.dock
    active = t > tr.when

    frame = Image.new("RGB", (2 * W, 2 * H), "#040912")
    pen = ImageDraw.Draw(frame)
    rng = np.random.default_rng(430)
    for x, y in rng.integers([2 * W, 2 * H], size=(560, 2)):
        pen.point((int(x), int(y)), fill="#8598ae")
    # Paint the star between the rear and near halves of the formation.
    for i in np.argsort(np.r_[centers[:, 2], 0.]):
        if i == tr.N:
            star, mask = sunlight(camera)
            frame.paste(star, mask=mask)
            continue
        if vertices[i, 0, :, 2].max() >= camera[0]:
            continue
        outer, bevel, inner = [list(map(tuple, ring)) for ring in hull[i]]
        if max(x for x, _ in outer) < 0 or min(x for x, _ in outer) >= 2 * W:
            continue
        in_flight = not docked[i]
        rim = GOLD if active[i] else ICE if in_flight else "#566c86"
        tint = np.array((34, 99, 107) if in_flight else (45, 67, 93))
        if active[i]:
            tint = np.array((137, 78, 41))
        face = tuple((tint * (.43 + .57 * diffuse[i])).astype(int))
        # A closed panel is solid. With the leaves lifted the background
        # must stay visible between projected edges, including the Sun.
        opened = body[i, 3, 3] > 0
        if not opened:
            pen.polygon(outer, fill=face)
        for k in range(3):
            pen.polygon([outer[k-1], outer[k], inner[k], inner[k-1]], fill=face)
        for blade in shutter[:, i]:
            pen.polygon(list(map(tuple, blade)), fill=face, outline="#111d2d")
        pen.line(bevel + bevel[:1], fill=rim)
        pen.line(outer + outer[:1], fill="#050913", width=2)
        if active[i] or in_flight:
            pen.line(inner + inner[:1], fill=rim, width=2)

    frame = frame.resize((W, H), Image.Resampling.LANCZOS)
    # Diffuse the visible warm highlights, never the hidden stellar disk.
    warm = ImageChops.subtract(frame.getchannel('R'), frame.getchannel('B'))
    glow = warm.filter(ImageFilter.GaussianBlur(9))
    frame = ImageChops.screen(frame, ImageOps.colorize(glow, "black", "#ff7d28"))
    return frame, int(docked.sum()), count


def storyboard():
    margin, gap, top, step = 48, 24, 134, H + 82
    width = 2 * margin + 3 * W + 2 * gap
    sheet = Image.new("RGB", (width, top + 3 * step + 68), INK)
    pen = ImageDraw.Draw(sheet)

    def text(x, y, words, size=21, color=WHITE, anchor="lm"):
        pen.text((x, y), words, fill=color, font=ImageFont.load_default(size=size), anchor=anchor)

    text(margin, 57, "DYSON SPHERE", 43)
    text(margin + 365, 61, "Camera and assembly plan", 27, MUTED)
    text(width - margin, 61, f"{tr.N} craft     /     {tr.DURATION} s     /     {tr.FPS} fps",
         24, WHITE, "rm")
    pen.line((margin, 102, width - margin, 102), fill="#374558")
    for i, (seconds, name) in enumerate(BEATS):
        x = margin + (i % 3) * (W + gap)
        y = top + (i // 3) * step
        frame, docked, outlets = panel(seconds)
        sheet.paste(frame, (x, y))
        pen.line((x, y + H, x + W, y + H), fill="#34465a", width=3)
        pen.line((x, y + H, x + round(W * seconds / tr.DURATION), y + H),
                 fill=GOLD, width=3)
        caption = y + H + 33
        s, f = divmod(round(seconds * tr.FPS), tr.FPS)
        text(x, caption, f"00:{s:02}:{f:02}", 21, GOLD)
        text(x + 116, caption, name, 24)
        status = f"{docked} docked" if not outlets else f"{outlets} outlets active"
        text(x + W, caption, status, 20, MUTED, "rm")

    y = top + 3 * step + 14
    for x, color, name in ((margin, ICE, "Approaching"), (margin + 200, STEEL, "Docked"),
                           (margin + 356, GOLD, "Active outlet")):
        pen.rectangle((x, y - 7, x + 14, y + 7), fill=color)
        text(x + 28, y, name, 21, MUTED)
    text(width - margin, y, "Simplified geometry     /     Timecode in minutes, seconds and frames",
         20, MUTED, "rm")
    return sheet


def main():
    parser = argparse.ArgumentParser(description="Project nine key frames of the Dyson sphere assembly shot.")
    parser.add_argument("--output", type=Path, default=Path("plan.png"),
                        help="new PNG file (default: plan.png in the working directory)")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("choose a .png output")
    try:
        if args.output.exists():
            parser.error(f"{args.output} already exists. Choose another --output path.")
        sheet = storyboard()
        with args.output.open("xb") as file:
            sheet.save(file, format="PNG")
    except OSError as error:
        parser.error(str(error))
    print(f"Wrote {args.output} ({sheet.width} x {sheet.height})")


if __name__ == "__main__":
    main()
