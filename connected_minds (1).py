"""Connected Minds: a 3D neural sphere. Needs: py -m pip install numpy pillow imageio-ffmpeg"""
import subprocess
import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS, SECONDS = 1280, 720, 30, 16
TITLE, SUBTITLE = "CONNECTED MINDS", "every idea grows when it is shared"
GOLD, TEAL, IVORY = np.array((232, 190, 120)), np.array((80, 200, 210)), (240, 236, 228)
rng = np.random.default_rng(5)

# Nodes spread evenly over a sphere (golden spiral)
N = 220
k = np.arange(N) + .5
phi, theta = np.arccos(1 - 2 * k / N), np.pi * (1 + 5**.5) * k
NODES = np.stack([np.sin(phi) * np.cos(theta), np.cos(phi), np.sin(phi) * np.sin(theta)], 1)

# Connect each node to its 4 nearest neighbours
dist = np.linalg.norm(NODES[:, None] - NODES[None], axis=2)
EDGES = sorted({tuple(sorted((i, int(j)))) for i in range(N) for j in np.argsort(dist[i])[1:5]})
PULSES = [(EDGES[i], rng.random(), .25 + .45 * rng.random())
          for i in rng.choice(len(EDGES), 70, replace=False)]

# Two tilted orbit rings
a = np.linspace(0, 2 * np.pi, 240)
ring = np.stack([1.45 * np.cos(a), np.zeros_like(a), 1.45 * np.sin(a)], 1)

def rotate(p, ax, ay):
    cy, sy, cx, sx = np.cos(ay), np.sin(ay), np.cos(ax), np.sin(ax)
    x = p[:, 0] * cy - p[:, 2] * sy
    z = p[:, 0] * sy + p[:, 2] * cy
    y = p[:, 1] * cx - z * sx
    return np.stack([x, y, p[:, 1] * sx + z * cx], 1)

def project(p, zoom):
    s = zoom / (4 + p[:, 2])
    return np.stack([W / 2 + p[:, 0] * s, H * .43 - p[:, 1] * s], 1)

def ease(x):
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)

yy, xx = np.mgrid[:H, :W]
glow_bg = np.exp(-np.hypot(xx - W / 2, yy - H * .43) / 320)[..., None]
BACK = np.array((5, 8, 18)) + glow_bg * np.array((12, 30, 48))
FONT_BIG, FONT_SMALL = ImageFont.load_default(size=44), ImageFont.load_default(size=22)

def frame(t):
    layer = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(layer)
    grow = ease(t / 4)
    zoom = 880 * (.85 + .15 * grow)
    p = rotate(NODES * grow, .35 + .1 * np.sin(t * .4), t * .28)
    xy = project(p, zoom)
    near = np.clip((1 - p[:, 2]) / 2, 0, 1)             # 1 = front, 0 = back
    mix = ((NODES[:, 1] + 1) / 2)[:, None]
    colors = GOLD * mix + TEAL * (1 - mix)

    for tilt, spin in ((.45, .2), (-.3, -.15)):
        r = project(rotate(rotate(ring, 0, t * spin), tilt, 0), zoom)
        d.line([tuple(v) for v in r], fill=tuple(int(90 * grow) for _ in range(3)), width=1)

    links = int(len(EDGES) * ease((t - 2) / 5))         # connections appear
    for i, j in EDGES[:links]:
        c = (colors[i] + colors[j]) / 2 * (.12 + .6 * (near[i] + near[j]) / 2)
        d.line([tuple(xy[i]), tuple(xy[j])], fill=tuple(c.astype(int)), width=1)

    for i in np.argsort(-p[:, 2]):
        size = 1 + 3.2 * near[i]
        c = tuple((colors[i] * (.25 + .75 * near[i])).astype(int))
        x, y = xy[i]
        d.ellipse((x - size, y - size, x + size, y + size), fill=c)

    if t > 5:                                           # travelling light pulses
        for (i, j), phase, speed in PULSES:
            u = (phase + t * speed) % 1
            x, y = xy[i] * (1 - u) + xy[j] * u
            size = 1.5 + 2 * (near[i] + near[j]) / 2
            d.ellipse((x - size, y - size, x + size, y + size), fill=IVORY)

    img = BACK + np.asarray(layer, float)
    for radius, power in ((4, .7), (18, .9)):
        img += power * np.asarray(layer.filter(ImageFilter.GaussianBlur(radius)), float)
    out = Image.fromarray(img.clip(0, 255).astype(np.uint8))

    fade = ease((t - 7) / 2)
    if fade:
        text = out.copy()
        d = ImageDraw.Draw(text)
        spacing = 14
        total = sum(FONT_BIG.getlength(ch) + spacing for ch in TITLE) - spacing
        x = (W - total) / 2
        for ch in TITLE:                                # wide letter spacing
            d.text((x, 618), ch, font=FONT_BIG, fill=IVORY, anchor="lm")
            x += FONT_BIG.getlength(ch) + spacing
        d.line((W / 2 - 60, 652, W / 2 + 60, 652), fill=tuple(GOLD), width=2)
        d.text((W / 2, 680), SUBTITLE, font=FONT_SMALL, fill=(165, 180, 195), anchor="mm")
        out = Image.blend(out, text, fade)
    return np.asarray(out)

if __name__ == "__main__":
    ff = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
         "-crf", "18", "-pix_fmt", "yuv420p", "connected_minds.mp4"], stdin=subprocess.PIPE)
    for i in range(FPS * SECONDS):
        ff.stdin.write(frame(i / FPS).tobytes())
    ff.stdin.close()
    ff.wait()
    print("Saved connected_minds.mp4")
