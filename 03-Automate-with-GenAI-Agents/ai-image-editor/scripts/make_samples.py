"""Generate small synthetic demo images into ./samples (no downloads needed)."""
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 480, 320
OUT = Path(__file__).resolve().parent.parent / "samples"
rng = np.random.default_rng(7)


def vgrad(top, bottom, h=H, w=W):
    t = np.linspace(0, 1, h)[:, None, None]
    return (np.array(top) * (1 - t) + np.array(bottom) * t) * np.ones((h, w, 3))


def save(arr, name):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(OUT / name, quality=82)


def ridge(base, amp, seed, freq=(7, 17, 41)):
    r = np.random.default_rng(seed)
    x = np.arange(W)
    y = base + sum(amp / (i + 1) * np.sin(x / W * f * np.pi + r.uniform(0, 6)) for i, f in enumerate(freq))
    return y


def sunset():
    img = vgrad((235, 92, 40), (255, 190, 80), h=int(H * 0.72))
    img = np.vstack([img, np.zeros((H - img.shape[0], W, 3)) + (28, 18, 22)])
    yy, xx = np.mgrid[:H, :W]
    sun = ((xx - W * 0.5) ** 2 + (yy - H * 0.66) ** 2) < 40 ** 2
    img[sun & (yy < H * 0.72)] = (255, 236, 160)
    hill = ridge(H * 0.74, 6, 3, (3, 5))
    img[yy > hill[None, :]] = (28, 18, 22)
    save(img, "sunset_over_hills.jpg")


def mountain():
    img = vgrad((90, 150, 225), (190, 220, 245))
    yy = np.mgrid[:H, :W][0]
    far = ridge(H * 0.48, 50, 11, (9, 23, 47))
    img[yy > far[None, :]] = (112, 118, 132)
    near = ridge(H * 0.68, 38, 5, (11, 29, 59))
    img[yy > near[None, :]] = (70, 74, 86)
    snow = (yy > far[None, :]) & (yy < far[None, :] + 14)
    img[snow] = (245, 247, 250)
    save(img, "mountain_peaks.jpg")


def beach():
    img = vgrad((110, 175, 235), (200, 228, 248), h=int(H * 0.42))
    sea = vgrad((20, 120, 175), (10, 80, 130), h=int(H * 0.40))
    sand = np.zeros((H - img.shape[0] - sea.shape[0], W, 3)) + (232, 208, 150)
    img = np.vstack([img, sea, sand])
    img[:, :, :] += rng.normal(0, 3, img.shape)
    save(img, "beach_ocean_waves.jpg")


def forest():
    img = vgrad((190, 225, 200), (40, 110, 55))
    yy, xx = np.mgrid[:H, :W]
    for x0 in rng.integers(0, W, 18):
        top = rng.integers(int(H * 0.25), int(H * 0.5))
        img[(abs(xx - x0) < 5) & (yy > top)] = (70, 50, 30)
        crown = ((xx - x0) ** 2 + ((yy - top) * 1.2) ** 2) < 34 ** 2
        img[crown] = (rng.integers(20, 50), rng.integers(100, 150), rng.integers(30, 60))
    img[int(H * 0.8):] = (35, 95, 40)
    save(img, "green_forest_trees.jpg")


def night():
    img = vgrad((6, 8, 30), (20, 22, 55))
    for _ in range(140):
        x, y = rng.integers(0, W), rng.integers(0, int(H * 0.8))
        img[y, x] = (255, 255, 235)
        if rng.random() < 0.2:
            img[y:y + 2, x:x + 2] = (255, 255, 220)
    yy, xx = np.mgrid[:H, :W]
    img[((xx - 380) ** 2 + (yy - 70) ** 2) < 22 ** 2] = (240, 240, 220)
    save(img, "starry_night_sky.jpg")


def desert():
    img = vgrad((110, 170, 230), (200, 225, 245), h=int(H * 0.45))
    sand = vgrad((226, 180, 100), (200, 150, 80), h=H - img.shape[0])
    img = np.vstack([img, sand])
    yy = np.mgrid[:H, :W][0]
    d = ridge(H * 0.62, 18, 9, (2, 4))
    img[yy > d[None, :]] = (214, 166, 92)
    save(img, "desert_sand_dunes.jpg")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for fn in (sunset, mountain, beach, forest, night, desert):
        fn()
    print("Wrote", len(list(OUT.glob("*.jpg"))), "images to", OUT)
