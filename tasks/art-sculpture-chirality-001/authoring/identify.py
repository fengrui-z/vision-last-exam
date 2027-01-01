"""Exclude opposite-handed camera fits to the original sculptures."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from geometry import scenes

ROOT = Path(__file__).resolve().parents[1]


def witnesses(shape, vein):
    # Locate interior points near the surface, then check the implicit field.
    p0, p1, r0, r1 = [x.astype(float) for x in shape]
    edge = p1 - p0
    den = (edge**2).sum(axis=1)

    def field(p):
        w = p[:, None, :] - p0
        u = (np.einsum("ijk,jk->ij", w, edge) / den).clip(0, 1)
        gap = np.linalg.norm(w - u[..., None] * edge, axis=2) - r0 - u * (r1 - r0)
        x, y, z = p.T
        return -np.log(np.exp(-8.5 * gap).sum(axis=1)) / 8.5 + 0.028 * np.sin(
            2.9 * x + vein
        ) * np.cos(2.7 * y - 0.8 * z)

    rng = np.random.default_rng(0)
    idx = rng.integers(len(edge), size=5000)
    frac = rng.uniform(-0.4, 1.4, size=(len(idx), 1)).clip(0, 1)
    start = p0[idx] + frac * edge[idx]
    ray = rng.normal(size=start.shape)
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    lo, hi = np.zeros(len(idx)), np.full(len(idx), 5.0)
    for _ in range(15):
        mid = (lo + hi) / 2
        inside = field(start + mid[:, None] * ray) < -0.003
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    p = start + lo[:, None] * ray
    assert field(p).max() < -0.00299
    # Order spatially separated witnesses first for quicker pruning.
    dist = np.linalg.norm(p, axis=1)
    indices = []
    for _ in range(96):
        i = np.argmax(dist)
        indices.append(i)
        dist = np.minimum(dist, np.linalg.norm(p - p[i], axis=1))
    return np.vstack([p[indices], p[dist > 0]])


def check(exe):
    labels = {}
    for k, shape, vein, views in scenes():
        p = witnesses(shape, vein)
        signs = []
        for suffix, (matrix, fov, distance, _, _) in zip("ab", views):
            path = ROOT / f"environment/assets/coral_chiral/pair_{k}_{suffix}.png"
            im = np.asarray(Image.open(path))
            dist = distance_transform_edt(im[..., 0] <= im[..., 2])
            world = p @ matrix.T
            uv = (
                384
                * world[:, :2]
                / ((distance - world[:, 2:]) * np.tan(np.deg2rad(fov / 2)))
            )
            x, y = np.floor(384 + uv * [1, -1]).astype(int).T
            assert x.min() >= 0 and y.min() >= 0 and x.max() < 768 and y.max() < 768
            err = dist[y, x].max() + np.sqrt(0.5)
            sign = int(np.sign(np.linalg.det(matrix)))
            signs.append(sign)
            # Extreme well-inside foreground pixels in 32 image directions.
            yy, xx = np.where(distance_transform_edt(im[..., 0] > im[..., 2]) >= 2.0)
            phi = np.arange(32) * (np.pi / 16)
            dx, dy = np.cos(phi), np.sin(phi)
            h = [np.max((xx - 383.5) * a + (383.5 - yy) * b) for a, b in zip(dx, dy)]
            support = np.column_stack([dx, dy, (np.array(h) - 5) / 384])
            p0, p1, r0, r1 = shape
            ends = np.vstack(
                (np.column_stack([p0, r0]), np.column_stack([p1, r1]))
            ).astype(float)
            miss = np.max(np.array(h) - (uv @ support[:, :2].T).max(axis=0))
            assert max(err, miss) < 5
            assert p.shape == (5000, 3) and ends.shape == (30, 4)
            assert np.max(np.linalg.norm(ends[:, :3], axis=1) + ends[:, 3]) < 2.251
            print(
                f"{k}{suffix} sign {sign:+d} outside <= {err:.4f} px shortfall {max(0, miss):.4f} px",
                flush=True,
            )
            # Sign here selects a component of O(3). No pose is supplied.
            subprocess.run(
                [exe, str(-sign)],
                input=p.tobytes() + dist.tobytes() + support.tobytes() + ends.tobytes(),
                check=True,
            )

        labels[k] = "same" if signs[0] == signs[1] else "mirrored"
    assert labels == json.loads((ROOT / "tests/gt.json").read_text())


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "exclude"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                str(Path(__file__).with_name("exclude.cpp")),
                "-o",
                str(exe),
            ],
            check=True,
        )
        check(exe)
