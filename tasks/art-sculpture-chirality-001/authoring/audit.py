"""Check transform parity and sampled PNG silhouettes on CPU."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from geometry import scenes

ROOT = Path(__file__).resolve().parents[1]
STEP = 8


def silhouette(shape, vein, matrix, fov, distance):
    # Transform pinhole rays back to local object coordinates.
    u = (np.arange(STEP // 2, 768, STEP) + .5 - 384) / 384
    x, y = np.meshgrid(u, -u)
    t = np.tan(np.deg2rad(fov / 2))
    rays = np.stack((x * t, y * t, -np.ones_like(x)), axis=-1).reshape(-1, 3)
    rays = rays @ matrix
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    eye = np.array([0., 0., distance]) @ matrix
    p0, p1, r0, r1 = shape
    edges = p1 - p0
    lengths2 = (edges * edges).sum(axis=1)
    depth = np.full(len(rays), distance - 3.)
    hit = np.zeros(len(rays), bool)
    for _ in range(88):
        idx = np.flatnonzero(~hit & (depth < distance + 3.))
        if len(idx) == 0:
            break
        pts = eye + rays[idx] * depth[idx, None]
        d = pts[:, None, :] - p0
        a = (np.einsum("ijk,jk->ij", d, edges) / lengths2).clip(0, 1)
        gap = np.linalg.norm(d - a[..., None] * edges, axis=2) - r0 - a * (r1 - r0)
        field = -np.log(np.exp(-8.5 * gap).sum(axis=1)) / 8.5
        px, py, pz = pts.T
        field += .028 * np.sin(2.9 * px + vein) * np.cos(2.7 * py - .8 * pz)
        hit[idx] = field < .0016
        depth[idx] += .78 * field
    return hit.reshape(x.shape)


def overlap(mask, ref):
    return np.count_nonzero(mask & ref) / np.count_nonzero(mask | ref)


def audit(root=ROOT):
    labels = {}
    for k, shape, vein, views in scenes():
        a, b = (view[0].astype(float) for view in views)
        relative = b @ a.T
        assert np.allclose(relative.T @ relative, np.eye(3), atol=1e-6)
        print(relative.round(6).tolist())
        det = np.linalg.det(relative)
        labels[k] = "same" if det > 0 else "mirrored"
        scores = []
        for suffix, (matrix, fov, distance, _, _) in zip("ab", views):
            path = root / f"environment/assets/coral_chiral/pair_{k}_{suffix}.png"
            image = np.asarray(Image.open(path))
            assert image.shape == (768, 768, 3)
            sample = image[STEP // 2::STEP, STEP // 2::STEP]
            mask = sample[..., 0] > sample[..., 2]
            model = silhouette(shape, vein, matrix, fov, distance)
            scores.append(overlap(mask, model))
            if suffix == "b":
                flipped = matrix @ np.diag([-1., 1., 1.])
                control = overlap(mask, silhouette(shape, vein, flipped, fov, distance))
        print(k, labels[k], round(det, 6), *np.round(scores + [control], 4), flush=True)
        assert min(scores) > .97 and scores[1] > control
    assert labels == json.loads((root / "tests/gt.json").read_text())


if __name__ == "__main__":
    audit()
