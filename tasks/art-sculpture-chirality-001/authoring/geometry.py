from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

def _rot_matrix_euler(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    return Ry @ Rx @ Rz


def _generate_branching_coral_primitives(seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a strongly chiral branching organic 3D sculpture as smooth-blended tapered capsules + bulbs.

    Returns (p0, p1, r0, r1) arrays of shape (K, 3), (K, 3), (K,), (K,).
    """
    rng = np.random.default_rng(seed)

    for _attempt in range(500):
        p0_list: List[np.ndarray] = []
        p1_list: List[np.ndarray] = []
        r0_list: List[float] = []
        r1_list: List[float] = []

        # Asymmetric curved central torso spine (3 linked thick tapered segments)
        spine = [np.array([0.0, -0.75, 0.0], dtype=np.float64)]
        for s in range(3):
            step = np.array([
                rng.uniform(-0.55, 0.55),
                rng.uniform(0.45, 0.65),
                rng.uniform(-0.55, 0.55),
            ])
            spine.append(spine[-1] + step)
        spine_r = [float(rng.uniform(0.42, 0.54)), float(rng.uniform(0.38, 0.50)), float(rng.uniform(0.34, 0.46)), float(rng.uniform(0.28, 0.40))]
        for s in range(3):
            p0_list.append(spine[s])
            p1_list.append(spine[s + 1])
            r0_list.append(spine_r[s])
            r1_list.append(spine_r[s + 1])

        # 5 distinct asymmetric branching curved limbs/horns/fins radiating in well-separated 3D directions
        dirs = []
        for b in range(5):
            # Spread directions around the sphere so limbs don't collapse together
            for _ in range(40):
                d = rng.normal(size=3)
                d /= np.linalg.norm(d) + 1e-8
                if all(abs(float(np.dot(d, prev))) < 0.72 for prev in dirs):
                    dirs.append(d)
                    break
            else:
                d = rng.normal(size=3)
                d /= np.linalg.norm(d) + 1e-8
                dirs.append(d)

            anchor = spine[b % 4]
            # 2-segment curving limb with distinct length & thickness profile
            l1 = float(rng.uniform(0.75, 1.35))
            l2 = float(rng.uniform(0.55, 1.15))
            perp = np.cross(d, rng.normal(size=3))
            perp /= np.linalg.norm(perp) + 1e-8
            d2 = d * 0.55 + perp * float(rng.uniform(0.65, 1.15))
            d2 /= np.linalg.norm(d2) + 1e-8

            mid = anchor + d * l1
            tip = mid + d2 * l2
            rb = float(rng.uniform(0.28, 0.42))
            rm = float(rng.uniform(0.20, 0.34))
            rt = float(rng.uniform(0.14, 0.30))

            p0_list.extend([anchor, mid])
            p1_list.extend([mid, tip])
            r0_list.extend([rb, rm])
            r1_list.extend([rm, rt])

        # Add 1 curved handle/bridge connecting limb 0 mid to limb 2 mid
        bridge_a = p1_list[3]  # mid of limb 0
        bridge_b = p1_list[7]  # mid of limb 2
        bridge_mid = 0.5 * (bridge_a + bridge_b) + rng.uniform(-0.45, 0.45, size=3)
        p0_list.extend([bridge_a, bridge_mid])
        p1_list.extend([bridge_mid, bridge_b])
        r0_list.extend([0.22, 0.19])
        r1_list.extend([0.19, 0.22])

        p0 = np.array(p0_list, dtype=np.float64)
        p1 = np.array(p1_list, dtype=np.float64)
        r0 = np.array(r0_list, dtype=np.float64)
        r1 = np.array(r1_list, dtype=np.float64)

        # Center & normalize overall radius to ~2.15
        all_pts = np.vstack([p0, p1])
        ctr = all_pts.mean(axis=0, keepdims=True)
        p0 -= ctr
        p1 -= ctr
        max_r = float(np.max(np.linalg.norm(np.vstack([p0, p1]), axis=-1) + np.concatenate([r0, r1])))
        if max_r < 1.2:
            continue
        sc = 2.25 / max_r
        p0 *= sc
        p1 *= sc
        r0 *= sc
        r1 *= sc

        # Screen sampled points for near-reflection symmetry.
        samples = []
        for a, b, ra, rb in zip(p0, p1, r0, r1):
            for u in (0.0, 0.33, 0.67, 1.0):
                samples.append(a * (1.0 - u) + b * u)
        S = np.array(samples, dtype=np.float64)
        Sm = S.copy()
        Sm[:, 0] *= -1.0

        # Sample 60 points and compare against 72 rotations of their reflection.
        min_chamfer = 1e9
        for ia in range(6):
            for ib in range(4):
                for ic in range(3):
                    R = _rot_matrix_euler(ia * math.pi / 3.0, (ib - 1.5) * 0.7, ic * math.pi / 1.5).astype(np.float64)
                    Sr = Sm @ R.T
                    dmat = np.linalg.norm(S[:, None, :] - Sr[None, :, :], axis=-1)
                    ch = 0.5 * (float(dmat.min(axis=1).mean()) + float(dmat.min(axis=0).mean()))
                    if ch < min_chamfer:
                        min_chamfer = ch
        if min_chamfer < 0.38:
            continue

        # Also ensure non-planar (all 3 PCA eigenvalues substantial -> genuinely 3D!)
        cov = np.cov(S.T)
        evals = np.sort(np.linalg.eigvalsh(cov))
        if evals[0] / (evals[2] + 1e-8) < 0.16:
            continue

        return p0.astype(np.float32), p1.astype(np.float32), r0.astype(np.float32), r1.astype(np.float32)

    raise RuntimeError(f"Failed synthesizing chiral coral sculpture for seed {seed}")


SEED = 17101


def scenes(seed=SEED):
    """Replay the v7 random draws without requiring a GPU."""
    rng = np.random.default_rng(seed)

    # Random non-guaranteed-4/4 split (3..5 mirrored)
    n_mir = int(rng.choice([3, 4, 5]))
    flags = [True] * n_mir + [False] * (8 - n_mir)
    rng.shuffle(flags)

    for idx in range(8):
        k_str = str(idx + 1)
        is_mir = bool(flags[idx])
        p0, p1, r0, r1 = _generate_branching_coral_primitives(seed + (idx + 1) * 409)
        vein_seed = float(rng.uniform(0.0, 6.28))

        # View A: random orientation + FOV + lighting
        R_a = _rot_matrix_euler(float(rng.uniform(0, 6.28)), float(rng.uniform(-0.85, 0.85)), float(rng.uniform(0, 6.28)))
        fov_a = float(rng.uniform(33.0, 47.0))
        dist_a = 3.05 / math.tan(math.radians(fov_a * 0.5)) * float(rng.uniform(0.95, 1.08))
        la = (float(rng.uniform(0.25, 0.75)), float(rng.uniform(0.65, 1.0)), float(rng.uniform(0.25, 0.75)))

        # View B: large arbitrary 3D rotation (105 to 158 degrees from R_a) + independent FOV/scale/light
        while True:
            R_b = _rot_matrix_euler(float(rng.uniform(0, 6.28)), float(rng.uniform(-1.05, 1.05)), float(rng.uniform(0, 6.28)))
            tr = float(np.trace(R_a.T @ R_b))
            ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))
            if 105.0 <= ang_deg <= 158.0:
                break
        fov_b = float(rng.uniform(33.0, 49.0))
        dist_b = 3.05 / math.tan(math.radians(fov_b * 0.5)) * float(rng.uniform(0.93, 1.12))
        lb = (float(rng.uniform(-0.75, 0.75)), float(rng.uniform(0.55, 1.0)), float(rng.uniform(0.20, 0.80)))

        if is_mir:
            R_b = R_b @ np.diag([-1., 1., 1.]).astype(np.float32)
        yield k_str, (p0, p1, r0, r1), vein_seed, (
            (R_a, fov_a, dist_a, la, seed + idx * 31),
            (R_b, fov_b, dist_b, lb, seed + idx * 31 + 17),
        )
