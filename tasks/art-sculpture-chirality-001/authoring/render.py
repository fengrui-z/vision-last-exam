"""Render the original studio scenes. Run from this directory."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import numpy as np
import torch
from PIL import Image

from geometry import scenes

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class OrganicCoralSDF:
    """Blended branching implicit surface with local-space 3D procedural marble veining."""

    def __init__(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        r0: np.ndarray,
        r1: np.ndarray,
        rot_mat: np.ndarray,
        vein_seed: float,
        device: torch.device = DEVICE,
    ):
        self.device = device
        # Transform geometry into world space while keeping inverse transform to evaluate 3D marble in local object space!
        M = rot_mat.astype(np.float32)
        self.M = torch.tensor(M, device=device, dtype=torch.float32)        # obj -> world
        self.M_inv = torch.tensor(M.T, device=device, dtype=torch.float32)  # orthogonal -> inverse is transpose!
        self.vein_seed = float(vein_seed)

        p0_w = (p0 @ M.T).astype(np.float32)
        p1_w = (p1 @ M.T).astype(np.float32)

        self.p0 = torch.tensor(p0_w, device=device, dtype=torch.float32)
        self.ba = torch.tensor(p1_w - p0_w, device=device, dtype=torch.float32)
        self.baba = (self.ba * self.ba).sum(dim=-1).clamp(min=1e-8)
        self.r0 = torch.tensor(r0, device=device, dtype=torch.float32)
        self.r1 = torch.tensor(r1, device=device, dtype=torch.float32)

        all_w = torch.cat([self.p0, self.p0 + self.ba], dim=0)
        self.center = all_w.mean(dim=0)
        self.bound_r = float((all_w - self.center).norm(dim=-1).max().item() + self.r0.max().item() + 0.45)

    def eval(self, x: torch.Tensor) -> torch.Tensor:
        pa = x.unsqueeze(1) - self.p0.unsqueeze(0)  # (N, K, 3)
        h = ((pa * self.ba.unsqueeze(0)).sum(dim=-1) / self.baba.unsqueeze(0)).clamp(0.0, 1.0)
        diff = pa - self.ba.unsqueeze(0) * h.unsqueeze(-1)
        dist = torch.sqrt((diff * diff).sum(dim=-1).clamp(min=1e-12))
        rad = self.r0.unsqueeze(0) + (self.r1 - self.r0).unsqueeze(0) * h
        d_all = dist - rad  # (N, K)

        # Wide smooth-min (beta=8.5) melts branches into ONE continuous organic ceramic sculpture!
        beta = 8.5
        d_min = d_all.min(dim=1).values
        lse = torch.log(torch.exp(-beta * (d_all - d_min.unsqueeze(1)).clamp(max=4.0)).sum(dim=1).clamp(min=1e-12))
        d_base = d_min - lse / beta

        # Gentle 3D organic surface undulation in local object coordinates (rotates & mirrors identically!)
        xl = x @ self.M_inv.T
        bump = 0.028 * torch.sin(2.9 * xl[:, 0] + self.vein_seed) * torch.cos(2.7 * xl[:, 1] - 0.8 * xl[:, 2])
        return d_base + bump

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        eps = 2.8e-3
        ex = torch.tensor([eps, 0.0, 0.0], device=self.device)
        ey = torch.tensor([0.0, eps, 0.0], device=self.device)
        ez = torch.tensor([0.0, 0.0, eps], device=self.device)
        gx = self.eval(x + ex) - self.eval(x - ex)
        gy = self.eval(x + ey) - self.eval(x - ey)
        gz = self.eval(x + ez) - self.eval(x - ez)
        n = torch.stack([gx, gy, gz], dim=-1)
        return n / (n.norm(dim=-1, keepdim=True) + 1e-8)

    def marble_albedo(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the same local mineral veins in both views."""
        xl = x @ self.M_inv.T
        s = self.vein_seed
        w1 = torch.sin(2.1 * xl[:, 0] + 1.4 * xl[:, 1] + 0.9 * xl[:, 2] + s)
        w2 = torch.sin(3.4 * xl[:, 1] - 2.3 * xl[:, 2] + 1.7 * w1 + s * 1.7)
        w3 = torch.cos(4.8 * xl[:, 2] + 2.6 * xl[:, 0] - 1.3 * w2 + s * 0.6)
        band = (0.5 + 0.5 * torch.sin(3.4 * (xl[:, 0] * 0.65 + xl[:, 1] * 0.55 - xl[:, 2] * 0.52) + 2.1 * w2 + 0.7 * w3)).clamp(0.0, 1.0)
        vein = band ** 1.6
        c_cream = torch.tensor([0.86, 0.79, 0.68], device=self.device)
        c_ochre = torch.tensor([0.55, 0.36, 0.24], device=self.device)
        c_slate = torch.tensor([0.19, 0.18, 0.20], device=self.device)
        mid = c_cream * (1.0 - 0.75 * band.unsqueeze(-1)) + c_ochre * (0.75 * band.unsqueeze(-1))
        return mid * (1.0 - 0.72 * vein.unsqueeze(-1)) + c_slate * (0.72 * vein.unsqueeze(-1))


@torch.no_grad()
def _render_coral_sdf(
    sdf: OrganicCoralSDF,
    cam: SimpleNamespace,
    light_dir: Tuple[float, float, float],
    width: int = 768,
    height: int = 768,
    ssaa: int = 2,
    seed: int = 0,
) -> np.ndarray:
    W, H = width * ssaa, height * ssaa
    dev = sdf.device

    pos = torch.tensor(cam.pos, device=dev, dtype=torch.float32)
    look = torch.tensor(cam.look_at, device=dev, dtype=torch.float32)
    up = torch.tensor(cam.up, device=dev, dtype=torch.float32)
    fwd = look - pos
    fwd = fwd / (fwd.norm() + 1e-8)
    right = torch.linalg.cross(fwd, up)
    right = right / (right.norm() + 1e-8)
    cam_up = torch.linalg.cross(right, fwd)

    half_h = math.tan(math.radians(cam.fov_y_deg) * 0.5)
    half_w = half_h * (float(W) / float(H))

    xs = (torch.arange(W, device=dev, dtype=torch.float32) + 0.5) / W * 2.0 - 1.0
    ys = 1.0 - (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) / H * 2.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    rd = fwd + right * (xx * half_w).unsqueeze(-1) + cam_up * (yy * half_h).unsqueeze(-1)
    rd = rd / rd.norm(dim=-1, keepdim=True)
    rd_flat = rd.reshape(-1, 3)
    N_pix = rd_flat.shape[0]

    # Soft studio background gradient (NO floor shadow!)
    bg_t = (rd_flat[:, 1] * 0.5 + 0.5).clamp(0.0, 1.0).unsqueeze(-1)
    col = torch.tensor([0.33, 0.36, 0.41], device=dev) * (1.0 - bg_t) + torch.tensor([0.52, 0.56, 0.62], device=dev) * bg_t

    # Ray-sphere bounding test
    oc = pos - sdf.center
    b = (rd_flat * oc.unsqueeze(0)).sum(dim=-1)
    c = (oc * oc).sum() - sdf.bound_r * sdf.bound_r
    disc = b * b - c
    active_idx = torch.nonzero(disc > 0.0, as_tuple=False).squeeze(-1)

    if active_idx.numel() > 0:
        sq = torch.sqrt(disc[active_idx].clamp(min=0.0))
        t_cur = (-b[active_idx] - sq).clamp(min=0.05)
        t_max = (-b[active_idx] + sq).clamp(min=0.10)
        rd_a = rd_flat[active_idx]
        hit = torch.zeros_like(t_cur, dtype=torch.bool)

        # Sphere-trace in chunks to keep GPU memory tight and fast
        chunk = 160000
        for s0 in range(0, active_idx.numel(), chunk):
            s1 = min(s0 + chunk, active_idx.numel())
            tc = t_cur[s0:s1].clone()
            tm = t_max[s0:s1]
            rc = rd_a[s0:s1]
            alive = torch.ones_like(tc, dtype=torch.bool)
            hc = torch.zeros_like(tc, dtype=torch.bool)

            for _step in range(88):
                idx_al = torch.nonzero(alive, as_tuple=False).squeeze(-1)
                if idx_al.numel() == 0:
                    break
                pts = pos.unsqueeze(0) + rc[idx_al] * tc[idx_al].unsqueeze(-1)
                d = sdf.eval(pts)
                just_hit = d < 1.6e-3
                if just_hit.any():
                    h_loc = idx_al[just_hit]
                    hc[h_loc] = True
                    alive[h_loc] = False
                rem = ~just_hit
                if rem.any():
                    r_loc = idx_al[rem]
                    tc[r_loc] += d[rem] * 0.78  # slightly conservative step for bumpy surface
                    out = tc[r_loc] > tm[r_loc]
                    if out.any():
                        alive[r_loc[out]] = False

            if hc.any():
                h_idx = torch.nonzero(hc, as_tuple=False).squeeze(-1)
                p_hit = pos.unsqueeze(0) + rc[h_idx] * tc[h_idx].unsqueeze(-1)
                nrm = sdf.normal(p_hit)
                alb = sdf.marble_albedo(p_hit)

                ldir = torch.tensor(light_dir, device=dev, dtype=torch.float32)
                ldir = ldir / (ldir.norm() + 1e-8)
                fill_dir = torch.tensor([-ldir[0] * 0.65, 0.50, -ldir[2] * 0.55], device=dev)
                fill_dir = fill_dir / (fill_dir.norm() + 1e-8)

                # Soft raymarched self-shadow along light_dir
                sh = torch.ones(p_hit.shape[0], device=dev)
                t_sh = torch.full((p_hit.shape[0],), 0.045, device=dev)
                for _sh_step in range(28):
                    p_s = p_hit + nrm * 0.012 + ldir.unsqueeze(0) * t_sh.unsqueeze(-1)
                    ds = sdf.eval(p_s)
                    sh = torch.minimum(sh, (8.5 * ds / t_sh).clamp(0.0, 1.0))
                    t_sh = t_sh + ds.clamp(min=0.03, max=0.22)
                    if float(t_sh.min()) > 4.5:
                        break
                sh = sh.clamp(0.14, 1.0)

                # 4-tap SDF Ambient Occlusion for crisp crevice depth
                ao = torch.ones(p_hit.shape[0], device=dev)
                for k_ao, step_d in enumerate((0.06, 0.14, 0.26, 0.42)):
                    da = sdf.eval(p_hit + nrm * step_d)
                    ao -= (0.28 / (1.0 + 0.5 * k_ao)) * (step_d - da).clamp(min=0.0)
                ao = ao.clamp(0.22, 1.0)

                ndotl = (nrm * ldir.unsqueeze(0)).sum(dim=-1).clamp(min=0.0)
                ndotf = (nrm * fill_dir.unsqueeze(0)).sum(dim=-1).clamp(min=0.0)
                # Subtle matte ceramic specular sheen
                hvec = ldir.unsqueeze(0) - rc[h_idx]
                hvec = hvec / (hvec.norm(dim=-1, keepdim=True) + 1e-8)
                spec = ((nrm * hvec).sum(dim=-1).clamp(min=0.0) ** 18) * 0.12 * sh

                hemi = 0.28 + 0.14 * nrm[:, 1].clamp(-1.0, 1.0)
                shade = (
                    alb * (1.28 * ndotl * sh + 0.36 * ndotf + hemi * ao).unsqueeze(-1)
                    + spec.unsqueeze(-1)
                )
                col[active_idx[s0:s1][h_idx]] = shade

    # Tone mapping + tiny film grain
    col = col / (1.0 + 0.25 * col)
    col = col.clamp(0.0, 1.0) ** (1.0 / 2.2)
    gen = torch.Generator(device=dev).manual_seed(seed + 77)
    col = (col + torch.randn(col.shape, generator=gen, device=dev) * 0.004).clamp(0.0, 1.0)
    img_hi = col.reshape(H, W, 3)
    if ssaa > 1:
        img_lo = img_hi.reshape(height, ssaa, width, ssaa, 3).mean(dim=(1, 3))
    else:
        img_lo = img_hi
    return (img_lo.clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


if __name__ == "__main__":
    out = Path("coral_chiral")
    out.mkdir(exist_ok=True)
    for key, shape, vein, views in scenes():
        for suffix, (matrix, fov, distance, light, seed) in zip("ab", views):
            sdf = OrganicCoralSDF(*shape, matrix, vein)
            camera = SimpleNamespace(pos=(0., 0., distance), look_at=(0., 0., 0.),
                                     up=(0., 1., 0.), fov_y_deg=fov)
            rgb = _render_coral_sdf(sdf, camera, light, seed=seed)
            Image.fromarray(rgb).save(out / f"pair_{key}_{suffix}.png")
