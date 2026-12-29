"""KART-9000 Phase 5: Weapon-Aware Arena 2.5D GPU-Vectorized CTDE MAPPO (38-dim obs, 16M steps).

Unlike single-bullet 30-dim RL champions, this agent directly perceives & masters:
  - Weapon type one-hot: bullet(0), rocket(1), mine(2), rapid(3)  [4 dims]
  - Active shield fraction (0..1)                                  [1 dim]
  - Nearest enemy mine relative (dx, dy, dist)                     [3 dims]
  - 4 procedural map layouts: open_ring, corridors, central_pillar, gauntlet
Trains with CTDE CentralizedCritic (4 x 38 = 152-dim) against Guided+Lidar, self-snap, and random!
Outputs: best_arena25_v2_mappo.pt + arena25_v2_mappo_metrics.json
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Categorical

ACTION_SPACE_SIZE = 18
MAP_NAMES = ("open_ring", "corridors", "central_pillar", "gauntlet")


def build_map_bank(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed max_obs=6 bank for the 4 procedural Arena 2.5D maps."""
    ox = torch.full((4, 6), -50.0, device=device)
    oy = torch.full((4, 6), -50.0, device=device)
    orad = torch.full((4, 6), 0.1, device=device)
    # 0: open_ring (4)
    for i, a in enumerate((0.0, math.pi * 0.5, math.pi, math.pi * 1.5)):
        ox[0, i], oy[0, i], orad[0, i] = 50.0 + 26.0 * math.cos(a), 50.0 + 26.0 * math.sin(a), 4.2
    # 1: corridors (6)
    pts1 = [(28, 32, 6.5), (72, 32, 6.5), (28, 68, 6.5), (72, 68, 6.5), (50, 22, 4.5), (50, 78, 4.5)]
    for i, (x, y, r) in enumerate(pts1):
        ox[1, i], oy[1, i], orad[1, i] = x, y, r
    # 2: central_pillar (3)
    pts2 = [(50, 50, 10.5), (22, 22, 4.5), (78, 78, 4.5)]
    for i, (x, y, r) in enumerate(pts2):
        ox[2, i], oy[2, i], orad[2, i] = x, y, r
    # 3: gauntlet (6)
    pts3 = [(25, 50, 5.0), (50, 30, 5.5), (50, 70, 5.5), (75, 50, 5.0), (25, 20, 3.8), (75, 80, 3.8)]
    for i, (x, y, r) in enumerate(pts3):
        ox[3, i], oy[3, i], orad[3, i] = x, y, r
    return ox, oy, orad


class GPUArena25Env:
    """Vectorized Arena 2.5D with bullet/rocket/mine/rapid/shield + 4 named maps (38-dim obs)."""

    def __init__(self, num_envs: int = 512, num_agents: int = 4, max_steps: int = 300, device: str = "cpu", seed: int = 42, map_idx: int | None = None) -> None:
        self.B = num_envs; self.A = num_agents; self.O = 6; self.P = 5; self.M = 10; self.MN = 8
        self.max_steps = max_steps; self.device = torch.device(device); self.map_idx = map_idx
        self.W = 100.0; self.H = 100.0; self.dt = 1.0 / 60.0; self.kr = 2.5; self.lidar_range = 35.0
        self.lidar_angles = torch.linspace(0.0, 2.0 * math.pi * (7.0 / 8.0), 8, device=self.device)
        self.map_ox, self.map_oy, self.map_or = build_map_bank(self.device)
        self.gen = torch.Generator(device=self.device); self.gen.manual_seed(seed)
        self.reset()

    def _rand(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, device=self.device, generator=self.gen)

    def reset(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            m = torch.ones(self.B, dtype=torch.bool, device=self.device)
            self.kx = torch.zeros(self.B, self.A, device=self.device)
            self.ky = torch.zeros(self.B, self.A, device=self.device)
            self.vx = torch.zeros(self.B, self.A, device=self.device)
            self.vy = torch.zeros(self.B, self.A, device=self.device)
            self.hd = torch.zeros(self.B, self.A, device=self.device)
            self.hp = torch.full((self.B, self.A), 100.0, device=self.device)
            self.ammo = torch.full((self.B, self.A), 3.0, device=self.device)
            self.cd = torch.zeros(self.B, self.A, device=self.device)
            self.resp = torch.zeros(self.B, self.A, device=self.device)
            self.alive = torch.ones(self.B, self.A, dtype=torch.bool, device=self.device)
            self.wp = torch.zeros(self.B, self.A, dtype=torch.long, device=self.device)  # 0=bullet,1=rocket,2=mine,3=rapid
            self.shield = torch.zeros(self.B, self.A, device=self.device)
            self.step_count = torch.zeros(self.B, dtype=torch.long, device=self.device)
            self.ox = torch.zeros(self.B, self.O, device=self.device)
            self.oy = torch.zeros(self.B, self.O, device=self.device)
            self.orad = torch.zeros(self.B, self.O, device=self.device)
            self.px = torch.zeros(self.B, self.P, device=self.device)
            self.py = torch.zeros(self.B, self.P, device=self.device)
            self.p_act = torch.ones(self.B, self.P, dtype=torch.bool, device=self.device)
            self.p_tm = torch.zeros(self.B, self.P, device=self.device)
            self.p_wp = torch.arange(self.P, device=self.device).unsqueeze(0).expand(self.B, self.P).clone()  # 0..4 (4=shield)
            self.prx = torch.zeros(self.B, self.M, device=self.device); self.pry = torch.zeros(self.B, self.M, device=self.device)
            self.prvx = torch.zeros(self.B, self.M, device=self.device); self.prvy = torch.zeros(self.B, self.M, device=self.device)
            self.pr_ttl = torch.zeros(self.B, self.M, device=self.device); self.pr_dmg = torch.full((self.B, self.M), 35.0, device=self.device)
            self.pr_r = torch.full((self.B, self.M), 1.0, device=self.device); self.pr_ow = torch.full((self.B, self.M), -1, dtype=torch.long, device=self.device)
            self.mnx = torch.zeros(self.B, self.MN, device=self.device); self.mny = torch.zeros(self.B, self.MN, device=self.device)
            self.mn_ttl = torch.zeros(self.B, self.MN, device=self.device); self.mn_ow = torch.full((self.B, self.MN), -1, dtype=torch.long, device=self.device)
        else:
            m = mask
            if not m.any():
                return self.observe()
        idx = m.nonzero(as_tuple=False).squeeze(-1); n = idx.numel()
        sa = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / self.A), self.A, device=self.device)
        ang = sa.unsqueeze(0) + self._rand((n, self.A), -0.25, 0.25)
        self.kx[idx] = 50.0 + 36.0 * torch.cos(ang); self.ky[idx] = 50.0 + 36.0 * torch.sin(ang)
        self.vx[idx] = 0.0; self.vy[idx] = 0.0; self.hd[idx] = ang + math.pi
        self.hp[idx] = 100.0; self.ammo[idx] = 3.0; self.cd[idx] = 0.0; self.resp[idx] = 0.0; self.alive[idx] = True
        self.wp[idx] = 0; self.shield[idx] = 0.0; self.step_count[idx] = 0
        mid = torch.full((n,), self.map_idx, dtype=torch.long, device=self.device) if self.map_idx is not None else torch.randint(0, 4, (n,), device=self.device, generator=self.gen)
        self.ox[idx] = self.map_ox[mid]; self.oy[idx] = self.map_oy[mid]; self.orad[idx] = self.map_or[mid]
        self.px[idx] = self._rand((n, self.P), 10.0, 90.0); self.py[idx] = self._rand((n, self.P), 10.0, 90.0)
        self.p_act[idx] = True; self.p_tm[idx] = 0.0
        self.pr_ttl[idx] = 0.0; self.pr_ow[idx] = -1; self.mn_ttl[idx] = 0.0; self.mn_ow[idx] = -1
        return self.observe()

    def _lidar8(self) -> torch.Tensor:
        ang = self.hd.unsqueeze(-1) + self.lidar_angles.view(1, 1, 8)
        rdx, rdy = torch.cos(ang), torch.sin(ang)
        kx, ky = self.kx.unsqueeze(-1), self.ky.unsqueeze(-1); eps = 1e-5
        txm = torch.where(rdx > eps, (self.W - kx) / rdx.clamp(min=eps), torch.full_like(rdx, 1e6))
        txn = torch.where(rdx < -eps, -kx / rdx.clamp(max=-eps), torch.full_like(rdx, 1e6))
        tym = torch.where(rdy > eps, (self.H - ky) / rdy.clamp(min=eps), torch.full_like(rdy, 1e6))
        tyn = torch.where(rdy < -eps, -ky / rdy.clamp(max=-eps), torch.full_like(rdy, 1e6))
        dw = torch.minimum(torch.minimum(txm, txn), torch.minimum(tym, tyn)).clamp(0.0, self.lidar_range)
        ocx = kx.unsqueeze(-1) - self.ox.view(self.B, 1, 1, self.O)
        ocy = ky.unsqueeze(-1) - self.oy.view(self.B, 1, 1, self.O)
        bc = ocx * rdx.unsqueeze(-1) + ocy * rdy.unsqueeze(-1)
        cc = ocx * ocx + ocy * ocy - (self.orad.view(self.B, 1, 1, self.O) + self.kr * 0.5) ** 2
        disc = bc * bc - cc
        t_obs = torch.where((disc >= 0.0) & (bc < 0.0), -bc - torch.sqrt(disc.clamp(min=0.0)), torch.full_like(disc, self.lidar_range))
        return torch.minimum(dw, t_obs.min(dim=-1).values.clamp(0.0, self.lidar_range)) / self.lidar_range

    def observe(self) -> torch.Tensor:
        inv = 0.01
        odx = (self.kx.unsqueeze(1) - self.kx.unsqueeze(2)) * inv; ody = (self.ky.unsqueeze(1) - self.ky.unsqueeze(2)) * inv
        odist = torch.hypot(odx, ody)
        invm = torch.eye(self.A, dtype=torch.bool, device=self.device).unsqueeze(0) | (~self.alive.unsqueeze(1))
        odm = odist.masked_fill(invm, 9.0); bo = odm.argmin(dim=-1, keepdim=True)
        nod = odm.gather(-1, bo).squeeze(-1).clamp(max=1.0); noo = nod >= 0.999
        nodx = torch.where(noo, torch.zeros_like(nod), odx.gather(-1, bo).squeeze(-1))
        nody = torch.where(noo, torch.zeros_like(nod), ody.gather(-1, bo).squeeze(-1))

        pdx = (self.px.unsqueeze(1) - self.kx.unsqueeze(2)) * inv; pdy = (self.py.unsqueeze(1) - self.ky.unsqueeze(2)) * inv
        pdm = torch.hypot(pdx, pdy).masked_fill(~self.p_act.unsqueeze(1), 9.0); bp = pdm.argmin(dim=-1, keepdim=True)
        npd = pdm.gather(-1, bp).squeeze(-1).clamp(max=1.0); nop = npd >= 0.999
        npdx = torch.where(nop, torch.zeros_like(npd), pdx.gather(-1, bp).squeeze(-1))
        npdy = torch.where(nop, torch.zeros_like(npd), pdy.gather(-1, bp).squeeze(-1))

        vxn, vyn = self.vx / 24.0, self.vy / 24.0; ch, sh = torch.cos(self.hd), torch.sin(self.hd)
        tf = (self.step_count.float() / max(1, self.max_steps)).unsqueeze(-1).expand(self.B, self.A)
        base16 = torch.stack([self.kx * inv, self.ky * inv, vxn, vyn, ch, sh, self.hp * 0.01, self.ammo / 6.0, self.alive.float(), nodx, nody, nod, npdx, npdy, npd, tf], dim=-1)
        lid8 = self._lidar8()
        sod, spd = nod.clamp(min=1e-5), npd.clamp(min=1e-5)
        ego6 = torch.stack([(nodx * ch + nody * sh) / sod, (-nodx * sh + nody * ch) / sod, (npdx * ch + npdy * sh) / spd, (-npdx * sh + npdy * ch) / spd, vxn * ch + vyn * sh, -vxn * sh + vyn * ch], dim=-1)
        # +8 Arena 2.5D weapon-aware features: wp_onehot(4) + shield_frac(1) + nearest_enemy_mine(3)
        wp_oh = torch.nn.functional.one_hot(self.wp, num_classes=4).float()
        sh_f = (self.shield / 4.0).clamp(0.0, 1.0).unsqueeze(-1)
        mdx = (self.mnx.unsqueeze(1) - self.kx.unsqueeze(2)) * inv; mdy = (self.mny.unsqueeze(1) - self.ky.unsqueeze(2)) * inv
        a_ids = torch.arange(self.A, device=self.device).view(1, self.A, 1)
        m_inv = (self.mn_ttl.unsqueeze(1) <= 0.0) | (self.mn_ow.unsqueeze(1) == a_ids)
        mdm = torch.hypot(mdx, mdy).masked_fill(m_inv, 9.0); bm = mdm.argmin(dim=-1, keepdim=True)
        nmd = mdm.gather(-1, bm).squeeze(-1).clamp(max=1.0); nom = nmd >= 0.999
        nmdx = torch.where(nom, torch.zeros_like(nmd), mdx.gather(-1, bm).squeeze(-1))
        nmdy = torch.where(nom, torch.zeros_like(nmd), mdy.gather(-1, bm).squeeze(-1))
        nmd_o = torch.where(nom, torch.ones_like(nmd), nmd)
        mine3 = torch.stack([nmdx, nmdy, nmd_o], dim=-1)
        return torch.cat([base16, lid8, ego6, wp_oh, sh_f, mine3], dim=-1)  # (B, A, 38)

    def step(self, actions: torch.Tensor):
        rew = torch.zeros(self.B, self.A, device=self.device)
        hits = torch.tensor(0.0, device=self.device); elims = torch.tensor(0.0, device=self.device)
        a_i = actions.long().clamp(0, 17); fr = (a_i % 2) == 1; rem = a_i // 2; th = rem % 3; st = rem // 3
        sv = (st - 1).float(); fwd = (th == 2).float(); rev = (th == 0).float()
        pslots = torch.arange(self.M, device=self.device).unsqueeze(0); mslots = torch.arange(self.MN, device=self.device).unsqueeze(0)
        a_ids_m = torch.arange(self.A, device=self.device).view(1, 1, self.A)
        dt = self.dt
        for _ in range(4):
            dead = ~self.alive
            self.resp = torch.where(dead, self.resp - dt, self.resp)
            do_r = dead & (self.resp <= 0.0)
            if do_r.any():
                self.kx = torch.where(do_r, self._rand((self.B, self.A), 10.0, 90.0), self.kx)
                self.ky = torch.where(do_r, self._rand((self.B, self.A), 10.0, 90.0), self.ky)
                self.vx = torch.where(do_r, torch.zeros_like(self.vx), self.vx); self.vy = torch.where(do_r, torch.zeros_like(self.vy), self.vy)
                self.hp = torch.where(do_r, torch.full_like(self.hp, 100.0), self.hp); self.ammo = torch.where(do_r, torch.full_like(self.ammo, 3.0), self.ammo)
                self.wp = torch.where(do_r, torch.zeros_like(self.wp), self.wp); self.shield = torch.where(do_r, torch.zeros_like(self.shield), self.shield)
                self.alive = self.alive | do_r
            self.cd = (self.cd - dt).clamp(min=0.0); self.shield = (self.shield - dt).clamp(min=0.0)
            al_f = self.alive.float()
            self.hd = self.hd + sv * 2.8 * dt * al_f
            ch, sh = torch.cos(self.hd), torch.sin(self.hd)
            acc = (fwd * 36.0 - rev * 20.0) * al_f
            self.vx = (self.vx + ch * acc * dt) * 0.94; self.vy = (self.vy + sh * acc * dt) * 0.94
            spd = torch.hypot(self.vx, self.vy).clamp(min=1e-6); sc = torch.minimum(torch.ones_like(spd), 24.0 / spd)
            self.vx *= sc; self.vy *= sc
            self.kx = self.kx + self.vx * dt * al_f; self.ky = self.ky + self.vy * dt * al_f
            lx = self.kx < self.kr; rx = self.kx > self.W - self.kr; ly = self.ky < self.kr; ry = self.ky > self.H - self.kr
            self.kx = self.kx.clamp(self.kr, self.W - self.kr); self.ky = self.ky.clamp(self.kr, self.H - self.kr)
            self.vx = torch.where(lx, self.vx.abs() * 0.4, torch.where(rx, -self.vx.abs() * 0.4, self.vx))
            self.vy = torch.where(ly, self.vy.abs() * 0.4, torch.where(ry, -self.vy.abs() * 0.4, self.vy))
            for oi in range(self.O):
                ox_i = self.ox[:, oi : oi + 1]; oy_i = self.oy[:, oi : oi + 1]; md = self.kr + self.orad[:, oi : oi + 1]
                dx = self.kx - ox_i; dy = self.ky - oy_i; d = torch.hypot(dx, dy); hit_o = (d < md) & self.alive
                if hit_o.any():
                    ds = d.clamp(min=1e-5); nx, ny = dx / ds, dy / ds
                    self.kx = torch.where(hit_o, ox_i + nx * md, self.kx); self.ky = torch.where(hit_o, oy_i + ny * md, self.ky)
                    vn = self.vx * nx + self.vy * ny; neg = hit_o & (vn < 0.0)
                    self.vx = torch.where(neg, self.vx - 1.4 * vn * nx, self.vx); self.vy = torch.where(neg, self.vy - 1.4 * vn * ny, self.vy)
            # Fire weapons (0=bullet, 1=rocket, 2=mine, 3=rapid)
            can_f = self.alive & fr & (self.ammo > 0.0) & (self.cd <= 0.0)
            if can_f.any():
                for ai in range(self.A):
                    fa = can_f[:, ai]
                    if not fa.any(): continue
                    wpi = self.wp[:, ai]
                    is_mn = fa & (wpi == 2); is_rk = fa & (wpi == 1); is_pr = fa & (wpi != 2)
                    if is_mn.any():
                        sl = (self.mn_ttl <= 0.0).float().argmax(dim=-1)
                        free = is_mn & (self.mn_ttl.gather(-1, sl.unsqueeze(-1)).squeeze(-1) <= 0.0)
                        if free.any():
                            m = pslots == sl.unsqueeze(-1)  # dummy overwritten below
                            m = mslots == sl.unsqueeze(-1)
                            mf = m & free.unsqueeze(-1)
                            bx = (self.kx[:, ai] - ch[:, ai] * (self.kr + 3.0)).unsqueeze(-1)
                            by = (self.ky[:, ai] - sh[:, ai] * (self.kr + 3.0)).unsqueeze(-1)
                            self.mnx = torch.where(mf, bx, self.mnx); self.mny = torch.where(mf, by, self.mny)
                            self.mn_ttl = torch.where(mf, torch.full_like(self.mn_ttl, 12.0), self.mn_ttl)
                            self.mn_ow = torch.where(mf, torch.full_like(self.mn_ow, ai), self.mn_ow)
                            self.ammo[:, ai] = torch.where(free, self.ammo[:, ai] - 1.0, self.ammo[:, ai])
                            self.cd[:, ai] = torch.where(free, torch.full_like(self.cd[:, ai], 0.55), self.cd[:, ai])
                    if is_pr.any():
                        sl = (self.pr_ttl <= 0.0).float().argmax(dim=-1)
                        free = is_pr & (self.pr_ttl.gather(-1, sl.unsqueeze(-1)).squeeze(-1) <= 0.0)
                        if free.any():
                            mf = (pslots == sl.unsqueeze(-1)) & free.unsqueeze(-1)
                            spd_p = torch.where(is_rk, torch.full_like(ch[:, ai], 62.0), torch.full_like(ch[:, ai], 55.0)).unsqueeze(-1)
                            dmg_p = torch.where(is_rk, torch.full_like(ch[:, ai], 50.0), torch.full_like(ch[:, ai], 35.0)).unsqueeze(-1)
                            rad_p = torch.where(is_rk, torch.full_like(ch[:, ai], 1.8), torch.full_like(ch[:, ai], 1.0)).unsqueeze(-1)
                            self.prx = torch.where(mf, (self.kx[:, ai] + ch[:, ai] * (self.kr + 1.5)).unsqueeze(-1), self.prx)
                            self.pry = torch.where(mf, (self.ky[:, ai] + sh[:, ai] * (self.kr + 1.5)).unsqueeze(-1), self.pry)
                            self.prvx = torch.where(mf, ch[:, ai].unsqueeze(-1) * spd_p, self.prvx)
                            self.prvy = torch.where(mf, sh[:, ai].unsqueeze(-1) * spd_p, self.prvy)
                            self.pr_ttl = torch.where(mf, torch.full_like(self.pr_ttl, 2.2), self.pr_ttl)
                            self.pr_dmg = torch.where(mf, dmg_p, self.pr_dmg); self.pr_r = torch.where(mf, rad_p, self.pr_r)
                            self.pr_ow = torch.where(mf, torch.full_like(self.pr_ow, ai), self.pr_ow)
                            self.ammo[:, ai] = torch.where(free, self.ammo[:, ai] - 1.0, self.ammo[:, ai])
                            cd_v = torch.where(wpi == 3, torch.full_like(self.cd[:, ai], 0.20), torch.where(wpi == 1, torch.full_like(self.cd[:, ai], 0.70), torch.full_like(self.cd[:, ai], 0.45)))
                            self.cd[:, ai] = torch.where(free, cd_v, self.cd[:, ai])
            # Pickups (rotate bullet/rocket/mine/rapid/shield)
            self.p_tm = torch.where(~self.p_act, self.p_tm - dt, self.p_tm)
            self.p_act = self.p_act | (self.p_tm <= 0.0)
            for pi in range(self.P):
                act = self.p_act[:, pi]
                if not act.any(): continue
                d = torch.hypot(self.kx - self.px[:, pi : pi + 1], self.ky - self.py[:, pi : pi + 1])
                d = d.masked_fill(~self.alive, 1e6)
                mn, who = d.min(dim=-1)
                got = act & (mn < self.kr + 2.8)
                if got.any():
                    oh = (torch.arange(self.A, device=self.device).unsqueeze(0) == who.unsqueeze(-1)) & got.unsqueeze(-1)
                    self.ammo = torch.where(oh, (self.ammo + 3.0).clamp(max=6.0), self.ammo)
                    self.hp = torch.where(oh, (self.hp + 20.0).clamp(max=100.0), self.hp)
                    pwp = self.p_wp[:, pi : pi + 1].expand(self.B, self.A)
                    self.shield = torch.where(oh & (pwp == 4), torch.full_like(self.shield, 4.0), self.shield)
                    self.wp = torch.where(oh & (pwp < 4), pwp, self.wp)
                    rew = rew + oh.float() * 2.0
                    self.p_act[:, pi] = torch.where(got, torch.zeros_like(act), act)
                    self.p_tm[:, pi] = torch.where(got, torch.full_like(self.p_tm[:, pi], 6.0), self.p_tm[:, pi])
                    self.p_wp[:, pi] = torch.where(got, (self.p_wp[:, pi] + 1) % 5, self.p_wp[:, pi])
            # Projectiles
            ap = self.pr_ttl > 0.0
            self.prx = torch.where(ap, self.prx + self.prvx * dt, self.prx); self.pry = torch.where(ap, self.pry + self.prvy * dt, self.pry)
            self.pr_ttl = torch.where(ap, self.pr_ttl - dt, self.pr_ttl)
            oob = (self.prx < 0.0) | (self.prx > self.W) | (self.pry < 0.0) | (self.pry > self.H)
            self.pr_ttl = torch.where(oob, torch.zeros_like(self.pr_ttl), self.pr_ttl)
            ap = self.pr_ttl > 0.0
            if ap.any():
                dxo = self.prx.unsqueeze(-1) - self.ox.unsqueeze(1); dyo = self.pry.unsqueeze(-1) - self.oy.unsqueeze(1)
                ho = (torch.hypot(dxo, dyo) < (self.orad.unsqueeze(1) + self.pr_r.unsqueeze(-1))).any(-1)
                self.pr_ttl = torch.where(ho, torch.zeros_like(self.pr_ttl), self.pr_ttl)
                ap = self.pr_ttl > 0.0
                dxk = self.prx.unsqueeze(-1) - self.kx.unsqueeze(1); dyk = self.pry.unsqueeze(-1) - self.ky.unsqueeze(1)
                vm = (torch.hypot(dxk, dyk) < (self.kr + self.pr_r.unsqueeze(-1))) & ap.unsqueeze(-1) & self.alive.unsqueeze(1) & (self.pr_ow.unsqueeze(-1) != a_ids_m)
                if vm.any():
                    sh_mul = torch.where(self.shield > 0.0, torch.full_like(self.shield, 0.35), torch.ones_like(self.shield))
                    dmg = (vm.float() * self.pr_dmg.unsqueeze(-1)).sum(dim=1) * sh_mul
                    pa = self.alive.clone(); self.hp = self.hp - dmg
                    died = pa & (self.hp <= 0.0); self.alive = self.alive & (~died); self.resp = torch.where(died, torch.full_like(self.resp, 2.0), self.resp)
                    rew = rew - died.float() * 4.0 - (dmg > 0).float() * 0.5
                    so = self.pr_ow.clamp(min=0); oh = so.unsqueeze(-1) == a_ids_m
                    h_cnt = (oh.float() * vm.any(-1, keepdim=True).float()).sum(dim=1)
                    e_cnt = (oh.float() * (vm & died.unsqueeze(1)).any(-1, keepdim=True).float()).sum(dim=1)
                    rew = rew + h_cnt * 4.0 + e_cnt * 10.0; hits = hits + h_cnt.sum(); elims = elims + e_cnt.sum()
                    self.pr_ttl = torch.where(vm.any(-1), torch.zeros_like(self.pr_ttl), self.pr_ttl)
            # Mines
            am = self.mn_ttl > 0.0
            self.mn_ttl = torch.where(am, self.mn_ttl - dt, self.mn_ttl)
            am = self.mn_ttl > 0.0
            if am.any():
                dxk = self.mnx.unsqueeze(-1) - self.kx.unsqueeze(1); dyk = self.mny.unsqueeze(-1) - self.ky.unsqueeze(1)
                vm = (torch.hypot(dxk, dyk) < (self.kr + 3.2)) & am.unsqueeze(-1) & self.alive.unsqueeze(1) & (self.mn_ow.unsqueeze(-1) != a_ids_m)
                if vm.any():
                    sh_mul = torch.where(self.shield > 0.0, torch.full_like(self.shield, 0.35), torch.ones_like(self.shield))
                    dmg = (vm.float() * 55.0).sum(dim=1) * sh_mul
                    pa = self.alive.clone(); self.hp = self.hp - dmg
                    died = pa & (self.hp <= 0.0); self.alive = self.alive & (~died); self.resp = torch.where(died, torch.full_like(self.resp, 2.0), self.resp)
                    rew = rew - died.float() * 4.0 - (dmg > 0).float() * 1.0
                    so = self.mn_ow.clamp(min=0); oh = so.unsqueeze(-1) == a_ids_m
                    h_cnt = (oh.float() * vm.any(-1, keepdim=True).float()).sum(dim=1)
                    e_cnt = (oh.float() * (vm & died.unsqueeze(1)).any(-1, keepdim=True).float()).sum(dim=1)
                    rew = rew + h_cnt * 4.0 + e_cnt * 10.0; hits = hits + h_cnt.sum(); elims = elims + e_cnt.sum()
                    self.mn_ttl = torch.where(vm.any(-1), torch.zeros_like(self.mn_ttl), self.mn_ttl)
        self.step_count += 1
        dones = self.step_count >= self.max_steps
        if dones.any():
            self.reset(mask=dones)
        return self.observe(), rew, dones, {"hits": hits, "elims": elims}


def guided_actions_38(obs38: torch.Tensor, ai: int) -> torch.Tensor:
    o = obs38[:, ai, :]
    ch, sh = o[:, 4], o[:, 5]; hp, ammo = o[:, 6], o[:, 7]
    odx, ody, od = o[:, 9], o[:, 10], o[:, 11]; pdx, pdy, pd = o[:, 12], o[:, 13], o[:, 14]
    wp_mine = o[:, 32] > 0.5
    want_pk = (((ammo < 0.7) & (pd < 0.25)) | (hp < 0.45) | (ammo < 0.18)) & (pd < 0.9)
    tdx = torch.where(want_pk, pdx, odx); tdy = torch.where(want_pk, pdy, ody)
    diff = ((torch.atan2(tdy, tdx) - torch.atan2(sh, ch) + math.pi) % (2.0 * math.pi)) - math.pi
    st = torch.where(diff > 0.18, torch.full_like(diff, 2), torch.where(diff < -0.18, torch.zeros_like(diff), torch.ones_like(diff))).long()
    front, right, left = o[:, 16], o[:, 17], o[:, 23]
    avoid = torch.where(right > left, torch.full_like(st, 2), torch.zeros_like(st))
    st = torch.where(front < 0.30, avoid, st)
    # Dodge close enemy mine!
    mdx, mdy, md = o[:, 35], o[:, 36], o[:, 37]
    m_ang = ((torch.atan2(mdy, mdx) - torch.atan2(sh, ch) + math.pi) % (2.0 * math.pi)) - math.pi
    m_avoid = torch.where(m_ang > 0, torch.zeros_like(st), torch.full_like(st, 2))
    st = torch.where(md < 0.12, m_avoid, st)
    fr_b = ((~want_pk) & (st == 1) & (ammo > 0.0) & (od < 0.45)) | (wp_mine & (od < 0.22) & (ammo > 0.0))
    th = torch.where(want_pk | (od > 0.14), torch.full_like(st, 2), torch.ones_like(st))
    return (st * 3 + th) * 2 + fr_b.long()


class FactoredGRUActor38(nn.Module):
    def __init__(self, obs_dim: int = 38, hidden: int = 256) -> None:
        super().__init__()
        self.hidden = hidden
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.post = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden // 2), nn.GELU())
        self.steer = nn.Linear(hidden // 2, 3); self.throttle = nn.Linear(hidden // 2, 3); self.fire = nn.Linear(hidden // 2, 2)
    def init_hidden(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.hidden, device=device)
    def forward_step(self, x, h):
        hn = self.gru(self.enc(x), h); p = self.post(hn)
        return self.steer(p), self.throttle(p), self.fire(p), hn
    @torch.no_grad()
    def act_greedy(self, x, h, ft: float = 0.45):
        ls, lt, lf, hn = self.forward_step(x, h)
        a = (ls.argmax(-1) * 3 + lt.argmax(-1)) * 2 + (torch.softmax(lf, -1)[..., 1] >= ft).long()
        return a, hn

class CentralizedCritic(nn.Module):
    def __init__(self, gdim: int = 152, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(gdim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, 1))
    def forward(self, g): return self.net(g).squeeze(-1)


def corrupt_obs38(x: torch.Tensor, modes: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    out = x.clone()
    is_drop = (modes == 1) & (torch.rand(x.shape[0], device=x.device, generator=gen) < 0.30)
    if is_drop.any():
        out[is_drop, 9:12] = 0.0
        out[is_drop, 24:26] = 0.0
    return out


def main() -> None:
    smoke = os.environ.get("KART_SMOKE", "0") == "1"
    seed = 2527; torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("/kaggle/working/arena25_v3_gru") if Path("/kaggle/working").exists() else Path("experiments/arena25_v3_gru")
    out_dir.mkdir(parents=True, exist_ok=True)
    B = 16 if smoke else 512; A = 4; T = 8 if smoke else 32; H = 256
    total_steps = (B * T * 2) if smoke else 24_000_000
    eval_every = 1 if smoke else 100; mb_b = 8 if smoke else 128; gdim = A * 38

    actor = FactoredGRUActor38(38, H).to(device); critic = CentralizedCritic(gdim, 512).to(device)
    snap = FactoredGRUActor38(38, H).to(device); snap.load_state_dict(actor.state_dict()); snap.eval()
    env = GPUArena25Env(num_envs=B, num_agents=A, max_steps=300, device=str(device), seed=seed)
    obs = env.reset()
    aug_gen = torch.Generator(device=device); aug_gen.manual_seed(seed + 99)
    # 60% clean, 40% enemy-drop (30% rate)
    modes = (torch.rand(B, device=device, generator=aug_gen) >= 0.60).long()
    t0 = time.perf_counter()
    print(f"[ARENA25-V3-GRU] device={device} B={B} A={A} T={T} gdim={gdim} steps={total_steps:,}")

    # Phase 0: BC warm-start from weapon-aware Guided+MineAvoid teacher
    opt_bc = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4)
    h_bc = actor.init_hidden(B, device)
    for _ in range(1, (4 if smoke else 200) + 1):
        ta = torch.stack([guided_actions_38(obs, i) for i in range(A)], dim=-1)
        t0a = ta[:, 0]; tf = t0a % 2; tr_ = t0a // 2; tt = tr_ % 3; ts = tr_ // 3
        ls, lt, lf, h_bc = actor.forward_step(obs[:, 0, :], h_bc.detach())
        wf = torch.where(tf == 1, torch.full_like(tf, 3.5, dtype=torch.float32), torch.ones_like(tf, dtype=torch.float32))
        loss = nn.functional.cross_entropy(ls, ts) + nn.functional.cross_entropy(lt, tt) + (nn.functional.cross_entropy(lf, tf, reduction="none") * wf).mean()
        opt_bc.zero_grad(); loss.backward(); opt_bc.step()
        obs, _, dn, _ = env.step(ta)
        h_bc = h_bc * (~dn).float().unsqueeze(-1)
    snap.load_state_dict(actor.state_dict())

    opt_a = torch.optim.AdamW(actor.parameters(), lr=8e-5, eps=1e-5)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=2e-4, eps=1e-5)
    ob = torch.zeros(T, B, 38, device=device); gb = torch.zeros(T, B, gdim, device=device)
    sb = torch.zeros(T, B, dtype=torch.long, device=device); tb = torch.zeros(T, B, dtype=torch.long, device=device)
    fb = torch.zeros(T, B, dtype=torch.long, device=device); lpb = torch.zeros(T, B, device=device)
    rwb = torch.zeros(T, B, device=device); dnb = torch.zeros(T, B, device=device); vlb = torch.zeros(T, B, device=device)

    @torch.no_grad()
    def eval_maps():
        ev_n = 16 if smoke else 64; ev_ms = 30 if smoke else 300
        by_m = {}; ws = []
        for mi, mn in enumerate(MAP_NAMES):
            e = GPUArena25Env(num_envs=ev_n, num_agents=2, max_steps=ev_ms, device=str(device), seed=9300 + mi, map_idx=mi)
            o = e.reset(); rr = torch.zeros(ev_n, 2, device=device); hh = actor.init_hidden(ev_n, device)
            for _ in range(ev_ms):
                a0, hh = actor.act_greedy(o[:, 0, :], hh); a1 = guided_actions_38(o, 1)
                o, rw, dn, _ = e.step(torch.stack([a0, a1], dim=-1)); hh = hh * (~dn).float().unsqueeze(-1); rr += rw
            w = (rr[:, 0] > rr[:, 1]).float().mean().item(); by_m[mn] = round(w, 4); ws.append(w)
        # Drop50 test on corridors (hardest indoor multi-weapon layout)
        ed = GPUArena25Env(num_envs=ev_n, num_agents=2, max_steps=ev_ms, device=str(device), seed=9350, map_idx=1)
        od = ed.reset(); rd = torch.zeros(ev_n, 2, device=device); hd = actor.init_hidden(ev_n, device)
        dg = torch.Generator(device=device); dg.manual_seed(9351)
        for _ in range(ev_ms):
            x0 = od[:, 0, :].clone(); dm = torch.rand(ev_n, device=device, generator=dg) < 0.50
            if dm.any(): x0[dm, 9:12] = 0.0; x0[dm, 24:26] = 0.0
            a0, hd = actor.act_greedy(x0, hd); a1 = guided_actions_38(od, 1)
            od, rw, dn, _ = ed.step(torch.stack([a0, a1], dim=-1)); hd = hd * (~dn).float().unsqueeze(-1); rd += rw
        wd = (rd[:, 0] > rd[:, 1]).float().mean().item()
        # 4P mixed multi-weapon
        e4 = GPUArena25Env(num_envs=ev_n, num_agents=4, max_steps=ev_ms, device=str(device), seed=9400)
        o4 = e4.reset(); r4 = torch.zeros(ev_n, 4, device=device); h0 = actor.init_hidden(ev_n, device); h1 = snap.init_hidden(ev_n, device)
        for _ in range(ev_ms):
            a0, h0 = actor.act_greedy(o4[:, 0, :], h0); a1, h1 = snap.act_greedy(o4[:, 1, :], h1)
            o4, rw, dn, _ = e4.step(torch.stack([a0, a1, guided_actions_38(o4, 2), guided_actions_38(o4, 3)], dim=-1))
            nt = (~dn).float().unsqueeze(-1); h0 *= nt; h1 *= nt; r4 += rw
        w4 = (r4[:, 0] > r4[:, 1:].max(-1).values).float().mean().item()
        avg_m = sum(ws) / len(ws)
        sc = 0.35 * avg_m + 0.20 * min(ws) + 0.25 * w4 + 0.20 * wd
        return {"by_map": by_m, "avg_2p_maps": round(avg_m, 4), "min_map_wr": round(min(ws), 4), "drop50_corridors": round(wd, 4), "4p_mixed_wr": round(w4, 4), "score": round(sc, 4)}

    pre = eval_maps(); best_sc = pre["score"]; best_ev = pre; best_sd = {k: v.cpu().clone() for k, v in actor.state_dict().items()}
    print(f"  [PRE] avg_2p={pre['avg_2p_maps']*100:.1f}% drop50={pre['drop50_corridors']*100:.1f}% 4p={pre['4p_mixed_wr']*100:.1f}%")
    hist = []; steps = 0; tot_u = max(1, total_steps // (T * B))
    h_ego = actor.init_hidden(B, device); h_sn = snap.init_hidden(B * (A - 1), device)
    for upd in range(1, tot_u + 1):
        ent_c = 0.0018 * (1.0 - 0.85 * (upd / tot_u))
        h0_chunk = h_ego.detach().clone()
        for t in range(T):
            g = obs.reshape(B, gdim); gb[t] = g
            x0_in = corrupt_obs38(obs[:, 0, :], modes, aug_gen); ob[t] = x0_in
            with torch.no_grad():
                ls, lt, lf, h_next = actor.forward_step(x0_in, h_ego)
                ds, dt_, df = Categorical(logits=ls), Categorical(logits=lt), Categorical(logits=lf)
                st_, th_, fr_ = ds.sample(), dt_.sample(), df.sample()
                lpb[t] = ds.log_prob(st_) + dt_.log_prob(th_) + df.log_prob(fr_)
                sb[t], tb[t], fb[t] = st_, th_, fr_
                vlb[t] = critic(g)
                a0 = (st_ * 3 + th_) * 2 + fr_
                xo = obs[:, 1:, :].reshape(B * (A - 1), 38)
                as_, h_sn = snap.act_greedy(xo, h_sn)
                as_ = as_.reshape(B, A - 1)
                sel = (torch.arange(B, device=device) + upd) % 4
                al = [a0]
                for ai in range(1, A):
                    ag = guided_actions_38(obs, ai); ar = torch.randint(0, 18, (B,), device=device)
                    so = (sel + ai) % 4
                    al.append(torch.where(so < 2, ag, torch.where(so == 2, as_[:, ai - 1], ar)))
            obs, rw, dn, _ = env.step(torch.stack(al, dim=-1))
            rwb[t] = rw[:, 0]; dnb[t] = dn.float()
            nt = (~dn).float().unsqueeze(-1)
            h_ego = h_next * nt
            h_sn = (h_sn.reshape(B, A - 1, H) * nt.unsqueeze(-1)).reshape(B * (A - 1), H)
        steps += T * B
        if upd % 40 == 0: snap.load_state_dict(actor.state_dict())
        with torch.no_grad(): lv = critic(obs.reshape(B, gdim))
        adv = torch.zeros(T, B, device=device); gae = torch.zeros(B, device=device)
        for t in reversed(range(T)):
            nv = lv if t == T - 1 else vlb[t + 1]; nt = 1.0 - dnb[t]
            gae = (rwb[t] + 0.99 * nv * nt - vlb[t]) + 0.99 * 0.95 * nt * gae; adv[t] = gae
        ret = adv + vlb; advn = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(3):
            perm = torch.randperm(B, device=device)
            for s in range(0, B, mb_b):
                idx = perm[s : s + mb_b]
                h = h0_chunk[idx]
                pl_l, el_l = [], []
                for t in range(T):
                    ls, lt, lf, h = actor.forward_step(ob[t, idx], h)
                    ds, dt_, df = Categorical(logits=ls), Categorical(logits=lt), Categorical(logits=lf)
                    nlp = ds.log_prob(sb[t, idx]) + dt_.log_prob(tb[t, idx]) + df.log_prob(fb[t, idx])
                    rat = (nlp - lpb[t, idx]).exp(); at = advn[t, idx]
                    pl_l.append(-torch.min(rat * at, rat.clamp(0.8, 1.2) * at).mean())
                    el_l.append((ds.entropy() + dt_.entropy() + df.entropy()).mean())
                    h = h * (1.0 - dnb[t, idx]).unsqueeze(-1)
                opt_a.zero_grad(set_to_none=True)
                (torch.stack(pl_l).mean() - ent_c * torch.stack(el_l).mean()).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5); opt_a.step()
                cg = gb[:, idx].reshape(-1, gdim); cr = ret[:, idx].reshape(-1)
                vl = 0.5 * (critic(cg) - cr).pow(2).mean()
                opt_c.zero_grad(set_to_none=True); vl.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5); opt_c.step()
        if upd % eval_every == 0 or upd == tot_u:
            ev = eval_maps(); ev["upd"] = upd; ev["steps"] = steps; ev["elapsed_s"] = round(time.perf_counter() - t0, 1); hist.append(ev)
            print(f"  upd={upd:04d} {steps:,} ({steps/max(1e-6,ev['elapsed_s']):,.0f}/s) | avg_2p={ev['avg_2p_maps']*100:4.1f}% drop50={ev['drop50_corridors']*100:4.1f}% 4p={ev['4p_mixed_wr']*100:4.1f}% sc={ev['score']*100:4.1f}%")
            if ev["score"] > best_sc:
                best_sc = ev["score"]; best_ev = ev; best_sd = {k: v.cpu().clone() for k, v in actor.state_dict().items()}
    torch.save({"state_dict": best_sd, "obs_dim": 38, "hidden": H, "arch": "arena25_v3_gru_ctde", "metrics": best_ev}, out_dir / "best_arena25_v3_gru.pt")
    summary = {"model": "Arena25_v3_GRU_CTDE(38->256, critic=152->512, drop40)", "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "steps": steps, "elapsed_s": round(time.perf_counter() - t0, 1), "pre": pre, "best": best_ev, "history": hist}
    (out_dir / "arena25_v3_gru_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[ARENA25-V3-GRU] DONE in {summary['elapsed_s']}s best={best_sc*100:.1f}%")


if __name__ == "__main__":
    main()
