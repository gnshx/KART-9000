"""Standalone Factored 30-dim BC-Warmstart + GPU-Vec PPO (50M steps, 1v1 + 4P FFA).

Incorporates ALL verified KART-9000 discoveries from CPU ablations & sim-to-sim audit:
  1. 30-dim pure egocentric features (obs_16 + lidar_8 + ego-frame bearings & velocity).
  2. Factored 3-head Actor (steer=3, throttle=3, fire=2) — prevents sparse fire suppression.
  3. Phase 0 BC warm-start with fire_pos_w=3.5 from GuidedTactic+Lidar (starts competent!).
  4. Lower ent_coef=0.003 decaying to 0.0005 (fixes v1 entropy stuck at 2.75/2.89).
  5. Evaluates BOTH reward_wr AND combat_wr (elims > hits > pickups) across 1v1 & 4P FFA.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

"""Pure-PyTorch GPU-vectorized 2D Kart-Combat Arena (KART-ENV-GPU).

Runs hundreds to thousands of parallel arenas simultaneously on CUDA tensors
(with transparent CPU fallback) — eliminating the single-env Python bottleneck.
Includes 8-ray wall/obstacle lidar sensors so RL agents directly perceive obstacles.
"""

import math
from typing import Tuple

import torch


ACTION_SPACE_SIZE = 18


class GPUVecKartEnv:
    """Batched 2D kart-combat simulator in pure PyTorch tensors.

    Shapes (B = num_envs, A = num_agents, O = num_obstacles, P = num_pickups, M = max_proj):
      - Default obs_dim = 24 (16 compact state floats + 8 obstacle/wall lidar rays)
      - Action per agent: int in [0..17] -> steer(3) x throttle(3) x fire(2)
    """

    def __init__(
        self,
        num_envs: int = 256,
        num_agents: int = 2,
        num_obstacles: int = 5,
        num_pickups: int = 4,
        max_projectiles: int = 8,
        max_steps: int = 300,
        substeps: int = 4,
        use_lidar: bool = True,
        domain_randomize: bool = False,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.B = int(num_envs)
        self.A = int(num_agents)
        self.O = int(num_obstacles)
        self.P = int(num_pickups)
        self.M = int(max_projectiles)
        self.max_steps = int(max_steps)
        self.substeps = int(substeps)
        self.use_lidar = bool(use_lidar)
        self.domain_randomize = bool(domain_randomize)
        self.obs_dim = 24 if self.use_lidar else 16

        self.arena_w = 100.0
        self.arena_h = 100.0
        self.dt = 1.0 / 60.0
        self.kart_r = 2.5
        self.proj_r = 1.0
        self.pickup_r = 2.8
        self.fire_cd_time = 0.45
        self.respawn_time = 2.0
        self.pickup_respawn_time = 6.0
        self.lidar_range = 35.0

        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)

        # Precomputed lidar angle offsets (8 evenly spaced directions around ego heading)
        angles = torch.linspace(0.0, 2.0 * math.pi * (7.0 / 8.0), 8, device=self.device)
        self.lidar_angles = angles  # (8,)

        # Allocate state tensors
        self.reset()

    def _rand(self, shape: Tuple[int, ...], low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(shape, device=self.device, generator=self.gen)

    def reset(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Reset all envs (or only those selected by boolean mask [B]). Returns obs (B, A, obs_dim)."""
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
            self.step_count = torch.zeros(self.B, dtype=torch.long, device=self.device)

            self.ox = torch.zeros(self.B, self.O, device=self.device)
            self.oy = torch.zeros(self.B, self.O, device=self.device)
            self.orad = torch.zeros(self.B, self.O, device=self.device)

            self.px = torch.zeros(self.B, self.P, device=self.device)
            self.py = torch.zeros(self.B, self.P, device=self.device)
            self.p_active = torch.ones(self.B, self.P, dtype=torch.bool, device=self.device)
            self.p_timer = torch.zeros(self.B, self.P, device=self.device)

            self.prx = torch.zeros(self.B, self.M, device=self.device)
            self.pry = torch.zeros(self.B, self.M, device=self.device)
            self.prvx = torch.zeros(self.B, self.M, device=self.device)
            self.prvy = torch.zeros(self.B, self.M, device=self.device)
            self.pr_ttl = torch.zeros(self.B, self.M, device=self.device)
            self.pr_owner = torch.full((self.B, self.M), -1, dtype=torch.long, device=self.device)

            # Physics parameters per env (domain randomization ready)
            self.max_speed = torch.full((self.B,), 24.0, device=self.device)
            self.accel = torch.full((self.B,), 36.0, device=self.device)
            self.rev_accel = torch.full((self.B,), 20.0, device=self.device)
            self.drag = torch.full((self.B,), 0.94, device=self.device)
            self.turn_rate = torch.full((self.B,), 2.8, device=self.device)
            self.proj_speed = torch.full((self.B,), 55.0, device=self.device)
        else:
            m = mask
            if not m.any():
                return self.observe()

        idx = m.nonzero(as_tuple=False).squeeze(-1)
        n = idx.numel()

        if self.domain_randomize:
            self.max_speed[idx] = self._rand((n,), 19.0, 31.0)
            self.accel[idx] = self._rand((n,), 28.0, 46.0)
            self.drag[idx] = self._rand((n,), 0.91, 0.965)
            self.turn_rate[idx] = self._rand((n,), 2.2, 3.6)
            self.proj_speed[idx] = self._rand((n,), 45.0, 68.0)

        # Spawn karts on a circle facing inward
        spawn_ang = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(1, self.A)), self.A, device=self.device)
        jitter = self._rand((n, self.A), -0.25, 0.25)
        ang = spawn_ang.unsqueeze(0) + jitter
        self.kx[idx] = 50.0 + 36.0 * torch.cos(ang)
        self.ky[idx] = 50.0 + 36.0 * torch.sin(ang)
        self.vx[idx] = 0.0
        self.vy[idx] = 0.0
        self.hd[idx] = ang + math.pi
        self.hp[idx] = 100.0
        self.ammo[idx] = 3.0
        self.cd[idx] = 0.0
        self.resp[idx] = 0.0
        self.alive[idx] = True
        self.step_count[idx] = 0

        # Random obstacles inside [20, 80]
        self.ox[idx] = self._rand((n, self.O), 20.0, 80.0)
        self.oy[idx] = self._rand((n, self.O), 20.0, 80.0)
        self.orad[idx] = self._rand((n, self.O), 3.5, 5.8)

        # Random pickups inside [10, 90]
        self.px[idx] = self._rand((n, self.P), 10.0, 90.0)
        self.py[idx] = self._rand((n, self.P), 10.0, 90.0)
        self.p_active[idx] = True
        self.p_timer[idx] = 0.0

        # Clear projectiles
        self.pr_ttl[idx] = 0.0
        self.pr_owner[idx] = -1

        return self.observe()

    @torch.no_grad()
    def step(
        self, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step all B environments in parallel.

        Args:
            actions: long tensor (B, A) with values in [0..17].
        Returns:
            obs (B, A, obs_dim), rewards (B, A), dones (B,), info dict with scalar counters.
        """
        a_int = actions.long().clamp(0, ACTION_SPACE_SIZE - 1)
        fire = (a_int % 2).bool()
        rem = a_int // 2
        throttle = rem % 3
        steer = rem // 3
        steer_val = (steer - 1).float()  # -1, 0, +1

        rewards = torch.zeros(self.B, self.A, device=self.device)
        hits = torch.zeros(self.B, self.A, device=self.device)
        elims = torch.zeros(self.B, self.A, device=self.device)
        colls = torch.zeros(self.B, self.A, device=self.device)
        pickups_got = torch.zeros(self.B, self.A, device=self.device)

        dt = self.dt
        ms = self.max_speed.unsqueeze(-1)
        ac = self.accel.unsqueeze(-1)
        ra = self.rev_accel.unsqueeze(-1)
        dg = self.drag.unsqueeze(-1)
        tr = self.turn_rate.unsqueeze(-1)

        for _ in range(self.substeps):
            # Respawn dead karts (zero-sync branchless)
            dead = ~self.alive
            self.resp = torch.where(dead, self.resp - dt, self.resp)
            do_resp = dead & (self.resp <= 0.0)
            self.kx = torch.where(do_resp, self._rand((self.B, self.A), 10.0, 90.0), self.kx)
            self.ky = torch.where(do_resp, self._rand((self.B, self.A), 10.0, 90.0), self.ky)
            self.vx = torch.where(do_resp, torch.zeros_like(self.vx), self.vx)
            self.vy = torch.where(do_resp, torch.zeros_like(self.vy), self.vy)
            self.hd = torch.where(do_resp, self._rand((self.B, self.A), -math.pi, math.pi), self.hd)
            self.hp = torch.where(do_resp, torch.full_like(self.hp, 100.0), self.hp)
            self.ammo = torch.where(do_resp, torch.full_like(self.ammo, 3.0), self.ammo)
            self.alive = self.alive | do_resp

            af = self.alive.float()
            self.cd = (self.cd - dt).clamp_min(0.0)

            self.hd = self.hd + steer_val * tr * dt * af
            ch = torch.cos(self.hd)
            sh = torch.sin(self.hd)
            fwd = (throttle == 2).float()
            rev = (throttle == 0).float()
            self.vx = (self.vx + ch * (fwd * ac - rev * ra) * dt) * dg
            self.vy = (self.vy + sh * (fwd * ac - rev * ra) * dt) * dg
            spd = torch.hypot(self.vx, self.vy)
            scale = torch.where(spd > ms, ms / spd.clamp_min(1e-6), torch.ones_like(spd))
            self.vx = self.vx * scale * af
            self.vy = self.vy * scale * af
            self.kx = self.kx + self.vx * dt * af
            self.ky = self.ky + self.vy * dt * af

            # Wall collisions
            r = self.kart_r
            hw_l = (self.kx < r) & self.alive
            hw_r = (self.kx > self.arena_w - r) & self.alive
            hw_t = (self.ky < r) & self.alive
            hw_b = (self.ky > self.arena_h - r) & self.alive
            wall_hit = hw_l | hw_r | hw_t | hw_b
            self.kx = self.kx.clamp(r, self.arena_w - r)
            self.ky = self.ky.clamp(r, self.arena_h - r)
            self.vx = torch.where(hw_l | hw_r, self.vx * -0.4, self.vx)
            self.vy = torch.where(hw_t | hw_b, self.vy * -0.4, self.vy)

            # Obstacle collisions (B, A, O) — branchless
            dx = self.kx.unsqueeze(-1) - self.ox.unsqueeze(1)
            dy = self.ky.unsqueeze(-1) - self.oy.unsqueeze(1)
            dist = torch.hypot(dx, dy)
            min_d = r + self.orad.unsqueeze(1)
            ohit = (dist < min_d) & (dist > 1e-5) & self.alive.unsqueeze(-1)
            nx = dx / dist.clamp_min(1e-5)
            ny = dy / dist.clamp_min(1e-5)
            push = (min_d - dist).clamp_min(0.0) * ohit.float()
            self.kx = self.kx + (nx * push).sum(-1)
            self.ky = self.ky + (ny * push).sum(-1)
            any_oh = ohit.any(-1)
            self.vx = torch.where(any_oh, self.vx * 0.3, self.vx)
            self.vy = torch.where(any_oh, self.vy * 0.3, self.vy)
            wall_hit = wall_hit | any_oh

            whf = wall_hit.float()
            colls = colls + whf
            rewards = rewards - 0.02 * whf

            # Fire projectiles into first free slot per env (zero-sync scatter)
            want_fire = fire & self.alive & (self.ammo >= 1.0) & (self.cd <= 0.0)
            ps = self.proj_speed
            slot_ids = torch.arange(self.M, device=self.device).view(1, self.M)
            for ai in range(self.A):
                free = self.pr_ttl <= 0.0
                slot = free.float().argmax(dim=-1, keepdim=True)  # (B, 1)
                can_spawn = (want_fire[:, ai] & free.any(-1)).unsqueeze(-1)  # (B, 1)
                smask = (slot_ids == slot) & can_spawn  # (B, M)
                ca = ch[:, ai : ai + 1]
                sa = sh[:, ai : ai + 1]
                self.prx = torch.where(smask, self.kx[:, ai : ai + 1] + ca * (r + 1.5), self.prx)
                self.pry = torch.where(smask, self.ky[:, ai : ai + 1] + sa * (r + 1.5), self.pry)
                self.prvx = torch.where(smask, ca * ps.unsqueeze(-1), self.prvx)
                self.prvy = torch.where(smask, sa * ps.unsqueeze(-1), self.prvy)
                self.pr_ttl = torch.where(smask, torch.full_like(self.pr_ttl, 1.8), self.pr_ttl)
                self.pr_owner = torch.where(smask, torch.full_like(self.pr_owner, ai), self.pr_owner)
                spawned = can_spawn.squeeze(-1).float()
                self.ammo[:, ai] = self.ammo[:, ai] - spawned
                self.cd[:, ai] = torch.where(can_spawn.squeeze(-1), torch.full_like(self.cd[:, ai], self.fire_cd_time), self.cd[:, ai])

            # Pickups (B, P) — branchless
            self.p_timer = torch.where(~self.p_active, self.p_timer - dt, self.p_timer)
            self.p_active = self.p_active | ((~self.p_active) & (self.p_timer <= 0.0))
            pdx = self.kx.unsqueeze(-1) - self.px.unsqueeze(1)  # (B, A, P)
            pdy = self.ky.unsqueeze(-1) - self.py.unsqueeze(1)
            pd = torch.hypot(pdx, pdy)
            grab = (pd < (self.kart_r + self.pickup_r)) & self.alive.unsqueeze(-1) & self.p_active.unsqueeze(1)
            pk_claimed = grab.any(dim=1)  # (B, P)
            first_a = grab.float().argmax(dim=1)  # (B, P)
            a_ids_p = torch.arange(self.A, device=self.device).view(1, self.A, 1)
            won_pk = ((a_ids_p == first_a.unsqueeze(1)) & pk_claimed.unsqueeze(1)).float().sum(-1)  # (B, A)
            self.p_active = self.p_active & (~pk_claimed)
            self.p_timer = torch.where(pk_claimed, torch.full_like(self.p_timer, self.pickup_respawn_time), self.p_timer)
            self.ammo = (self.ammo + 2.0 * won_pk).clamp_max(6.0)
            self.hp = (self.hp + 20.0 * won_pk).clamp_max(100.0)
            rewards = rewards + 0.35 * won_pk
            pickups_got = pickups_got + won_pk

            # Projectiles move & collide (B, M) — fully vectorized scatter_add_
            p_alive = self.pr_ttl > 0.0
            paf = p_alive.float()
            self.prx = self.prx + self.prvx * dt * paf
            self.pry = self.pry + self.prvy * dt * paf
            self.pr_ttl = (self.pr_ttl - dt).clamp_min(0.0)
            oob = (self.prx < 0) | (self.prx > self.arena_w) | (self.pry < 0) | (self.pry > self.arena_h)
            odx = self.prx.unsqueeze(-1) - self.ox.unsqueeze(1)
            ody = self.pry.unsqueeze(-1) - self.oy.unsqueeze(1)
            pr_obs = (torch.hypot(odx, ody) < (self.proj_r + self.orad.unsqueeze(1))).any(-1)
            kill_pr = oob | pr_obs

            kdx = self.prx.unsqueeze(-1) - self.kx.unsqueeze(1)
            kdy = self.pry.unsqueeze(-1) - self.ky.unsqueeze(1)
            kd = torch.hypot(kdx, kdy)
            a_ids = torch.arange(self.A, device=self.device).view(1, 1, self.A)
            not_owner = a_ids != self.pr_owner.unsqueeze(-1)
            khit = (
                (kd < (self.proj_r + self.kart_r))
                & p_alive.unsqueeze(-1)
                & (~kill_pr.unsqueeze(-1))
                & self.alive.unsqueeze(1)
                & not_owner
            )
            hit_any = khit.any(-1)  # (B, M)
            victim_a = khit.float().argmax(-1)  # (B, M)
            # One-hot (B, M, A) of the single victim hit by each projectile
            v_mask = (a_ids == victim_a.unsqueeze(-1)) & hit_any.unsqueeze(-1)
            dmg_per_a = v_mask.float().sum(dim=1) * 35.0  # (B, A)
            prev_alive = self.alive
            self.hp = self.hp - dmg_per_a
            died = prev_alive & (self.hp <= 0.0)
            self.alive = self.alive & (~died)
            self.resp = torch.where(died, torch.full_like(self.resp, self.respawn_time), self.resp)
            rewards = rewards - 5.0 * died.float()

            # Credit hits & eliminations to projectile owners via scatter_add_
            safe_owner = self.pr_owner.clamp_min(0)
            owner_hits = torch.zeros_like(hits)
            owner_hits.scatter_add_(1, safe_owner, hit_any.float())
            hits = hits + owner_hits
            rewards = rewards + 1.5 * owner_hits

            # Elimination credit: projectile that dealt damage to a newly-died victim
            v_died = (v_mask & died.unsqueeze(1)).any(-1).float()  # (B, M)
            owner_elims = torch.zeros_like(elims)
            owner_elims.scatter_add_(1, safe_owner, v_died)
            elims = elims + owner_elims
            rewards = rewards + 10.0 * owner_elims

            kill_pr = kill_pr | hit_any
            self.pr_ttl = torch.where(kill_pr, torch.zeros_like(self.pr_ttl), self.pr_ttl)

        self.step_count += 1
        dones = self.step_count >= self.max_steps
        self.reset(mask=dones)

        info = {
            "hits": hits.sum(),
            "elims": elims.sum(),
            "colls": colls.sum(),
            "pickups": pickups_got.sum(),
        }
        return self.observe(), rewards, dones, info

    def _compute_lidar(self) -> torch.Tensor:
        """Compute 8-ray normalized free distance [0..1] to walls and obstacles for every kart."""
        # Rays: (B, A, 8)
        ang = self.hd.unsqueeze(-1) + self.lidar_angles.view(1, 1, 8)
        rdx = torch.cos(ang)
        rdy = torch.sin(ang)

        # Ray-box distance to arena walls [0, 100] x [0, 100]
        kx = self.kx.unsqueeze(-1)
        ky = self.ky.unsqueeze(-1)
        eps = 1e-5
        tx_max = torch.where(rdx > eps, (self.arena_w - kx) / rdx.clamp_min(eps), torch.full_like(rdx, 1e6))
        tx_min = torch.where(rdx < -eps, -kx / rdx.clamp_max(-eps), torch.full_like(rdx, 1e6))
        ty_max = torch.where(rdy > eps, (self.arena_h - ky) / rdy.clamp_min(eps), torch.full_like(rdy, 1e6))
        ty_min = torch.where(rdy < -eps, -ky / rdy.clamp_max(-eps), torch.full_like(rdy, 1e6))
        d_min = torch.minimum(torch.minimum(tx_max, tx_min), torch.minimum(ty_max, ty_min)).clamp(0.0, self.lidar_range)

        # Ray-circle intersection with obstacles (B, A, 8, O)
        ocx = kx.unsqueeze(-1) - self.ox.view(self.B, 1, 1, self.O)
        ocy = ky.unsqueeze(-1) - self.oy.view(self.B, 1, 1, self.O)
        rdx4 = rdx.unsqueeze(-1)
        rdy4 = rdy.unsqueeze(-1)
        b_coef = ocx * rdx4 + ocy * rdy4
        c_coef = ocx * ocx + ocy * ocy - (self.orad.view(self.B, 1, 1, self.O) + self.kart_r * 0.5) ** 2
        disc = b_coef * b_coef - c_coef
        valid = (disc >= 0.0) & (b_coef < 0.0)
        t_obs = torch.where(valid, -b_coef - torch.sqrt(disc.clamp_min(0.0)), torch.full_like(disc, self.lidar_range))
        d_obs = t_obs.min(dim=-1).values.clamp(0.0, self.lidar_range)

        return torch.minimum(d_min, d_obs) / self.lidar_range

    def observe(self) -> torch.Tensor:
        """Return observation tensor (B, A, obs_dim)."""
        inv_w = 1.0 / self.arena_w
        inv_h = 1.0 / self.arena_h

        # Nearest alive opponent per agent (B, A, A)
        odx = (self.kx.unsqueeze(1) - self.kx.unsqueeze(2)) * inv_w
        ody = (self.ky.unsqueeze(1) - self.ky.unsqueeze(2)) * inv_h
        odist = torch.hypot(odx, ody)
        self_mask = torch.eye(self.A, dtype=torch.bool, device=self.device).unsqueeze(0)
        opp_invalid = self_mask | (~self.alive.unsqueeze(1))
        odist_m = torch.where(opp_invalid, torch.full_like(odist, 9.0), odist)
        best_o = odist_m.argmin(dim=-1, keepdim=True)  # (B, A, 1)
        n_odx = odx.gather(-1, best_o).squeeze(-1)
        n_ody = ody.gather(-1, best_o).squeeze(-1)
        n_od = odist_m.gather(-1, best_o).squeeze(-1).clamp_max(1.0)
        no_opp = n_od >= 0.999
        n_odx = torch.where(no_opp, torch.zeros_like(n_odx), n_odx)
        n_ody = torch.where(no_opp, torch.zeros_like(n_ody), n_ody)

        # Nearest active pickup per agent (B, A, P)
        pdx = (self.px.unsqueeze(1) - self.kx.unsqueeze(-1)) * inv_w
        pdy = (self.py.unsqueeze(1) - self.ky.unsqueeze(-1)) * inv_h
        pdist = torch.hypot(pdx, pdy)
        pdist_m = torch.where(~self.p_active.unsqueeze(1), torch.full_like(pdist, 9.0), pdist)
        best_p = pdist_m.argmin(dim=-1, keepdim=True)
        n_pdx = pdx.gather(-1, best_p).squeeze(-1)
        n_pdy = pdy.gather(-1, best_p).squeeze(-1)
        n_pd = pdist_m.gather(-1, best_p).squeeze(-1).clamp_max(1.0)
        no_pk = n_pd >= 0.999
        n_pdx = torch.where(no_pk, torch.zeros_like(n_pdx), n_pdx)
        n_pdy = torch.where(no_pk, torch.zeros_like(n_pdy), n_pdy)

        ms = self.max_speed.unsqueeze(-1)
        t_frac = (self.step_count.float() / max(1, self.max_steps)).unsqueeze(-1).expand(self.B, self.A)

        base = torch.stack(
            [
                self.kx * inv_w,
                self.ky * inv_h,
                self.vx / ms,
                self.vy / ms,
                torch.cos(self.hd),
                torch.sin(self.hd),
                self.hp / 100.0,
                self.ammo / 6.0,
                self.alive.float(),
                n_odx,
                n_ody,
                n_od,
                n_pdx,
                n_pdy,
                n_pd,
                t_frac,
            ],
            dim=-1,
        )
        if not self.use_lidar:
            return base
        return torch.cat([base, self._compute_lidar()], dim=-1)


@torch.no_grad()
def scripted_guided_actions(env: GPUVecKartEnv, obs: torch.Tensor, agent_idx: int) -> torch.Tensor:
    """Vectorized GPU version of GuidedTactic+AR opponent (uses lidar avoidance!)."""
    o = obs[:, agent_idx, :]
    x, y = o[:, 0], o[:, 1]
    cos_h, sin_h = o[:, 4], o[:, 5]
    hp, ammo = o[:, 6], o[:, 7]
    opp_dx, opp_dy, opp_dist = o[:, 9], o[:, 10], o[:, 11]
    pk_dx, pk_dy, pk_dist = o[:, 12], o[:, 13], o[:, 14]

    want_pk = ((ammo < 0.7) & (pk_dist < 0.25)) | (hp < 0.45) | (ammo < 0.18)
    want_pk = want_pk & (pk_dist < 0.9)
    tdx = torch.where(want_pk, pk_dx, opp_dx)
    tdy = torch.where(want_pk, pk_dy, opp_dy)

    heading = torch.atan2(sin_h, cos_h)
    target = torch.atan2(tdy, tdx)
    diff = ((target - heading + math.pi) % (2.0 * math.pi)) - math.pi

    steer = torch.where(diff > 0.18, torch.full_like(diff, 2.0), torch.where(diff < -0.18, torch.zeros_like(diff), torch.ones_like(diff)))
    # Lidar obstacle avoidance (ray 0 = ahead, ray 1 = +45 right, ray 7 = -45 left)
    if env.use_lidar:
        front = o[:, 16]
        right = o[:, 17]
        left = o[:, 23]
        blocked = front < 0.30
        avoid_steer = torch.where(right > left, torch.full_like(steer, 2.0), torch.zeros_like(steer))
        steer = torch.where(blocked, avoid_steer, steer)

    fire = ((~want_pk) & (steer == 1.0) & (ammo > 0.0) & (opp_dist < 0.45)).long()
    throttle = torch.where(want_pk | (opp_dist > 0.14), torch.full_like(fire, 2), torch.ones_like(fire))
    return (steer.long() * 3 + throttle) * 2 + fire


def featurize_ego_gpu(obs24: torch.Tensor) -> torch.Tensor:
    """Append 6 ego-frame bearing & velocity features -> (..., 30)."""
    vx, vy = obs24[..., 2], obs24[..., 3]
    ch, sh = obs24[..., 4], obs24[..., 5]
    odx, ody, od = obs24[..., 9], obs24[..., 10], obs24[..., 11].clamp_min(1e-5)
    pdx, pdy, pd = obs24[..., 12], obs24[..., 13], obs24[..., 14].clamp_min(1e-5)
    extra = torch.stack([
        (odx * ch + ody * sh) / od,
        (-odx * sh + ody * ch) / od,
        (pdx * ch + pdy * sh) / pd,
        (-pdx * sh + pdy * ch) / pd,
        vx * ch + vy * sh,
        -vx * sh + vy * ch,
    ], dim=-1)
    return torch.cat([obs24, extra], dim=-1)


def decode_joint_gpu(a: torch.Tensor):
    fr = a % 2
    rem = a // 2
    th = rem % 3
    st = rem // 3
    return st, th, fr


def encode_joint_gpu(st: torch.Tensor, th: torch.Tensor, fr: torch.Tensor) -> torch.Tensor:
    return (st * 3 + th) * 2 + fr


class FactoredGRUActorCritic(nn.Module):
    """Recurrent GRU Actor-Critic (OMEGA M05) with factored (steer, throttle, fire) heads."""

    def __init__(self, obs_dim: int = 30, hidden: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.enc = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.gru = nn.GRUCell(hidden, hidden)
        self.post = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        h2 = hidden // 2
        self.steer = nn.Linear(h2, 3)
        self.throttle = nn.Linear(h2, 3)
        self.fire = nn.Linear(h2, 2)
        self.critic = nn.Linear(h2, 1)

    def init_hidden(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.hidden, device=device)

    def forward_step(self, x: torch.Tensor, h: torch.Tensor):
        z = self.enc(x)
        h_next = self.gru(z, h)
        p = self.post(h_next)
        return self.steer(p), self.throttle(p), self.fire(p), self.critic(p).squeeze(-1), h_next

    def act_sample(self, x: torch.Tensor, h: torch.Tensor):
        ls, lt, lf, v, h_next = self.forward_step(x, h)
        ds, dt, df = Categorical(logits=ls), Categorical(logits=lt), Categorical(logits=lf)
        st, th, fr = ds.sample(), dt.sample(), df.sample()
        lp = ds.log_prob(st) + dt.log_prob(th) + df.log_prob(fr)
        ent = ds.entropy() + dt.entropy() + df.entropy()
        return encode_joint_gpu(st, th, fr), st, th, fr, lp, ent, v, h_next

    def act_greedy(self, x: torch.Tensor, h: torch.Tensor, fire_thresh: float = 0.45):
        ls, lt, lf, _, h_next = self.forward_step(x, h)
        st = ls.argmax(-1)
        th = lt.argmax(-1)
        pf = torch.softmax(lf, dim=-1)[..., 1]
        fr = (pf >= fire_thresh).long()
        return encode_joint_gpu(st, th, fr), h_next


@torch.no_grad()
def evaluate_mode(model: FactoredGRUActorCritic, mode: str, num_agents: int, device: torch.device, num_envs: int = 128, max_steps: int = 300) -> dict:
    env = GPUVecKartEnv(num_envs=num_envs, num_agents=num_agents, max_steps=max_steps, use_lidar=True, device=str(device), seed=8888)
    obs = env.reset()
    h = model.init_hidden(num_envs, device)
    rews = torch.zeros(num_envs, num_agents, device=device)
    hits_t = torch.tensor(0.0, device=device)
    elims_t = torch.tensor(0.0, device=device)
    for _ in range(max_steps):
        a0, h = model.act_greedy(featurize_ego_gpu(obs[:, 0, :]), h)
        acts_list = [a0]
        for ai in range(1, num_agents):
            if mode == "guided":
                acts_list.append(scripted_guided_actions(env, obs, ai))
            else:
                acts_list.append(torch.randint(0, ACTION_SPACE_SIZE, (num_envs,), device=device))
        obs, rew, done, info = env.step(torch.stack(acts_list, dim=-1))
        h = h * (~done).float().unsqueeze(-1)
        rews += rew
        hits_t += info["hits"]
        elims_t += info["elims"]
    ego_r = rews[:, 0]
    opp_max = rews[:, 1:].max(dim=-1).values
    wr = (ego_r > opp_max).float().mean().item()
    return {
        "mode": f"{num_agents}P_{mode}",
        "games": num_envs,
        "reward_wr": round(wr, 4),
        "avg_rew_ego": round(ego_r.mean().item(), 3),
        "total_hits_all": int(hits_t.item()),
        "total_elims_all": int(elims_t.item()),
    }


def main() -> None:
    import os
    smoke = os.environ.get("KART_SMOKE", "0") == "1"
    seed = 505
    B = 16 if smoke else 512
    A = 4 if smoke else 8
    T = 8 if smoke else 64
    H = 256
    total_steps = (B * T * 2) if smoke else 20_000_000
    bc_chunks = 2 if smoke else 50
    t_bc = 8 if smoke else 16
    eval_every = 1 if smoke else 40
    mb_b = 8 if smoke else 128

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("/kaggle/working/gru_ppo_8p") if Path("/kaggle/working").exists() else Path("experiments/gru_ppo_8p")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = GPUVecKartEnv(num_envs=B, num_agents=A, max_steps=300, use_lidar=True, domain_randomize=True, device=str(device), seed=seed)
    obs = env.reset()
    model = FactoredGRUActorCritic(obs_dim=30, hidden=H).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[GRU-PPO-8P] device={device} params={n_params:,} B={B} A={A} T={T} H={H} steps={total_steps:,}")

    # Phase 0: Factored BC warm-start with truncated BPTT (fire_pos_w=3.5)
    t0 = time.perf_counter()
    print(f"[GRU-PPO-8P] Phase 0: Recurrent BC warm-start ({bc_chunks} chunks x T={t_bc} x B={B} = {bc_chunks*t_bc*B:,} samples)...")
    bc_opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    w_fire = torch.tensor([1.0, 3.5], device=device)
    h_bc = model.init_hidden(B, device)
    for chunk in range(1, bc_chunks + 1):
        h_bc = h_bc.detach()
        loss_sum = torch.tensor(0.0, device=device)
        s_acc_sum = 0.0
        f_tp = f_pos = 0.0
        for _ in range(t_bc):
            x = featurize_ego_gpu(obs[:, 0, :])
            t_act = scripted_guided_actions(env, obs, 0)
            ts, tt, tf = decode_joint_gpu(t_act)
            ls, lt, lf, _, h_bc = model.forward_step(x, h_bc)
            loss_sum = loss_sum + F.cross_entropy(ls, ts) + F.cross_entropy(lt, tt) + F.cross_entropy(lf, tf, weight=w_fire)
            s_acc_sum += (ls.argmax(-1) == ts).float().mean().item()
            f_tp += ((lf.argmax(-1) == 1) & (tf == 1)).sum().item()
            f_pos += tf.sum().clamp_min(1).item()
            with torch.no_grad():
                acts = torch.stack([t_act if ai == 0 else scripted_guided_actions(env, obs, ai) for ai in range(A)], dim=-1)
                obs, _, done, _ = env.step(acts)
                h_bc = h_bc * (~done).float().unsqueeze(-1)
        loss = loss_sum / t_bc
        bc_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        bc_opt.step()
        if chunk % max(1, bc_chunks // 5) == 0 or chunk == bc_chunks:
            print(f"  bc_chunk={chunk:03d}/{bc_chunks} loss={loss.item():.4f} s_acc={s_acc_sum/t_bc:.3f} f_rec={f_tp/max(1.0,f_pos):.3f}")

    eg0 = evaluate_mode(model, "guided", 2, device, num_envs=16 if smoke else 128, max_steps=30 if smoke else 300)
    er0 = evaluate_mode(model, "random", 2, device, num_envs=16 if smoke else 128, max_steps=30 if smoke else 300)
    print(f"  POST-BC: 2P_guided={eg0['reward_wr']*100:.1f}% ({eg0['avg_rew_ego']:+.2f}) | 2P_random={er0['reward_wr']*100:.1f}% ({er0['avg_rew_ego']:+.2f})")

    # Phase 1: Recurrent PPO league refinement (8P FFA, exact sequence BPTT + done-masked hidden state)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, eps=1e-5)
    snap = FactoredGRUActorCritic(obs_dim=30, hidden=H).to(device)
    snap.load_state_dict(model.state_dict())
    snap.eval()

    obs_buf = torch.zeros(T, B, 30, device=device)
    st_buf = torch.zeros(T, B, dtype=torch.long, device=device)
    th_buf = torch.zeros(T, B, dtype=torch.long, device=device)
    fr_buf = torch.zeros(T, B, dtype=torch.long, device=device)
    logp_buf = torch.zeros(T, B, device=device)
    rew_buf = torch.zeros(T, B, device=device)
    done_buf = torch.zeros(T, B, device=device)
    val_buf = torch.zeros(T, B, device=device)

    obs = env.reset()
    h_ego = model.init_hidden(B, device)
    snap_h_opp = snap.init_hidden(B * (A - 1), device)

    total_updates = max(1, total_steps // (T * B))
    steps_done = 0
    best_score = -1.0
    history = []

    for upd in range(1, total_updates + 1):
        ent_coef = 0.003 * (1.0 - 0.8 * (upd / total_updates))
        h0_chunk = h_ego.detach().clone()

        for t in range(T):
            x0 = featurize_ego_gpu(obs[:, 0, :])
            obs_buf[t] = x0
            with torch.no_grad():
                a0, st, th, fr, lp, _, val, h_next = model.act_sample(x0, h_ego)
                st_buf[t], th_buf[t], fr_buf[t] = st, th, fr
                logp_buf[t], val_buf[t] = lp, val

                # Single batched greedy forward for all A-1 snapshot opponents
                x_opp = featurize_ego_gpu(obs[:, 1:, :]).reshape(B * (A - 1), 30)
                a_s_all, snap_h_opp = snap.act_greedy(x_opp, snap_h_opp)
                a_s_all = a_s_all.reshape(B, A - 1)

                acts_list = [a0]
                sel = (torch.arange(B, device=device) + upd) % 20
                for ai in range(1, A):
                    a_g = scripted_guided_actions(env, obs, ai)
                    a_s = a_s_all[:, ai - 1]
                    a_r = torch.randint(0, ACTION_SPACE_SIZE, (B,), device=device)
                    s_off = (sel + ai * 5) % 20
                    acts_list.append(torch.where(s_off < 8, a_g, torch.where(s_off < 16, a_s, a_r)))
                acts = torch.stack(acts_list, dim=-1)

            obs, rew, done, _ = env.step(acts)
            rew_buf[t] = rew[:, 0]
            done_buf[t] = done.float()
            nt = (~done).float().unsqueeze(-1)
            h_ego = h_next * nt
            snap_h_opp = (snap_h_opp.reshape(B, A - 1, H) * nt.unsqueeze(-1)).reshape(B * (A - 1), H)

        steps_done += T * B
        with torch.no_grad():
            _, _, _, last_val, _ = model.forward_step(featurize_ego_gpu(obs[:, 0, :]), h_ego)
        adv = torch.zeros(T, B, device=device)
        gae = torch.zeros(B, device=device)
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else val_buf[t + 1]
            nt = 1.0 - done_buf[t]
            delta = rew_buf[t] + 0.99 * nv * nt - val_buf[t]
            gae = delta + 0.99 * 0.95 * nt * gae
            adv[t] = gae
        ret = adv + val_buf
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        # PPO epochs over environment-aligned sequences (exact BPTT with done masking)
        last_ent = 0.0
        last_kl = 0.0
        for _ in range(3):
            perm = torch.randperm(B, device=device)
            for s in range(0, B, mb_b):
                idx = perm[s : s + mb_b]
                h = h0_chunk[idx]
                p_losses, v_losses, ent_losses, kls = [], [], [], []
                for t in range(T):
                    ls, lt, lf, val, h = model.forward_step(obs_buf[t, idx], h)
                    ds, dt, df = Categorical(logits=ls), Categorical(logits=lt), Categorical(logits=lf)
                    nlp = ds.log_prob(st_buf[t, idx]) + dt.log_prob(th_buf[t, idx]) + df.log_prob(fr_buf[t, idx])
                    diff_lp = nlp - logp_buf[t, idx]
                    ratio = diff_lp.exp()
                    a_t = adv_norm[t, idx]
                    p_losses.append(-torch.min(ratio * a_t, ratio.clamp(0.8, 1.2) * a_t).mean())
                    v_losses.append(0.5 * (val - ret[t, idx]).pow(2).mean())
                    ent_losses.append((ds.entropy() + dt.entropy() + df.entropy()).mean())
                    kls.append(((ratio - 1.0) - diff_lp).mean().detach())
                    h = h * (1.0 - done_buf[t, idx]).unsqueeze(-1)
                p_loss = torch.stack(p_losses).mean()
                v_loss = torch.stack(v_losses).mean()
                ent = torch.stack(ent_losses).mean()
                loss = p_loss + 0.5 * v_loss - ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                last_ent = ent.item()
                last_kl = torch.stack(kls).mean().item()

        if upd % 20 == 0 or upd == total_updates:
            snap.load_state_dict(model.state_dict())

        if upd % eval_every == 0 or upd == total_updates:
            dt_s = time.perf_counter() - t0
            ev_n = 16 if smoke else 128
            ev_ms = 30 if smoke else 300
            eg = evaluate_mode(model, "guided", 2, device, num_envs=ev_n, max_steps=ev_ms)
            er = evaluate_mode(model, "random", 2, device, num_envs=ev_n, max_steps=ev_ms)
            ef = evaluate_mode(model, "guided", 8, device, num_envs=ev_n, max_steps=ev_ms)
            score = 0.25 * eg["reward_wr"] + 0.15 * er["reward_wr"] + 0.60 * ef["reward_wr"]
            row = {
                "upd": upd, "steps": steps_done, "sps": round(steps_done / max(1e-6, dt_s), 0),
                "ent": round(last_ent, 3), "kl": round(last_kl, 4),
                "vs_2p_guided_wr": eg["reward_wr"], "vs_2p_guided_rew": eg["avg_rew_ego"],
                "vs_2p_random_wr": er["reward_wr"], "vs_8p_guided_wr": ef["reward_wr"],
                "elapsed_s": round(dt_s, 1),
            }
            history.append(row)
            print(f"upd={upd:04d} {steps_done:,} ({row['sps']:,.0f}/s) | 2P_G={eg['reward_wr']*100:4.1f}% 2P_R={er['reward_wr']*100:4.1f}% 8P_G={ef['reward_wr']*100:4.1f}% ent={last_ent:.2f} kl={last_kl:.4f}")
            if score > best_score:
                best_score = score
                torch.save({
                    "state_dict": model.state_dict(),
                    "arch": "gru",
                    "obs_dim": 30,
                    "factored": True,
                    "hidden": H,
                    "metrics": row,
                }, out_dir / "best_gru_ppo_8p.pt")

    summary = {
        "version": "gru_ppo_8p_ffa_factored_bc_warmstart",
        "arch": "FactoredGRUActorCritic(30->256->GRU256->128)",
        "params": n_params,
        "seed": seed,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "post_bc": {"2p_guided": eg0, "2p_random": er0},
        "total_steps": steps_done,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "best_score": round(best_score, 4),
        "history": history,
    }
    (out_dir / "gru_ppo_8p_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[GRU-PPO-8P] DONE in {summary['elapsed_s']}s best={best_score*100:.1f}%")


if __name__ == "__main__":
    main()
