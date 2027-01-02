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




@torch.no_grad()
def scripted_pro_playbook_actions(env: GPUVecKartEnv, obs: torch.Tensor, agent_idx: int, step_t: int) -> torch.Tensor:
    """Vectorized GPU version of owner's ProPlaybookBot (58.8% 4P FFA vs Expert+ARv2)."""
    o = obs[:, agent_idx, :]
    cos_h, sin_h = o[:, 4], o[:, 5]
    ammo = o[:, 7]
    opp_dx, opp_dy, opp_dist = o[:, 9], o[:, 10], o[:, 11]
    pk_dx, pk_dy, pk_dist = o[:, 12], o[:, 13], o[:, 14]
    has_opp = opp_dist < 0.99
    has_pk = pk_dist < 0.99
    has_ammo = ammo > 0.01

    heading = torch.atan2(sin_h, cos_h)
    opp_diff = ((torch.atan2(opp_dy, opp_dx) - heading + math.pi) % (2.0 * math.pi)) - math.pi
    pk_diff = ((torch.atan2(pk_dy, pk_dx) - heading + math.pi) % (2.0 * math.pi)) - math.pi
    opp_fire = (has_opp & has_ammo & (opp_diff.abs() <= 0.28) & (opp_dist <= 0.78)).long()

    want_pk = (~has_ammo & has_pk) | (has_ammo & has_pk & (pk_dist < 0.45) & (~has_opp | (pk_dist < opp_dist * 0.85)) & ~(has_opp & (opp_dist < 0.26) & (opp_diff.abs() < 0.9)))
    diff = torch.where(want_pk, pk_diff, opp_diff)
    # Hard S-turn weave when unarmed and close to threat
    weave_sign = 0.45 if ((step_t // 8) % 2 == 0) else -0.45
    diff = torch.where((~has_ammo) & has_opp & (opp_dist < 0.28), diff + weave_sign, diff)

    steer = torch.where(diff > 0.16, torch.full_like(diff, 2.0), torch.where(diff < -0.16, torch.zeros_like(diff), torch.ones_like(diff)))
    if env.use_lidar:
        front, right, left = o[:, 16], o[:, 17], o[:, 23]
        avoid_steer = torch.where(right > left, torch.full_like(steer, 2.0), torch.zeros_like(steer))
        steer = torch.where(front < 0.28, avoid_steer, steer)
    # Always forward throttle (ProPlaybookBot rule)
    throttle = torch.full_like(opp_fire, 2)
    fire = torch.where(has_ammo, opp_fire, torch.zeros_like(opp_fire))
    return (steer.long() * 3 + throttle) * 2 + fire


def find_champ_paths() -> dict:
    """Index checkpoint filenames across both champions-v1 and champions-v2 Kaggle datasets."""
    out = {}
    roots = [
        Path("/kaggle/input/kart-9000-champions-v1"),
        Path("/kaggle/input/kart-9000-champions-v2"),
        Path("/kaggle/input/datasets/nahiwin/kart-9000-champions-v1"),
        Path("/kaggle/input/datasets/nahiwin/kart-9000-champions-v2"),
        Path("models/checkpoints"),
    ]
    for r in roots:
        if r.exists():
            for f in r.iterdir():
                if f.suffix in (".pt", ".npz") and f.name not in out:
                    out[f.name] = f
    ki = Path("/kaggle/input")
    if ki.exists():
        for f in ki.rglob("*.pt"):
            out.setdefault(f.name, f)
        for f in ki.rglob("*.npz"):
            out.setdefault(f.name, f)
    return out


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



class FactoredActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 30, hidden: int = 512) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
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

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        return self.steer(h), self.throttle(h), self.fire(h), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act_greedy(self, x: torch.Tensor, fire_thresh: float = 0.45):
        ls, lt, lf, _ = self.forward(x)
        st = ls.argmax(-1)
        th = lt.argmax(-1)
        pf = torch.softmax(lf, dim=-1)[..., 1]
        fr = (pf >= fire_thresh).long()
        return encode_joint_gpu(st, th, fr)


def find_champ_dir() -> Path:
    cands = [
        Path("/kaggle/input/kart-9000-champions-v1"),
        Path("/kaggle/input/datasets/nahiwin/kart-9000-champions-v1"),
        Path("models/checkpoints"),
    ]
    for p in cands:
        if (p / "best_vec_ppo_v2.pt").exists():
            return p
    # Fallback recursive search inside /kaggle/input
    ki = Path("/kaggle/input")
    if ki.exists():
        for m in ki.rglob("best_vec_ppo_v2.pt"):
            return m.parent
    raise FileNotFoundError("Could not locate kart-9000-champions-v1 checkpoints")


def load_mlp_champ(path: Path, device: torch.device) -> FactoredActorCritic:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = FactoredActorCritic(obs_dim=int(ck.get("obs_dim", 30)), hidden=int(ck.get("hidden", 512))).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def corrupt_ego_obs_gpu(x30: torch.Tensor, env_modes: torch.Tensor, t_step: int, gen: torch.Generator) -> torch.Tensor:
    """Live YOLO-failure augmentation directly on GPU tensors.

    env_modes: 0=clean (60%), 1=enemy_drop_25pct (25%), 2=lidar_blackout_3step (15%)
    """
    out = x30.clone()
    is_drop = (env_modes == 1) & (torch.rand(x30.shape[0], device=x30.device, generator=gen) < 0.25)
    if is_drop.any():
        out[is_drop, 9:12] = 0.0
        out[is_drop, 24:26] = 0.0
    if (t_step % 10) in (3, 4, 5):
        is_lb = env_modes == 2
        if is_lb.any():
            out[is_lb, 16:24] = 0.0
    return out


@torch.no_grad()
def eval_league_4p(model: FactoredGRUActorCritic, league: dict, device: torch.device, num_envs: int = 128, max_steps: int = 300) -> dict:
    env = GPUVecKartEnv(num_envs=num_envs, num_agents=4, max_steps=max_steps, use_lidar=True, device=str(device), seed=9101)
    obs = env.reset()
    h = model.init_hidden(num_envs, device)
    rews = torch.zeros(num_envs, 4, device=device)
    elims = torch.tensor(0.0, device=device)
    opps = [league["vec"], league["ffa"], league["8p"]]
    for _ in range(max_steps):
        a0, h = model.act_greedy(featurize_ego_gpu(obs[:, 0, :]), h)
        acts = [a0]
        for ai, om in enumerate(opps, start=1):
            acts.append(om.act_greedy(featurize_ego_gpu(obs[:, ai, :])))
        obs, rew, done, info = env.step(torch.stack(acts, dim=-1))
        h = h * (~done).float().unsqueeze(-1)
        rews += rew
        elims += info["elims"]
    ego_r = rews[:, 0]
    wr = (ego_r > rews[:, 1:].max(dim=-1).values).float().mean().item()
    return {"mode": "4P_vs_Vec_FFA_8P", "games": num_envs, "win_rate": round(wr, 4), "avg_rew": round(ego_r.mean().item(), 3), "elims_all": int(elims.item())}


@torch.no_grad()
def eval_2p_opp(model: FactoredGRUActorCritic, opp_fn, device: torch.device, drop_p: float = 0.0, num_envs: int = 128, max_steps: int = 300, seed: int = 9202) -> dict:
    env = GPUVecKartEnv(num_envs=num_envs, num_agents=2, max_steps=max_steps, use_lidar=True, device=str(device), seed=seed)
    obs = env.reset()
    h = model.init_hidden(num_envs, device)
    rews = torch.zeros(num_envs, 2, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 17)
    for _ in range(max_steps):
        x0 = featurize_ego_gpu(obs[:, 0, :])
        if drop_p > 0.0:
            dm = torch.rand(num_envs, device=device, generator=gen) < drop_p
            if dm.any():
                x0 = x0.clone()
                x0[dm, 9:12] = 0.0
                x0[dm, 24:26] = 0.0
        a0, h = model.act_greedy(x0, h)
        a1 = opp_fn(env, obs)
        obs, rew, done, _ = env.step(torch.stack([a0, a1], dim=-1))
        h = h * (~done).float().unsqueeze(-1)
        rews += rew
    wr = (rews[:, 0] > rews[:, 1]).float().mean().item()
    return {"reward_wr": round(wr, 4), "avg_rew": round(rews[:, 0].mean().item(), 3)}



# ===== OMEGA v2 APEX: CTDE Centralized-Critic MAPPO + Recurrent GRU + Live Occlusion Aug =====
# Fuses M17 MAPPO (51% 4P Finals, 80% vs VecPPO_v2, 96.9% Arena 2.5D) with Trinity_GRU (100% @ 50% drop)!
class CentralizedCritic(nn.Module):
    def __init__(self, global_dim: int = 120, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        return self.net(g).squeeze(-1)


def main() -> None:
    import os
    smoke = os.environ.get("KART_SMOKE", "0") == "1"
    seed = 2026
    B = 16 if smoke else 512
    A = 4
    T = 8 if smoke else 64
    H = 256
    total_steps = (B * T * 2) if smoke else 16_000_000
    eval_every = 1 if smoke else 40
    mb_b = 8 if smoke else 128

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cp = find_champ_paths()
    champ_dir = Path("models/checkpoints")
    out_dir = Path("/kaggle/working/omega_v5_proleague") if Path("/kaggle/working").exists() else Path("experiments/omega_v5_proleague")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[OMEGA-V5-PROLEAGUE] device={device} B={B} A={A} T={T} steps={total_steps:,}")

    league = {
        "vec": load_mlp_champ(cp.get("best_vec_ppo_v2.pt", champ_dir / "MISSING.pt"), device),
        "duel": load_mlp_champ(cp.get("best_duel_polish.pt", champ_dir / "MISSING.pt"), device),
        "ffa": load_mlp_champ(cp.get("best_ffa_v2.pt", champ_dir / "MISSING.pt"), device),
        "8p": load_mlp_champ(cp.get("best_8p_v2.pt", champ_dir / "MISSING.pt"), device),
        "dis": load_mlp_champ(cp.get("best_distilled_vh.pt", champ_dir / "MISSING.pt"), device),
    }
    has_mappo = "best_m17_mappo_s202.pt" in cp and "best_m17_mappo_s303.pt" in cp
    if has_mappo:
        league["m202"] = load_mlp_champ(cp["best_m17_mappo_s202.pt"], device)
        league["m303"] = load_mlp_champ(cp["best_m17_mappo_s303.pt"], device)
    has_jax = "best_jax_ctde_league_100m.pt" in cp
    has_m8p = "best_m17_mappo_8p.pt" in cp
    if has_jax: league["jax100"] = load_mlp_champ(cp["best_jax_ctde_league_100m.pt"], device)
    if has_m8p: league["m8p"] = load_mlp_champ(cp["best_m17_mappo_8p.pt"], device)
    print(f"  has_mappo_opps={has_mappo} has_jax100={has_jax} has_m8p={has_m8p} champs_found={len(cp)}")

    # Warm-start from best_omega_v4_mappo_gru.pt (falls back to v3/v2/trinity/robust)
    init_name = next((n for n in ("best_omega_v4_mappo_gru.pt", "best_omega_v3_mappo_gru.pt", "best_omega_v2_mappo_gru.pt", "best_trinity_gru.pt", "best_robust_gru.pt") if n in cp), "best_robust_gru.pt")
    model = FactoredGRUActorCritic(obs_dim=30, hidden=H).to(device)
    model.load_state_dict(torch.load(cp[init_name], map_location=device, weights_only=False)["state_dict"])
    critic = CentralizedCritic(global_dim=120, hidden=512).to(device)
    snap = FactoredGRUActorCritic(obs_dim=30, hidden=H).to(device)
    snap.load_state_dict(model.state_dict())
    snap.eval()
    print(f"  warm_start={init_name}")

    env = GPUVecKartEnv(num_envs=B, num_agents=A, max_steps=300, use_lidar=True, domain_randomize=True, device=str(device), seed=seed)
    obs = env.reset()
    aug_gen = torch.Generator(device=device)
    aug_gen.manual_seed(seed + 77)
    r_m = torch.rand(B, device=device, generator=aug_gen)
    # 55% clean, 30% enemy-detection dropout (25% rate), 15% lidar blackout
    env_modes = torch.where(r_m < 0.45, torch.zeros(B, dtype=torch.long, device=device), torch.where(r_m < 0.85, torch.ones(B, dtype=torch.long, device=device), torch.full((B,), 2, dtype=torch.long, device=device)))

    opt_a = torch.optim.AdamW(model.parameters(), lr=4e-5, eps=1e-5)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=2e-4, eps=1e-5)

    obs_buf = torch.zeros(T, B, 30, device=device)
    glb_buf = torch.zeros(T, B, 120, device=device)
    st_buf = torch.zeros(T, B, dtype=torch.long, device=device)
    th_buf = torch.zeros(T, B, dtype=torch.long, device=device)
    fr_buf = torch.zeros(T, B, dtype=torch.long, device=device)
    lp_buf = torch.zeros(T, B, device=device)
    rew_buf = torch.zeros(T, B, device=device)
    done_buf = torch.zeros(T, B, device=device)
    val_buf = torch.zeros(T, B, device=device)

    h_ego = model.init_hidden(B, device)
    snap_h = snap.init_hidden(B * (A - 1), device)
    total_updates = max(1, total_steps // (T * B))
    steps_done = 0
    best_score = -1.0
    history = []
    t0 = time.perf_counter()

    def _ev(tag: str) -> dict:
        ev_n = 16 if smoke else 128
        ev_ms = 30 if smoke else 300
        e4 = eval_league_4p(model, league, device, num_envs=ev_n, max_steps=ev_ms)
        e_vec = eval_2p_opp(model, lambda e, o: league["vec"].act_greedy(featurize_ego_gpu(o[:, 1, :])), device, drop_p=0.0, num_envs=ev_n, max_steps=ev_ms, seed=9202)
        e_drp = eval_2p_opp(model, lambda e, o: scripted_guided_actions(e, o, 1), device, drop_p=0.50, num_envs=ev_n, max_steps=ev_ms, seed=9404)
        e_g = eval_2p_opp(model, lambda e, o: scripted_guided_actions(e, o, 1), device, drop_p=0.0, num_envs=ev_n, max_steps=ev_ms, seed=9505)
        e_pro = eval_2p_opp(model, lambda e, o: scripted_pro_playbook_actions(e, o, 1, int(e.step_count[0].item())), device, drop_p=0.0, num_envs=ev_n, max_steps=ev_ms, seed=9808)
        e_jax = eval_2p_opp(model, lambda e, o: league["jax100"].act_greedy(featurize_ego_gpu(o[:, 1, :])), device, drop_p=0.0, num_envs=ev_n, max_steps=ev_ms, seed=9707) if has_jax else None
        e_m202 = None
        if has_mappo:
            e_m202 = eval_2p_opp(model, lambda e, o: league["m202"].act_greedy(featurize_ego_gpu(o[:, 1, :])), device, drop_p=0.0, num_envs=ev_n, max_steps=ev_ms, seed=9606)
            if e_jax is not None:
                sc = 0.20 * e4["win_rate"] + 0.22 * e_jax["reward_wr"] + 0.10 * e_m202["reward_wr"] + 0.30 * e_drp["reward_wr"] + 0.08 * e_g["reward_wr"] + 0.10 * e_pro["reward_wr"]
            else:
                sc = 0.35 * e4["win_rate"] + 0.20 * e_m202["reward_wr"] + 0.15 * e_vec["reward_wr"] + 0.15 * e_drp["reward_wr"] + 0.05 * e_g["reward_wr"] + 0.10 * e_pro["reward_wr"]
            print(f"  [{tag}] 4P={e4['win_rate']*100:4.1f}% 2P_M202={e_m202['reward_wr']*100:4.1f}% 2P_Vec={e_vec['reward_wr']*100:4.1f}% 2P_Pro={e_pro['reward_wr']*100:4.1f}% Drop50={e_drp['reward_wr']*100:4.1f}% sc={sc*100:4.1f}%")
        else:
            sc = 0.40 * e4["win_rate"] + 0.25 * e_vec["reward_wr"] + 0.20 * e_drp["reward_wr"] + 0.05 * e_g["reward_wr"] + 0.10 * e_pro["reward_wr"]
            print(f"  [{tag}] 4P={e4['win_rate']*100:4.1f}% 2P_Vec={e_vec['reward_wr']*100:4.1f}% 2P_Pro={e_pro['reward_wr']*100:4.1f}% Drop50={e_drp['reward_wr']*100:4.1f}% sc={sc*100:4.1f}%")
        out = {"4p_champs": e4, "2p_vec": e_vec, "2p_guided": e_g, "2p_pro_playbook": e_pro, "2p_drop50": e_drp, "score": round(sc, 4)}
        if e_m202 is not None:
            out["2p_m202"] = e_m202
        if e_jax is not None:
            out["2p_jax100"] = e_jax
            print(f"    (2P_JAX100={e_jax['reward_wr']*100:4.1f}%)")
        return out

    pre = _ev("PRE")
    best_score = pre["score"]
    torch.save({"state_dict": model.state_dict(), "arch": "omega_v5_proleague", "obs_dim": 30, "factored": True, "hidden": H, "metrics": pre}, out_dir / "best_omega_v5_proleague.pt")

    import subprocess as _sp
    def _gpu_temp():
        try:
            r = _sp.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,fan.speed", "--format=csv,noheader,nounits"], text=True).strip().split(",")
            return int(r[0]), int(r[1])
        except Exception:
            return 0, 0
    for upd in range(1, total_updates + 1):
        if device.type == "cuda" and upd % 5 == 0:
            gt, gf = _gpu_temp()
            if gt >= 86:
                print(f"[THERMAL_ABORT] GPU temp={gt}C fan={gf}% at upd={upd}! Stopping safely.")
                break
        ent_coef = 0.0012 * (1.0 - 0.85 * (upd / total_updates))
        h0_chunk = h_ego.detach().clone()
        for t in range(T):
            x_all = featurize_ego_gpu(obs)  # CLEAN global 4-kart state (CTDE critic ONLY!)
            g_t = x_all.reshape(B, 120)
            x0_in = corrupt_ego_obs_gpu(x_all[:, 0, :], env_modes, t, aug_gen)  # CORRUPTED actor obs!
            obs_buf[t] = x0_in
            glb_buf[t] = g_t
            with torch.no_grad():
                a0, st, th, fr, lp, _, _, h_next = model.act_sample(x0_in, h_ego)
                val_buf[t] = critic(g_t)
                st_buf[t], th_buf[t], fr_buf[t], lp_buf[t] = st, th, fr, lp

                xo = x_all[:, 1:, :].reshape(B * (A - 1), 30)
                av = league["vec"].act_greedy(xo).reshape(B, A - 1)
                ad = league["dis"].act_greedy(xo).reshape(B, A - 1)
                af = league["ffa"].act_greedy(xo).reshape(B, A - 1)
                a8 = league["8p"].act_greedy(xo).reshape(B, A - 1)
                if has_mappo:
                    am2 = league["m202"].act_greedy(xo).reshape(B, A - 1)
                    am3 = league["m303"].act_greedy(xo).reshape(B, A - 1)
                if has_jax:
                    ajx = league["jax100"].act_greedy(xo).reshape(B, A - 1)
                if has_m8p:
                    am8 = league["m8p"].act_greedy(xo).reshape(B, A - 1)
                as_, snap_h = snap.act_greedy(xo, snap_h)
                as_ = as_.reshape(B, A - 1)

                acts_l = [a0]
                sel = (torch.arange(B, device=device) + upd) % 10
                for ai in range(1, A):
                    so = (sel + ai * 3) % 10; j = ai - 1
                    ag = scripted_guided_actions(env, obs, ai)
                    ap = scripted_pro_playbook_actions(env, obs, ai, int(t + upd * T))
                    if has_jax and has_m8p and has_mappo:
                        aa = torch.where(so < 2, ajx[:, j], torch.where(so < 4, am8[:, j], torch.where(so < 5, am2[:, j], torch.where(so < 6, am3[:, j], torch.where(so < 7, av[:, j], torch.where(so < 8, as_[:, j], torch.where(so < 9, ap, ag)))))))
                    elif has_mappo:
                        aa = torch.where(so < 2, am2[:, j], torch.where(so < 3, am3[:, j], torch.where(so < 4, av[:, j], torch.where(so < 5, ad[:, j], torch.where(so < 6, af[:, j], torch.where(so < 7, a8[:, j], torch.where(so < 8, as_[:, j], torch.where(so < 9, ap, ag))))))))
                    else:
                        aa = torch.where(so < 2, av[:, j], torch.where(so < 4, ad[:, j], torch.where(so < 6, af[:, j], torch.where(so < 7, a8[:, j], torch.where(so < 8, as_[:, j], torch.where(so < 9, ap, ag))))))
                    acts_l.append(aa)
                acts = torch.stack(acts_l, dim=-1)
            prev_ammo0 = env.ammo[:, 0].clone()
            obs, rew, done, _ = env.step(acts)
            spd0 = torch.hypot(env.vx[:, 0], env.vy[:, 0])
            pin_pen = torch.where(env.alive[:, 0] & (spd0 < 1.0), torch.full_like(spd0, -0.005), torch.zeros_like(spd0))
            pk_bonus = torch.where((prev_ammo0 <= 0.01) & (env.ammo[:, 0] > 0.01), torch.full_like(spd0, 0.03), torch.zeros_like(spd0))
            rew_buf[t] = rew[:, 0] + pin_pen + pk_bonus
            done_buf[t] = done.float()
            nt = (~done).float().unsqueeze(-1)
            h_ego = h_next * nt
            snap_h = (snap_h.reshape(B, A - 1, H) * nt.unsqueeze(-1)).reshape(B * (A - 1), H)
        steps_done += T * B

        with torch.no_grad():
            last_val = critic(featurize_ego_gpu(obs).reshape(B, 120))
        adv = torch.zeros(T, B, device=device); gae = torch.zeros(B, device=device)
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else val_buf[t + 1]
            nt = 1.0 - done_buf[t]
            delta = rew_buf[t] + 0.99 * nv * nt - val_buf[t]
            gae = delta + 0.99 * 0.95 * nt * gae
            adv[t] = gae
        ret = adv + val_buf
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

        last_ent = 0.0; last_kl = 0.0
        for _ in range(3):
            perm = torch.randperm(B, device=device)
            for s in range(0, B, mb_b):
                idx = perm[s : s + mb_b]
                h = h0_chunk[idx]
                pl_l, el_l, kl_l = [], [], []
                for t in range(T):
                    ls, lt, lf, _, h = model.forward_step(obs_buf[t, idx], h)
                    ds, dt, df = Categorical(logits=ls), Categorical(logits=lt), Categorical(logits=lf)
                    nlp = ds.log_prob(st_buf[t, idx]) + dt.log_prob(th_buf[t, idx]) + df.log_prob(fr_buf[t, idx])
                    dl = nlp - lp_buf[t, idx]; rat = dl.exp(); at = adv_n[t, idx]
                    pl_l.append(-torch.min(rat * at, rat.clamp(0.8, 1.2) * at).mean())
                    el_l.append((ds.entropy() + dt.entropy() + df.entropy()).mean())
                    kl_l.append(((rat - 1.0) - dl).mean().detach())
                    h = h * (1.0 - done_buf[t, idx]).unsqueeze(-1)
                aloss = torch.stack(pl_l).mean() - ent_coef * torch.stack(el_l).mean()
                opt_a.zero_grad(set_to_none=True); aloss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt_a.step()

                # Centralized critic update (batched over T x mb_b)
                cg = glb_buf[:, idx].reshape(-1, 120)
                cr = ret[:, idx].reshape(-1)
                vloss = 0.5 * (critic(cg) - cr).pow(2).mean()
                opt_c.zero_grad(set_to_none=True); vloss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5); opt_c.step()
                last_ent = torch.stack(el_l).mean().item()
                last_kl = torch.stack(kl_l).mean().item()

        if upd % 25 == 0 or upd == total_updates:
            snap.load_state_dict(model.state_dict())

        if upd % eval_every == 0 or upd == total_updates:
            dt_s = time.perf_counter() - t0
            ev = _ev(f"upd={upd:04d} {steps_done:,} ({steps_done/max(1e-6,dt_s):,.0f}/s) ent={last_ent:.2f} kl={last_kl:.4f}")
            ev["upd"] = upd; ev["steps"] = steps_done; ev["ent"] = round(last_ent, 3); ev["kl"] = round(last_kl, 4); ev["elapsed_s"] = round(dt_s, 1)
            history.append(ev)
            if ev["score"] > best_score:
                best_score = ev["score"]
                torch.save({"state_dict": model.state_dict(), "arch": "omega_v5_proleague", "obs_dim": 30, "factored": True, "hidden": H, "metrics": ev}, out_dir / "best_omega_v5_proleague.pt")

    summary = {"version": "omega_v4_mappo_gru_vs_jax100_occlusion", "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "init": init_name, "has_mappo_opps": has_mappo, "total_steps": steps_done, "elapsed_s": round(time.perf_counter() - t0, 2), "pre": pre, "best_score": round(best_score, 4), "history": history}
    (out_dir / "omega_v5_proleague_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[OMEGA-V5-PROLEAGUE] DONE in {summary['elapsed_s']}s best={best_score*100:.1f}%")


if __name__ == "__main__":
    main()
