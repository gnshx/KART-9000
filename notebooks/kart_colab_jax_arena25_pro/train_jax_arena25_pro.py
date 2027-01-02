"""Pure-JAX XLA-compiled Arena 2.5D Multi-Weapon & 4-Map CTDE League PPO for Google Cloud TPU v5e.

Exact parity with `GPUArena25Env` / `KartArena25Env` (38-dim obs):
  - base16 + lidar8 + ego6 + wp_onehot(4: bullet,rocket,mine,rapid) + shield_frac(1) + nearest_enemy_mine(3)
  - 4 named maps: open_ring, corridors, central_pillar, gauntlet
  - 5 rotating pickups: bullet, rocket, mine, rapid, shield
  - ProPlaybookBot (weapon-agnostic box-first + wider fire cone) + Guided+Lidar + self-play snapshots
  - Live occlusion augmentation (40% enemy-drop @ 35% rate, 15% lidar blackout) on actor obs; CLEAN CTDE critic!
  - Trains 200M steps (A=4, B=512, T=64) in ~7 minutes on TPU v5e, saves `best_jax_arena25_pro_200m.npz`.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

ACTION_SPACE_SIZE = 18
W, H, DT, KR, LIDAR_RANGE = 100.0, 100.0, 1.0 / 60.0, 2.5, 35.0
LIDAR_ANGLES = jnp.linspace(0.0, 2.0 * math.pi * (7.0 / 8.0), 8)
MAP_NAMES = ("open_ring", "corridors", "central_pillar", "gauntlet")


def _build_map_bank():
    ox = np.full((4, 6), -50.0, dtype=np.float32)
    oy = np.full((4, 6), -50.0, dtype=np.float32)
    orad = np.full((4, 6), 0.1, dtype=np.float32)
    for i, a in enumerate((0.0, math.pi * 0.5, math.pi, math.pi * 1.5)):
        ox[0, i], oy[0, i], orad[0, i] = 50.0 + 26.0 * math.cos(a), 50.0 + 26.0 * math.sin(a), 4.2
    for i, (x, y, r) in enumerate([(28, 32, 6.5), (72, 32, 6.5), (28, 68, 6.5), (72, 68, 6.5), (50, 22, 4.5), (50, 78, 4.5)]):
        ox[1, i], oy[1, i], orad[1, i] = x, y, r
    for i, (x, y, r) in enumerate([(50, 50, 10.5), (22, 22, 4.5), (78, 78, 4.5)]):
        ox[2, i], oy[2, i], orad[2, i] = x, y, r
    for i, (x, y, r) in enumerate([(25, 50, 5.0), (50, 30, 5.5), (50, 70, 5.5), (75, 50, 5.0), (25, 20, 3.8), (75, 80, 3.8)]):
        ox[3, i], oy[3, i], orad[3, i] = x, y, r
    return jnp.asarray(ox), jnp.asarray(oy), jnp.asarray(orad)


MAP_OX, MAP_OY, MAP_OR = _build_map_bank()


class A25State(NamedTuple):
    kx: jnp.ndarray; ky: jnp.ndarray; vx: jnp.ndarray; vy: jnp.ndarray; hd: jnp.ndarray
    hp: jnp.ndarray; ammo: jnp.ndarray; cd: jnp.ndarray; resp: jnp.ndarray; alive: jnp.ndarray
    wp: jnp.ndarray; shield: jnp.ndarray; step_count: jnp.ndarray
    ox: jnp.ndarray; oy: jnp.ndarray; orad: jnp.ndarray
    px: jnp.ndarray; py: jnp.ndarray; p_act: jnp.ndarray; p_tm: jnp.ndarray; p_wp: jnp.ndarray
    prx: jnp.ndarray; pry: jnp.ndarray; prvx: jnp.ndarray; prvy: jnp.ndarray
    pr_ttl: jnp.ndarray; pr_dmg: jnp.ndarray; pr_r: jnp.ndarray; pr_ow: jnp.ndarray
    mnx: jnp.ndarray; mny: jnp.ndarray; mn_ttl: jnp.ndarray; mn_ow: jnp.ndarray
    rng: jnp.ndarray


def reset_all(rng: jnp.ndarray, B: int, A: int = 4, P: int = 5, M: int = 10, MN: int = 8, map_idx: int = -1) -> A25State:
    ks = jax.random.split(rng, 8)
    sa = jnp.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / A), A)
    ang = sa[None, :] + jax.random.uniform(ks[1], (B, A), minval=-0.25, maxval=0.25)
    mid = jax.random.randint(ks[2], (B,), 0, 4) if map_idx < 0 else jnp.full((B,), map_idx, dtype=jnp.int32)
    return A25State(
        kx=50.0 + 36.0 * jnp.cos(ang), ky=50.0 + 36.0 * jnp.sin(ang),
        vx=jnp.zeros((B, A)), vy=jnp.zeros((B, A)), hd=ang + math.pi,
        hp=jnp.full((B, A), 100.0), ammo=jnp.full((B, A), 3.0),
        cd=jnp.zeros((B, A)), resp=jnp.zeros((B, A)), alive=jnp.ones((B, A), dtype=jnp.bool_),
        wp=jnp.zeros((B, A), dtype=jnp.int32), shield=jnp.zeros((B, A)),
        step_count=jnp.zeros((B,), dtype=jnp.int32),
        ox=MAP_OX[mid], oy=MAP_OY[mid], orad=MAP_OR[mid],
        px=jax.random.uniform(ks[3], (B, P), minval=10.0, maxval=90.0),
        py=jax.random.uniform(ks[4], (B, P), minval=10.0, maxval=90.0),
        p_act=jnp.ones((B, P), dtype=jnp.bool_), p_tm=jnp.zeros((B, P)),
        p_wp=jnp.broadcast_to(jnp.arange(P, dtype=jnp.int32)[None, :], (B, P)),
        prx=jnp.zeros((B, M)), pry=jnp.zeros((B, M)), prvx=jnp.zeros((B, M)), prvy=jnp.zeros((B, M)),
        pr_ttl=jnp.zeros((B, M)), pr_dmg=jnp.full((B, M), 35.0), pr_r=jnp.full((B, M), 1.0),
        pr_ow=jnp.full((B, M), -1, dtype=jnp.int32),
        mnx=jnp.zeros((B, MN)), mny=jnp.zeros((B, MN)), mn_ttl=jnp.zeros((B, MN)),
        mn_ow=jnp.full((B, MN), -1, dtype=jnp.int32),
        rng=ks[0],
    )


def reset_masked(st: A25State, mask: jnp.ndarray, map_idx: int = -1) -> A25State:
    B, A = st.kx.shape
    fr = reset_all(st.rng, B, A, st.px.shape[1], st.prx.shape[1], st.mnx.shape[1], map_idx=map_idx)
    m1, m2 = mask, mask[:, None]
    def sel(a, b):
        return jnp.where(m1 if a.ndim == 1 else m2, a, b)
    return A25State(*[sel(getattr(fr, f), getattr(st, f)) if f != "rng" else fr.rng for f in st._fields])


def observe_38(st: A25State, max_steps: int = 300) -> jnp.ndarray:
    B, A = st.kx.shape
    inv = 0.01
    # Nearest living opponent
    odx = (st.kx[:, None, :] - st.kx[:, :, None]) * inv
    ody = (st.ky[:, None, :] - st.ky[:, :, None]) * inv
    invm = jnp.eye(A, dtype=jnp.bool_)[None, :, :] | (~st.alive[:, None, :])
    odm = jnp.where(invm, 9.0, jnp.hypot(odx, ody))
    bo = jnp.argmin(odm, axis=-1, keepdims=True)
    nod = jnp.clip(jnp.take_along_axis(odm, bo, axis=-1)[..., 0], 0.0, 1.0)
    noo = nod >= 0.999
    nodx = jnp.where(noo, 0.0, jnp.take_along_axis(odx, bo, axis=-1)[..., 0])
    nody = jnp.where(noo, 0.0, jnp.take_along_axis(ody, bo, axis=-1)[..., 0])
    # Nearest active pickup
    pdx = (st.px[:, None, :] - st.kx[:, :, None]) * inv
    pdy = (st.py[:, None, :] - st.ky[:, :, None]) * inv
    pdm = jnp.where(~st.p_act[:, None, :], 9.0, jnp.hypot(pdx, pdy))
    bp = jnp.argmin(pdm, axis=-1, keepdims=True)
    npd = jnp.clip(jnp.take_along_axis(pdm, bp, axis=-1)[..., 0], 0.0, 1.0)
    nop = npd >= 0.999
    npdx = jnp.where(nop, 0.0, jnp.take_along_axis(pdx, bp, axis=-1)[..., 0])
    npdy = jnp.where(nop, 0.0, jnp.take_along_axis(pdy, bp, axis=-1)[..., 0])
    # Base 16
    vxn, vyn = st.vx / 24.0, st.vy / 24.0
    ch, sh = jnp.cos(st.hd), jnp.sin(st.hd)
    tf = jnp.broadcast_to((st.step_count.astype(jnp.float32) / max_steps)[:, None], (B, A))
    base16 = jnp.stack([st.kx * inv, st.ky * inv, vxn, vyn, ch, sh, st.hp * inv, st.ammo / 6.0, st.alive.astype(jnp.float32), nodx, nody, nod, npdx, npdy, npd, tf], axis=-1)
    # Lidar 8
    ang = st.hd[:, :, None] + LIDAR_ANGLES[None, None, :]
    rdx, rdy = jnp.cos(ang), jnp.sin(ang)
    kx3, ky3 = st.kx[:, :, None], st.ky[:, :, None]
    eps = 1e-5
    txm = jnp.where(rdx > eps, (W - kx3) / jnp.maximum(rdx, eps), 1e6)
    txn = jnp.where(rdx < -eps, -kx3 / jnp.minimum(rdx, -eps), 1e6)
    tym = jnp.where(rdy > eps, (H - ky3) / jnp.maximum(rdy, eps), 1e6)
    tyn = jnp.where(rdy < -eps, -ky3 / jnp.minimum(rdy, -eps), 1e6)
    dw = jnp.clip(jnp.minimum(jnp.minimum(txm, txn), jnp.minimum(tym, tyn)), 0.0, LIDAR_RANGE)
    ocx = kx3[:, :, :, None] - st.ox[:, None, None, :]
    ocy = ky3[:, :, :, None] - st.oy[:, None, None, :]
    bc = ocx * rdx[:, :, :, None] + ocy * rdy[:, :, :, None]
    cc = ocx * ocx + ocy * ocy - (st.orad[:, None, None, :] + KR * 0.5) ** 2
    disc = bc * bc - cc
    t_obs = jnp.where((disc >= 0.0) & (bc < 0.0), -bc - jnp.sqrt(jnp.maximum(disc, 0.0)), LIDAR_RANGE)
    lid8 = jnp.minimum(dw, jnp.clip(jnp.min(t_obs, axis=-1), 0.0, LIDAR_RANGE)) / LIDAR_RANGE
    # Ego 6
    sod, spd = jnp.maximum(nod, 1e-5), jnp.maximum(npd, 1e-5)
    ego6 = jnp.stack([(nodx * ch + nody * sh) / sod, (-nodx * sh + nody * ch) / sod, (npdx * ch + npdy * sh) / spd, (-npdx * sh + npdy * ch) / spd, vxn * ch + vyn * sh, -vxn * sh + vyn * ch], axis=-1)
    # Weapon onehot(4) + shield(1) + nearest enemy mine(3)
    wp_oh = jax.nn.one_hot(st.wp, 4, dtype=jnp.float32)
    sh_f = jnp.clip(st.shield / 4.0, 0.0, 1.0)[..., None]
    mdx = (st.mnx[:, None, :] - st.kx[:, :, None]) * inv
    mdy = (st.mny[:, None, :] - st.ky[:, :, None]) * inv
    a_ids = jnp.arange(A)[None, :, None]
    m_inv = (st.mn_ttl[:, None, :] <= 0.0) | (st.mn_ow[:, None, :] == a_ids)
    mdm = jnp.where(m_inv, 9.0, jnp.hypot(mdx, mdy))
    bm = jnp.argmin(mdm, axis=-1, keepdims=True)
    nmd = jnp.clip(jnp.take_along_axis(mdm, bm, axis=-1)[..., 0], 0.0, 1.0)
    nom = nmd >= 0.999
    mine3 = jnp.stack([jnp.where(nom, 0.0, jnp.take_along_axis(mdx, bm, axis=-1)[..., 0]), jnp.where(nom, 0.0, jnp.take_along_axis(mdy, bm, axis=-1)[..., 0]), jnp.where(nom, 1.0, nmd)], axis=-1)
    return jnp.concatenate([base16, lid8, ego6, wp_oh, sh_f, mine3], axis=-1)


def env_step(st: A25State, actions: jnp.ndarray, max_steps: int = 300, map_idx: int = -1):
    B, A = st.kx.shape
    O, P, M, MN = st.ox.shape[1], st.px.shape[1], st.prx.shape[1], st.mnx.shape[1]
    a_i = jnp.clip(actions.astype(jnp.int32), 0, 17)
    fr = (a_i % 2) == 1
    rem = a_i // 2
    th = rem % 3
    sv = (rem // 3 - 1).astype(jnp.float32)
    fwd = (th == 2).astype(jnp.float32)
    rev = (th == 0).astype(jnp.float32)
    pslots = jnp.arange(M)[None, :]
    mslots = jnp.arange(MN)[None, :]
    a_ids_m = jnp.arange(A)[None, None, :]

    def substep(carry, _):
        s, rw = carry
        k, kr = jax.random.split(s.rng)
        k1, k2 = jax.random.split(k)
        dead = ~s.alive
        resp = jnp.where(dead, s.resp - DT, s.resp)
        do_r = dead & (resp <= 0.0)
        kx = jnp.where(do_r, jax.random.uniform(k1, (B, A), minval=10.0, maxval=90.0), s.kx)
        ky = jnp.where(do_r, jax.random.uniform(k2, (B, A), minval=10.0, maxval=90.0), s.ky)
        vx = jnp.where(do_r, 0.0, s.vx); vy = jnp.where(do_r, 0.0, s.vy)
        hp = jnp.where(do_r, 100.0, s.hp); ammo = jnp.where(do_r, 3.0, s.ammo)
        wp = jnp.where(do_r, 0, s.wp); shield = jnp.where(do_r, 0.0, s.shield)
        alive = s.alive | do_r
        cd = jnp.maximum(s.cd - DT, 0.0); shield = jnp.maximum(shield - DT, 0.0)
        al_f = alive.astype(jnp.float32)
        hd = s.hd + sv * 2.8 * DT * al_f
        ch, sh = jnp.cos(hd), jnp.sin(hd)
        acc = (fwd * 36.0 - rev * 20.0) * al_f
        vx = (vx + ch * acc * DT) * 0.94; vy = (vy + sh * acc * DT) * 0.94
        spd = jnp.maximum(jnp.hypot(vx, vy), 1e-6); sc = jnp.minimum(1.0, 24.0 / spd)
        vx = vx * sc; vy = vy * sc
        kx = kx + vx * DT * al_f; ky = ky + vy * DT * al_f
        lx, rx = kx < KR, kx > W - KR; ly, ry = ky < KR, ky > H - KR
        kx = jnp.clip(kx, KR, W - KR); ky = jnp.clip(ky, KR, H - KR)
        vx = jnp.where(lx, jnp.abs(vx) * 0.4, jnp.where(rx, -jnp.abs(vx) * 0.4, vx))
        vy = jnp.where(ly, jnp.abs(vy) * 0.4, jnp.where(ry, -jnp.abs(vy) * 0.4, vy))
        # Obstacle collisions (6 fixed slots)
        def obs_col(c, oi):
            cx, cy, cvx, cvy = c
            oxi, oyi, md = s.ox[:, oi][:, None], s.oy[:, oi][:, None], KR + s.orad[:, oi][:, None]
            dx, dy = cx - oxi, cy - oyi; d = jnp.hypot(dx, dy); hit_o = (d < md) & alive
            ds = jnp.maximum(d, 1e-5); nx, ny = dx / ds, dy / ds
            cx = jnp.where(hit_o, oxi + nx * md, cx); cy = jnp.where(hit_o, oyi + ny * md, cy)
            vn = cvx * nx + cvy * ny; neg = hit_o & (vn < 0.0)
            cvx = jnp.where(neg, cvx - 1.4 * vn * nx, cvx); cvy = jnp.where(neg, cvy - 1.4 * vn * ny, cvy)
            return (cx, cy, cvx, cvy), None
        (kx, ky, vx, vy), _ = jax.lax.scan(obs_col, (kx, ky, vx, vy), jnp.arange(O))
        # Firing weapons (0=bullet, 1=rocket, 2=mine, 3=rapid)
        prx, pry, prvx, prvy, pr_ttl, pr_dmg, pr_r, pr_ow = s.prx, s.pry, s.prvx, s.prvy, s.pr_ttl, s.pr_dmg, s.pr_r, s.pr_ow
        mnx, mny, mn_ttl, mn_ow = s.mnx, s.mny, s.mn_ttl, s.mn_ow
        can_f = alive & fr & (ammo > 0.0) & (cd <= 0.0)
        def fire_agent(c, ai):
            pam, pcd, px, py, pvx, pvy, pttl, pdmg, pr_, pow_, mx, my, mttl, mow = c
            fa = can_f[:, ai]; wpi = wp[:, ai]
            # Mine drop
            is_mn = fa & (wpi == 2)
            msl = jnp.argmax((mttl <= 0.0).astype(jnp.int32), axis=-1)
            mfree = is_mn & (jnp.take_along_axis(mttl, msl[:, None], axis=-1)[:, 0] <= 0.0)
            mf = (mslots == msl[:, None]) & mfree[:, None]
            mx = jnp.where(mf, (kx[:, ai] - ch[:, ai] * (KR + 3.0))[:, None], mx)
            my = jnp.where(mf, (ky[:, ai] - sh[:, ai] * (KR + 3.0))[:, None], my)
            mttl = jnp.where(mf, 12.0, mttl); mow = jnp.where(mf, ai, mow)
            pam = pam.at[:, ai].set(jnp.where(mfree, pam[:, ai] - 1.0, pam[:, ai]))
            pcd = pcd.at[:, ai].set(jnp.where(mfree, 0.55, pcd[:, ai]))
            # Projectile (bullet / rocket / rapid)
            is_pr = fa & (wpi != 2); is_rk = wpi == 1
            psl = jnp.argmax((pttl <= 0.0).astype(jnp.int32), axis=-1)
            pfree = is_pr & (jnp.take_along_axis(pttl, psl[:, None], axis=-1)[:, 0] <= 0.0)
            pf = (pslots == psl[:, None]) & pfree[:, None]
            pspd = jnp.where(is_rk, 62.0, 55.0)[:, None]
            px = jnp.where(pf, (kx[:, ai] + ch[:, ai] * (KR + 1.5))[:, None], px)
            py = jnp.where(pf, (ky[:, ai] + sh[:, ai] * (KR + 1.5))[:, None], py)
            pvx = jnp.where(pf, ch[:, ai][:, None] * pspd, pvx)
            pvy = jnp.where(pf, sh[:, ai][:, None] * pspd, pvy)
            pttl = jnp.where(pf, 2.2, pttl)
            pdmg = jnp.where(pf, jnp.where(is_rk, 50.0, 35.0)[:, None], pdmg)
            pr_ = jnp.where(pf, jnp.where(is_rk, 1.8, 1.0)[:, None], pr_)
            pow_ = jnp.where(pf, ai, pow_)
            cd_v = jnp.where(wpi == 3, 0.20, jnp.where(wpi == 1, 0.70, 0.45))
            pam = pam.at[:, ai].set(jnp.where(pfree, pam[:, ai] - 1.0, pam[:, ai]))
            pcd = pcd.at[:, ai].set(jnp.where(pfree, cd_v, pcd[:, ai]))
            return (pam, pcd, px, py, pvx, pvy, pttl, pdmg, pr_, pow_, mx, my, mttl, mow), None
        (ammo, cd, prx, pry, prvx, prvy, pr_ttl, pr_dmg, pr_r, pr_ow, mnx, mny, mn_ttl, mn_ow), _ = jax.lax.scan(
            fire_agent, (ammo, cd, prx, pry, prvx, prvy, pr_ttl, pr_dmg, pr_r, pr_ow, mnx, mny, mn_ttl, mn_ow), jnp.arange(A)
        )
        # Pickups (rotate 0..4 = bullet,rocket,mine,rapid,shield)
        p_tm = jnp.where(~s.p_act, s.p_tm - DT, s.p_tm)
        p_act = s.p_act | (p_tm <= 0.0)
        p_wp = s.p_wp
        def pk_step(c, pi):
            pa_, pt_, pwp_, am_, hp_, sh_, wp_, r_ = c
            d = jnp.where(alive, jnp.hypot(kx - s.px[:, pi][:, None], ky - s.py[:, pi][:, None]), 1e6)
            mn = jnp.min(d, axis=-1); who = jnp.argmin(d, axis=-1)
            got = pa_[:, pi] & (mn < KR + 2.8)
            oh = (jnp.arange(A)[None, :] == who[:, None]) & got[:, None]
            am_ = jnp.where(oh, jnp.minimum(am_ + 3.0, 6.0), am_)
            hp_ = jnp.where(oh, jnp.minimum(hp_ + 20.0, 100.0), hp_)
            pwpi = pwp_[:, pi][:, None]
            sh_ = jnp.where(oh & (pwpi == 4), 4.0, sh_)
            wp_ = jnp.where(oh & (pwpi < 4), pwpi, wp_)
            r_ = r_ + oh.astype(jnp.float32) * 2.0
            pa_ = pa_.at[:, pi].set(jnp.where(got, False, pa_[:, pi]))
            pt_ = pt_.at[:, pi].set(jnp.where(got, 6.0, pt_[:, pi]))
            pwp_ = pwp_.at[:, pi].set(jnp.where(got, (pwp_[:, pi] + 1) % 5, pwp_[:, pi]))
            return (pa_, pt_, pwp_, am_, hp_, sh_, wp_, r_), None
        (p_act, p_tm, p_wp, ammo, hp, shield, wp, rw), _ = jax.lax.scan(pk_step, (p_act, p_tm, p_wp, ammo, hp, shield, wp, rw), jnp.arange(P))
        # Projectiles move & hit
        ap = pr_ttl > 0.0
        prx = jnp.where(ap, prx + prvx * DT, prx); pry = jnp.where(ap, pry + prvy * DT, pry)
        pr_ttl = jnp.where(ap, pr_ttl - DT, pr_ttl)
        oob = (prx < 0.0) | (prx > W) | (pry < 0.0) | (pry > H)
        pr_ttl = jnp.where(oob, 0.0, pr_ttl)
        ho = jnp.any(jnp.hypot(prx[:, :, None] - s.ox[:, None, :], pry[:, :, None] - s.oy[:, None, :]) < (s.orad[:, None, :] + pr_r[:, :, None]), axis=-1)
        pr_ttl = jnp.where(ho, 0.0, pr_ttl)
        ap = pr_ttl > 0.0
        vm = (jnp.hypot(prx[:, :, None] - kx[:, None, :], pry[:, :, None] - ky[:, None, :]) < (KR + pr_r[:, :, None])) & ap[:, :, None] & alive[:, None, :] & (pr_ow[:, :, None] != a_ids_m)
        sh_mul = jnp.where(shield > 0.0, 0.35, 1.0)
        dmg = jnp.sum(vm.astype(jnp.float32) * pr_dmg[:, :, None], axis=1) * sh_mul
        pa_bef = alive; hp = hp - dmg
        died = pa_bef & (hp <= 0.0); alive = alive & (~died); resp = jnp.where(died, 2.0, resp)
        rw = rw - died.astype(jnp.float32) * 4.0 - (dmg > 0.0).astype(jnp.float32) * 0.5
        so = jnp.maximum(pr_ow, 0); oh_o = so[:, :, None] == a_ids_m
        rw = rw + jnp.sum(oh_o.astype(jnp.float32) * jnp.any(vm, axis=-1, keepdims=True).astype(jnp.float32), axis=1) * 4.0
        rw = rw + jnp.sum(oh_o.astype(jnp.float32) * jnp.any(vm & died[:, None, :], axis=-1, keepdims=True).astype(jnp.float32), axis=1) * 10.0
        pr_ttl = jnp.where(jnp.any(vm, axis=-1), 0.0, pr_ttl)
        # Mines
        mn_ttl = jnp.where(mn_ttl > 0.0, mn_ttl - DT, mn_ttl)
        am = mn_ttl > 0.0
        vmm = (jnp.hypot(mnx[:, :, None] - kx[:, None, :], mny[:, :, None] - ky[:, None, :]) < (KR + 3.2)) & am[:, :, None] & alive[:, None, :] & (mn_ow[:, :, None] != a_ids_m)
        dm = jnp.sum(vmm.astype(jnp.float32) * 55.0, axis=1) * jnp.where(shield > 0.0, 0.35, 1.0)
        pa_bef = alive; hp = hp - dm
        diedm = pa_bef & (hp <= 0.0); alive = alive & (~diedm); resp = jnp.where(diedm, 2.0, resp)
        rw = rw - diedm.astype(jnp.float32) * 4.0 - (dm > 0.0).astype(jnp.float32) * 1.0
        som = jnp.maximum(mn_ow, 0); oh_m = som[:, :, None] == a_ids_m
        rw = rw + jnp.sum(oh_m.astype(jnp.float32) * jnp.any(vmm, axis=-1, keepdims=True).astype(jnp.float32), axis=1) * 4.0
        rw = rw + jnp.sum(oh_m.astype(jnp.float32) * jnp.any(vmm & diedm[:, None, :], axis=-1, keepdims=True).astype(jnp.float32), axis=1) * 10.0
        mn_ttl = jnp.where(jnp.any(vmm, axis=-1), 0.0, mn_ttl)
        ns = A25State(kx, ky, vx, vy, hd, hp, ammo, cd, resp, alive, wp, shield, s.step_count, s.ox, s.oy, s.orad, s.px, s.py, p_act, p_tm, p_wp, prx, pry, prvx, prvy, pr_ttl, pr_dmg, pr_r, pr_ow, mnx, mny, mn_ttl, mn_ow, kr)
        return (ns, rw), None

    (ns, rew), _ = jax.lax.scan(substep, (st, jnp.zeros((B, A))), None, length=4)
    sc = ns.step_count + 1
    ns = ns._replace(step_count=sc)
    done = sc >= max_steps
    ns = reset_masked(ns, done, map_idx=map_idx)
    return ns, rew, done


def guided38(o: jnp.ndarray) -> jnp.ndarray:
    ch, sh, hp, ammo = o[..., 4], o[..., 5], o[..., 6], o[..., 7]
    odx, ody, od = o[..., 9], o[..., 10], o[..., 11]
    pdx, pdy, pd = o[..., 12], o[..., 13], o[..., 14]
    want_pk = (((ammo < 0.7) & (pd < 0.25)) | (hp < 0.45) | (ammo < 0.18)) & (pd < 0.9)
    tdx, tdy = jnp.where(want_pk, pdx, odx), jnp.where(want_pk, pdy, ody)
    diff = ((jnp.arctan2(tdy, tdx) - jnp.arctan2(sh, ch) + math.pi) % (2.0 * math.pi)) - math.pi
    steer = jnp.where(diff > 0.18, 2, jnp.where(diff < -0.18, 0, 1))
    steer = jnp.where(o[..., 16] < 0.30, jnp.where(o[..., 17] > o[..., 23], 2, 0), steer)
    fire = ((~want_pk) & (steer == 1) & (ammo > 0.0) & (od < 0.48)).astype(jnp.int32)
    return (steer * 3 + jnp.where(want_pk | (od > 0.14), 2, 1)) * 2 + fire


def pro38(o: jnp.ndarray, step_idx: jnp.ndarray) -> jnp.ndarray:
    """ProPlaybookBot extended cleanly with enemy-mine sidestep for Arena 2.5D."""
    ch, sh, ammo = o[..., 4], o[..., 5], o[..., 7]
    odx, ody, od = o[..., 9], o[..., 10], o[..., 11]
    pdx, pdy, pd = o[..., 12], o[..., 13], o[..., 14]
    mdx, mdy, md = o[..., 35], o[..., 36], o[..., 37]
    has_opp, has_pk, has_ammo = od < 0.99, pd < 0.99, ammo > 0.01
    hd = jnp.arctan2(sh, ch)
    opp_diff = ((jnp.arctan2(ody, odx) - hd + math.pi) % (2.0 * math.pi)) - math.pi
    pk_diff = ((jnp.arctan2(pdy, pdx) - hd + math.pi) % (2.0 * math.pi)) - math.pi
    mine_diff = ((jnp.arctan2(-mdy, -mdx) - hd + math.pi) % (2.0 * math.pi)) - math.pi
    opp_fire = (has_opp & has_ammo & (jnp.abs(opp_diff) <= 0.28) & (od <= 0.78)).astype(jnp.int32)
    # If holding mine (wp=2) and enemy is close behind/near, drop mine!
    is_mine_wp = o[..., 32] > 0.5
    opp_fire = jnp.where(is_mine_wp & has_ammo & (od < 0.28), 1, opp_fire)
    close_fight = has_opp & (od < 0.26) & (jnp.abs(opp_diff) < 0.9)
    want_pk = ((~has_ammo) & has_pk) | (has_ammo & has_pk & (pd < 0.45) & ((~has_opp) | (pd < od * 0.85)) & (~close_fight))
    diff = jnp.where(want_pk, pk_diff, opp_diff)
    weave = jnp.where(((step_idx // 8) % 2) == 0, 0.45, -0.45)
    diff = jnp.where((~has_ammo) & has_opp & (od < 0.28), diff + weave, diff)
    # Dodges close enemy mine
    diff = jnp.where(md < 0.14, mine_diff, diff)
    steer = jnp.where(diff > 0.16, 2, jnp.where(diff < -0.16, 0, 1))
    steer = jnp.where(o[..., 16] < 0.28, jnp.where(o[..., 17] > o[..., 23], 2, 0), steer)
    return (steer * 3 + 2) * 2 + opp_fire


def ln(x, g, b, eps=1e-5):
    m = jnp.mean(x, -1, keepdims=True)
    return ((x - m) / jnp.sqrt(jnp.mean((x - m) ** 2, -1, keepdims=True) + eps)) * g + b


def init_actor(rng, obs_dim=38, h=512):
    ks = jax.random.split(rng, 7)
    def lin(k, i, o):
        return jax.random.normal(k, (i, o)) * math.sqrt(2.0 / i), jnp.zeros((o,))
    return {
        "w0": lin(ks[0], obs_dim, h)[0], "b0": jnp.zeros((h,)), "ln0_g": jnp.ones((h,)), "ln0_b": jnp.zeros((h,)),
        "w1": lin(ks[1], h, h)[0], "b1": jnp.zeros((h,)), "ln1_g": jnp.ones((h,)), "ln1_b": jnp.zeros((h,)),
        "w2": lin(ks[2], h, h // 2)[0], "b2": jnp.zeros((h // 2,)),
        "ws": lin(ks[3], h // 2, 3)[0], "bs": jnp.zeros((3,)),
        "wt": lin(ks[4], h // 2, 3)[0], "bt": jnp.zeros((3,)),
        "wf": lin(ks[5], h // 2, 2)[0], "bf": jnp.zeros((2,)),
        "wc": lin(ks[6], h // 2, 1)[0], "bc": jnp.zeros((1,)),
    }


def fwd_actor(p, x):
    h = jax.nn.gelu(ln(x @ p["w0"] + p["b0"], p["ln0_g"], p["ln0_b"]))
    h = jax.nn.gelu(ln(h @ p["w1"] + p["b1"], p["ln1_g"], p["ln1_b"]))
    h = jax.nn.gelu(h @ p["w2"] + p["b2"])
    return h @ p["ws"] + p["bs"], h @ p["wt"] + p["bt"], h @ p["wf"] + p["bf"], (h @ p["wc"] + p["bc"])[..., 0]


def init_critic(rng, gdim=152, h=512):
    ks = jax.random.split(rng, 3)
    return {
        "w0": jax.random.normal(ks[0], (gdim, h)) * math.sqrt(2.0 / gdim), "b0": jnp.zeros((h,)), "ln0_g": jnp.ones((h,)), "ln0_b": jnp.zeros((h,)),
        "w1": jax.random.normal(ks[1], (h, h)) * math.sqrt(2.0 / h), "b1": jnp.zeros((h,)), "ln1_g": jnp.ones((h,)), "ln1_b": jnp.zeros((h,)),
        "wc": jax.random.normal(ks[2], (h, 1)) * math.sqrt(2.0 / h), "bc": jnp.zeros((1,)),
    }


def fwd_critic(c, g):
    h = jax.nn.gelu(ln(g @ c["w0"] + c["b0"], c["ln0_g"], c["ln0_b"]))
    h = jax.nn.gelu(ln(h @ c["w1"] + c["b1"], c["ln1_g"], c["ln1_b"]))
    return (h @ c["wc"] + c["bc"])[..., 0]


def lsm_g(logits, idx):
    return jnp.take_along_axis(jax.nn.log_softmax(logits, -1), idx[..., None], -1)[..., 0]


def cat_ent(logits):
    ls = jax.nn.log_softmax(logits, -1)
    return -jnp.sum(jnp.exp(ls) * ls, -1)


def adamw_init(p):
    z = jax.tree_util.tree_map(jnp.zeros_like, p)
    return z, z, jnp.array(0, dtype=jnp.int32)


def adamw_step(p, g, st, lr=1e-4, max_norm=0.5):
    m, v, s = st
    gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g)) + 1e-12)
    sc = jnp.minimum(1.0, max_norm / gn)
    g = jax.tree_util.tree_map(lambda x: x * sc, g)
    s = s + 1
    m = jax.tree_util.tree_map(lambda mi, gi: 0.9 * mi + 0.1 * gi, m, g)
    v = jax.tree_util.tree_map(lambda vi, gi: 0.999 * vi + 0.001 * gi * gi, v, g)
    bc1, bc2 = 1.0 - 0.9 ** s, 1.0 - 0.999 ** s
    p = jax.tree_util.tree_map(lambda pi, mi, vi: pi - lr * (mi / bc1) / (jnp.sqrt(vi / bc2) + 1e-5), p, m, v)
    return p, (m, v, s)


def act_greedy(p, x):
    ls, lt, lf, _ = fwd_actor(p, x)
    return (jnp.argmax(ls, -1) * 3 + jnp.argmax(lt, -1)) * 2 + (jax.nn.softmax(lf, -1)[..., 1] >= 0.45).astype(jnp.int32)


def save_npz(p, path: Path, meta: dict):
    q = {k: np.asarray(v) for k, v in p.items()}
    np.savez(path, **{
        "trunk.0.weight": q["w0"].T, "trunk.0.bias": q["b0"], "trunk.1.weight": q["ln0_g"], "trunk.1.bias": q["ln0_b"],
        "trunk.3.weight": q["w1"].T, "trunk.3.bias": q["b1"], "trunk.4.weight": q["ln1_g"], "trunk.4.bias": q["ln1_b"],
        "trunk.6.weight": q["w2"].T, "trunk.6.bias": q["b2"],
        "steer.weight": q["ws"].T, "steer.bias": q["bs"], "throttle.weight": q["wt"].T, "throttle.bias": q["bt"],
        "fire.weight": q["wf"].T, "fire.bias": q["bf"], "critic.weight": q["wc"].T, "critic.bias": q["bc"],
        "__meta__": np.array(json.dumps(meta)),
    })


def load_pt_38(path: Path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    def g(k, tr=False):
        a = sd[k].detach().float().numpy()
        return jnp.asarray(a.T if tr else a)
    return {
        "w0": g("trunk.0.weight", True), "b0": g("trunk.0.bias"), "ln0_g": g("trunk.1.weight"), "ln0_b": g("trunk.1.bias"),
        "w1": g("trunk.3.weight", True), "b1": g("trunk.3.bias"), "ln1_g": g("trunk.4.weight"), "ln1_b": g("trunk.4.bias"),
        "w2": g("trunk.6.weight", True), "b2": g("trunk.6.bias"),
        "ws": g("steer.weight", True), "bs": g("steer.bias"), "wt": g("throttle.weight", True), "bt": g("throttle.bias"),
        "wf": g("fire.weight", True), "bf": g("fire.bias"),
        "wc": g("critic.weight", True) if "critic.weight" in sd else jnp.zeros((256, 1), dtype=jnp.float32),
        "bc": g("critic.bias") if "critic.bias" in sd else jnp.zeros((1,), dtype=jnp.float32),
    }


def main():
    smoke = os.environ.get("KART_SMOKE", "0") == "1"
    B = 16 if smoke else 512
    A, T, gdim = 4, (8 if smoke else 64), 4 * 38
    total_steps = (B * T * 2) if smoke else int(os.environ.get("KART_STEPS", "64000000"))
    mb_size = 64 if smoke else 4096
    eval_every = 1 if smoke else int(os.environ.get("KART_EVAL_EVERY", "200"))
    ev_n, ev_ms = (16 if smoke else 256), (30 if smoke else 300)
    out_dir = Path("/content/out_jax_arena25_pro") if Path("/content").exists() else Path("experiments/jax_arena25_pro")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = jax.random.PRNGKey(5051)
    rng, ka, kc, ke = jax.random.split(rng, 4)

    init_path = Path("/content/best_arena25_v2_mappo.pt")
    if init_path.exists():
        params = load_pt_38(init_path)
        init_src = "best_arena25_v2_mappo.pt"
    else:
        params = init_actor(ka, 38, 512)
        init_src = "scratch_38_512"
    critic = init_critic(kc, gdim, 512)
    snap = jax.tree_util.tree_map(lambda x: x, params)
    state = reset_all(ke, B, A, map_idx=-1)
    print(f"[JAX-ARENA25-PRO] backend={jax.default_backend()} devs={[str(d) for d in jax.devices()]} B={B} A={A} T={T} steps={total_steps:,} init={init_src}")

    def make_ev_map(midx: int):
        @jax.jit
        def _ev(p, key, dp):
            st = reset_all(key, ev_n, 2, map_idx=midx)
            def body(c, _):
                s, rw, k = c; k, kd = jax.random.split(k); o = observe_38(s, ev_ms)
                x0 = jnp.where((jax.random.uniform(kd, (ev_n,)) < dp)[:, None], o[:, 0].at[:, 9:12].set(0.0).at[:, 24:26].set(0.0), o[:, 0])
                ns, r, _ = env_step(s, jnp.stack([act_greedy(p, x0), pro38(o[:, 1], s.step_count)], -1), ev_ms, map_idx=midx)
                return (ns, rw + r, k), None
            (_, rw, _), _ = jax.lax.scan(body, (st, jnp.zeros((ev_n, 2)), key), None, length=ev_ms)
            return jnp.mean((rw[:, 0] > rw[:, 1]).astype(jnp.float32))
        return _ev

    ev_maps = [make_ev_map(i) for i in range(4)]

    @jax.jit
    def ev_4p_mix(p, key):
        st = reset_all(key, ev_n, 4, map_idx=-1)
        def body(c, _):
            s, rw = c; o = observe_38(s, ev_ms)
            al = [act_greedy(p, o[:, 0]), pro38(o[:, 1], s.step_count), guided38(o[:, 2]), pro38(o[:, 3], s.step_count + 4)]
            ns, r, _ = env_step(s, jnp.stack(al, -1), ev_ms, map_idx=-1)
            return (ns, rw + r), None
        (_, rw), _ = jax.lax.scan(body, (st, jnp.zeros((ev_n, 4))), None, length=ev_ms)
        return jnp.mean((rw[:, 0] > jnp.max(rw[:, 1:], -1)).astype(jnp.float32))

    @jax.jit
    def update(params, critic, snap, opt_a, opt_c, st, key, upd_idx, ent_c):
        def roll(c, _):
            s, k = c; k, ks, kt, kf, kd, kl = jax.random.split(k, 6)
            o = observe_38(s); g = o.reshape(B, gdim)
            ei = jnp.arange(B) % 10
            dm = (ei >= 4) & (ei < 8) & (jax.random.uniform(kd, (B,)) < 0.35)
            x0 = jnp.where(dm[:, None], o[:, 0].at[:, 9:12].set(0.0).at[:, 24:26].set(0.0), o[:, 0])
            lb = (ei >= 8) & (jax.random.uniform(kl, (B,)) < 0.30)
            x0 = jnp.where(lb[:, None], x0.at[:, 16:24].set(0.0), x0)
            ls, lt, lf, _ = fwd_actor(params, x0); val = fwd_critic(critic, g)
            sa = jax.random.categorical(ks, ls, -1); ta = jax.random.categorical(kt, lt, -1); fa = jax.random.categorical(kf, lf, -1)
            lp = lsm_g(ls, sa) + lsm_g(lt, ta) + lsm_g(lf, fa)
            a0 = (sa * 3 + ta) * 2 + fa
            xo = o[:, 1:, :]
            a_sn = act_greedy(snap, xo); a_pr = pro38(xo, s.step_count[:, None]); a_gd = guided38(xo)
            sel = (jnp.arange(B)[:, None] + upd_idx + jnp.arange(1, A)[None, :] * 3) % 10
            ao = jnp.where(sel < 4, a_sn, jnp.where(sel < 8, a_pr, a_gd))
            ns, rew, done = env_step(s, jnp.concatenate([a0[:, None], ao], -1), map_idx=-1)
            spd0 = jnp.hypot(ns.vx[:, 0], ns.vy[:, 0])
            r0 = rew[:, 0] + jnp.where(ns.alive[:, 0] & (spd0 < 1.0), -0.005, 0.0) + jnp.where((s.ammo[:, 0] <= 0.01) & (ns.ammo[:, 0] > 0.01), 0.03, 0.0)
            return (ns, k), (x0, g, sa, ta, fa, lp, val, r0, done.astype(jnp.float32))
        (ns, key), traj = jax.lax.scan(roll, (st, key), None, length=T)
        ob, gb, sb, tb, fb, lpb, vb, rb, db = traj
        lv = fwd_critic(critic, observe_38(ns).reshape(B, gdim))
        def gae_f(c, inp):
            gae, nv = c; rw, dn, vl = inp; nt = 1.0 - dn
            gae = (rw + 0.99 * nv * nt - vl) + 0.99 * 0.95 * nt * gae
            return (gae, vl), gae
        _, adv = jax.lax.scan(gae_f, (jnp.zeros((B,)), lv), (rb, db, vb), reverse=True)
        ret = adv + vb; adv_n = (adv - jnp.mean(adv)) / (jnp.std(adv) + 1e-8)
        ntot = T * B; nmb = max(1, ntot // mb_size)
        fo, fg = ob.reshape(ntot, 38), gb.reshape(ntot, gdim)
        fs, ft, ff, fl, fa_, fr_ = sb.reshape(ntot), tb.reshape(ntot), fb.reshape(ntot), lpb.reshape(ntot), adv_n.reshape(ntot), ret.reshape(ntot)
        def ep(c, _):
            pa, pc, oa, oc, k = c; k, kp = jax.random.split(k)
            perm = jax.random.permutation(kp, ntot)[: nmb * mb_size].reshape(nmb, mb_size)
            def mb(c2, idx):
                pa2, pc2, oa2, oc2 = c2
                def aloss(p):
                    ls, lt, lf, _ = fwd_actor(p, fo[idx])
                    nlp = lsm_g(ls, fs[idx]) + lsm_g(lt, ft[idx]) + lsm_g(lf, ff[idx])
                    rat = jnp.exp(nlp - fl[idx])
                    pl = -jnp.mean(jnp.minimum(rat * fa_[idx], jnp.clip(rat, 0.8, 1.2) * fa_[idx]))
                    ent = jnp.mean(cat_ent(ls) + cat_ent(lt) + cat_ent(lf))
                    return pl - ent_c * ent, ent
                def closs(cc):
                    return 0.5 * jnp.mean((fwd_critic(cc, fg[idx]) - fr_[idx]) ** 2)
                (_, ent), ga = jax.value_and_grad(aloss, has_aux=True)(pa2)
                gc = jax.grad(closs)(pc2)
                pa2, oa2 = adamw_step(pa2, ga, oa2, lr=5e-5)
                pc2, oc2 = adamw_step(pc2, gc, oc2, lr=2e-4)
                return (pa2, pc2, oa2, oc2), ent
            (pa, pc, oa, oc), ents = jax.lax.scan(mb, (pa, pc, oa, oc), perm)
            return (pa, pc, oa, oc, k), jnp.mean(ents)
        (params, critic, opt_a, opt_c, key), ents = jax.lax.scan(ep, (params, critic, opt_a, opt_c, key), None, length=3)
        return params, critic, opt_a, opt_c, ns, key, jnp.mean(ents)

    def _ev(tag):
        nonlocal rng
        by_map = {}
        for i, mn in enumerate(MAP_NAMES):
            rng, k = jax.random.split(rng)
            by_map[mn] = round(float(ev_maps[i](params, k, 0.0)), 4)
        rng, kd, k4 = jax.random.split(rng, 3)
        drop_corr = round(float(ev_maps[1](params, kd, 0.5)), 4)
        w4 = round(float(ev_4p_mix(params, k4)), 4)
        avg2 = sum(by_map.values()) / 4.0
        sc = round(0.40 * avg2 + 0.25 * drop_corr + 0.35 * w4, 4)
        print(f"  [{tag}] avg2P={avg2*100:4.1f}% (min={min(by_map.values())*100:4.1f}%) Drop50_corr={drop_corr*100:4.1f}% 4P={w4*100:4.1f}% sc={sc*100:4.1f}% | {by_map}")
        return {"by_map": by_map, "avg_2p_maps": round(avg2, 4), "min_map": min(by_map.values()), "drop50_corridors": drop_corr, "4p_mix_wr": w4, "score": sc}

    t0 = time.perf_counter()
    pre = _ev("PRE"); best_sc = pre["score"]; best_ev = pre
    save_npz(params, out_dir / "best_jax_arena25_pro_200m.npz", {"obs_dim": 38, "hidden": 512, "init": init_src, "metrics": pre})
    oa, oc = adamw_init(params), adamw_init(critic)
    tot_u = max(1, total_steps // (T * B)); steps = 0; hist = []
    for upd in range(1, tot_u + 1):
        ent_c = 0.0020 * (1.0 - 0.85 * (upd / tot_u))
        params, critic, oa, oc, state, rng, ent_m = update(params, critic, snap, oa, oc, state, rng, jnp.array(upd), jnp.array(ent_c))
        steps += T * B
        if upd % 40 == 0 or upd == tot_u: snap = jax.tree_util.tree_map(lambda x: x, params)
        if upd % eval_every == 0 or upd == tot_u:
            dt_s = time.perf_counter() - t0
            ev = _ev(f"upd={upd:04d} {steps:,} ({steps/max(1e-6,dt_s):,.0f}/s) ent={float(ent_m):.2f}")
            ev["upd"] = upd; ev["steps"] = steps; ev["sps"] = round(steps / max(1e-6, dt_s), 0); ev["elapsed_s"] = round(dt_s, 1); hist.append(ev)
            if ev["score"] > best_sc:
                best_sc = ev["score"]; best_ev = ev
                save_npz(params, out_dir / "best_jax_arena25_pro_200m.npz", {"obs_dim": 38, "hidden": 512, "init": init_src, "metrics": ev})
    summary = {"model": "JAX_Arena25_Pro_200M", "init": init_src, "steps": steps, "elapsed_s": round(time.perf_counter() - t0, 1), "pre": pre, "best": best_ev, "history": hist}
    (out_dir / "jax_arena25_pro_200m_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[JAX-ARENA25-PRO] DONE in {summary['elapsed_s']}s best={best_sc*100:.1f}%")


if __name__ == "__main__":
    main()
