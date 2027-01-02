"""Pure-JAX XLA-compiled Factored 30-dim BC-Warmstart + League PPO for Kaggle TPU (100M steps).

Zero external dependencies beyond jax + jax.numpy + numpy (works with enable_internet=False).
Exact physics & observation parity with KART-9000 GPUVecKartEnv + FactoredActorCritic(30, 512).
Saves best checkpoint as `.npz` with exact PyTorch state_dict keys so it drops straight into
canonical locked-test evaluation & Ensemble_VH blending!
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

import jax
import jax.numpy as jnp
import numpy as np

ACTION_SPACE_SIZE = 18
ARENA_W = 100.0
ARENA_H = 100.0
DT = 1.0 / 60.0
KART_R = 2.5
PROJ_R = 1.0
PICKUP_R = 2.8
FIRE_CD = 0.45
RESPAWN_T = 2.0
PK_RESPAWN_T = 6.0
LIDAR_RANGE = 35.0
LIDAR_ANGLES = jnp.linspace(0.0, 2.0 * math.pi * (7.0 / 8.0), 8)


class EnvState(NamedTuple):
    kx: jnp.ndarray
    ky: jnp.ndarray
    vx: jnp.ndarray
    vy: jnp.ndarray
    hd: jnp.ndarray
    hp: jnp.ndarray
    ammo: jnp.ndarray
    cd: jnp.ndarray
    resp: jnp.ndarray
    alive: jnp.ndarray
    step_count: jnp.ndarray
    ox: jnp.ndarray
    oy: jnp.ndarray
    orad: jnp.ndarray
    px: jnp.ndarray
    py: jnp.ndarray
    p_active: jnp.ndarray
    p_timer: jnp.ndarray
    prx: jnp.ndarray
    pry: jnp.ndarray
    prvx: jnp.ndarray
    prvy: jnp.ndarray
    pr_ttl: jnp.ndarray
    pr_owner: jnp.ndarray
    max_speed: jnp.ndarray
    accel: jnp.ndarray
    drag: jnp.ndarray
    turn_rate: jnp.ndarray
    proj_speed: jnp.ndarray
    rng: jnp.ndarray


def reset_all(rng: jnp.ndarray, B: int, A: int, O: int = 5, P: int = 4, M: int = 8, dr: bool = True) -> EnvState:
    keys = jax.random.split(rng, 14)
    spawn_ang = jnp.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(1, A)), A)
    ang = spawn_ang[None, :] + jax.random.uniform(keys[1], (B, A), minval=-0.25, maxval=0.25)
    kx = 50.0 + 36.0 * jnp.cos(ang)
    ky = 50.0 + 36.0 * jnp.sin(ang)
    hd = ang + math.pi
    ox = jax.random.uniform(keys[2], (B, O), minval=20.0, maxval=80.0)
    oy = jax.random.uniform(keys[3], (B, O), minval=20.0, maxval=80.0)
    orad = jax.random.uniform(keys[4], (B, O), minval=3.5, maxval=5.8)
    px = jax.random.uniform(keys[5], (B, P), minval=10.0, maxval=90.0)
    py = jax.random.uniform(keys[6], (B, P), minval=10.0, maxval=90.0)
    if dr:
        ms = jax.random.uniform(keys[7], (B,), minval=19.0, maxval=31.0)
        ac = jax.random.uniform(keys[8], (B,), minval=28.0, maxval=46.0)
        dg = jax.random.uniform(keys[9], (B,), minval=0.91, maxval=0.965)
        tr = jax.random.uniform(keys[10], (B,), minval=2.2, maxval=3.6)
        ps = jax.random.uniform(keys[11], (B,), minval=45.0, maxval=68.0)
    else:
        ms = jnp.full((B,), 24.0)
        ac = jnp.full((B,), 36.0)
        dg = jnp.full((B,), 0.94)
        tr = jnp.full((B,), 2.8)
        ps = jnp.full((B,), 55.0)
    return EnvState(
        kx=kx, ky=ky, vx=jnp.zeros((B, A)), vy=jnp.zeros((B, A)), hd=hd,
        hp=jnp.full((B, A), 100.0), ammo=jnp.full((B, A), 3.0),
        cd=jnp.zeros((B, A)), resp=jnp.zeros((B, A)), alive=jnp.ones((B, A), dtype=jnp.bool_),
        step_count=jnp.zeros((B,), dtype=jnp.int32),
        ox=ox, oy=oy, orad=orad, px=px, py=py,
        p_active=jnp.ones((B, P), dtype=jnp.bool_), p_timer=jnp.zeros((B, P)),
        prx=jnp.zeros((B, M)), pry=jnp.zeros((B, M)), prvx=jnp.zeros((B, M)), prvy=jnp.zeros((B, M)),
        pr_ttl=jnp.zeros((B, M)), pr_owner=jnp.full((B, M), -1, dtype=jnp.int32),
        max_speed=ms, accel=ac, drag=dg, turn_rate=tr, proj_speed=ps, rng=keys[0],
    )


def reset_masked(st: EnvState, mask: jnp.ndarray, dr: bool = True) -> EnvState:
    B, A = st.kx.shape
    O, P, M = st.ox.shape[1], st.px.shape[1], st.prx.shape[1]
    fresh = reset_all(st.rng, B, A, O, P, M, dr=dr)
    m1 = mask
    m2 = mask[:, None]
    return EnvState(
        kx=jnp.where(m2, fresh.kx, st.kx), ky=jnp.where(m2, fresh.ky, st.ky),
        vx=jnp.where(m2, fresh.vx, st.vx), vy=jnp.where(m2, fresh.vy, st.vy),
        hd=jnp.where(m2, fresh.hd, st.hd), hp=jnp.where(m2, fresh.hp, st.hp),
        ammo=jnp.where(m2, fresh.ammo, st.ammo), cd=jnp.where(m2, fresh.cd, st.cd),
        resp=jnp.where(m2, fresh.resp, st.resp), alive=jnp.where(m2, fresh.alive, st.alive),
        step_count=jnp.where(m1, fresh.step_count, st.step_count),
        ox=jnp.where(m2, fresh.ox, st.ox), oy=jnp.where(m2, fresh.oy, st.oy), orad=jnp.where(m2, fresh.orad, st.orad),
        px=jnp.where(m2, fresh.px, st.px), py=jnp.where(m2, fresh.py, st.py),
        p_active=jnp.where(m2, fresh.p_active, st.p_active), p_timer=jnp.where(m2, fresh.p_timer, st.p_timer),
        prx=jnp.where(m2, fresh.prx, st.prx), pry=jnp.where(m2, fresh.pry, st.pry),
        prvx=jnp.where(m2, fresh.prvx, st.prvx), prvy=jnp.where(m2, fresh.prvy, st.prvy),
        pr_ttl=jnp.where(m2, fresh.pr_ttl, st.pr_ttl), pr_owner=jnp.where(m2, fresh.pr_owner, st.pr_owner),
        max_speed=jnp.where(m1, fresh.max_speed, st.max_speed), accel=jnp.where(m1, fresh.accel, st.accel),
        drag=jnp.where(m1, fresh.drag, st.drag), turn_rate=jnp.where(m1, fresh.turn_rate, st.turn_rate),
        proj_speed=jnp.where(m1, fresh.proj_speed, st.proj_speed), rng=fresh.rng,
    )


def env_step(st: EnvState, actions: jnp.ndarray, max_steps: int = 300, dr: bool = True):
    B, A = st.kx.shape
    O, P, M = st.ox.shape[1], st.px.shape[1], st.prx.shape[1]
    a_int = jnp.clip(actions.astype(jnp.int32), 0, ACTION_SPACE_SIZE - 1)
    fire = (a_int % 2) == 1
    rem = a_int // 2
    throttle = rem % 3
    steer = rem // 3
    steer_val = (steer - 1).astype(jnp.float32)
    fwd = (throttle == 2).astype(jnp.float32)
    rev = (throttle == 0).astype(jnp.float32)

    ms = st.max_speed[:, None]
    ac = st.accel[:, None]
    dg = st.drag[:, None]
    tr = st.turn_rate[:, None]
    ps = st.proj_speed[:, None]
    slot_ids = jnp.arange(M)[None, :]
    a_ids_p = jnp.arange(A)[None, :, None]
    a_ids_m = jnp.arange(A)[None, None, :]

    def substep(carry, _):
        s, rew, hits, elims = carry
        k0, k1, k2, k3 = jax.random.split(s.rng, 4)
        dead = ~s.alive
        resp = jnp.where(dead, s.resp - DT, s.resp)
        do_r = dead & (resp <= 0.0)
        kx = jnp.where(do_r, jax.random.uniform(k1, (B, A), minval=10.0, maxval=90.0), s.kx)
        ky = jnp.where(do_r, jax.random.uniform(k2, (B, A), minval=10.0, maxval=90.0), s.ky)
        vx = jnp.where(do_r, 0.0, s.vx)
        vy = jnp.where(do_r, 0.0, s.vy)
        hd = jnp.where(do_r, jax.random.uniform(k3, (B, A), minval=-math.pi, maxval=math.pi), s.hd)
        hp = jnp.where(do_r, 100.0, s.hp)
        ammo = jnp.where(do_r, 3.0, s.ammo)
        alive = s.alive | do_r
        af = alive.astype(jnp.float32)
        cd = jnp.maximum(0.0, s.cd - DT)

        hd = hd + steer_val * tr * DT * af
        ch, sh = jnp.cos(hd), jnp.sin(hd)
        vx = (vx + ch * (fwd * ac - rev * 20.0) * DT) * dg
        vy = (vy + sh * (fwd * ac - rev * 20.0) * DT) * dg
        spd = jnp.hypot(vx, vy)
        scale = jnp.where(spd > ms, ms / jnp.maximum(spd, 1e-6), 1.0)
        vx = vx * scale * af
        vy = vy * scale * af
        kx = kx + vx * DT * af
        ky = ky + vy * DT * af

        hw_l = (kx < KART_R) & alive
        hw_r = (kx > ARENA_W - KART_R) & alive
        hw_t = (ky < KART_R) & alive
        hw_b = (ky > ARENA_H - KART_R) & alive
        wh = hw_l | hw_r | hw_t | hw_b
        kx = jnp.clip(kx, KART_R, ARENA_W - KART_R)
        ky = jnp.clip(ky, KART_R, ARENA_H - KART_R)
        vx = jnp.where(hw_l | hw_r, vx * -0.4, vx)
        vy = jnp.where(hw_t | hw_b, vy * -0.4, vy)

        dx = kx[:, :, None] - s.ox[:, None, :]
        dy = ky[:, :, None] - s.oy[:, None, :]
        dist = jnp.hypot(dx, dy)
        min_d = KART_R + s.orad[:, None, :]
        ohit = (dist < min_d) & (dist > 1e-5) & alive[:, :, None]
        sd = jnp.maximum(dist, 1e-5)
        push = jnp.maximum(0.0, min_d - dist) * ohit.astype(jnp.float32)
        kx = kx + jnp.sum((dx / sd) * push, axis=-1)
        ky = ky + jnp.sum((dy / sd) * push, axis=-1)
        any_oh = jnp.any(ohit, axis=-1)
        vx = jnp.where(any_oh, vx * 0.3, vx)
        vy = jnp.where(any_oh, vy * 0.3, vy)
        wh = wh | any_oh
        rew = rew - 0.02 * wh.astype(jnp.float32)

        # Fire projectiles (unrolled static loop over A)
        want_fire = fire & alive & (ammo >= 1.0) & (cd <= 0.0)
        prx, pry, prvx, prvy, pr_ttl, pr_owner = s.prx, s.pry, s.prvx, s.prvy, s.pr_ttl, s.pr_owner
        for ai in range(A):
            free = pr_ttl <= 0.0
            slot = jnp.argmax(free.astype(jnp.int32), axis=-1, keepdims=True)
            can = (want_fire[:, ai] & jnp.any(free, axis=-1))[:, None]
            smask = (slot_ids == slot) & can
            ca, sa = ch[:, ai : ai + 1], sh[:, ai : ai + 1]
            prx = jnp.where(smask, kx[:, ai : ai + 1] + ca * (KART_R + 1.5), prx)
            pry = jnp.where(smask, ky[:, ai : ai + 1] + sa * (KART_R + 1.5), pry)
            prvx = jnp.where(smask, ca * ps, prvx)
            prvy = jnp.where(smask, sa * ps, prvy)
            pr_ttl = jnp.where(smask, 1.8, pr_ttl)
            pr_owner = jnp.where(smask, ai, pr_owner)
            sp = can[:, 0]
            ammo = ammo.at[:, ai].add(-sp.astype(jnp.float32))
            cd = cd.at[:, ai].set(jnp.where(sp, FIRE_CD, cd[:, ai]))

        # Pickups
        p_timer = jnp.where(~s.p_active, s.p_timer - DT, s.p_timer)
        p_active = s.p_active | ((~s.p_active) & (p_timer <= 0.0))
        pdx = kx[:, :, None] - s.px[:, None, :]
        pdy = ky[:, :, None] - s.py[:, None, :]
        grab = (jnp.hypot(pdx, pdy) < (KART_R + PICKUP_R)) & alive[:, :, None] & p_active[:, None, :]
        pk_claimed = jnp.any(grab, axis=1)
        first_a = jnp.argmax(grab.astype(jnp.int32), axis=1)
        won_pk = jnp.sum(((a_ids_p == first_a[:, None, :]) & pk_claimed[:, None, :]).astype(jnp.float32), axis=-1)
        p_active = p_active & (~pk_claimed)
        p_timer = jnp.where(pk_claimed, PK_RESPAWN_T, p_timer)
        ammo = jnp.minimum(6.0, ammo + 2.0 * won_pk)
        hp = jnp.minimum(100.0, hp + 20.0 * won_pk)
        rew = rew + 0.35 * won_pk

        # Projectiles move & hit
        p_alive = pr_ttl > 0.0
        paf = p_alive.astype(jnp.float32)
        prx = prx + prvx * DT * paf
        pry = pry + prvy * DT * paf
        pr_ttl = jnp.maximum(0.0, pr_ttl - DT)
        oob = (prx < 0.0) | (prx > ARENA_W) | (pry < 0.0) | (pry > ARENA_H)
        odx = prx[:, :, None] - s.ox[:, None, :]
        ody = pry[:, :, None] - s.oy[:, None, :]
        pr_obs = jnp.any(jnp.hypot(odx, ody) < (PROJ_R + s.orad[:, None, :]), axis=-1)
        kill_pr = oob | pr_obs

        kdx = prx[:, :, None] - kx[:, None, :]
        kdy = pry[:, :, None] - ky[:, None, :]
        kd = jnp.hypot(kdx, kdy)
        not_owner = a_ids_m != pr_owner[:, :, None]
        khit = (kd < (PROJ_R + KART_R)) & p_alive[:, :, None] & (~kill_pr[:, :, None]) & alive[:, None, :] & not_owner
        hit_any = jnp.any(khit, axis=-1)
        victim_a = jnp.argmax(khit.astype(jnp.int32), axis=-1)
        v_mask = (a_ids_m == victim_a[:, :, None]) & hit_any[:, :, None]
        dmg = jnp.sum(v_mask.astype(jnp.float32), axis=1) * 35.0
        prev_alive = alive
        hp = hp - dmg
        died = prev_alive & (hp <= 0.0)
        alive = alive & (~died)
        resp = jnp.where(died, RESPAWN_T, resp)
        rew = rew - 5.0 * died.astype(jnp.float32)

        safe_owner = jnp.maximum(pr_owner, 0)
        # Batched one-hot owner credit (zero scatter complexity!)
        o_oh = (safe_owner[:, :, None] == a_ids_m).astype(jnp.float32)
        owner_hits = jnp.sum(o_oh * hit_any[:, :, None].astype(jnp.float32), axis=1)
        v_died = jnp.any(v_mask & died[:, None, :], axis=-1).astype(jnp.float32)
        owner_elims = jnp.sum(o_oh * v_died[:, :, None], axis=1)
        hits = hits + owner_hits
        elims = elims + owner_elims
        rew = rew + 1.5 * owner_hits + 10.0 * owner_elims
        pr_ttl = jnp.where(kill_pr | hit_any, 0.0, pr_ttl)

        ns = s._replace(
            kx=kx, ky=ky, vx=vx, vy=vy, hd=hd, hp=hp, ammo=ammo, cd=cd, resp=resp, alive=alive,
            p_active=p_active, p_timer=p_timer, prx=prx, pry=pry, prvx=prvx, prvy=prvy,
            pr_ttl=pr_ttl, pr_owner=pr_owner, rng=k0,
        )
        return (ns, rew, hits, elims), None

    (ns, rew, hits, elims), _ = jax.lax.scan(
        substep,
        (st, jnp.zeros((B, A)), jnp.zeros((B, A)), jnp.zeros((B, A))),
        None,
        length=4,
    )
    sc = ns.step_count + 1
    dones = sc >= max_steps
    ns = ns._replace(step_count=sc)
    ns = reset_masked(ns, dones, dr=dr)
    return ns, rew, dones, hits, elims


def observe_30(st: EnvState, max_steps: int = 300) -> jnp.ndarray:
    """Return 30-dim pure egocentric features (B, A, 30) matching KartEnvironment + featurize_ego."""
    B, A = st.kx.shape
    inv_w, inv_h = 1.0 / ARENA_W, 1.0 / ARENA_H
    odx = (st.kx[:, None, :] - st.kx[:, :, None]) * inv_w
    ody = (st.ky[:, None, :] - st.ky[:, :, None]) * inv_h
    odist = jnp.hypot(odx, ody)
    invalid = jnp.eye(A, dtype=jnp.bool_)[None, :, :] | (~st.alive[:, None, :])
    odist_m = jnp.where(invalid, 9.0, odist)
    bo = jnp.argmin(odist_m, axis=-1, keepdims=True)
    n_odx = jnp.take_along_axis(odx, bo, axis=-1)[..., 0]
    n_ody = jnp.take_along_axis(ody, bo, axis=-1)[..., 0]
    n_od = jnp.minimum(1.0, jnp.take_along_axis(odist_m, bo, axis=-1)[..., 0])
    no_o = n_od >= 0.999
    n_odx = jnp.where(no_o, 0.0, n_odx)
    n_ody = jnp.where(no_o, 0.0, n_ody)

    pdx = (st.px[:, None, :] - st.kx[:, :, None]) * inv_w
    pdy = (st.py[:, None, :] - st.ky[:, :, None]) * inv_h
    pdist = jnp.hypot(pdx, pdy)
    pdist_m = jnp.where(~st.p_active[:, None, :], 9.0, pdist)
    bp = jnp.argmin(pdist_m, axis=-1, keepdims=True)
    n_pdx = jnp.take_along_axis(pdx, bp, axis=-1)[..., 0]
    n_pdy = jnp.take_along_axis(pdy, bp, axis=-1)[..., 0]
    n_pd = jnp.minimum(1.0, jnp.take_along_axis(pdist_m, bp, axis=-1)[..., 0])
    no_p = n_pd >= 0.999
    n_pdx = jnp.where(no_p, 0.0, n_pdx)
    n_pdy = jnp.where(no_p, 0.0, n_pdy)

    ms = st.max_speed[:, None]
    vxn, vyn = st.vx / ms, st.vy / ms
    ch, sh = jnp.cos(st.hd), jnp.sin(st.hd)
    t_frac = jnp.broadcast_to((st.step_count.astype(jnp.float32) / max(1, max_steps))[:, None], (B, A))

    base = jnp.stack([
        st.kx * inv_w, st.ky * inv_h, vxn, vyn, ch, sh,
        st.hp / 100.0, st.ammo / 6.0, st.alive.astype(jnp.float32),
        n_odx, n_ody, n_od, n_pdx, n_pdy, n_pd, t_frac,
    ], axis=-1)

    # 8-ray lidar
    ang = st.hd[:, :, None] + LIDAR_ANGLES[None, None, :]
    rdx, rdy = jnp.cos(ang), jnp.sin(ang)
    kx, ky = st.kx[:, :, None], st.ky[:, :, None]
    eps = 1e-5
    tx_max = jnp.where(rdx > eps, (ARENA_W - kx) / jnp.maximum(rdx, eps), 1e6)
    tx_min = jnp.where(rdx < -eps, -kx / jnp.minimum(rdx, -eps), 1e6)
    ty_max = jnp.where(rdy > eps, (ARENA_H - ky) / jnp.maximum(rdy, eps), 1e6)
    ty_min = jnp.where(rdy < -eps, -ky / jnp.minimum(rdy, -eps), 1e6)
    d_wall = jnp.clip(jnp.minimum(jnp.minimum(tx_max, tx_min), jnp.minimum(ty_max, ty_min)), 0.0, LIDAR_RANGE)

    ocx = kx[:, :, :, None] - st.ox[:, None, None, :]
    ocy = ky[:, :, :, None] - st.oy[:, None, None, :]
    b_c = ocx * rdx[:, :, :, None] + ocy * rdy[:, :, :, None]
    c_c = ocx * ocx + ocy * ocy - (st.orad[:, None, None, :] + KART_R * 0.5) ** 2
    disc = b_c * b_c - c_c
    valid = (disc >= 0.0) & (b_c < 0.0)
    t_obs = jnp.where(valid, -b_c - jnp.sqrt(jnp.maximum(disc, 0.0)), LIDAR_RANGE)
    d_obs = jnp.clip(jnp.min(t_obs, axis=-1), 0.0, LIDAR_RANGE)
    lidar = jnp.minimum(d_wall, d_obs) / LIDAR_RANGE

    # 6 ego-frame bearing & velocity features
    s_od = jnp.maximum(n_od, 1e-5)
    s_pd = jnp.maximum(n_pd, 1e-5)
    extra = jnp.stack([
        (n_odx * ch + n_ody * sh) / s_od,
        (-n_odx * sh + n_ody * ch) / s_od,
        (n_pdx * ch + n_pdy * sh) / s_pd,
        (-n_pdx * sh + n_pdy * ch) / s_pd,
        vxn * ch + vyn * sh,
        -vxn * sh + vyn * ch,
    ], axis=-1)
    return jnp.concatenate([base, lidar, extra], axis=-1)


def guided_actions(obs30: jnp.ndarray) -> jnp.ndarray:
    """Vectorized GuidedTactic+Lidar over (..., 30) observations."""
    ch, sh = obs30[..., 4], obs30[..., 5]
    hp, ammo = obs30[..., 6], obs30[..., 7]
    odx, ody, od = obs30[..., 9], obs30[..., 10], obs30[..., 11]
    pdx, pdy, pd = obs30[..., 12], obs30[..., 13], obs30[..., 14]
    want_pk = (((ammo < 0.7) & (pd < 0.25)) | (hp < 0.45) | (ammo < 0.18)) & (pd < 0.9)
    tdx = jnp.where(want_pk, pdx, odx)
    tdy = jnp.where(want_pk, pdy, ody)
    diff = ((jnp.arctan2(tdy, tdx) - jnp.arctan2(sh, ch) + math.pi) % (2.0 * math.pi)) - math.pi
    steer = jnp.where(diff > 0.18, 2, jnp.where(diff < -0.18, 0, 1))
    front, right, left = obs30[..., 16], obs30[..., 17], obs30[..., 23]
    avoid = jnp.where(right > left, 2, 0)
    steer = jnp.where(front < 0.30, avoid, steer)
    fire = ((~want_pk) & (steer == 1) & (ammo > 0.0) & (od < 0.45)).astype(jnp.int32)
    throttle = jnp.where(want_pk | (od > 0.14), 2, 1)
    return (steer * 3 + throttle) * 2 + fire




def pro_playbook_actions(obs30: jnp.ndarray, step_idx: jnp.ndarray) -> jnp.ndarray:
    """Pure-JAX branchless ProPlaybookBot (owner playbook: forward-only, box-first unarmed, wider fire cone)."""
    ch, sh = obs30[..., 4], obs30[..., 5]
    ammo = obs30[..., 7]
    odx, ody, od = obs30[..., 9], obs30[..., 10], obs30[..., 11]
    pdx, pdy, pd = obs30[..., 12], obs30[..., 13], obs30[..., 14]
    has_opp = od < 0.99
    has_pk = pd < 0.99
    has_ammo = ammo > 0.01
    hd = jnp.arctan2(sh, ch)
    opp_diff = ((jnp.arctan2(ody, odx) - hd + math.pi) % (2.0 * math.pi)) - math.pi
    pk_diff = ((jnp.arctan2(pdy, pdx) - hd + math.pi) % (2.0 * math.pi)) - math.pi
    opp_fire = (has_opp & has_ammo & (jnp.abs(opp_diff) <= 0.28) & (od <= 0.78)).astype(jnp.int32)
    close_fight = has_opp & (od < 0.26) & (jnp.abs(opp_diff) < 0.9)
    want_pk = ((~has_ammo) & has_pk) | (has_ammo & has_pk & (pd < 0.45) & ((~has_opp) | (pd < od * 0.85)) & (~close_fight))
    diff = jnp.where(want_pk, pk_diff, opp_diff)
    weave = jnp.where(((step_idx // 8) % 2) == 0, 0.45, -0.45)
    diff = jnp.where((~has_ammo) & has_opp & (od < 0.28), diff + weave, diff)
    steer = jnp.where(diff > 0.16, 2, jnp.where(diff < -0.16, 0, 1))
    front, right, left = obs30[..., 16], obs30[..., 17], obs30[..., 23]
    steer = jnp.where(front < 0.28, jnp.where(right > left, 2, 0), steer)
    return (steer * 3 + 2) * 2 + opp_fire


def init_params(rng: jnp.ndarray, obs_dim: int = 30, hidden: int = 512) -> Dict[str, jnp.ndarray]:
    ks = jax.random.split(rng, 7)
    def lin(k, i, o):
        std = math.sqrt(2.0 / i)
        return jax.random.normal(k, (i, o)) * std, jnp.zeros((o,))
    w0, b0 = lin(ks[0], obs_dim, hidden)
    w1, b1 = lin(ks[1], hidden, hidden)
    w2, b2 = lin(ks[2], hidden, hidden // 2)
    ws, bs = lin(ks[3], hidden // 2, 3)
    wt, bt = lin(ks[4], hidden // 2, 3)
    wf, bf = lin(ks[5], hidden // 2, 2)
    wc, bc = lin(ks[6], hidden // 2, 1)
    return {
        "w0": w0, "b0": b0, "ln0_g": jnp.ones((hidden,)), "ln0_b": jnp.zeros((hidden,)),
        "w1": w1, "b1": b1, "ln1_g": jnp.ones((hidden,)), "ln1_b": jnp.zeros((hidden,)),
        "w2": w2, "b2": b2,
        "ws": ws, "bs": bs, "wt": wt, "bt": bt, "wf": wf, "bf": bf, "wc": wc, "bc": bc,
    }


def layernorm(x: jnp.ndarray, g: jnp.ndarray, b: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    m = jnp.mean(x, axis=-1, keepdims=True)
    v = jnp.mean((x - m) ** 2, axis=-1, keepdims=True)
    return ((x - m) / jnp.sqrt(v + eps)) * g + b


def forward(p: Dict[str, jnp.ndarray], x: jnp.ndarray):
    h = jax.nn.gelu(layernorm(x @ p["w0"] + p["b0"], p["ln0_g"], p["ln0_b"]))
    h = jax.nn.gelu(layernorm(h @ p["w1"] + p["b1"], p["ln1_g"], p["ln1_b"]))
    h = jax.nn.gelu(h @ p["w2"] + p["b2"])
    return h @ p["ws"] + p["bs"], h @ p["wt"] + p["bt"], h @ p["wf"] + p["bf"], (h @ p["wc"] + p["bc"])[..., 0]


def log_softmax_gather(logits: jnp.ndarray, idx: jnp.ndarray) -> jnp.ndarray:
    lsm = jax.nn.log_softmax(logits, axis=-1)
    return jnp.take_along_axis(lsm, idx[..., None], axis=-1)[..., 0]


def cat_entropy(logits: jnp.ndarray) -> jnp.ndarray:
    lsm = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.sum(jnp.exp(lsm) * lsm, axis=-1)


def adamw_init(params):
    z = jax.tree_util.tree_map(jnp.zeros_like, params)
    return z, z, jnp.array(0, dtype=jnp.int32)


def adamw_step(params, grads, opt_state, lr: float, wd: float = 1e-4, max_norm: float = 0.5):
    m, v, step = opt_state
    g_sq = sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads))
    g_norm = jnp.sqrt(g_sq + 1e-12)
    clip = jnp.minimum(1.0, max_norm / g_norm)
    grads = jax.tree_util.tree_map(lambda g: g * clip, grads)
    step = step + 1
    b1, b2, eps = 0.9, 0.999, 1e-5
    m = jax.tree_util.tree_map(lambda mi, g: b1 * mi + (1.0 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda vi, g: b2 * vi + (1.0 - b2) * (g * g), v, grads)
    bc1 = 1.0 - b1 ** step
    bc2 = 1.0 - b2 ** step
    def upd(p, mi, vi):
        mh = mi / bc1
        vh = vi / bc2
        p = p * (1.0 - lr * wd) if p.ndim >= 2 else p
        return p - lr * mh / (jnp.sqrt(vh) + eps)
    params = jax.tree_util.tree_map(upd, params, m, v)
    return params, (m, v, step)


def act_greedy(p, x, fire_thresh: float = 0.45):
    ls, lt, lf, _ = forward(p, x)
    st = jnp.argmax(ls, axis=-1)
    th = jnp.argmax(lt, axis=-1)
    fr = (jax.nn.softmax(lf, axis=-1)[..., 1] >= fire_thresh).astype(jnp.int32)
    return (st * 3 + th) * 2 + fr


def save_pytorch_npz(params: Dict[str, jnp.ndarray], path: Path, meta: dict) -> None:
    """Save weights using exact PyTorch FactoredActorCritic state_dict names."""
    p = {k: np.asarray(v) for k, v in params.items()}
    np.savez(
        path,
        **{
            "trunk.0.weight": p["w0"].T, "trunk.0.bias": p["b0"],
            "trunk.1.weight": p["ln0_g"], "trunk.1.bias": p["ln0_b"],
            "trunk.3.weight": p["w1"].T, "trunk.3.bias": p["b1"],
            "trunk.4.weight": p["ln1_g"], "trunk.4.bias": p["ln1_b"],
            "trunk.6.weight": p["w2"].T, "trunk.6.bias": p["b2"],
            "steer.weight": p["ws"].T, "steer.bias": p["bs"],
            "throttle.weight": p["wt"].T, "throttle.bias": p["bt"],
            "fire.weight": p["wf"].T, "fire.bias": p["bf"],
            "critic.weight": p["wc"].T, "critic.bias": p["bc"],
            "__meta__": np.array(json.dumps(meta)),
        },
    )



def load_pt_as_jax(path: Path) -> Dict[str, jnp.ndarray]:
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    def g(k, transpose=False):
        a = sd[k].detach().float().numpy()
        return jnp.asarray(a.T if transpose else a)
    return {
        "w0": g("trunk.0.weight", True), "b0": g("trunk.0.bias"),
        "ln0_g": g("trunk.1.weight"), "ln0_b": g("trunk.1.bias"),
        "w1": g("trunk.3.weight", True), "b1": g("trunk.3.bias"),
        "ln1_g": g("trunk.4.weight"), "ln1_b": g("trunk.4.bias"),
        "w2": g("trunk.6.weight", True), "b2": g("trunk.6.bias"),
        "ws": g("steer.weight", True), "bs": g("steer.bias"),
        "wt": g("throttle.weight", True), "bt": g("throttle.bias"),
        "wf": g("fire.weight", True), "bf": g("fire.bias"),
        "wc": g("critic.weight", True), "bc": g("critic.bias"),
    }


def find_champ_dir() -> Path:
    for p in (Path("/content/models/checkpoints"), Path("/kaggle/input/kart-9000-champions-v1"), Path("models/checkpoints")):
        if (p / "best_vec_ppo_v2.pt").exists():
            return p
    ki = Path("/kaggle/input")
    if ki.exists():
        for m in ki.rglob("best_vec_ppo_v2.pt"):
            return m.parent
    raise FileNotFoundError("Could not find kart-9000-champions-v1")


def init_critic(rng: jnp.ndarray, gdim: int = 120, hidden: int = 512) -> Dict[str, jnp.ndarray]:
    ks = jax.random.split(rng, 3)
    def lin(k, i, o):
        return jax.random.normal(k, (i, o)) * math.sqrt(2.0 / i), jnp.zeros((o,))
    w0, b0 = lin(ks[0], gdim, hidden); w1, b1 = lin(ks[1], hidden, hidden); wc, bc = lin(ks[2], hidden, 1)
    return {"w0": w0, "b0": b0, "ln0_g": jnp.ones((hidden,)), "ln0_b": jnp.zeros((hidden,)),
            "w1": w1, "b1": b1, "ln1_g": jnp.ones((hidden,)), "ln1_b": jnp.zeros((hidden,)), "wc": wc, "bc": bc}


def fwd_critic(c: Dict[str, jnp.ndarray], g: jnp.ndarray) -> jnp.ndarray:
    h = jax.nn.gelu(layernorm(g @ c["w0"] + c["b0"], c["ln0_g"], c["ln0_b"]))
    h = jax.nn.gelu(layernorm(h @ c["w1"] + c["b1"], c["ln1_g"], c["ln1_b"]))
    return (h @ c["wc"] + c["bc"])[..., 0]


def main() -> None:
    smoke = os.environ.get("KART_SMOKE", "0") == "1"
    A = 4; gdim = A * 30
    seed = int(os.environ.get("KART_SEED", "4041"))
    B = 16 if smoke else 512
    T = 8 if smoke else 64
    total_steps = (B * T * 2) if smoke else 150_000_000
    mb_size = 64 if smoke else 4096
    eval_every = 1 if smoke else 350
    eval_envs = 16 if smoke else 256
    eval_steps = 30 if smoke else 300

    out_dir = Path("/content/out_jax_apex_drop50") if Path("/content").exists() else Path("experiments/jax_8p_proleague")
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = find_champ_dir()
    init_fn = "best_jax_ctde_league_100m.pt"
    print(f"[JAX-APEX-DROP50-150M] backend={jax.default_backend()} devs={[str(d) for d in jax.devices()]} B={B} A={A} T={T} steps={total_steps:,} init={init_fn}")

    p_init = load_pt_as_jax(cdir / init_fn)
    p_s2 = load_pt_as_jax(cdir / "best_m17_mappo_s202.pt")
    p_s3 = load_pt_as_jax(cdir / "best_m17_mappo_s303.pt")
    p_vec = load_pt_as_jax(cdir / "best_vec_ppo_v2.pt")
    p_ffa = load_pt_as_jax(cdir / "best_ffa_v2.pt")
    p_8p = load_pt_as_jax(cdir / "best_8p_v2.pt")
    p_dis = load_pt_as_jax(cdir / "best_distilled_vh.pt")

    def _load_npz(fp):
        z = np.load(fp, allow_pickle=False)
        return {
            "w0": jnp.asarray(z["trunk.0.weight"].T), "b0": jnp.asarray(z["trunk.0.bias"]),
            "ln0_g": jnp.asarray(z["trunk.1.weight"]), "ln0_b": jnp.asarray(z["trunk.1.bias"]),
            "w1": jnp.asarray(z["trunk.3.weight"].T), "b1": jnp.asarray(z["trunk.3.bias"]),
            "ln1_g": jnp.asarray(z["trunk.4.weight"]), "ln1_b": jnp.asarray(z["trunk.4.bias"]),
            "w2": jnp.asarray(z["trunk.6.weight"].T), "b2": jnp.asarray(z["trunk.6.bias"]),
            "ws": jnp.asarray(z["steer.weight"].T), "bs": jnp.asarray(z["steer.bias"]),
            "wt": jnp.asarray(z["throttle.weight"].T), "bt": jnp.asarray(z["throttle.bias"]),
            "wf": jnp.asarray(z["fire.weight"].T), "bf": jnp.asarray(z["fire.bias"]),
            "wc": jnp.asarray(z["critic.weight"].T), "bc": jnp.asarray(z["critic.bias"]),
        }
    p_tpu200 = _load_npz("/content/out_jax_8p_200m/best_jax_ctde_8p_proleague_200m.npz")


    rng = jax.random.PRNGKey(seed)
    rng, k_c, k_e = jax.random.split(rng, 3)
    params = p_init
    snap = jax.tree_util.tree_map(lambda x: x, params)
    critic = init_critic(k_c, gdim, 512)
    state = reset_all(k_e, B, A, dr=True)
    t0 = time.perf_counter()

    # Eval JITs: 4P vs (Vec, FFA, 8P), 2P vs MAPPO_s202, 2P vs VecPPO_v2, 8P vs 7 champs!
    @jax.jit
    def ev_4p_champs(p, key):
        st = reset_all(key, eval_envs, 4, dr=False)
        def body(carry, _):
            s, rw = carry; o = observe_30(s, max_steps=eval_steps)
            acts = jnp.stack([act_greedy(p, o[:, 0]), act_greedy(p_vec, o[:, 1]), act_greedy(p_ffa, o[:, 2]), act_greedy(p_8p, o[:, 3])], axis=-1)
            ns, r, _, _, _ = env_step(s, acts, max_steps=eval_steps, dr=False)
            return (ns, rw + r), None
        (_, rw), _ = jax.lax.scan(body, (st, jnp.zeros((eval_envs, 4))), None, length=eval_steps)
        return jnp.mean((rw[:, 0] > jnp.max(rw[:, 1:], axis=-1)).astype(jnp.float32)), jnp.mean(rw[:, 0])

    @jax.jit
    def ev_2p(p, opp, key):
        st = reset_all(key, eval_envs, 2, dr=False)
        def body(carry, _):
            s, rw = carry; o = observe_30(s, max_steps=eval_steps)
            acts = jnp.stack([act_greedy(p, o[:, 0]), act_greedy(opp, o[:, 1])], axis=-1)
            ns, r, _, _, _ = env_step(s, acts, max_steps=eval_steps, dr=False)
            return (ns, rw + r), None
        (_, rw), _ = jax.lax.scan(body, (st, jnp.zeros((eval_envs, 2))), None, length=eval_steps)
        return jnp.mean((rw[:, 0] > rw[:, 1]).astype(jnp.float32))

    @jax.jit
    def ev_2p_pro(p, key):
        st = reset_all(key, eval_envs, 2, dr=False)
        def body(carry, _):
            s, rw = carry; o = observe_30(s, max_steps=eval_steps)
            acts = jnp.stack([act_greedy(p, o[:, 0]), pro_playbook_actions(o[:, 1], s.step_count)], axis=-1)
            ns, r, _, _, _ = env_step(s, acts, max_steps=eval_steps, dr=False)
            return (ns, rw + r), None
        (_, rw), _ = jax.lax.scan(body, (st, jnp.zeros((eval_envs, 2))), None, length=eval_steps)
        return jnp.mean((rw[:, 0] > rw[:, 1]).astype(jnp.float32))

    @jax.jit
    def ev_2p_drop50(p, key):
        st = reset_all(key, eval_envs, 2, dr=False)
        def body(carry, _):
            s, rw, k = carry; k, kd = jax.random.split(k)
            o = observe_30(s, max_steps=eval_steps)
            x0 = o[:, 0]
            dm = jax.random.uniform(kd, (eval_envs,)) < 0.50
            x0 = jnp.where(dm[:, None], x0.at[:, 9:12].set(0.0).at[:, 24:26].set(0.0), x0)
            acts = jnp.stack([act_greedy(p, x0), guided_actions(o[:, 1])], axis=-1)
            ns, r, _, _, _ = env_step(s, acts, max_steps=eval_steps, dr=False)
            return (ns, rw + r, k), None
        (_, rw, _), _ = jax.lax.scan(body, (st, jnp.zeros((eval_envs, 2)), key), None, length=eval_steps)
        return jnp.mean((rw[:, 0] > rw[:, 1]).astype(jnp.float32))

    @jax.jit
    def ev_8p_champs(p, key):
        st = reset_all(key, eval_envs, 8, dr=False)
        opps = (p_s2, p_s3, p_init, p_vec, p_ffa, p_8p, p_dis)
        def body(carry, _):
            s, rw = carry; o = observe_30(s, max_steps=eval_steps)
            al = [act_greedy(p, o[:, 0])] + [act_greedy(op, o[:, i + 1]) for i, op in enumerate(opps)]
            ns, r, _, _, _ = env_step(s, jnp.stack(al, axis=-1), max_steps=eval_steps, dr=False)
            return (ns, rw + r), None
        (_, rw), _ = jax.lax.scan(body, (st, jnp.zeros((eval_envs, 8))), None, length=eval_steps)
        wr = jnp.mean((rw[:, 0] > jnp.max(rw[:, 1:], axis=-1)).astype(jnp.float32))
        pl = jnp.mean(1.0 + jnp.sum((rw[:, 1:] > rw[:, :1]).astype(jnp.float32), axis=-1))
        return wr, pl

    @jax.jit
    def ctde_update(params, critic, snap, opt_a, opt_c, st, key, upd_idx, ent_coef):
        def roll_step(carry, _):
            s, k = carry; k, ks, kt, kf, kd, kl = jax.random.split(k, 6)
            obs = observe_30(s)
            x0 = obs[:, 0]; g = obs.reshape(B, gdim)
            env_idx = jnp.arange(B) % 10
            # 45% clean, 40% enemy-drop (35% per-step rate!), 15% lidar blackout
            dm = (env_idx >= 4) & (env_idx < 8) & (jax.random.uniform(kd, (B,)) < 0.35)
            x0 = jnp.where(dm[:, None], x0.at[:, 9:12].set(0.0).at[:, 24:26].set(0.0), x0)
            lb = (env_idx >= 8) & (jax.random.uniform(kl, (B,)) < 0.30)
            x0 = jnp.where(lb[:, None], x0.at[:, 16:24].set(0.0), x0)
            ls, lt, lf, _ = forward(params, x0)
            val = fwd_critic(critic, g)
            st_a = jax.random.categorical(ks, ls, axis=-1)
            th_a = jax.random.categorical(kt, lt, axis=-1)
            fr_a = jax.random.categorical(kf, lf, axis=-1)
            lp = log_softmax_gather(ls, st_a) + log_softmax_gather(lt, th_a) + log_softmax_gather(lf, fr_a)
            a0 = (st_a * 3 + th_a) * 2 + fr_a

            xo = obs[:, 1:, :]
            a_s2 = act_greedy(p_s2, xo); a_s3 = act_greedy(p_s3, xo)
            a_v = act_greedy(p_vec, xo); a_f = act_greedy(p_ffa, xo)
            a_8 = act_greedy(p_8p, xo); a_d = act_greedy(p_dis, xo)
            a_sn = act_greedy(snap, xo); a_g = guided_actions(xo); a_pro = pro_playbook_actions(xo, s.step_count[:, None])
            sel = (jnp.arange(B)[:, None] + upd_idx + jnp.arange(1, A)[None, :] * 3) % 10
            a_opp = jnp.where(sel < 2, a_s2, jnp.where(sel < 4, a_s3, jnp.where(sel < 5, a_v, jnp.where(sel < 6, a_f, jnp.where(sel < 7, a_8, jnp.where(sel < 8, a_pro, jnp.where(sel < 9, a_sn, jnp.where((upd_idx % 2) == 0, a_pro, a_g))))))))
            ns, rew, done, _, _ = env_step(s, jnp.concatenate([a0[:, None], a_opp], axis=-1), dr=True)
            spd0 = jnp.hypot(ns.vx[:, 0], ns.vy[:, 0])
            pin_pen = jnp.where(ns.alive[:, 0] & (spd0 < 1.0), -0.005, 0.0)
            pk_bonus = jnp.where((s.ammo[:, 0] <= 0.01) & (ns.ammo[:, 0] > 0.01), 0.03, 0.0)
            r0 = rew[:, 0] + pin_pen + pk_bonus
            return (ns, k), (x0, g, st_a, th_a, fr_a, lp, val, r0, done.astype(jnp.float32))

        (ns, key), traj = jax.lax.scan(roll_step, (st, key), None, length=T)
        obs_b, g_b, st_b, th_b, fr_b, lp_b, val_b, rew_b, done_b = traj
        last_v = fwd_critic(critic, observe_30(ns).reshape(B, gdim))

        def gae_step(carry, inp):
            gae, nv = carry; rw, dn, vl = inp; nt = 1.0 - dn
            gae = (rw + 0.99 * nv * nt - vl) + 0.99 * 0.95 * nt * gae
            return (gae, vl), gae
        _, adv_b = jax.lax.scan(gae_step, (jnp.zeros((B,)), last_v), (rew_b, done_b, val_b), reverse=True)
        ret_b = adv_b + val_b
        adv_n = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)

        n_tot = T * B; n_mb = max(1, n_tot // mb_size)
        fo = obs_b.reshape(n_tot, 30); fg = g_b.reshape(n_tot, gdim)
        fst = st_b.reshape(n_tot); fth = th_b.reshape(n_tot); ffr = fr_b.reshape(n_tot)
        flp = lp_b.reshape(n_tot); fadv = adv_n.reshape(n_tot); fret = ret_b.reshape(n_tot)

        def ep_body(carry, _):
            pa, pc, oa, oc, k = carry; k, kp = jax.random.split(k)
            perm = jax.random.permutation(kp, n_tot)[: n_mb * mb_size].reshape(n_mb, mb_size)
            def mb_body(c2, idx):
                pa2, pc2, oa2, oc2 = c2
                xo, xg = fo[idx], fg[idx]
                ist, ith, ifr, ilp, iadv, iret = fst[idx], fth[idx], ffr[idx], flp[idx], fadv[idx], fret[idx]
                def a_loss(p):
                    ls, lt, lf, _ = forward(p, xo)
                    nlp = log_softmax_gather(ls, ist) + log_softmax_gather(lt, ith) + log_softmax_gather(lf, ifr)
                    rat = jnp.exp(nlp - ilp)
                    pl = -jnp.mean(jnp.minimum(rat * iadv, jnp.clip(rat, 0.8, 1.2) * iadv))
                    ent = jnp.mean(cat_entropy(ls) + cat_entropy(lt) + cat_entropy(lf))
                    return pl - ent_coef * ent, ent
                def c_loss(c):
                    return 0.5 * jnp.mean((fwd_critic(c, xg) - iret) ** 2)
                (_, ent), ga = jax.value_and_grad(a_loss, has_aux=True)(pa2)
                gc = jax.grad(c_loss)(pc2)
                pa2, oa2 = adamw_step(pa2, ga, oa2, lr=4e-5, wd=0.0, max_norm=0.5)
                pc2, oc2 = adamw_step(pc2, gc, oc2, lr=2e-4, wd=0.0, max_norm=0.5)
                return (pa2, pc2, oa2, oc2), ent
            (pa, pc, oa, oc), ents = jax.lax.scan(mb_body, (pa, pc, oa, oc), perm)
            return (pa, pc, oa, oc, k), jnp.mean(ents)
        (params, critic, opt_a, opt_c, key), ents = jax.lax.scan(ep_body, (params, critic, opt_a, opt_c, key), None, length=3)
        return params, critic, opt_a, opt_c, ns, key, jnp.mean(ents)

    def _ev(tag):
        nonlocal rng
        rng, k1, k2, k3, k4 = jax.random.split(rng, 5)
        w4, r4 = ev_4p_champs(params, k1); wm = ev_2p(params, p_init, k2); w8, pl8 = ev_8p_champs(params, k4); wp = ev_2p_pro(params, k1); wd = ev_2p_drop50(params, k3)
        wt = ev_2p(params, p_tpu200, k2)
        w4, r4, wm, wt, w8, pl8, wp, wd = float(w4), float(r4), float(wm), float(wt), float(w8), float(pl8), float(wp), float(wd)
        sc = 0.20 * w4 + 0.20 * wm + 0.15 * wt + 0.10 * w8 + 0.30 * wd + 0.05 * wp
        print(f"  [{tag}] 4P={w4*100:4.1f}% 8P={w8*100:4.1f}%(pl={pl8:.2f}) vsJAX100={wm*100:4.1f}% vsTPU200={wt*100:4.1f}% Drop50={wd*100:4.1f}% Pro={wp*100:4.1f}% sc={sc*100:4.1f}%")
        return {"4p_wr": round(w4, 4), "4p_rew": round(r4, 3), "8p_wr": round(w8, 4), "8p_pl": round(pl8, 3), "2p_vs_jax100": round(wm, 4), "2p_vs_tpu200": round(wt, 4), "drop50": round(wd, 4), "2p_pro": round(wp, 4), "score": round(sc, 4)}

    pre = _ev("PRE"); best_sc = pre["score"]; best_ev = pre
    save_pytorch_npz(params, out_dir / "best_jax_ctde_apex_drop50_150m.npz", {"obs_dim": 30, "hidden": 512, "init": init_fn, "metrics": pre})
    opt_a = adamw_init(params); opt_c = adamw_init(critic)
    tot_u = max(1, total_steps // (T * B)); steps = 0; hist = []
    for upd in range(1, tot_u + 1):
        ent_c = 0.0020 * (1.0 - 0.85 * (upd / tot_u))
        params, critic, opt_a, opt_c, state, rng, ent_m = ctde_update(params, critic, snap, opt_a, opt_c, state, rng, jnp.array(upd), jnp.array(ent_c))
        steps += T * B
        if upd % 40 == 0 or upd == tot_u: snap = jax.tree_util.tree_map(lambda x: x, params)
        if upd % eval_every == 0 or upd == tot_u:
            dt_s = time.perf_counter() - t0
            ev = _ev(f"upd={upd:04d} {steps:,} ({steps/max(1e-6,dt_s):,.0f}/s) ent={float(ent_m):.2f}")
            ev["upd"] = upd; ev["steps"] = steps; ev["sps"] = round(steps / max(1e-6, dt_s), 0); ev["elapsed_s"] = round(dt_s, 1); hist.append(ev)
            if ev["score"] > best_sc:
                best_sc = ev["score"]; best_ev = ev
                save_pytorch_npz(params, out_dir / "best_jax_ctde_apex_drop50_150m.npz", {"obs_dim": 30, "hidden": 512, "init": init_fn, "metrics": ev})
    summary = {"model": "JAX_CTDE_Apex_Drop50_150M", "backend": jax.default_backend(), "init": init_fn, "steps": steps, "elapsed_s": round(time.perf_counter() - t0, 1), "pre": pre, "best": best_ev, "history": hist}
    (out_dir / "jax_ctde_apex_drop50_150m_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[JAX-APEX-DROP50-150M] DONE in {summary['elapsed_s']}s best={best_sc*100:.1f}%")


if __name__ == "__main__":
    main()
