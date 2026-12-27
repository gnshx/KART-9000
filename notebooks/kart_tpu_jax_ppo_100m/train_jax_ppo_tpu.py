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


def main() -> None:
    smoke = os.environ.get("KART_SMOKE", "0") == "1"
    A = int(os.environ.get("KART_NUM_AGENTS", "2"))
    seed = int(os.environ.get("KART_SEED", "777" if A == 2 else "888"))
    B = 16 if smoke else (1024 if A == 2 else 512)
    T = 8 if smoke else 64
    total_steps = (B * T * 2) if smoke else 100_000_000
    bc_steps = 4 if smoke else 240
    mb_size = 64 if smoke else 8192
    eval_every = 1 if smoke else 40
    eval_envs = 16 if smoke else 256
    eval_steps = 30 if smoke else 300

    out_dir = Path(f"/kaggle/working/tpu_jax_ppo_{A}p") if Path("/kaggle/working").exists() else Path(f"experiments/tpu_jax_ppo_{A}p")
    out_dir.mkdir(parents=True, exist_ok=True)
    devs = [str(d) for d in jax.devices()]
    print(f"[TPU-JAX-PPO-{A}P] backend={jax.default_backend()} devices={devs} B={B} A={A} T={T} steps={total_steps:,} seed={seed}")

    rng = jax.random.PRNGKey(seed)
    rng, k_p, k_e = jax.random.split(rng, 3)
    params = init_params(k_p, 30, 512)
    snap = jax.tree_util.tree_map(lambda x: x, params)
    state = reset_all(k_e, B, A, dr=True)
    t0 = time.perf_counter()

    # Phase 0: Factored BC warm-start (fire_pos_w = 3.5)
    @jax.jit
    def bc_step(params, opt_st, st):
        obs = observe_30(st)
        x = obs[:, 0, :]
        t_act = jax.vmap(guided_actions)(obs)
        ts = (t_act[:, 0] // 2) // 3
        tt = (t_act[:, 0] // 2) % 3
        tf = t_act[:, 0] % 2

        def loss_fn(p):
            ls, lt, lf, _ = forward(p, x)
            l_s = -jnp.mean(log_softmax_gather(ls, ts))
            l_t = -jnp.mean(log_softmax_gather(lt, tt))
            wf = jnp.where(tf == 1, 3.5, 1.0)
            l_f = -jnp.mean(log_softmax_gather(lf, tf) * wf)
            return l_s + l_t + l_f

        loss, grads = jax.value_and_grad(loss_fn)(params)
        params, opt_st = adamw_step(params, grads, opt_st, lr=1e-3, wd=1e-4, max_norm=1.0)
        ns, _, _, _, _ = env_step(st, t_act, dr=True)
        return params, opt_st, ns, loss

    bc_opt = adamw_init(params)
    for step in range(1, bc_steps + 1):
        params, bc_opt, state, bl = bc_step(params, bc_opt, state)
        if step % max(1, bc_steps // 4) == 0:
            print(f"  bc={step:03d}/{bc_steps} loss={float(bl):.4f}")
    snap = jax.tree_util.tree_map(lambda x: x, params)

    # Eval JIT factory
    def make_eval(n_ag: int, mode: str):
        @jax.jit
        def run_eval(params, key):
            st = reset_all(key, eval_envs, n_ag, dr=False)
            def body(carry, _):
                s, rews, k = carry
                obs = observe_30(s, max_steps=eval_steps)
                a0 = act_greedy(params, obs[:, 0, :])
                k, kr = jax.random.split(k)
                if mode == "guided":
                    a_opp = guided_actions(obs[:, 1:, :])
                else:
                    a_opp = jax.random.randint(kr, (eval_envs, n_ag - 1), 0, ACTION_SPACE_SIZE)
                acts = jnp.concatenate([a0[:, None], a_opp], axis=-1)
                ns, rw, _, _, _ = env_step(s, acts, max_steps=eval_steps, dr=False)
                return (ns, rews + rw, k), None
            (_, rews, _), _ = jax.lax.scan(body, (st, jnp.zeros((eval_envs, n_ag)), key), None, length=eval_steps)
            ego = rews[:, 0]
            opp_max = jnp.max(rews[:, 1:], axis=-1)
            return jnp.mean((ego > opp_max).astype(jnp.float32)), jnp.mean(ego)
        return run_eval

    ev_2g = make_eval(2, "guided")
    ev_2r = make_eval(2, "random")
    ev_8g = make_eval(8, "guided")

    rng, ke1, ke2 = jax.random.split(rng, 3)
    w2g, r2g = ev_2g(params, ke1)
    w2r, r2r = ev_2r(params, ke2)
    print(f"  POST-BC: 2P_G={float(w2g)*100:.1f}% ({float(r2g):+.2f}) | 2P_R={float(w2r)*100:.1f}% ({float(r2r):+.2f})")

    # Phase 1: Full JIT-compiled PPO update (rollout + GAE + 3 epochs minibatches!)
    @jax.jit
    def ppo_update(params, snap, opt_st, st, key, upd_idx, ent_coef):
        def roll_step(carry, _):
            s, k = carry
            k, ks, kt, kf, kr, ksel = jax.random.split(k, 6)
            obs = observe_30(s)
            x0 = obs[:, 0, :]
            ls, lt, lf, val = forward(params, x0)
            st_a = jax.random.categorical(ks, ls, axis=-1)
            th_a = jax.random.categorical(kt, lt, axis=-1)
            fr_a = jax.random.categorical(kf, lf, axis=-1)
            lp = log_softmax_gather(ls, st_a) + log_softmax_gather(lt, th_a) + log_softmax_gather(lf, fr_a)
            a0 = (st_a * 3 + th_a) * 2 + fr_a

            a_g = guided_actions(obs[:, 1:, :])
            a_s = act_greedy(snap, obs[:, 1:, :])
            a_r = jax.random.randint(kr, (B, A - 1), 0, ACTION_SPACE_SIZE)
            sel = (jnp.arange(B)[:, None] + upd_idx + jnp.arange(1, A)[None, :] * 5) % 20
            a_opp = jnp.where(sel < 8, a_g, jnp.where(sel < 16, a_s, a_r))
            acts = jnp.concatenate([a0[:, None], a_opp], axis=-1)
            ns, rew, done, _, _ = env_step(s, acts, dr=True)
            return (ns, k), (x0, st_a, th_a, fr_a, lp, val, rew[:, 0], done.astype(jnp.float32))

        (ns, key), traj = jax.lax.scan(roll_step, (st, key), None, length=T)
        obs_b, st_b, th_b, fr_b, lp_b, val_b, rew_b, done_b = traj
        _, _, _, last_val = forward(params, observe_30(ns)[:, 0, :])

        # Reverse scan for GAE
        def gae_step(carry, inp):
            gae, nv = carry
            rw, dn, vl = inp
            nt = 1.0 - dn
            delta = rw + 0.99 * nv * nt - vl
            gae = delta + 0.99 * 0.95 * nt * gae
            return (gae, vl), gae
        _, adv_b = jax.lax.scan(gae_step, (jnp.zeros((B,)), last_val), (rew_b, done_b, val_b), reverse=True)
        ret_b = adv_b + val_b
        adv_n = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)

        fo = obs_b.reshape(T * B, 30)
        fst = st_b.reshape(T * B)
        fth = th_b.reshape(T * B)
        ffr = fr_b.reshape(T * B)
        flp = lp_b.reshape(T * B)
        fadv = adv_n.reshape(T * B)
        fret = ret_b.reshape(T * B)
        n_total = T * B
        n_mb = max(1, n_total // mb_size)

        def epoch_body(carry, _):
            p, os_, k = carry
            k, kp = jax.random.split(k)
            perm = jax.random.permutation(kp, n_total)[: n_mb * mb_size].reshape(n_mb, mb_size)

            def mb_body(c2, idx):
                p2, o2 = c2
                xo, ist, ith, ifr, ilp, iadv, iret = fo[idx], fst[idx], fth[idx], ffr[idx], flp[idx], fadv[idx], fret[idx]
                def loss_fn(par):
                    ls, lt, lf, v = forward(par, xo)
                    nlp = log_softmax_gather(ls, ist) + log_softmax_gather(lt, ith) + log_softmax_gather(lf, ifr)
                    ratio = jnp.exp(nlp - ilp)
                    pl = -jnp.mean(jnp.minimum(ratio * iadv, jnp.clip(ratio, 0.8, 1.2) * iadv))
                    vl = 0.5 * jnp.mean((v - iret) ** 2)
                    ent = jnp.mean(cat_entropy(ls) + cat_entropy(lt) + cat_entropy(lf))
                    return pl + 0.5 * vl - ent_coef * ent, ent
                (loss, ent), grads = jax.value_and_grad(loss_fn, has_aux=True)(p2)
                p2, o2 = adamw_step(p2, grads, o2, lr=1.5e-4, wd=0.0, max_norm=0.5)
                return (p2, o2), ent

            (p, os_), ents = jax.lax.scan(mb_body, (p, os_), perm)
            return (p, os_, k), jnp.mean(ents)

        (params, opt_st, key), ents = jax.lax.scan(epoch_body, (params, opt_st, key), None, length=3)
        return params, opt_st, ns, key, jnp.mean(ents)

    ppo_opt = adamw_init(params)
    total_updates = max(1, total_steps // (T * B))
    steps_done = 0
    best_score = -1.0
    history = []

    for upd in range(1, total_updates + 1):
        ent_coef = 0.003 * (1.0 - 0.8 * (upd / total_updates))
        params, ppo_opt, state, rng, ent_m = ppo_update(params, snap, ppo_opt, state, rng, jnp.array(upd), jnp.array(ent_coef))
        steps_done += T * B
        if upd % 20 == 0 or upd == total_updates:
            snap = jax.tree_util.tree_map(lambda x: x, params)
        if upd % eval_every == 0 or upd == total_updates:
            rng, k1, k2, k3 = jax.random.split(rng, 4)
            w2g, r2g = ev_2g(params, k1)
            w2r, _ = ev_2r(params, k2)
            w8g, _ = ev_8g(params, k3)
            w2gf, w2rf, w8gf, emf = float(w2g), float(w2r), float(w8g), float(ent_m)
            dt_s = time.perf_counter() - t0
            score = (0.60 * w2gf + 0.25 * w2rf + 0.15 * w8gf) if A == 2 else (0.25 * w2gf + 0.15 * w2rf + 0.60 * w8gf)
            row = {
                "upd": upd, "steps": steps_done, "sps": round(steps_done / max(1e-6, dt_s), 0),
                "ent": round(emf, 3), "vs_2p_guided_wr": round(w2gf, 4),
                "vs_2p_guided_rew": round(float(r2g), 3), "vs_2p_random_wr": round(w2rf, 4),
                "vs_8p_guided_wr": round(w8gf, 4), "elapsed_s": round(dt_s, 1),
            }
            history.append(row)
            print(f"upd={upd:04d} {steps_done:,} ({row['sps']:,.0f}/s) | 2P_G={w2gf*100:4.1f}% 2P_R={w2rf*100:4.1f}% 8P_G={w8gf*100:4.1f}% ent={emf:.2f}")
            if score > best_score:
                best_score = score
                save_pytorch_npz(params, out_dir / f"best_tpu_ppo_{A}p.npz", {"obs_dim": 30, "hidden": 512, "num_agents": A, "seed": seed, "metrics": row})

    summary = {
        "version": f"tpu_jax_ppo_{A}p_100m_factored_bc_warmstart",
        "backend": jax.default_backend(),
        "devices": devs,
        "num_agents": A,
        "seed": seed,
        "total_steps": steps_done,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "best_score": round(best_score, 4),
        "history": history,
    }
    (out_dir / f"tpu_jax_ppo_{A}p_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[TPU-JAX-PPO-{A}P] DONE in {summary['elapsed_s']}s best={best_score*100:.1f}%")


if __name__ == "__main__":
    main()
