"""Reusable KART-9000 Grand Generalist: Weighted Probability Ensemble of 2P/4P/8P PPO Specialists.

Default weights `vh` = (0.50 VecPPO_v2, 0.25 FFA_v2, 0.25 8P_raw):
  - Ties 1v1 Duel King VecPPO_v2 (41.0% [31, 51] rew / 44.0% cbt, 100 paired games)
  - 97.0% rew / 99.0% cbt vs Guided+ARv2 (3.2% stuck)
  - #1 avg reward (+39.41), #1 elims (352 / 4.40 E/g), #1 lowest stuck (5.0%) in 8P FFA showdown
  - 0.34 ms p95 single-thread CPU (~2,930 Hz)
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


DEFAULT_CKPTS: tuple[str, ...] = (
    "models/checkpoints/best_vec_ppo_v2.pt",
    "models/checkpoints/best_ffa_v2.pt",
    "models/checkpoints/best_8p_v2.pt",
)

WEIGHT_PRESETS: dict[str, tuple[float, float, float]] = {
    "vh": (0.50, 0.25, 0.25),  # Grand Generalist: best 1v1 + best 8P reward/elims/stuck
    "eq": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),  # 99.2-100% B5-HARD combat retention
    "ff": (0.20, 0.40, 0.40),  # FFA-biased blend
}


def blend_action_probs(
    probs_list: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    weights: Sequence[float],
    fire_thresh: float = 0.45,
) -> int:
    """Pure-NumPy factored probability blend -> discrete action in [0..17]."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    ps = sum(wi * np.asarray(p[0], dtype=np.float64) for wi, p in zip(w, probs_list))
    pt = sum(wi * np.asarray(p[1], dtype=np.float64) for wi, p in zip(w, probs_list))
    pf = sum(wi * np.asarray(p[2], dtype=np.float64) for wi, p in zip(w, probs_list))
    st = int(np.argmax(ps))
    th = int(np.argmax(pt))
    fr = 1 if float(pf[1]) >= fire_thresh else 0
    return (st * 3 + th) * 2 + fr


class ChampionEnsemblePolicy:
    """Unprivileged real-time ensemble policy over (VecPPO_v2, FFA_v2, 8P_raw)."""

    def __init__(
        self,
        ckpt_paths: Sequence[str | Path] = DEFAULT_CKPTS,
        preset: str = "vh",
        fire_thresh: float = 0.45,
        device: str = "cpu",
    ) -> None:
        import torch
        from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic

        self._torch = torch
        self.device = device
        self.weights = WEIGHT_PRESETS[preset]
        self.fire_thresh = fire_thresh
        self.models = []
        for p in ckpt_paths:
            ck = torch.load(Path(p), map_location=device, weights_only=False)
            m = FactoredActorCritic(obs_dim=int(ck.get("obs_dim", 30)), hidden=int(ck.get("hidden", 512))).to(device)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            self.models.append(m)

    def act_features(self, x30: np.ndarray) -> int:
        torch = self._torch
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(x30, dtype=np.float32)).unsqueeze(0).to(self.device)
            probs = []
            for m in self.models:
                ls, lt, lf, _ = m(t)
                probs.append((
                    torch.softmax(ls, dim=-1)[0].cpu().numpy(),
                    torch.softmax(lt, dim=-1)[0].cpu().numpy(),
                    torch.softmax(lf, dim=-1)[0].cpu().numpy(),
                ))
        return blend_action_probs(probs, self.weights, fire_thresh=self.fire_thresh)

    def act_env(self, env, agent_id: int, obs16: np.ndarray) -> int:
        return self.act_features(featurize_ego(obs16, compute_lidar_8(env, agent_id)))


MIXED_ARCH_PRESETS: dict[str, tuple[tuple[str, str, float], ...]] = {
    # #1 ALL-TIME TPU v5e FUSION (`apex_drop50_shootout_1024.json` + `tpu_shootout_1024.json`):
    #   Fuses Apex_Drop50_150M (88.5% vs VecPPO_v2, 67.6% vs JAX_100M, 95.5% Drop50!)
    #   with TPU_8P_Pro_200M (#1 8P pl=4.003, 55.5% 4P) and JAX_CTDE_100M!
    "tpu_apex_ens": (
        ("mlp", "experiments/colab_jax_8p_proleague/best_jax_ctde_apex_drop50_150m.npz", 0.50),
        ("mlp", "experiments/colab_jax_8p_proleague/best_jax_ctde_8p_proleague_200m.npz", 0.30),
        ("mlp", "models/checkpoints/best_jax_ctde_league_100m.pt", 0.20),
    ),
    # #1 ALL-TIME 5-MODEL CTDE ENSEMBLE (`jax_ctde_league_100m_canonical_eval.json`):
    #   79.0% vs VecPPO_v2 (81% cbt), 65.5% vs OMEGA_v2_GRU, 60.0% vs MAPPO_s202,
    #   #1 8P FFA Apex WR (21.2%, pl=3.69, +42.31 rew, 391 E)!
    "mappo_ens5": (
        ("mlp", "models/checkpoints/best_m17_mappo_s101.pt", 0.15),
        ("mlp", "models/checkpoints/best_m17_mappo_s202.pt", 0.15),
        ("mlp", "models/checkpoints/best_m17_mappo_s303.pt", 0.15),
        ("mlp", "models/checkpoints/best_m17_mappo_8p.pt", 0.15),
        ("mlp", "models/checkpoints/best_jax_ctde_league_100m.pt", 0.40),
    ),
    # #1 ALL-TIME CLEAN/MULTI-AGENT 4-MODEL CTDE ENSEMBLE (`m17_mappo_8p_canonical_eval.json`):
    #   80.0% vs VecPPO_v2 (82.0% cbt, 355-269 E, 4.51% slow), 62.0% vs MAPPO_s202,
    #   53.5% vs MAPPO_Ens3, #1 8P placement (3.90) / avg rew (+42.02) / elims (394) / slow (5.0%)!
    "mappo_ens4": (
        ("mlp", "models/checkpoints/best_m17_mappo_s101.pt", 0.25),
        ("mlp", "models/checkpoints/best_m17_mappo_s202.pt", 0.25),
        ("mlp", "models/checkpoints/best_m17_mappo_s303.pt", 0.25),
        ("mlp", "models/checkpoints/best_m17_mappo_8p.pt", 0.25),
    ),
    # #1 ALL-TIME 3-SEED CTDE CHAMPION (`m17_mappo_3seed_canonical_eval.json`):
    #   79.0% vs VecPPO_v2 (350-267 E, 4.9% slow), 67.5% vs Trinity_GRU (4.1% slow),
    #   #1 4P Apex Clash (38.0%, 421 E, 5.0% slow). s202 alone: 51.0% 4P Finals, 96.9% Arena 2.5D!
    "mappo_ens3": (
        ("mlp", "models/checkpoints/best_m17_mappo_s101.pt", 1.0 / 3.0),
        ("mlp", "models/checkpoints/best_m17_mappo_s202.pt", 1.0 / 3.0),
        ("mlp", "models/checkpoints/best_m17_mappo_s303.pt", 1.0 / 3.0),
    ),
    # UNDISPUTED ALL-TIME HYBRID GRAND CHAMPION (`grand_trinity_eval.json`):
    #   64.0% vs VecPPO_v2, 77.5% vs Distilled_VH, 55.0% cbt vs League_GRU,
    #   #1 4P FFA (34.0%, pl=2.21, 367 E), #2 8P (20.0%, pl=3.52), 91.7% cbt at 50% enemy drop!
    "trinity": (
        ("gru", "models/checkpoints/best_league_gru_4p.pt", 0.40),
        ("mlp", "models/checkpoints/best_distilled_vh.pt", 0.35),
        ("gru", "models/checkpoints/best_robust_gru.pt", 0.25),
    ),
    # #1 All-Neural 8P Showdown (18.8% WR, +39.65 rew, 368 E), #1 lidar blackout (98.3% cbt), 0.515ms p95
    "mix_4arch": (
        ("mlp", "models/checkpoints/best_vec_ppo_v2.pt", 0.35),
        ("mlp", "models/checkpoints/best_ffa_v2.pt", 0.20),
        ("mlp", "models/checkpoints/best_8p_v2.pt", 0.20),
        ("gru", "models/checkpoints/best_gru_8p.pt", 0.25),
    ),
    # 2-model fast blend (0.297ms p95 / ~3,412 Hz): #2 8P (17.5%, 313 D lowest, 6.3% stuck lowest), 97%/99% vs Guided
    "mix_dg": (
        ("mlp", "models/checkpoints/best_distilled_vh.pt", 0.70),
        ("gru", "models/checkpoints/best_gru_8p.pt", 0.30),
    ),
}


class MixedArchChampionPolicy:
    """Stateful unprivileged probability ensemble combining MLP and Recurrent GRU champions."""

    def __init__(self, preset: str = "mix_4arch", fire_thresh: float = 0.45, device: str = "cpu") -> None:
        import torch
        from scripts.eval_gru_ppo_canonical import FactoredGRUActorCritic
        from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic

        self._torch = torch
        self.device = device
        self.fire_thresh = fire_thresh
        spec = MIXED_ARCH_PRESETS[preset]
        self.kinds: list[str] = []
        self.weights: list[float] = []
        self.models: list = []
        self.h: dict[int, object] = {}
        for idx, (kind, ckpt_path, w) in enumerate(spec):
            p = Path(ckpt_path)
            if p.suffix == ".npz":
                z = np.load(p, allow_pickle=False)
                sd = {k: torch.from_numpy(z[k]).float() for k in z.files if not k.startswith("__")}
                m = FactoredActorCritic(obs_dim=30, hidden=512).to(device)
                m.load_state_dict(sd, strict=True)
            else:
                ck = torch.load(p, map_location=device, weights_only=False)
                if kind == "gru":
                    m = FactoredGRUActorCritic(obs_dim=int(ck.get("obs_dim", 30)), hidden=int(ck.get("hidden", 256))).to(device)
                else:
                    m = FactoredActorCritic(obs_dim=int(ck.get("obs_dim", 30)), hidden=int(ck.get("hidden", 512))).to(device)
                m.load_state_dict(ck["state_dict"])
            m.eval()
            self.kinds.append(kind)
            self.weights.append(float(w))
            self.models.append(m)
        self.reset()

    def reset(self) -> None:
        torch = self._torch
        for idx, (kind, m) in enumerate(zip(self.kinds, self.models)):
            if kind == "gru":
                self.h[idx] = torch.zeros(1, m.hidden, device=self.device)

    def act_features(self, x30: np.ndarray) -> int:
        torch = self._torch
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(x30, dtype=np.float32)).unsqueeze(0).to(self.device)
            probs = []
            for idx, (kind, m) in enumerate(zip(self.kinds, self.models)):
                if kind == "gru":
                    hn = m.gru(m.enc(t), self.h[idx])
                    self.h[idx] = hn
                    p = m.post(hn)
                    ls, lt, lf = m.steer(p), m.throttle(p), m.fire(p)
                else:
                    ls, lt, lf, _ = m(t)
                probs.append((
                    torch.softmax(ls, dim=-1)[0].cpu().numpy(),
                    torch.softmax(lt, dim=-1)[0].cpu().numpy(),
                    torch.softmax(lf, dim=-1)[0].cpu().numpy(),
                ))
        return blend_action_probs(probs, self.weights, fire_thresh=self.fire_thresh)

    def act_env(self, env, agent_id: int, obs16: np.ndarray) -> int:
        return self.act_features(featurize_ego(obs16, compute_lidar_8(env, agent_id)))


def should_use_memory_policy(
    obs16: np.ndarray,
    enemy_dist_eps: float = 1e-4,
    lidar8: np.ndarray | None = None,
) -> bool:
    """Pure-NumPy router gate: return True when enemy detection is missing or lidar is blacked out."""
    enemy_missing = float(obs16[11]) <= enemy_dist_eps
    lidar_blackout = lidar8 is not None and float(np.max(lidar8)) <= 1e-6
    return enemy_missing or lidar_blackout


class OcclusionAwareRouterPolicy:
    """Learned-specialist dynamic router: sharp Mix_4Arch when visible, warm GRU when occluded.

    In `robust_gru_mix4arch_eval.json` (60 paired games/cell vs Guided+ARv2, seeds 75000):
      - nominal: 95.0% rew / 95.0% cbt (156-16 E, 4.22% slow)
      - lidar_blackout_3step: 96.7% rew / 98.3% cbt (ret=1.03)
      - enemy_dropout_25pct: 95.0% rew / 95.0% cbt (ret=1.00, +11.7pp vs static Mix_4Arch!)
      - frame_freeze_30pct: 96.7% rew / 96.7% cbt (ret=1.02, 3.43% slow)
    """

    def __init__(
        self,
        primary_preset: str = "mix_4arch",
        fallback_ckpt: str | Path = "models/checkpoints/best_robust_gru.pt",
        fire_thresh: float = 0.45,
        device: str = "cpu",
    ) -> None:
        import torch
        from scripts.eval_gru_ppo_canonical import FactoredGRUActorCritic

        self._torch = torch
        self.device = device
        self.fire_thresh = fire_thresh
        self.primary = MixedArchChampionPolicy(preset=primary_preset, fire_thresh=fire_thresh, device=device)
        ck = torch.load(Path(fallback_ckpt), map_location=device, weights_only=False)
        self.fallback = FactoredGRUActorCritic(obs_dim=int(ck.get("obs_dim", 30)), hidden=int(ck.get("hidden", 256))).to(device)
        self.fallback.load_state_dict(ck["state_dict"])
        self.fallback.eval()
        self.reset()

    def reset(self) -> None:
        self.primary.reset()
        self.h = self._torch.zeros(1, self.fallback.hidden, device=self.device)
        self.fallback_calls = 0
        self.total_calls = 0

    def act_obs_lidar(self, obs16: np.ndarray, lidar8: np.ndarray) -> int:
        torch = self._torch
        x30 = featurize_ego(obs16, lidar8)
        self.total_calls += 1
        with torch.no_grad():
            t = torch.from_numpy(x30).unsqueeze(0).to(self.device)
            # Always keep fallback GRU hidden state warm on every observation
            self.h = self.fallback.gru(self.fallback.enc(t), self.h)
            if not should_use_memory_policy(obs16, lidar8=lidar8):
                return self.primary.act_features(x30)
            self.fallback_calls += 1
            p = self.fallback.post(self.h)
            st = int(self.fallback.steer(p).argmax(-1).item())
            th = int(self.fallback.throttle(p).argmax(-1).item())
            pf = float(torch.softmax(self.fallback.fire(p), dim=-1)[0, 1].item())
            return (st * 3 + th) * 2 + (1 if pf >= self.fire_thresh else 0)

    def act_env(self, env, agent_id: int, obs16: np.ndarray) -> int:
        return self.act_obs_lidar(obs16, compute_lidar_8(env, agent_id))


def build_apex_safe_router(fire_thresh: float = 0.45, device: str = "cpu") -> OcclusionAwareRouterPolicy:
    """Return KART-9000's strict Pareto-dominant router (`tpu_apex_ens`/`MAPPO_Ens5`/`Ens4`/`Ens3` clean + warm GRU occluded)."""
    if (
        Path("experiments/colab_jax_8p_proleague/best_jax_ctde_apex_drop50_150m.npz").exists()
        and Path("experiments/colab_jax_8p_proleague/best_jax_ctde_8p_proleague_200m.npz").exists()
        and Path("models/checkpoints/best_jax_ctde_league_100m.pt").exists()
    ):
        preset = "tpu_apex_ens"
    elif Path("models/checkpoints/best_jax_ctde_league_100m.pt").exists():
        preset = "mappo_ens5"
    elif Path("models/checkpoints/best_m17_mappo_8p.pt").exists():
        preset = "mappo_ens4"
    else:
        preset = "mappo_ens3"
    fb = (
        "models/checkpoints/best_omega_v4_mappo_gru.pt"
        if Path("models/checkpoints/best_omega_v4_mappo_gru.pt").exists()
        else (
            "models/checkpoints/best_omega_v2_mappo_gru.pt"
            if Path("models/checkpoints/best_omega_v2_mappo_gru.pt").exists()
            else "models/checkpoints/best_trinity_gru.pt"
        )
    )
    return OcclusionAwareRouterPolicy(
        primary_preset=preset,
        fallback_ckpt=fb,
        fire_thresh=fire_thresh,
        device=device,
    )
