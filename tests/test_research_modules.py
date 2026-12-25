from __future__ import annotations

import numpy as np

from agents.adaptive.domain_randomizer import DomainRandomizer, FailureMemory
from agents.evolutionary.map_elites import MAPElitesArchive
from agents.fusion.router import FusionRouter
from agents.instruction.tactical_planner import TacticalInstruction, rule_based_tactical_planner
from agents.observation_learning.idm import InverseDynamicsModel
from agents.world_model.mpc_planner import AnalyticalMPCPlanner
from environments.simulator_2d import KartEnvironment
from memory.episodic.replay_buffer import EpisodeReplayBuffer
from perception.state_estimation.world_state import extract_world_state
from training.curriculum.manager import CurriculumManager


def test_world_state_extraction():
    env = KartEnvironment(num_agents=2, seed=42)
    ws = extract_world_state(env, 0)
    assert ws.confidence == 1.0
    assert len(ws.opponents) == 1
    assert ws.ego_position is not None


def test_inverse_dynamics_model():
    idm = InverseDynamicsModel(obs_dim=16, action_dim=18, seed=42)
    s0 = np.zeros(16, dtype=np.float32)
    s1 = np.ones(16, dtype=np.float32) * 0.1
    loss1 = idm.train_step(s0, s1, action=5, lr=0.05)
    loss2 = idm.train_step(s0, s1, action=5, lr=0.05)
    assert loss2 < loss1
    pred, conf = idm.predict(s0, s1)
    assert 0 <= pred < 18
    assert 0.0 <= conf <= 1.0


def test_tactical_planner_and_schema():
    obs = np.zeros(16, dtype=np.float32)
    obs[6] = 0.2  # low HP
    inst = rule_based_tactical_planner(obs)
    assert isinstance(inst, TacticalInstruction)
    assert inst.skill == "EVADE"


def test_analytical_mpc_planner():
    env = KartEnvironment(num_agents=2, max_steps=60, seed=7)
    mpc = AnalyticalMPCPlanner(horizon=2, candidate_actions=(2, 5, 8))
    action, score = mpc.plan(env, 0)
    assert action in (2, 5, 8)
    assert isinstance(score, float)


def test_fusion_router():
    router = FusionRouter(champion_fn=lambda o: 5, recovery_fn=lambda o: 0, confidence_threshold=0.5, planner_fn=lambda o: 8)
    assert router.select_action(None, confidence=0.2).policy_name == "recovery"
    assert router.select_action(None, confidence=0.9, use_planner=True).policy_name == "world_model"
    assert router.select_action(None, confidence=0.9).policy_name == "selfplay_champion"


def test_map_elites_and_domain_randomizer():
    archive = MAPElitesArchive(bins=(4, 4))
    assert archive.add((0.2, 0.3), fitness=1.0, genome={"k": 1}) is True
    assert archive.add((0.2, 0.3), fitness=0.5, genome={"k": 2}) is False
    assert archive.add((0.2, 0.3), fitness=2.0, genome={"k": 3}) is True
    assert archive.best().genome == {"k": 3}

    dr = DomainRandomizer(seed=1)
    env = KartEnvironment(num_agents=2, seed=1)
    p = dr.apply(env)
    assert env.max_speed == p.max_speed

    fm = FailureMemory(max_entries=2)
    fm.record("wall", 1, -0.5)
    fm.record("hit", 2, -5.0)
    fm.record("elim", 3, -5.0)
    assert len(fm.entries) == 2


def test_replay_buffer_and_curriculum():
    buf = EpisodeReplayBuffer(capacity=10)
    obs = np.zeros(16, dtype=np.float32)
    for i in range(5):
        buf.add(obs, i, float(i), obs, False)
    assert len(buf) == 5
    assert len(buf.sample(3, seed=42)) == 3

    cm = CurriculumManager()
    assert cm.current.level == 0
    assert cm.update(0.25) is True
    assert cm.current.level == 1
