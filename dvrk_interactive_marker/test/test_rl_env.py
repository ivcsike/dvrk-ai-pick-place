"""Az RL kornyezet tesztjei (ROS, gymnasium es PyTorch nelkul): python3 -m pytest test/"""

import numpy as np

from dvrk_interactive_marker.rl_env import (OBS_DIM, PickPlaceTask, TaskConfig,
                                            action_to_command, expert_action,
                                            make_observation)
from dvrk_interactive_marker.rl_policy import RlPolicy


def run(task, policy_fn, seed):
    obs, _ = task.reset(seed=seed)
    total = 0.0
    for _ in range(TaskConfig.max_steps):
        obs, r, term, trunc, info = task.step(policy_fn(obs))
        total += r
        if term or trunc:
            break
    return info, total


def test_observation_shape_and_type():
    obs, _ = PickPlaceTask(seed=0).reset()
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32


def test_expert_solves_task():
    """A feladat megoldhato: a kezzel irt szakerto mindig sikerrel jar."""
    task = PickPlaceTask()
    results = [run(task, lambda _o: expert_action(task), s)[0]['success'] for s in range(20)]
    assert all(results)


def test_expert_beats_random_on_reward():
    task = PickPlaceTask()
    _, r_expert = run(task, lambda _o: expert_action(task), 1)
    rng = np.random.default_rng(1)
    _, r_random = run(task, lambda _o: rng.uniform(-1, 1, 4), 1)
    assert r_expert > 20 > r_random


def test_action_is_limited_and_clipped_to_workspace():
    new, jaw = action_to_command([5, -5, -5, 0.3], [0.0, 0.0, -0.145])
    assert np.isclose(new[0], TaskConfig.max_step)          # -1..1 -re vagva
    assert new[2] == TaskConfig.tcp_z_min                     # nem megy a talca ala
    assert jaw == TaskConfig.jaw_open
    _, jaw = action_to_command([0, 0, 0, -0.1], [0, 0, -0.12])
    assert jaw == TaskConfig.jaw_closed


def test_success_requires_release_at_goal():
    task = PickPlaceTask()
    task.reset(obj_pos=[0.0, 0.05, -0.14], goal=[0.04, 0.05, -0.14])
    for _ in range(400):
        _, _, term, _, info = task.step(expert_action(task))
        if info['grasped'] and np.allclose(task.obj.position[:2], task.goal[:2], atol=1e-3):
            break
    assert info['grasped'] and not term                      # meg fogja -> nem siker
    for _ in range(50):
        _, _, term, _, info = task.step(expert_action(task))
        if term:
            break
    assert info['success']


def test_make_observation_matches_env():
    task = PickPlaceTask(seed=3)
    obs, _ = task.reset()
    again = make_observation(task.psm.pos, task.psm.jaw, task.obj.position, task.goal, False)
    assert np.allclose(obs, again)


def test_rl_policy_save_load_and_range(tmp_path):
    rng = np.random.default_rng(0)
    pol = RlPolicy([rng.normal(size=(OBS_DIM, 8)), rng.normal(size=(8, 4)) * 10],
                   [np.zeros(8), np.zeros(4)])
    pol.save(tmp_path / 'p.npz')
    pol2 = RlPolicy.load(tmp_path / 'p.npz')
    obs = rng.normal(size=OBS_DIM)
    a = pol2.act(obs)
    assert np.allclose(a, pol.act(obs)) and a.shape == (4,)
    assert np.all(np.abs(a) <= 1.0)


def test_trained_policy_if_present():
    """Ha mar van betanitott policy (train_rl), annak tobbnyire sikerulnie kell."""
    import os

    import pytest
    from dvrk_interactive_marker.rl_policy import default_policy_path
    path = default_policy_path()
    if not os.path.exists(path):
        pytest.skip('meg nincs betanitott RL policy (train_rl)')
    pol = RlPolicy.load(path)
    task = PickPlaceTask()
    wins = sum(run(task, pol.act, 900 + s)[0]['success'] for s in range(30))
    assert wins >= 24
