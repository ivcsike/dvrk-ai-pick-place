"""ROS nelkul futtathato unit tesztek: python3 -m pytest test/"""

import numpy as np
import pytest

from dvrk_interactive_marker.grasp_logic import (FALLING, FREE, GRASPED,
                                                 GraspableObject)
from dvrk_interactive_marker.trajectory import (arc_trajectory,
                                                linear_trajectory,
                                                scalar_trajectory)


# ----------------------------------------------------------- trajektoria
def test_linear_ends_exactly_at_goal():
    traj = linear_trajectory([0, 0, -0.12], [0.0, 0.05, -0.12], 0.01, 0.01)
    assert np.allclose(traj[-1], [0.0, 0.05, -0.12])
    # 0.05 m / (0.01 m/s * 0.01 s) = 500 lepes
    assert len(traj) == 500


def test_linear_step_length_not_more_than_v_dt():
    traj = linear_trajectory([0, 0, 0], [0.03, -0.02, 0.01], 0.02, 0.01)
    steps = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    assert np.all(steps <= 0.02 * 0.01 + 1e-12)


def test_linear_zero_distance_gives_one_point():
    traj = linear_trajectory([1, 2, 3], [1, 2, 3], 0.01, 0.01)
    assert traj.shape == (1, 3)


def test_scalar_trajectory():
    traj = scalar_trajectory(0.8, 0.0, 0.1, 0.01)
    assert traj[-1] == pytest.approx(0.0)
    assert len(traj) == 800


def test_arc_trajectory_radius():
    traj = arc_trajectory([0, 0], 0.02, 0, np.pi, -0.12, 0.01, 0.01)
    r = np.linalg.norm(traj[:, :2], axis=1)
    assert np.allclose(r, 0.02)
    assert np.allclose(traj[-1], [-0.02, 0, -0.12])


def test_invalid_speed():
    with pytest.raises(ValueError):
        linear_trajectory([0, 0, 0], [1, 0, 0], 0, 0.01)


# ------------------------------------------------------------ megfogas
def make_obj():
    return GraspableObject([0, 0, -0.14], grasp_radius=0.008,
                           jaw_closed=0.3, jaw_open=0.5, floor_z=-0.14)


def test_grasp_requires_open_then_close_near_object():
    obj = make_obj()
    tcp = [0.001, 0, -0.14]
    obj.update(tcp, 0.8, 0.01)              # nyitva
    state, ev = obj.update(tcp, 0.1, 0.01)  # zar
    assert state == GRASPED and ev == 'grasped'


def test_no_grasp_when_far():
    obj = make_obj()
    obj.update([0.05, 0, -0.14], 0.8, 0.01)
    state, _ = obj.update([0.05, 0, -0.14], 0.1, 0.01)
    assert state == FREE


def test_no_grasp_with_already_closed_jaw():
    obj = make_obj()
    obj.update([0.05, 0, -0.14], 0.8, 0.01)   # nyit messze
    obj.update([0.05, 0, -0.14], 0.0, 0.01)   # zar messze
    state, _ = obj.update([0.0, 0, -0.14], 0.0, 0.01)  # zartan odamegy
    assert state == FREE


def test_object_follows_tcp_with_offset():
    obj = make_obj()
    obj.update([0.002, 0, -0.14], 0.8, 0.01)
    obj.update([0.002, 0, -0.14], 0.1, 0.01)
    obj.update([0.012, 0.01, -0.10], 0.1, 0.01)
    assert np.allclose(obj.position, [0.010, 0.01, -0.10])


def test_release_in_air_falls_and_lands():
    obj = make_obj()
    obj.update([0, 0, -0.14], 0.8, 0.01)
    obj.update([0, 0, -0.14], 0.1, 0.01)
    obj.update([0, 0, -0.10], 0.1, 0.01)        # felemel
    state, ev = obj.update([0, 0, -0.10], 0.8, 0.01)  # elenged
    assert state == FALLING and ev == 'released'
    for _ in range(1000):
        state, ev = obj.update([0, 0, -0.10], 0.8, 0.01)
        if ev == 'landed':
            break
    assert state == FREE
    assert obj.position[2] == pytest.approx(-0.14)


def test_cannot_drag_grasped_object():
    obj = make_obj()
    obj.update([0, 0, -0.14], 0.8, 0.01)
    obj.update([0, 0, -0.14], 0.1, 0.01)
    assert obj.set_position([1, 1, 1]) is False
    obj.drop()
    assert obj.set_position([0.01, 0.01, -0.14]) is True


def test_hysteresis_validation():
    with pytest.raises(ValueError):
        GraspableObject([0, 0, 0], jaw_closed=0.6, jaw_open=0.5)


# ------------------------------------------- teljes pick & place, ROS nelkul
def _simulate_pick_place(obj_start, place, lag_steps=0):
    """A psm_pick_place mozgaslogikajat es a fake PSM-et utanozza."""
    from dvrk_interactive_marker.pick_place_plan import plan_pick_place
    obj = GraspableObject(obj_start, floor_z=-0.14)
    cmd_pos, cmd_jaw = np.array([0.0, 0.0, -0.12]), 0.0
    history = [(cmd_pos.copy(), cmd_jaw)] * (lag_steps + 1)
    dt = 0.01

    def step(pos, jaw):
        history.append((pos.copy(), jaw))
        meas_pos, meas_jaw = history[-1 - lag_steps]   # kesleltetett "mert" ertek
        obj.update(meas_pos, meas_jaw, dt)

    for _name, kind, target in plan_pick_place(obj_start, place):
        if kind == 'tcp':
            for p in linear_trajectory(cmd_pos, target, 0.02, dt):
                cmd_pos = p
                step(cmd_pos, cmd_jaw)
        else:
            for a in scalar_trajectory(cmd_jaw, target, 1.0, dt):
                cmd_jaw = a
                step(cmd_pos, cmd_jaw)
            for _ in range(30):          # settle_time = 0.3 s
                step(cmd_pos, cmd_jaw)
    for _ in range(200):
        step(cmd_pos, cmd_jaw)
    return obj


def test_full_pick_place_moves_object_to_target():
    obj = _simulate_pick_place([-0.05, 0.08, -0.14], [0.03, 0.05, -0.14])
    assert obj.state == FREE
    assert np.allclose(obj.position, [0.03, 0.05, -0.14], atol=1e-6)


def test_full_pick_place_with_measurement_lag():
    obj = _simulate_pick_place([-0.05, 0.08, -0.14], [0.03, 0.05, -0.14], lag_steps=5)
    assert obj.state == FREE
    assert np.allclose(obj.position, [0.03, 0.05, -0.14], atol=1e-3)


def test_place_higher_than_floor_object_falls_to_floor():
    obj = _simulate_pick_place([-0.05, 0.08, -0.14], [0.0, 0.0, -0.12])
    assert obj.state == FREE
    assert obj.position[2] == pytest.approx(-0.14)