"""A tanult megfogas-felismero tesztjei (ROS nelkul): python3 -m pytest test/"""

import os

import numpy as np
import pytest

from dvrk_interactive_marker.grasp_logic import FREE, GRASPED, GraspableObject
from dvrk_interactive_marker.grasp_oracle import (generate_dataset,
                                                  rule_grasp, true_grasp)
from dvrk_interactive_marker.learned_grasp import (GraspClassifier,
                                                   default_model_path)
from dvrk_interactive_marker.sim_core import PsmCore, simulate_pick_place

MODEL = default_model_path()
needs_model = pytest.mark.skipif(not os.path.exists(MODEL),
                                 reason='nincs betanitott modell (train_grasp_model)')

OBJ, PLACE = [-0.05, 0.08, -0.14], [0.03, 0.05, -0.14]


# ------------------------------------------------------------- sim_core
def test_psm_core_respects_speed_limit():
    core = PsmCore([0, 0, 0], max_speed=0.2)
    core.command(position=[1, 0, 0])
    pos, _ = core.step(0.01)
    assert np.allclose(pos, [0.002, 0, 0])


def test_psm_core_jaw_reaches_command():
    core = PsmCore(jaw=0.0, max_jaw_speed=4.0)
    core.command(jaw=0.8)
    for _ in range(100):
        _, jaw = core.step(0.01)
    assert jaw == pytest.approx(0.8)


# --------------------------------------------------------------- valosag
def test_oracle_geometry():
    assert true_grasp([0, 0, 0])
    assert not true_grasp([0, 0, -0.006])     # a hegy 6 mm-rel a targy folott
    assert not true_grasp([0, 0.005, 0])      # oldalt, a pofak vastagsaga iranyaban
    assert true_grasp([0.0045, 0.0025, 0.0055])  # sarok: a 8 mm-es gombon kivul van


def test_rule_and_reality_disagree_somewhere():
    X, y = generate_dataset(n=5000, noise_std=0.0, seed=1)
    assert np.mean(rule_grasp(X) != y.astype(bool)) > 0.05


# ----------------------------------------------------- numpy-s futtatas
def test_classifier_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    clf = GraspClassifier(np.zeros(3), np.ones(3),
                          [rng.normal(size=(3, 4)), rng.normal(size=(4, 1))],
                          [rng.normal(size=4), rng.normal(size=1)])
    path = tmp_path / 'm.npz'
    clf.save(path)
    clf2 = GraspClassifier.load(path)
    x = rng.normal(size=(10, 3))
    assert np.allclose(clf.predict_proba(x), clf2.predict_proba(x))
    assert np.ndim(clf.predict_proba(x[0])) == 0     # egy mintara egy szam


# ------------------------------------------------------ betanitott modell
@needs_model
def test_trained_model_key_points():
    clf = GraspClassifier.load(MODEL)
    assert clf.predict([0, 0, 0])
    assert not clf.predict([0, 0, -0.006])
    assert not clf.predict([0, 0.005, 0])


@needs_model
def test_trained_model_beats_rule():
    clf = GraspClassifier.load(MODEL)
    X, y = generate_dataset(n=5000, seed=123)
    acc_model = np.mean(clf.predict(X) == y.astype(bool))
    acc_rule = np.mean(rule_grasp(X) == y.astype(bool))
    assert acc_model > 0.95 and acc_model > acc_rule


@needs_model
def test_full_pick_place_with_learned_model():
    obj = GraspableObject(OBJ, floor_z=-0.14, classifier=GraspClassifier.load(MODEL))
    obj = simulate_pick_place(OBJ, PLACE, obj=obj)
    assert obj.state == FREE
    assert np.allclose(obj.position, PLACE, atol=1e-6)


@needs_model
def test_pick_too_high_rule_grasps_but_learned_does_not():
    """A TCP 6 mm-rel a targy folott zar: a valosagban nem fogja meg.
    A szabaly (8 mm-es gomb) tevesen megfogottnak veszi, a modell nem."""
    offset = [0.0, 0.0, 0.006]
    rule_obj = simulate_pick_place(OBJ, PLACE, pick_offset=offset)
    assert not np.allclose(rule_obj.position, OBJ)          # elvitte (hibasan)

    learned = GraspableObject(OBJ, floor_z=-0.14, classifier=GraspClassifier.load(MODEL))
    learned = simulate_pick_place(OBJ, PLACE, obj=learned, pick_offset=offset)
    assert learned.state == FREE
    assert np.allclose(learned.position, OBJ)               # a helyen maradt


def test_classifier_is_used_by_state_machine():
    class Never:
        def predict(self, _rel):
            return False
    obj = GraspableObject([0, 0, -0.14], classifier=Never())
    obj.update([0, 0, -0.14], 0.8, 0.01)
    state, _ = obj.update([0, 0, -0.14], 0.1, 0.01)
    assert state != GRASPED


# -------------------------------------------------- tanitas (kis meretben)
def test_training_smoke():
    pytest.importorskip('sklearn')
    from dvrk_interactive_marker.train_grasp_model import train
    clf, (X_te, y_te) = train(n=3000, hidden=(8,))
    assert np.mean(clf.predict(X_te) == y_te.astype(bool)) > 0.85
