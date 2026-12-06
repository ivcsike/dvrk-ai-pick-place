"""A szimulacio ROS nelkuli "magja".

Ket dolog van benne:

* ``PsmCore``: a fake PSM mozgasa (a parancsot sebessegkorlattal koveti).
  Ezt hasznalja a ``fake_psm.py`` node is, igy a ROS-os es a ROS nelkuli
  szimulacio garantaltan ugyanugy szamol.
* ``simulate_pick_place``: a teljes pick & place lefuttatasa ROS nelkul,
  ugyanazokkal a fazisokkal es trajektoriakkal, mint a ``psm_pick_place``.

Mire jo: tesztekhez, a tanito adatok gyartasahoz, es kesobb az RL
kornyezethez (ott ezerszer gyorsabban kell futnia, mint valos idoben).
"""

import numpy as np

from dvrk_interactive_marker.grasp_logic import GraspableObject
from dvrk_interactive_marker.pick_place_plan import plan_pick_place
from dvrk_interactive_marker.trajectory import (linear_trajectory,
                                                scalar_trajectory)


class PsmCore:
    """A PSM egyszeru kinematikai modellje: pozicio + pofaszog, sebessegkorlattal."""

    def __init__(self, position=(0.0, 0.0, -0.12), jaw=0.0,
                 max_speed=0.2, max_jaw_speed=4.0):
        self.pos = np.asarray(position, dtype=float).reshape(3).copy()
        self.jaw = float(jaw)
        self.pos_cmd = self.pos.copy()
        self.jaw_cmd = self.jaw
        self.max_speed = max_speed          # m/s
        self.max_jaw_speed = max_jaw_speed  # rad/s

    def command(self, position=None, jaw=None):
        """Uj celertek (ez felel meg a servo_cp / jaw/servo_jp uzenetnek)."""
        if position is not None:
            self.pos_cmd = np.asarray(position, dtype=float).reshape(3).copy()
        if jaw is not None:
            self.jaw_cmd = float(jaw)

    def step(self, dt):
        """Egy idolepes: a parancs fele legfeljebb max_speed*dt-t lep."""
        max_step = self.max_speed * dt
        err = self.pos_cmd - self.pos
        dist = np.linalg.norm(err)
        self.pos = self.pos_cmd.copy() if dist <= max_step \
            else self.pos + err / dist * max_step

        max_jaw_step = self.max_jaw_speed * dt
        jerr = self.jaw_cmd - self.jaw
        self.jaw = self.jaw_cmd if abs(jerr) <= max_jaw_step \
            else self.jaw + np.sign(jerr) * max_jaw_step
        return self.pos, self.jaw


def simulate_pick_place(obj_start, place, obj=None, lag_steps=0, pick_offset=(0, 0, 0),
                        speed=0.02, jaw_speed=1.0, dt=0.01, settle_steps=30):
    """A psm_pick_place mozgaslogikajat futtatja le ROS nelkul.

    :param obj: sajat GraspableObject (pl. tanult megfogassal); ha None, alapertelmezett
    :param lag_steps: ennyi lepessel kesik a "mert" ertek a parancshoz kepest
    :param pick_offset: a megfogasi pont hibaja (pl. kalibracios hiba), m
    :return: a targy (GraspableObject) a futas vegen
    """
    if obj is None:
        obj = GraspableObject(obj_start, floor_z=-0.14)
    cmd_pos, cmd_jaw = np.array([0.0, 0.0, -0.12]), 0.0
    history = [(cmd_pos.copy(), cmd_jaw)] * (lag_steps + 1)

    def step(pos, jaw):
        history.append((pos.copy(), jaw))
        meas_pos, meas_jaw = history[-1 - lag_steps]   # kesleltetett "mert" ertek
        obj.update(meas_pos, meas_jaw, dt)

    pick = np.asarray(obj_start, float) + np.asarray(pick_offset, float)
    for _name, kind, target in plan_pick_place(pick, place):
        if kind == 'tcp':
            for p in linear_trajectory(cmd_pos, target, speed, dt):
                cmd_pos = p
                step(cmd_pos, cmd_jaw)
        else:
            for a in scalar_trajectory(cmd_jaw, target, jaw_speed, dt):
                cmd_jaw = a
                step(cmd_pos, cmd_jaw)
            for _ in range(settle_steps):
                step(cmd_pos, cmd_jaw)
    for _ in range(200):
        step(cmd_pos, cmd_jaw)
    return obj
