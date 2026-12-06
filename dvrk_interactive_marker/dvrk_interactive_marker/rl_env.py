"""Megerositeses tanulas (RL): a "tanulopalya", ROS nelkul.

A feladat: a csipesz vigye at a gombot a lerakasi celra. Senki nem mondja meg,
hogyan; az agens (a neuralis halo) minden lepesben csak ennyit lat es dont:

  MEGFIGYELES (11 szam)                     CSELEKVES (4 szam, mind -1..1)
    TCP pozicio (3)                           dx, dy, dz  -> legfeljebb 2 mm / lepes
    pofaszog (1)                              csipesz: > 0 nyit, <= 0 zar
    targy - TCP (3)
    cel - targy (3)
    meg van-e fogva (1)

es egy szamot kap vissza, a JUTALMAT. Ebbol tanulja meg, mi a jo viselkedes.

A szimulacio ugyanaz, mint a ROS-os rendszerben: sim_core.PsmCore mozgatja a
csipeszt, es grasp_logic.GraspableObject dont a megfogasrol (alapbol a
BETANITOTT neuralis halonkkal, igy a ket AI-resz egymasra epul).

Ez a fajl NEM fugg a gymnasium-tol vagy a PyTorch-tol: tesztelheto barhol.
A gymnasium-os "burok" a train_rl.py-ban van.
"""

import numpy as np

from dvrk_interactive_marker.grasp_logic import FREE, GRASPED, GraspableObject
from dvrk_interactive_marker.sim_core import PsmCore

OBS_DIM = 11
ACT_DIM = 4


class TaskConfig:
    """A feladat parameterei (m, s, rad). A ROS-os rl_pilot ugyanezeket hasznalja."""
    dt = 0.05                  # s, egy dontes ideje (20 Hz)
    max_step = 0.002           # m, ennyit mozdulhat a TCP egy lepesben tengelyenkent
    jaw_open = 0.8             # rad
    jaw_closed = 0.0           # rad
    floor_z = -0.14            # m, a targy kozepenek legalso helye (a talca)
    tcp_z_min = -0.146         # m, a TCP ennel lejjebb nem mehet (talca)
    tcp_z_max = -0.09          # m
    # a talca (munkater) x-y hatarai, ezen belul vannak a targyak es a TCP
    x_range = (-0.09, 0.07)
    y_range = (-0.015, 0.145)
    spawn_x = (-0.07, 0.05)    # ide kerulhet a targy es a cel
    spawn_y = (0.005, 0.125)
    min_goal_dist = 0.03       # m, a cel legalabb ennyire legyen a targytol
    home = (0.0, 0.0, -0.12)
    success_tol = 0.004        # m, ennyire kell a celhoz tenni a targyat
    max_steps = 400            # 20 s
    obs_scale = 20.0           # m -> kb. -1..1 (5 cm = 1)


def make_observation(tcp, jaw, obj_pos, goal, grasped, cfg=TaskConfig):
    """A megfigyeles-vektor. Kozos a tanitasnal es a ROS-os futtatasnal."""
    s = cfg.obs_scale
    tcp = np.asarray(tcp, float)
    obj_pos = np.asarray(obj_pos, float)
    goal = np.asarray(goal, float)
    return np.concatenate([
        (tcp - np.array(cfg.home)) * s,
        [jaw],
        (obj_pos - tcp) * s,
        (goal - obj_pos) * s,
        [1.0 if grasped else 0.0],
    ]).astype(np.float32)


def action_to_command(action, cmd_pos, cfg=TaskConfig):
    """Cselekves -> uj TCP celpont es pofaszog. Kozos a tanitasnal es a ROS-nal."""
    a = np.clip(np.asarray(action, float), -1.0, 1.0)
    new = np.asarray(cmd_pos, float) + a[:3] * cfg.max_step
    new[0] = np.clip(new[0], *cfg.x_range)
    new[1] = np.clip(new[1], *cfg.y_range)
    new[2] = np.clip(new[2], cfg.tcp_z_min, cfg.tcp_z_max)
    jaw = cfg.jaw_open if a[3] > 0 else cfg.jaw_closed
    return new, jaw


class PickPlaceTask:
    """A pick & place mint RL feladat. Felulete: reset() es step(), mint a gymnasium-ban."""

    def __init__(self, classifier=None, cfg=TaskConfig, seed=None):
        self.cfg = cfg
        self.classifier = classifier          # None: kezzel irt szabaly
        self.rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- reset
    def reset(self, seed=None, obj_pos=None, goal=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        if obj_pos is None:
            obj_pos = [self.rng.uniform(*c.spawn_x), self.rng.uniform(*c.spawn_y), c.floor_z]
        if goal is None:
            while True:
                goal = [self.rng.uniform(*c.spawn_x), self.rng.uniform(*c.spawn_y), c.floor_z]
                if np.linalg.norm(np.subtract(goal, obj_pos)[:2]) >= c.min_goal_dist:
                    break
        self.goal = np.asarray(goal, float)
        self.obj = GraspableObject(obj_pos, floor_z=c.floor_z, classifier=self.classifier)
        start = np.array(c.home) + self.rng.uniform(-0.01, 0.01, 3)
        self.psm = PsmCore(start, jaw=0.0)
        self.cmd_pos = start.copy()
        self.steps = 0
        self.grasp_bonus_given = False
        self.prev_potential = self._potential()
        return self._obs(), {}

    # ----------------------------------------------------------------- step
    def step(self, action):
        c = self.cfg
        self.cmd_pos, jaw_cmd = action_to_command(action, self.cmd_pos, c)
        self.psm.command(self.cmd_pos, jaw_cmd)
        tcp, jaw = self.psm.step(c.dt)
        state, event = self.obj.update(tcp, jaw, c.dt)
        # ha esik, hagyjuk lepottyanni (az eses nem fuggg a cselekvestol)
        while self.obj.state not in (FREE, GRASPED):
            state, _ = self.obj.update(tcp, jaw, c.dt)
        self.steps += 1

        # ------------------------------------------------------- JUTALOM
        # 1) haladas: potencial-alapu formalas (mennyivel kerultunk kozelebb)
        pot = self._potential()
        reward = 100.0 * (pot - self.prev_potential)      # kb. +1 pont / cm
        self.prev_potential = pot
        # 2) az elso sikeres megfogas jutalma
        if event == 'grasped' and not self.grasp_bonus_given:
            reward += 2.0
            self.grasp_bonus_given = True
        # 3) ha nem a celnal engedi el, buntetes
        if event == 'released' and not self._at_goal():
            reward -= 1.0
        # 4) minden lepes kicsit "kerul" -> siessen
        reward -= 0.01

        success = state == FREE and self._at_goal()
        if success:
            reward += 10.0
        terminated = success
        truncated = self.steps >= c.max_steps
        info = {'success': success, 'grasped': state == GRASPED}
        return self._obs(), float(reward), terminated, truncated, info

    # ---------------------------------------------------------------- belso
    def _potential(self):
        """Minel nagyobb, annal jobb: -(TCP-targy tavolsag) - 2 * (targy-cel tavolsag)."""
        tcp = self.psm.pos
        d_tcp_obj = np.linalg.norm(self.obj.position - tcp)
        d_obj_goal = np.linalg.norm(self.obj.position - self.goal)
        return -d_tcp_obj - 2.0 * d_obj_goal

    def _at_goal(self):
        d = self.obj.position - self.goal
        return (np.linalg.norm(d[:2]) <= self.cfg.success_tol
                and abs(d[2]) <= 0.001)

    def _obs(self):
        return make_observation(self.psm.pos, self.psm.jaw, self.obj.position,
                                self.goal, self.obj.state == GRASPED, self.cfg)


def expert_action(task):
    """Kezzel irt "szakerto" a TESZTEKHEZ: igazolja, hogy a feladat megoldhato.
    (Az RL agens ezt nem latja, magatol kell rajonnie.)"""
    c = task.cfg
    tcp, jaw = task.psm.pos, task.psm.jaw
    obj, goal = task.obj.position, task.goal
    grasped = task.obj.state == GRASPED
    above = 0.015

    def go(target):
        return np.clip((np.asarray(target) - tcp) / c.max_step, -1, 1)

    if not grasped:
        d_xy = np.linalg.norm((obj - tcp)[:2])
        if d_xy > 0.001:                             # a targy fole
            tgt = [obj[0], obj[1], obj[2] + above]
            return np.r_[go(tgt), 1.0]
        if jaw < c.jaw_open - 0.05 and tcp[2] > obj[2] + 0.002:
            return np.r_[0, 0, 0, 1.0]              # nyit
        if abs(tcp[2] - obj[2]) > 0.0005:            # le
            return np.r_[go(obj), 1.0]
        return np.r_[0, 0, 0, -1.0]                  # zar
    if np.linalg.norm((goal - tcp)[:2]) > 0.001:     # fel es a cel fole
        tgt = [goal[0], goal[1], goal[2] + above]
        if tcp[2] < goal[2] + above - 0.001:
            tgt = [tcp[0], tcp[1], goal[2] + above]
        return np.r_[go(tgt), -1.0]
    if abs(tcp[2] - goal[2]) > 0.0005:               # le
        return np.r_[go(goal), -1.0]
    return np.r_[0, 0, 0, 1.0]                       # elenged
