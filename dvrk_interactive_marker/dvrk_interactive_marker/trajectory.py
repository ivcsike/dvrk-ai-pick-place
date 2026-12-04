
import math

import numpy as np


def linear_trajectory(start, goal, v, dt):
    if v <= 0 or dt <= 0:
        raise ValueError('v es dt legyen pozitiv')
    start = np.asarray(start, dtype=float).reshape(3)
    goal = np.asarray(goal, dtype=float).reshape(3)
    dist = float(np.linalg.norm(goal - start))
    n = max(1, int(math.ceil(dist / (v * dt))))
    # s = 1/n, 2/n, ..., 1  -> a mozgas aranyos resze
    s = np.arange(1, n + 1, dtype=float) / n
    return start + np.outer(s, goal - start)


def scalar_trajectory(start, goal, omega, dt):
    """Linearis trajektoria egy skalar ertekre (pl. a csipesz pofaszoge, rad).

    :param omega: szogsebesseg (rad/s), > 0
    :return: (N,) numpy tomb, utolso eleme pontosan a goal.
    """
    if omega <= 0 or dt <= 0:
        raise ValueError('omega es dt legyen pozitiv')
    dist = abs(goal - start)
    n = max(1, int(math.ceil(dist / (omega * dt))))
    s = np.arange(1, n + 1, dtype=float) / n
    return start + s * (goal - start)


def arc_trajectory(center, radius, start_angle, end_angle, z, v, dt):
    """Koriv menti trajektoria a vizszintes (x-y) sikban (6. gyakorlat).

    A pick & place nem hasznalja, de a tananyag 6. feladatat lefedi, es
    bovitesi lehetosegkent jol jon (pl. korbejarni a targyat).
    """
    if radius <= 0:
        raise ValueError('a sugar legyen pozitiv')
    arc_len = abs(end_angle - start_angle) * radius
    n = max(1, int(math.ceil(arc_len / (v * dt))))
    angles = start_angle + (end_angle - start_angle) * np.arange(1, n + 1) / n
    cx, cy = center[0], center[1]
    return np.column_stack([cx + radius * np.cos(angles),
                            cy + radius * np.sin(angles),
                            np.full(n, z, dtype=float)])