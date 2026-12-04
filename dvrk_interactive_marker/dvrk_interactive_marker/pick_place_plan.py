
import numpy as np


def plan_pick_place(pick, place, approach_height=0.02,
                    jaw_open=0.8, jaw_closed=0.0):
    pick = np.asarray(pick, dtype=float).reshape(3)
    place = np.asarray(place, dtype=float).reshape(3)
    up = np.array([0.0, 0.0, approach_height])
    return [
        ('open_jaw',       'jaw', jaw_open),
        ('approach_pick',  'tcp', pick + up),     # a targy fole
        ('descend_pick',   'tcp', pick),          # le a targyhoz
        ('grasp',          'jaw', jaw_closed),    # megfog
        ('lift',           'tcp', pick + up),     # felemel
        ('approach_place', 'tcp', place + up),    # a cel fole
        ('descend_place',  'tcp', place),         # le a celhoz
        ('release',        'jaw', jaw_open),      # elenged
        ('retreat',        'tcp', place + up),    # el a targytol
    ]