"""A "valosag" a tanitashoz: mikor fogna meg TENYLEG a csipesz a targyat.

A szimulatorban nincs fizika, ezert a valodi eredmenyt egy egyszerusitett
csipesz-geometriaval helyettesitjuk. A csipesz lefele nez (a fake PSM-ben
mindig ugyanabban az orientacioban), a TCP a pofak hegye:

    x irany: ebben az iranyban nyilnak a pofak -> itt toleransabb (+-5 mm)
    y irany: a pofak vastagsaga              -> itt szigorubb  (+-3 mm)
    z irany: a pofak a hegytol FELFELE nyulnak -> a targy kozepe a hegynel
             legfeljebb 2 mm-rel lehet lejjebb, es legfeljebb 6 mm-rel feljebb

A kezzel irt szabaly ehelyett egy 8 mm sugaru gombot nez a TCP korul. Ez nehol
tul engedekeny (pl. ha a hegy 6 mm-rel a targy FOLOTT van, a szabaly szerint
megfogja, pedig a pofak a targy felett zarodnak ossze), nehol tul szigoru.

Ezt a fuggvenyt CSAK a tanito adatok cimkezesere hasznaljuk. A futo rendszer
nem ismeri: a modellnek a (zajos) mert adatokbol kell megtanulnia.
Valodi robotnal a cimke a kiserlet eredmenye lenne (felemeleskor jott-e a targy).
"""

import numpy as np

HALF_OPENING_X = 0.005   # m
HALF_WIDTH_Y = 0.003     # m
DZ_MIN = -0.002          # m, a targy kozepe ennyivel lehet a hegy alatt
DZ_MAX = 0.006           # m, es ennyivel felette (a pofak hossza menten)


def true_grasp(rel):
    """rel = targy - TCP (valodi, zajmentes), alakja (3,) vagy (N, 3).
    Visszater: bool vagy bool tomb."""
    rel = np.asarray(rel, dtype=float)
    dx, dy, dz = rel[..., 0], rel[..., 1], rel[..., 2]
    return ((np.abs(dx) <= HALF_OPENING_X)
            & (np.abs(dy) <= HALF_WIDTH_Y)
            & (dz >= DZ_MIN) & (dz <= DZ_MAX))


def rule_grasp(rel, grasp_radius=0.008):
    """A mostani kezzel irt szabaly, osszehasonlitashoz."""
    return np.linalg.norm(np.asarray(rel, dtype=float), axis=-1) <= grasp_radius


def generate_dataset(n=60000, box=0.010, noise_std=0.0005, seed=0):
    """Veletlen megfogasi kiserletek.

    Minden kiserletben a TCP valahol a targy kozeleben zarja a csipeszt.
    X: a MERT relativ pozicio (targy - mert TCP), meresi zajjal
    y: 1, ha a valosagban megfogta volna, kulonben 0

    :param box: a TCP ekkora (+-box) kockaban lehet a targyhoz kepest, m
    :param noise_std: a TCP-meres zajanak szorasa, m
    """
    rng = np.random.default_rng(seed)
    rel_true = rng.uniform(-box, box, size=(n, 3))
    labels = true_grasp(rel_true).astype(int)
    rel_measured = rel_true + rng.normal(0.0, noise_std, size=(n, 3))
    return rel_measured, labels
