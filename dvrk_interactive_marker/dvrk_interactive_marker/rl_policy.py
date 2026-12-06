"""A betanitott RL "pilota" futtatasa CSAK numpy-val.

A tanitas PyTorch-csal (stable-baselines3) tortenik, de a ROS node-nak nem
kell a PyTorch: a policy-halo sulyait .npz fajlba mentjuk, es itt kezzel
szamoljuk ki a cselekvest (matrixszorzas + tanh retegenkent), ugyanugy,
mint a megfogas-felismeronel (learned_grasp.py).
"""

import os

import numpy as np


class RlPolicy:
    """MLP: megfigyeles (11) -> rejtett retegek (tanh) -> cselekves (4), -1..1 kozott."""

    def __init__(self, weights, biases):
        self.weights = [np.asarray(w, float) for w in weights]   # (be, ki) alaku matrixok
        self.biases = [np.asarray(b, float) for b in biases]

    @classmethod
    def load(cls, path):
        data = np.load(path)
        n = int(data['n_layers'])
        return cls([data[f'W{i}'] for i in range(n)], [data[f'b{i}'] for i in range(n)])

    def save(self, path):
        arrays = {'n_layers': np.array(len(self.weights))}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f'W{i}'], arrays[f'b{i}'] = w, b
        np.savez(path, **arrays)

    def act(self, obs):
        h = np.asarray(obs, float)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.tanh(h @ w + b)                    # rejtett reteg
        a = h @ self.weights[-1] + self.biases[-1]    # kimenet: a cselekvesek atlaga
        return np.clip(a, -1.0, 1.0)                  # determinisztikus: az atlagot hasznaljuk


def default_policy_path():
    """A telepitett policy helye (share/<csomag>/models), ha nincs, a forrasfa."""
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('dvrk_interactive_marker'),
                            'models', 'rl_policy.npz')
        if os.path.exists(path):
            return path
    except Exception:  # noqa: BLE001 - ROS nelkul nincs ament
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, '..', 'models', 'rl_policy.npz')
