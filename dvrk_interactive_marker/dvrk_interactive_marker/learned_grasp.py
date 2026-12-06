"""A betanitott megfogas-felismero futtatasa, CSAK numpy-val.

A tanitas scikit-learn-nel tortenik (train_grasp_model.py), de a futo ROS
node-nak nem kell a scikit-learn: a halo sulyait egy .npz fajlba mentjuk,
es itt kezzel szamoljuk ki a kimenetet. Egy neuralis halo "futtatasa"
ugyanis csak matrixszorzas + aktivacios fuggveny, retegenkent.
"""

import os

import numpy as np


class GraspClassifier:
    """Kis neuralis halo (MLP): bemenet a targy - TCP vektor (m), kimenet a
    megfogas valoszinusege."""

    def __init__(self, mean, scale, weights, biases, threshold=0.5):
        self.mean = np.asarray(mean, float)
        self.scale = np.asarray(scale, float)
        self.weights = [np.asarray(w, float) for w in weights]
        self.biases = [np.asarray(b, float) for b in biases]
        self.threshold = threshold

    @classmethod
    def load(cls, path, threshold=0.5):
        data = np.load(path)
        n = int(data['n_layers'])
        return cls(data['mean'], data['scale'],
                   [data[f'W{i}'] for i in range(n)],
                   [data[f'b{i}'] for i in range(n)], threshold)

    def save(self, path):
        arrays = {'mean': self.mean, 'scale': self.scale,
                  'n_layers': np.array(len(self.weights))}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f'W{i}'], arrays[f'b{i}'] = w, b
        np.savez(path, **arrays)

    def predict_proba(self, rel):
        """rel: (3,) vagy (N, 3) -> valoszinuseg(ek) 0..1 kozott."""
        x = np.atleast_2d(np.asarray(rel, float))
        h = (x - self.mean) / self.scale              # normalizalas (StandardScaler)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.maximum(0.0, h @ w + b)            # rejtett reteg, ReLU
        z = h @ self.weights[-1] + self.biases[-1]    # kimeneti reteg
        p = 1.0 / (1.0 + np.exp(-z[:, 0]))            # szigmoid -> valoszinuseg
        return p[0] if np.ndim(rel) == 1 else p

    def predict(self, rel):
        return self.predict_proba(rel) >= self.threshold


def default_model_path():
    """A telepitett modell helye (share/<csomag>/models), ha nincs, a forrasfa."""
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('dvrk_interactive_marker'),
                            'models', 'grasp_model.npz')
        if os.path.exists(path):
            return path
    except Exception:  # noqa: BLE001 - ROS nelkul (pl. pytest) nincs ament
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, '..', 'models', 'grasp_model.npz')
