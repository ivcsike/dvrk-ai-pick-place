"""A megfogas-felismero tanitasa. Egyszer kell lefuttatni, ROS nem kell hozza.

    cd ~/ros2_ws/src/dvrk_marker_project/dvrk_interactive_marker
    python3 -m dvrk_interactive_marker.train_grasp_model

Lepesei:
  1. adatgyartas: veletlen megfogasi kiserletek zajos meressel (grasp_oracle)
  2. tanitas: StandardScaler + MLPClassifier (scikit-learn)
  3. kiertekeles kulon teszt adaton: a kezzel irt szabaly vs. a tanult modell
  4. mentes: models/grasp_model.npz (a sulyok) es models/grasp_model.png (abra)
"""

import argparse
import os

import numpy as np

from dvrk_interactive_marker.grasp_oracle import (generate_dataset,
                                                  rule_grasp, true_grasp)
from dvrk_interactive_marker.learned_grasp import GraspClassifier


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tp = np.sum(y_true & y_pred)
    fp = np.sum(~y_true & y_pred)      # azt hitte, megfogta, pedig nem
    fn = np.sum(y_true & ~y_pred)      # megfogta volna, de nem hitte el
    return {'pontossag': np.mean(y_true == y_pred),
            'hamis_megfogas': fp / max(1, np.sum(~y_true)),
            'elszalasztott': fn / max(1, np.sum(y_true)),
            'tp': tp, 'fp': fp, 'fn': fn}


def train(n=60000, noise_std=0.0005, seed=0, hidden=(32, 32)):
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    X, y = generate_dataset(n=n, noise_std=noise_std, seed=seed)
    print(f'{n} kiserlet, ebbol {y.mean():.1%} sikeres megfogas. Tanitas...')
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                              random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    mlp = MLPClassifier(hidden_layer_sizes=hidden, activation='relu',
                        max_iter=2000, tol=1e-5, n_iter_no_change=30,
                        random_state=seed)
    mlp.fit(scaler.transform(X_tr), y_tr)

    clf = GraspClassifier(scaler.mean_, scaler.scale_, mlp.coefs_, mlp.intercepts_)
    # a numpy-s futtatas ugyanazt adja, mint a scikit-learn
    assert np.allclose(clf.predict_proba(X_te[:200]),
                       mlp.predict_proba(scaler.transform(X_te[:200]))[:, 1])
    return clf, (X_te, y_te)


def plot(clf, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    g = np.linspace(-0.012, 0.012, 241)
    xx, zz = np.meshgrid(g, g)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (name, idx) in zip(axes, [('x', 0), ('y', 1)]):
        rel = np.zeros((xx.size, 3))
        rel[:, idx] = xx.ravel()
        rel[:, 2] = zz.ravel()
        mm = 1000
        ax.contourf(xx * mm, zz * mm, clf.predict_proba(rel).reshape(xx.shape),
                    levels=20, cmap='Greens', alpha=0.8)
        ax.contour(xx * mm, zz * mm, clf.predict_proba(rel).reshape(xx.shape),
                   levels=[0.5], colors='green', linewidths=2)
        ax.contour(xx * mm, zz * mm, true_grasp(rel).reshape(xx.shape).astype(float),
                   levels=[0.5], colors='black', linestyles='--', linewidths=1.5)
        ax.contour(xx * mm, zz * mm, rule_grasp(rel).reshape(xx.shape).astype(float),
                   levels=[0.5], colors='red', linewidths=1.5)
        ax.set_xlabel(f'targy - TCP, {name} irany (mm)')
        ax.set_ylabel('targy - TCP, z irany (mm)')
        ax.set_title(f'{name}-z metszet')
        ax.set_aspect('equal')
    fig.suptitle('zold: tanult modell (szin = valoszinuseg) | '
                 'fekete szaggatott: valosag | piros: kezzel irt szabaly (8 mm)')
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.normpath(os.path.join(here, '..', 'models', 'grasp_model.npz'))
    ap = argparse.ArgumentParser(description='Megfogas-felismero tanitasa')
    ap.add_argument('--out', default=default_out)
    ap.add_argument('-n', type=int, default=60000, help='kiserletek szama')
    ap.add_argument('--noise', type=float, default=0.0005, help='meresi zaj szorasa (m)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-plot', action='store_true')
    args = ap.parse_args()

    clf, (X_te, y_te) = train(args.n, args.noise, args.seed)
    rows = [('kezzel irt szabaly', metrics(y_te, rule_grasp(X_te))),
            ('tanult modell (MLP)', metrics(y_te, clf.predict(X_te))),
            # felso korlat: a pontos geometria, de a zajos meresre alkalmazva
            ('(elmeleti maximum)', metrics(y_te, true_grasp(X_te)))]
    print(f'\nKiertekeles {len(y_te)} teszt kiserleten (ezeket a modell nem latta):')
    print(f'{"":22s} {"pontossag":>10s} {"hamis megfogas":>15s} {"elszalasztott":>14s}')
    for name, m in rows:
        print(f'{name:22s} {m["pontossag"]:10.1%} {m["hamis_megfogas"]:15.1%} '
              f'{m["elszalasztott"]:14.1%}')
    print('hamis megfogas: azt hitte, megfogta, pedig nem | '
          'elszalasztott: megfogta volna, de nem ismerte fel')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    clf.save(args.out)
    print(f'\nModell mentve: {args.out}')
    if not args.no_plot:
        png = os.path.splitext(args.out)[0] + '.png'
        plot(clf, png)
        print(f'Abra mentve:  {png}')


if __name__ == '__main__':
    main()
