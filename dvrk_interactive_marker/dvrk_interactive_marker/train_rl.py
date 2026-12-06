"""Az RL pilota tanitasa PPO-val. ROS nem kell hozza, de PyTorch igen.

    source ~/rl_venv/bin/activate
    cd ~/ros2_ws/src/dvrk_marker_project/dvrk_interactive_marker
    python3 -m dvrk_interactive_marker.train_rl                # alap: 2 millio lepes
    python3 -m dvrk_interactive_marker.train_rl --steps 500000 # rovidebb proba

Kozben kiirja, hany szazalekban sikerul mar a feladat. A legjobb valtozatot
elmenti: models/rl_policy.npz (numpy sulyok, ezt hasznalja a ROS node) es
models/rl_ppo.zip (a teljes stable-baselines3 modell, a tanitas folytatasahoz).

PPO (Proximal Policy Optimization): a halo (policy) sok epizodot jatszik le,
utana a jobb jutalmat hozo dontesek valoszinuseget noveli, a rosszakat
csokkenti, de egy lepesben csak kicsit valtoztat ("proximal"), hogy a tanulas
stabil maradjon.
"""

import argparse
import os
import time

import numpy as np

from dvrk_interactive_marker.learned_grasp import (GraspClassifier,
                                                   default_model_path)
from dvrk_interactive_marker.rl_env import ACT_DIM, OBS_DIM, PickPlaceTask
from dvrk_interactive_marker.rl_policy import RlPolicy


def make_gym_env(classifier, seed):
    import gymnasium as gym
    from gymnasium import spaces

    class PickPlaceGym(gym.Env):
        """A PickPlaceTask gymnasium-os burka (ezt erti a stable-baselines3)."""
        metadata = {'render_modes': []}

        def __init__(self):
            self.task = PickPlaceTask(classifier, seed=seed)
            self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            return self.task.reset(seed=seed)

        def step(self, action):
            return self.task.step(action)

    return PickPlaceGym()


def export_policy(model):
    """A stable-baselines3 PPO policy-halojanak sulyai -> RlPolicy (numpy)."""
    import torch.nn as nn
    linears = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)]
    linears.append(model.policy.action_net)
    weights = [m.weight.detach().cpu().numpy().T for m in linears]   # (ki, be) -> (be, ki)
    biases = [m.bias.detach().cpu().numpy() for m in linears]
    return RlPolicy(weights, biases)


def evaluate(policy, classifier, episodes=100, seed=10_000):
    """A numpy-s policy kiprobalasa uj, sosem latott helyzeteken."""
    task = PickPlaceTask(classifier)
    succ, steps = 0, []
    for ep in range(episodes):
        obs, _ = task.reset(seed=seed + ep)
        for _ in range(task.cfg.max_steps):
            obs, _, term, trunc, info = task.step(policy.act(obs))
            if term or trunc:
                break
        succ += info['success']
        if info['success']:
            steps.append(task.steps)
    return succ / episodes, (np.mean(steps) if steps else float('nan'))


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.normpath(os.path.join(here, '..', 'models'))
    ap = argparse.ArgumentParser(description='RL pilota tanitasa (PPO)')
    ap.add_argument('--steps', type=int, default=2_000_000, help='osszes tanito lepes')
    ap.add_argument('--envs', type=int, default=8, help='parhuzamos kornyezetek')
    ap.add_argument('--eval-every', type=int, default=100_000)
    ap.add_argument('--grasp', choices=['learned', 'rule'], default='learned',
                    help='ki dont a megfogasrol a szimulacioban')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=out_dir)
    args = ap.parse_args()

    classifier = GraspClassifier.load(default_model_path()) if args.grasp == 'learned' else None
    env = DummyVecEnv([lambda i=i: make_gym_env(classifier, args.seed + i)
                       for i in range(args.envs)])
    # a jutalmat normalizaljuk (stabilabb tanulas); a megfigyeles mar skalazott
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)

    model = PPO('MlpPolicy', env, seed=args.seed, verbose=0,
                n_steps=1024, batch_size=256, n_epochs=10,
                learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])))

    os.makedirs(args.out, exist_ok=True)
    npz_path = os.path.join(args.out, 'rl_policy.npz')
    best = {'rate': -1.0}
    t0 = time.time()

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval = args.eval_every

        def _on_step(self):
            if self.num_timesteps >= self.next_eval:
                self.next_eval += args.eval_every
                policy = export_policy(self.model)
                rate, steps = evaluate(policy, classifier, episodes=50)
                mark = ''
                if rate > best['rate']:
                    best['rate'] = rate
                    policy.save(npz_path)
                    self.model.save(os.path.join(args.out, 'rl_ppo.zip'))
                    mark = '  <- uj legjobb, mentve'
                print(f'{self.num_timesteps:>9,d} lepes | {time.time() - t0:6.0f} s | '
                      f'siker: {rate:5.0%} | atlag {steps:5.0f} lepes/epizod{mark}',
                      flush=True)
            return True

    print(f'PPO tanitas: {args.steps:,} lepes, {args.envs} kornyezet, '
          f'megfogas: {args.grasp}. Kiertekeles {args.eval_every:,} lepesenkent.\n')
    model.learn(total_timesteps=args.steps, callback=Progress())

    print(f'\nKesz ({time.time() - t0:.0f} s). A legjobb siker 50 epizodon: {best["rate"]:.0%}')
    if best['rate'] >= 0:
        rate, steps = evaluate(RlPolicy.load(npz_path), classifier, episodes=200, seed=50_000)
        print(f'Vegso teszt 200 uj epizodon: siker {rate:.0%}, atlag {steps:.0f} lepes '
              f'({steps * 0.05:.1f} s)')
        print(f'Policy: {npz_path}')


if __name__ == '__main__':
    main()
