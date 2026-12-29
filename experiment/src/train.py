"""Навчання PPO. Запуск: python src/train.py --mode drl --seed 0"""
import argparse
import json
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

import config as C
from env import CobotEnv
from human import calibrate_conformal


def conformal_radii():
    """Радіуси калібруються один раз і зберігаються у results/conformal.json."""
    path = C.RESULTS / "conformal.json"
    if path.exists():
        return np.array(json.loads(path.read_text(encoding="utf-8"))["radii"])
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    radii, errors = calibrate_conformal()
    _, test = calibrate_conformal(seed0=C.CALIB_SEED0 + 10_000)
    q = np.quantile(errors, 1 - C.CONF_ALPHA, axis=0)
    path.write_text(json.dumps({
        "tau": C.TAU_PRED, "alpha": C.CONF_ALPHA, "radii": radii.tolist(),
        "coverage_shoulder_elbow_wrist_hand_head": (test <= q).mean(0).tolist(),
    }, indent=2), encoding="utf-8")
    return radii


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["drl", "cbf", "proposed"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=C.TOTAL_STEPS)
    args = ap.parse_args()
    torch.set_num_threads(1)
    radii = conformal_radii()

    name = f"{args.mode}_s{args.seed}"
    C.MODELS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "train").mkdir(parents=True, exist_ok=True)
    env = DummyVecEnv([lambda: CobotEnv(args.mode, radii=radii) for _ in range(C.N_ENVS)])
    env = VecMonitor(env, str(C.RESULTS / "train" / name), info_keywords=("is_success",))
    model = PPO(
        "MlpPolicy", env, learning_rate=C.LR, n_steps=C.N_STEPS, batch_size=C.BATCH,
        gamma=C.GAMMA_RL, policy_kwargs=dict(net_arch=C.NET, log_std_init=-0.5),
        seed=args.seed, device="cpu", verbose=0,
    )
    t0 = time.time()
    model.learn(total_timesteps=args.steps)
    model.save(C.MODELS / name)
    print(f"{name}: {args.steps} кроків за {(time.time() - t0) / 60:.1f} хв", flush=True)


if __name__ == "__main__":
    main()
