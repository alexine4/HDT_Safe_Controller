"""Sensitivity analysis: when does HDT prediction in the shield help?

The same trained 'proposed' policies (5 seeds) are evaluated with and without predictive constraints
for different static margins C and prediction horizons. Evaluation only (no retraining),
on VALIDATION scenarios. Usage: python src/sensitivity.py
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

import config as C
import human
from env import CobotEnv
from evaluate import run_episode

EPISODES = 200
C_VALUES = [0.15, 0.10, 0.05]
TAUS = [None, 0.2, 0.4]          # None - shield without prediction

_predict = human.HDT.predict
# the prediction horizon is read from config at call time, so that it can be changed
human.HDT.predict = lambda self, tau=None: _predict(self, C.TAU_PRED if tau is None else tau)


class Probe(CobotEnv):
    """The policy observation is unchanged (tau=0.2); also records whether prediction has any effect."""

    changed = 0
    total = 0

    def _obs(self):
        saved, C.TAU_PRED = C.TAU_PRED, 0.2
        obs = super()._obs()
        C.TAU_PRED = saved
        return obs

    def control(self, action):
        solve = self.shield.solve

        def probe(H, f, q, tcp, Jv, Rs, os_, now, pred, qd_prev):
            qd = solve(H, f, q, tcp, Jv, Rs, os_, now, pred, qd_prev)
            if pred is not None:
                base = solve(H, f, q, tcp, Jv, Rs, os_, now, None, qd_prev)
                self.changed += int(np.abs(qd - base).max() > 0.02)
            self.total += 1
            return qd

        self.shield.solve = probe
        try:
            return super().control(action)
        finally:
            self.shield.solve = solve


def job(args):
    c_dist, tau, seed, radii = args
    torch.set_num_threads(1)
    C.C_DIST = c_dist
    if tau is not None:
        C.TAU_PRED = tau
    env = Probe("proposed" if tau is not None else "cbf", radii=radii)
    model = PPO.load(C.MODELS / f"proposed_s{seed}", device="cpu")
    rows, over, vmax, n_speed = [], 0, 0.0, 0
    for i in range(EPISODES):
        row, trace, _ = run_episode(env, model, C.VAL_SEED0 + i)
        rows.append(row)
        v = np.array(trace["speed"])
        over += int((v > C.V_MAX + 0.01).sum())
        vmax = max(vmax, float(v.max()))
        n_speed += len(v)
    df = pd.DataFrame(rows)
    steps = df.steps.sum()
    env.close()
    return dict(
        C=c_dist, tau=0.0 if tau is None else tau, seed=seed,
        success=100 * df.success.mean(), cycle_time=df.cycle_time.mean(),
        violation=1000 * df.violation.sum() / steps, critical=1000 * df.critical.sum() / steps,
        contact=1000 * df.contact.sum() / steps,
        pred_active=100 * env.changed / max(env.total, 1),
        speed_over=100 * over / n_speed, speed_max=vmax,
    )


def main():
    radii = {tau: human.calibrate_conformal(100, tau=tau)[0] for tau in TAUS if tau is not None}
    jobs = [(c, t, s, radii.get(t)) for c in C_VALUES for t in TAUS for s in C.TRAIN_SEEDS]
    with ProcessPoolExecutor(16) as ex:
        res = pd.DataFrame(list(ex.map(job, jobs)))
    res.to_csv(C.RESULTS / "sensitivity_per_seed.csv", index=False)
    summary = res.drop(columns="seed").groupby(["C", "tau"]).agg(["mean", "std"])
    summary.to_csv(C.RESULTS / "sensitivity.csv")
    pd.set_option("display.width", 200)
    print(res.groupby(["C", "tau"]).mean().drop(columns="seed").round(3).to_string())
    for c in C_VALUES:
        base = res[(res.C == c) & (res.tau == 0)].set_index("seed")
        for t in TAUS[1:]:
            other = res[(res.C == c) & (res.tau == t)].set_index("seed")
            for m in ("violation", "cycle_time"):
                d = other[m] - base[m]
                print(f"C={c} tau={t} d({m}) = {d.mean():+.3f}; знак однаковий у {max((d > 0).sum(), (d < 0).sum())}/5 seed")


if __name__ == "__main__":
    main()
