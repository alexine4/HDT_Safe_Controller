"""Оцінювання всіх методів на однакових тестових сценаріях.

python src/evaluate.py                 # метрики (паралельно), results/episodes.csv
python src/evaluate.py --latency       # вимірювання затримки (один процес)
"""
import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pybullet as p
import torch
from stable_baselines3 import PPO

import config as C
from env import CobotEnv
from train import conformal_radii


def load(mode, seed, radii):
    env = CobotEnv(mode, radii=radii if mode == "proposed" else None)
    model = None if mode == "ssm" else PPO.load(C.MODELS / f"{mode}_s{seed}", device="cpu")
    return env, model


# пари несуміжних ланок, самоперетин яких можливий
_SELF_PAIRS = [(a, b) for a in ("base_link_inertia", "shoulder_link")
               for b in ("forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link")]
_SELF_PAIRS += [("upper_arm_link", b) for b in ("wrist_1_link", "wrist_2_link", "wrist_3_link")]


def self_collides(env):
    """Перевірка фізичної коректності за мешами PyBullet (на метрики безпеки людини не впливає)."""
    if not hasattr(env, "link_ids"):
        env.link_ids = {p.getJointInfo(env.body, i)[12].decode(): i for i in range(p.getNumJoints(env.body))}
    return any(c[8] < 0 for a, b in _SELF_PAIRS
               for c in p.getClosestPoints(env.body, env.body, 0.0, linkIndexA=env.link_ids[a],
                                           linkIndexB=env.link_ids[b]))


def run_episode(env, model, scenario, check_self=False):
    obs, _ = env.reset(seed=scenario)
    tcp, trace = [env.tcp.copy()], {k: [] for k in ("s_act", "s_p", "d_min", "speed", "si", "stopped", "leg")}
    n = dict(violation=0, critical=0, contact=0, contact_moving=0, stopped=0, self_collision=0)
    lat = {"total": [], "qp": []}
    while True:
        t0 = time.perf_counter()
        action = np.zeros(3) if model is None else model.predict(obs, deterministic=True)[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0
        obs, _, terminated, truncated, info = env.step(action)
        tcp.append(info["tcp"])
        for k in trace:
            trace[k].append(info[k])
        n["violation"] += info["violation"]
        n["critical"] += info["d_min"] < C.D_CRIT
        n["contact"] += info["d_min"] <= 0.0
        n["contact_moving"] += info["d_min"] <= 0.0 and info["closing"] > 0.02
        n["stopped"] += info["stopped"]
        n["self_collision"] += check_self and self_collides(env)
        lat["total"].append(infer_ms + info["control_ms"])
        lat["qp"].append(info["qp_ms"])
        if terminated or truncated:
            break
    pos = np.array([tcp[0]] * 3 + tcp)                     # старт зі стану спокою
    jerk = np.linalg.norm(np.diff(pos, 3, axis=0), axis=1) / C.DT ** 3
    si = np.array(trace["si"])
    row = dict(
        scenario=scenario, success=int(terminated), cycle_time=env.steps * C.DT, steps=env.steps, **n,
        jerk_sq=float(np.sum(jerk ** 2)), jerk_n=len(jerk), si_sum=float(si.sum()), si_min=float(si.min()),
        d_min=float(min(trace["d_min"])), speed_max=float(max(trace["speed"])),
    )
    return row, trace, lat


def job(args):
    mode, seed, episodes, radii = args
    torch.set_num_threads(1)
    env, model = load(mode, seed, radii)
    rows, traces = [], {}
    for i in range(episodes):
        row, trace, _ = run_episode(env, model, C.TEST_SEED0 + i, check_self=True)
        rows.append(dict(method=mode, seed=seed, **row))
        if seed == 0:
            traces[i] = {k: np.array(v) for k, v in trace.items()}
    failures = env.shield.failures if env.shield else 0
    env.close()
    return mode, seed, rows, traces, failures


def evaluate(episodes, workers):
    radii = conformal_radii()
    jobs = [("ssm", 0, episodes, radii)]
    jobs += [(m, s, episodes, radii) for m in ("drl", "cbf", "proposed") for s in C.TRAIN_SEEDS]
    rows, traces, failures = [], {}, {}
    with ProcessPoolExecutor(workers) as ex:
        for mode, seed, r, t, f in ex.map(job, jobs):
            rows += r
            failures[f"{mode}_s{seed}"] = f
            if seed == 0:
                traces[mode] = t
            print("done", mode, seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "episodes.csv", index=False)

    # показовий сценарій обирається лише за базовим методом SSM: була захисна зупинка,
    # а тривалість циклу - медіанна серед таких епізодів
    ssm = df[(df.method == "ssm") & (df.stopped > 0) & (df.success == 1)].sort_values(["cycle_time", "scenario"])
    idx = int(ssm.iloc[len(ssm) // 2].scenario - C.TEST_SEED0)
    np.savez(C.RESULTS / "trace.npz", scenario=C.TEST_SEED0 + idx,
             **{f"{m}__{k}": v for m, t in traces.items() for k, v in t[idx].items()})

    env = CobotEnv("ssm", human=False)
    free = [run_episode(env, None, C.TEST_SEED0 + i)[0]["cycle_time"] for i in range(100)]
    env.close()
    (C.RESULTS / "eval_meta.json").write_text(json.dumps(
        {"cycle_time_no_human": float(np.mean(free)), "qp_failures": failures, "trace_scenario": C.TEST_SEED0 + idx},
        indent=2), encoding="utf-8")


def latency(episodes=40):
    torch.set_num_threads(1)
    radii = conformal_radii()
    out = {"machine": f"{platform.processor()}, {platform.system()} {platform.release()}, Python {platform.python_version()}, 1 потік CPU"}
    for mode in C.METHODS:
        env, model = load(mode, 0, radii)
        total, qp = [], []
        for i in range(episodes):
            lat = run_episode(env, model, C.TEST_SEED0 + i)[2]
            total += lat["total"]
            qp += lat["qp"]
        env.close()
        # перші кроки містять одноразову ініціалізацію бібліотек
        total, qp = np.array(total[20:]), np.array(qp[20:])
        out[mode] = dict(
            total_mean=float(total.mean()), total_p99=float(np.quantile(total, 0.99)), total_max=float(total.max()),
            qp_mean=float(qp.mean()), qp_p99=float(np.quantile(qp, 0.99)), qp_max=float(qp.max()), n=len(total),
        )
        print(mode, out[mode], flush=True)
    (C.RESULTS / "latency.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=C.EVAL_EPISODES)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--latency", action="store_true")
    a = ap.parse_args()
    if a.latency:
        latency()
    else:
        evaluate(a.episodes, a.workers)
