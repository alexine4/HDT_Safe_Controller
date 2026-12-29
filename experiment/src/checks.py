"""Correctness checks for the test bench. Usage: python src/checks.py"""
import numpy as np
import pybullet as p

import config as C
from env import CobotEnv
from human import HDT, HumanMotion, calibrate_conformal
from robot import Q_REF, R_TOOL_DOWN, UR5e
from safety import segment_closest


def main():
    rng = np.random.default_rng(0)
    env = CobotEnv("drl")
    rob = env.robot
    tool0 = [i for i in range(p.getNumJoints(env.body)) if p.getJointInfo(env.body, i)[12] == b"tool0"][0]

    # 1. forward kinematics vs PyBullet
    err = 0.0
    for _ in range(200):
        env.q = rng.uniform(-3, 3, 6)
        env._place_robot()
        pb = np.array(p.getLinkState(env.body, tool0, computeForwardKinematics=1)[4])
        err = max(err, np.linalg.norm(pb - rob.fk(env.q)[2]))
    print(f"FK: max похибка проти PyBullet = {err * 1000:.4f} мм")

    # 2. Jacobian vs numerical derivative
    q = rng.uniform(-2, 2, 6)
    J = rob.point_jacobians(*rob.fk(q)[:2], rob.fk(q)[2][None], [5])[0]
    Jn = np.column_stack([(rob.fk(q + 1e-6 * e)[2] - rob.fk(q - 1e-6 * e)[2]) / 2e-6 for e in np.eye(6)])
    print(f"Jacobian: max похибка = {np.abs(J - Jn).max():.2e}")

    # 3. segment-to-segment distance vs brute force
    worst = 0.0
    s = np.linspace(0, 1, 401)
    for _ in range(300):
        a0, a1, b0, b1 = rng.uniform(-1, 1, (4, 3))
        if rng.random() < 0.2:
            b1 = b0.copy()
        pa, pb, _ = segment_closest(a0[None], a1[None], b0[None], b1[None])
        brute = np.linalg.norm((a0 + s[:, None] * (a1 - a0))[:, None] - (b0 + s[:, None] * (b1 - b0))[None], axis=2).min()
        worst = max(worst, np.linalg.norm(pa - pb) - brute)
    print(f"Segment distance: max перевищення над перебором = {worst:.2e} м")

    # 4. shield capsules vs meshes (the distance to a mesh must not be smaller than to its capsule)
    print("Радіуси капсул ланок, м:", rob.cap_r.round(3))
    ball = p.createMultiBody(0, p.createCollisionShape(p.GEOM_SPHERE, radius=0.05), -1, [0, 0, 0])
    gaps = []
    for _ in range(600):
        env.q = rob.ik(rng.uniform(C.A_LOW, C.B_HIGH), R_TOOL_DOWN, Q_REF, 40)
        env._place_robot()
        c = rng.uniform([0.1, -0.5, 0.0], [0.8, 0.5, 0.8])
        p.resetBasePositionAndOrientation(ball, c.tolist(), [0, 0, 0, 1])
        Rs, os_ = rob.fk(env.q)[:2]
        a, b = rob.capsules(Rs, os_)
        pa, pb, _ = segment_closest(a, b, c[None], c[None])
        d_cap = (np.linalg.norm(pa - pb, axis=-1)[:, 0] - rob.cap_r - 0.05).min()
        d_mesh = min(x[8] for x in p.getClosestPoints(env.body, ball, 3.0) if env.link_of.get(x[3], 0) >= 1)
        gaps.append(d_mesh - d_cap)
    print(f"mesh - capsule: min = {min(gaps) * 1000:.1f} мм (>= 0 означає консервативність), median = {np.median(gaps) * 1000:.1f} мм")

    # 5. IK for start/goal points
    e = []
    for _ in range(200):
        for lo, hi in ((C.A_LOW, C.A_HIGH), (C.B_LOW, C.B_HIGH)):
            t = rng.uniform(lo, hi)
            e.append(np.linalg.norm(rob.fk(rob.ik(t, R_TOOL_DOWN, Q_REF))[2] - t))
    print(f"IK: max похибка = {max(e) * 1000:.3f} мм")

    # 6. human motion and HDT
    hand, speed, est_err = [], [], []
    for ep in range(100):
        m = HumanMotion(ep)
        h = HDT(ep, m.kp)
        for _ in range(500):
            kp, vel = m.step()
            est, _ = h.step(kp)
            hand.append(kp[3])
            speed.append(np.linalg.norm(vel[3]))
            est_err.append(np.linalg.norm(est - kp, axis=1))
    hand, speed, est_err = np.array(hand), np.array(speed), np.array(est_err)
    print("Кисть: min", hand.min(0).round(2), "max", hand.max(0).round(2))
    print(f"Швидкість кисті: median {np.median(speed):.2f}, p95 {np.quantile(speed, .95):.2f}, max {speed.max():.2f} м/с")
    print("RMSE оцінки HDT (плече, лікоть, зап'ястя, кисть, голова), мм:", (np.sqrt((est_err ** 2).mean(0)) * 1000).round(1))
    radii, errors = calibrate_conformal(100)
    _, test = calibrate_conformal(100, seed0=C.TEST_SEED0 + 50_000)
    q = np.quantile(errors, 1 - C.CONF_ALPHA, axis=0)
    print("Конформні радіуси капсул, м:", radii.round(3))
    print("Фактичне покриття на незалежних даних:", (test <= q).mean(0).round(3))
    env.close()


if __name__ == "__main__":
    main()
