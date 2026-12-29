"""Gymnasium environment: UR5e + operator HDT, PyBullet for distances and contacts."""
import time

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces

import config as C
from human import CAPSULE_R, HAND, HDT, HEAD, N_KP, TORSO_A, TORSO_B, HumanMotion, capsule_ends
from robot import Q_REF, R_TOOL_DOWN, UR5e, orientation_error
from safety import (CBFQPShield, capsule_pairs, protective_distance, solve_velocity_qp, ssm_scale,
                    tracking_problem)

OBS_DIM = 47


def _quat_from_z(v):
    """Quaternion that aligns the capsule Z axis with direction v."""
    u = v / max(np.linalg.norm(v), 1e-9)
    w = 1.0 + u[2]
    if w < 1e-8:
        return [1.0, 0.0, 0.0, 0.0]
    q = np.array([-u[1], u[0], 0.0, w])
    return (q / np.linalg.norm(q)).tolist()


class CobotEnv(gym.Env):
    """mode: 'ssm' | 'drl' | 'cbf' | 'proposed'. Action: TCP velocity in [-1,1]^3 * V_MAX."""

    def __init__(self, mode="drl", radii=None, render=False, human=True):
        super().__init__()
        self.mode, self.render_gui, self.with_human = mode, render, human
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, (OBS_DIM,), np.float32)
        self.robot = UR5e()
        self.shield = None
        if mode in ("cbf", "proposed"):
            if mode == "proposed":
                assert radii is not None, "для 'proposed' потрібні конформні радіуси"
            self.shield = CBFQPShield(self.robot, radii if mode == "proposed" else None)
        self._build_world()
        self._scenario = 0

    # ---------- PyBullet ----------
    def _build_world(self):
        self.client = p.connect(p.GUI if self.render_gui else p.DIRECT)
        kw = dict(physicsClientId=self.client)
        # PyBullet warns about links without inertia (they are empty) - this is expected
        self.body = p.loadURDF(str(C.URDF), useFixedBase=True, **kw)
        info = {p.getJointInfo(self.body, i, **kw)[1].decode(): i for i in range(p.getNumJoints(self.body, **kw))}
        names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
        self.joint_ids = [info[n + "_joint"] for n in names]
        self.link_of = {j: k for k, j in enumerate(self.joint_ids)}   # link index -> 0..5

        lengths = [0.32, 0.28, 0.0, 0.0, float(np.linalg.norm(TORSO_B - TORSO_A))]
        self.parts = []
        for r, L in zip(CAPSULE_R, lengths):
            if L > 0:
                col = p.createCollisionShape(p.GEOM_CAPSULE, radius=r, height=L, **kw)
                vis = p.createVisualShape(p.GEOM_CAPSULE, radius=r, length=L, rgbaColor=[1, 0.55, 0.1, 0.9], **kw)
            else:
                col = p.createCollisionShape(p.GEOM_SPHERE, radius=r, **kw)
                vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=[1, 0.55, 0.1, 0.9], **kw)
            self.parts.append(p.createMultiBody(0, col, vis, [3, 3, 3], **kw))
        if self.render_gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, **kw)
            p.resetDebugVisualizerCamera(1.7, 35, -28, [0.5, 0.0, 0.2], **kw)

    def _place_robot(self):
        for j, q in zip(self.joint_ids, self.q):
            p.resetJointState(self.body, j, float(q), physicsClientId=self.client)

    def _place_human(self, kp):
        a, b = capsule_ends(kp)
        for body, pa, pb in zip(self.parts, a, b):
            v = pb - pa
            quat = _quat_from_z(v) if np.linalg.norm(v) > 1e-6 else [0, 0, 0, 1]
            p.resetBasePositionAndOrientation(body, ((pa + pb) / 2).tolist(), quat, physicsClientId=self.client)

    # ---------- helpers ----------
    def _kinematics(self):
        self.Rs, self.os, self.tcp, self.R_tcp = self.robot.fk(self.q)
        self.Jv = self.robot.point_jacobians(self.Rs, self.os, self.tcp[None], [5])[0]
        self.Jw = self.Rs[:, :, 2].T
        self.cap_a, self.cap_b = self.robot.capsules(self.Rs, self.os)

    def _estimated_pairs(self):
        """Capsule pairs from HDT data (what the control system 'sees')."""
        kp, vel = self.est_kp, self.est_vel
        a, b = capsule_ends(kp)
        va = np.array([vel[0], vel[1], vel[HAND], vel[HEAD], np.zeros(3)])
        vb = np.array([vel[1], vel[2], vel[HAND], vel[HEAD], np.zeros(3)])
        if not self.with_human:
            a, b = a + 50.0, b + 50.0
        return capsule_pairs(self.cap_a, self.cap_b, self.robot.cap_r, a, b, CAPSULE_R, va, vb)

    def _ground_truth(self, kp, kp_vel):
        """S_actual, S_p and approach speed from the true geometry (PyBullet) and true velocities."""
        a, b = capsule_ends(kp)
        va = np.array([kp_vel[0], kp_vel[1], kp_vel[HAND], kp_vel[HEAD], np.zeros(3)])
        vb = np.array([kp_vel[1], kp_vel[2], kp_vel[HAND], kp_vel[HEAD], np.zeros(3)])
        dist, pts, links, normals, vhs = [], [], [], [], []
        for k, body in enumerate(self.parts):
            seg = b[k] - a[k]
            L2 = float(seg @ seg)
            for c in p.getClosestPoints(self.body, body, 1.0, physicsClientId=self.client):
                if c[3] not in self.link_of:
                    continue
                pr, ph, d = np.array(c[5]), np.array(c[6]), c[8]
                t = float(np.clip((ph - a[k]) @ seg / L2, 0, 1)) if L2 > 1e-9 else 0.0
                dist.append(d)
                pts.append(pr)
                links.append(self.link_of[c[3]])
                normals.append(c[7])
                vhs.append(va[k] * (1 - t) + vb[k] * t)
        if not dist or not self.with_human:
            return dict(s_act=1.0, s_p=C.C_DIST, si=1.0 / C.C_DIST, violation=False, closing=0.0)
        d = np.array(dist)
        n = np.array(normals)                       # contactNormalOnB: from the human (B) to the robot (A)
        J = self.robot.point_jacobians(self.Rs, self.os, np.array(pts), np.array(links))
        v_r = J @ self.qd
        vr_app = np.maximum(-(n * v_r).sum(1), 0.0)
        vh_app = np.maximum((n * np.array(vhs)).sum(1), 0.0)
        sp = protective_distance(vh_app, vr_app)
        k = int(np.argmin(d / sp))
        i_min = int(np.argmin(d))
        return dict(
            s_act=float(d[k]), s_p=float(sp[k]), si=float(d[k] / sp[k]), d_min=float(d[i_min]),
            # SSM violation: the robot ITSELF approaches the human inside the protective zone
            violation=bool(np.any((d < sp) & (vr_app > 0.02))),
            closing=float(vr_app[i_min]),
        )

    def _obs(self):
        d, n, _, _ = self.pairs
        i, j = np.unravel_index(np.argmin(d), d.shape)
        rel = self.est_kp[[1, 2, 3]] - self.tcp
        pred = self.hdt.predict()[HAND] - self.tcp
        obs = np.concatenate([
            self.q / np.pi, self.qd / C.QD_MAX, self.tcp, 2.0 * (self.goal - self.tcp), [float(self.leg)],
            self.prev_action, rel.ravel(), 0.5 * self.est_vel[[1, 2, 3]].ravel(), pred,
            [min(d[i, j], 1.0)], n[i, j],
        ])
        return np.clip(obs, -10, 10).astype(np.float32)

    # ---------- Gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(100_000, 2 ** 31))   # training scenarios
        self._scenario = seed
        rng = np.random.default_rng([seed, 0])
        self.A = rng.uniform(C.A_LOW, C.A_HIGH)
        self.B = rng.uniform(C.B_LOW, C.B_HIGH)
        self.goal, self.leg = self.B.copy(), 0
        self.q = self.robot.ik(self.A, R_TOOL_DOWN, Q_REF)
        self.qd = np.zeros(6)
        self.prev_action = np.zeros(3)
        self.steps = 0
        self.motion = HumanMotion(seed)
        self.hdt = HDT(seed, self.motion.kp)
        self.est_kp, self.est_vel = self.hdt.estimate()
        self._kinematics()
        self._place_robot()
        self._place_human(self.motion.kp)
        self.pairs = self._estimated_pairs()
        return self._obs(), {}

    def nominal_velocity(self):
        """Fixed trajectory (SSM baseline): straight line to the current goal."""
        e = self.goal - self.tcp
        dist = np.linalg.norm(e)
        # no braking near the goal: stopping at the point is not required (same as for the RL methods)
        return e / max(dist, 1e-9) * min(C.V_MAX, 20.0 * dist)

    def control(self, action):
        """Upper-level action -> joint velocity command. Returns (qd_cmd, stopped)."""
        if self.mode == "ssm":
            v = self.nominal_velocity()
        else:
            v = np.clip(action, -1, 1) * C.V_MAX
            speed = np.linalg.norm(v)
            if speed > C.V_MAX:
                v = v * C.V_MAX / speed
        w = 3.0 * orientation_error(self.R_tcp, R_TOOL_DOWN)
        H, f = tracking_problem(self.Jv, self.Jw, v, w)

        if self.shield is not None:
            pred = None
            if self.shield.radii is not None:
                a, b = capsule_ends(self.hdt.predict())
                pred = capsule_pairs(self.cap_a, self.cap_b, self.robot.cap_r, a, b, CAPSULE_R)
            return self.shield.solve(
                H, f, self.q, self.tcp, self.Jv, self.Rs, self.os, self.pairs, pred, self.qd), False

        qd = solve_velocity_qp(H, f, self.q, self.tcp, self.Jv)[0]
        if self.mode != "ssm":
            return qd, False
        d, n, pts, vh = self.pairs
        i, j = np.nonzero(d < C.ACTIVATE_DIST)
        if not len(i):
            return qd, False
        J = self.robot.point_jacobians(self.Rs, self.os, pts[i, j], self.robot.cap_link[i])
        vr_app = np.maximum(-np.einsum("ki,kij,j->k", n[i, j], J, qd), 0.0)
        vh_app = np.maximum((n[i, j] * vh[i, j]).sum(1), 0.0)
        k = ssm_scale(d[i, j], vh_app, vr_app)
        return qd * k, k == 0.0

    def step(self, action):
        action = np.asarray(action, dtype=float)
        t0 = time.perf_counter()
        qd_cmd, stopped = self.control(action)
        control_ms = (time.perf_counter() - t0) * 1000.0

        # actuator: first-order lag with an acceleration limit
        dqd = np.clip((qd_cmd - self.qd) * min(C.DT / C.TAU_ACT, 1.0), -C.QDD_MAX * C.DT, C.QDD_MAX * C.DT)
        self.qd = self.qd + dqd
        speed = np.linalg.norm(self.Jv @ self.qd)        # hardware TCP speed limit (all methods)
        if speed > C.V_MAX:
            self.qd *= C.V_MAX / speed
        self.q = self.q + self.qd * C.DT
        self.steps += 1

        prev_dist = np.linalg.norm(self.goal - self.tcp)
        kp, kp_vel = self.motion.step()
        self.est_kp, self.est_vel = self.hdt.step(kp)
        self._kinematics()
        self._place_robot()
        self._place_human(kp)
        if self.render_gui:
            time.sleep(C.DT)
        self.pairs = self._estimated_pairs()
        gt = self._ground_truth(kp, kp_vel)
        gt.setdefault("d_min", gt["s_act"])

        dist = np.linalg.norm(self.goal - self.tcp)
        reward = 4.0 * (prev_dist - dist) - 0.02
        reward -= 0.01 * float(np.sum((action - self.prev_action) ** 2))
        if gt["violation"]:
            reward -= 2.0 * max(gt["s_p"] - gt["s_act"], 0.0)
        if gt["d_min"] <= 0.0:
            reward -= 1.0
        elif gt["d_min"] < C.D_CRIT:
            reward -= 0.3
        self.prev_action = np.clip(action, -1, 1)

        terminated = False
        if dist < C.GOAL_TOL:
            reward += 5.0
            if self.leg == 0:
                self.leg, self.goal = 1, self.A.copy()
            else:
                terminated = True
        truncated = self.steps >= C.MAX_STEPS and not terminated

        info = dict(gt)
        info.update(
            tcp=self.tcp.copy(), speed=float(np.linalg.norm(self.Jv @ self.qd)), control_ms=control_ms,
            qp_ms=self.shield.last_solve_ms if self.shield else 0.0, stopped=stopped,
            success=terminated, is_success=terminated, leg=self.leg,
        )
        return self._obs(), float(reward), terminated, truncated, info

    def close(self):
        p.disconnect(physicsClientId=self.client)
