"""Capsule distances, the reactive SSM (baseline) and the CBF-QP safety layer."""
import time

import daqp
import numpy as np

import config as C


def segment_closest(a0, a1, b0, b1):
    """Closest points for all segment pairs: a (n,3), b (m,3) -> (n,m,3), (n,m,3)."""
    d1 = (a1 - a0)[:, None, :]
    d2 = (b1 - b0)[None, :, :]
    r = a0[:, None, :] - b0[None, :, :]
    a = np.maximum((d1 * d1).sum(-1), 1e-12)
    e = (d2 * d2).sum(-1)
    b = (d1 * d2).sum(-1)
    c = (d1 * r).sum(-1)
    f = (d2 * r).sum(-1)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0, 1), 0.0)
    e_safe = np.maximum(e, 1e-12)
    t = np.where(e > 1e-12, (b * s + f) / e_safe, 0.0)
    s = np.where(t < 0, np.clip(-c / a, 0, 1), s)
    s = np.where(t > 1, np.clip((b - c) / a, 0, 1), s)
    t = np.clip(t, 0, 1)
    s = np.where(e > 1e-12, s, np.clip(-c / a, 0, 1))      # the second segment degenerates to a point
    pa = a0[:, None, :] + d1 * s[..., None]
    pb = b0[None, :, :] + d2 * t[..., None]
    return pa, pb, t


def capsule_pairs(ra, rb, rr, ha, hb, hr, h_vel_a=None, h_vel_b=None):
    """Pairs (robot link, body part): distance, normal from human to robot, point, human velocity."""
    pa, pb, t = segment_closest(ra, rb, ha, hb)
    diff = pa - pb
    axis = np.linalg.norm(diff, axis=-1)
    n = diff / np.maximum(axis, 1e-9)[..., None]
    d = axis - rr[:, None] - hr[None, :]
    vh = None
    if h_vel_a is not None:
        vh = h_vel_a[None] * (1 - t)[..., None] + h_vel_b[None] * t[..., None]
    return d, n, pa, vh


def protective_distance(v_h_app, v_r_app):
    """S_p per ISO/TS 15066 with velocities projected onto the approach direction."""
    return v_h_app * (C.T_R + C.T_S) + v_r_app * (C.T_R + 0.5 * C.T_S) + C.C_DIST


def tracking_problem(Jv, Jw, v_des, w_des):
    """Quadratic form ||Jv qd - v||^2 + W_ORI ||Jw qd - w||^2 + DAMPING ||qd||^2."""
    H = Jv.T @ Jv + C.W_ORI * Jw.T @ Jw + C.DAMPING * np.eye(6)
    f = -(Jv.T @ v_des + C.W_ORI * Jw.T @ w_des)
    return H, f


def ssm_scale(d, v_h_app, v_r_app):
    """Reactive SSM: fraction of the nominal speed that does not violate S_p (0 = protective stop)."""
    # same estimation-error margin as in CBF-QP (fair comparison)
    reserve = d - C.C_DIST - C.CBF_MARGIN - v_h_app * (C.T_R + C.T_S)
    if np.any(reserve <= 0):
        return 0.0
    need = v_r_app * (C.T_R + 0.5 * C.T_S)
    k = np.where(need > 1e-9, reserve / np.maximum(need, 1e-9), 1.0)
    return float(np.clip(k.min(), 0.0, 1.0))


# directions for the polyhedral approximation of the limit ||v_tcp|| <= V_MAX
_DIRS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], dtype=float)
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]


def solve_velocity_qp(H, f, q, tcp, Jv, rows=(), rhs=(), soft=()):
    """min 1/2 qd'H qd + f'qd + slack  subject to the robot's own limits and (optionally) rows*qd >= rhs.

    Own limits: joint limits, TCP speed <= V_MAX, TCP workspace.
    Returns (qd, ok).
    """
    lb = np.clip(C.K_LIM * (np.array(C.Q_MIN) - q), -C.QD_MAX, C.QD_MAX)
    ub = np.clip(C.K_LIM * (np.array(C.Q_MAX) - q), -C.QD_MAX, C.QD_MAX)
    ws_low = np.minimum(C.K_LIM * (np.array(C.WS_LOW) - tcp), 0.5 * C.V_MAX)
    ws_high = np.minimum(C.K_LIM * (tcp - np.array(C.WS_HIGH)), 0.5 * C.V_MAX)
    A = np.vstack([Jv, -Jv, -_DIRS @ Jv, *rows])
    b = np.concatenate([ws_low, ws_high, np.full(len(_DIRS), -C.V_MAX), *rhs])
    rho = np.concatenate([np.full(6 + len(_DIRS), C.RHO_ROBOT), *soft])
    # drop constraints that hold for any admissible qd
    need = b > -np.abs(A).sum(1) * C.QD_MAX
    A, b, rho = A[need], b[need], rho[need]
    m = len(b)
    # variables [qd, s]: A qd + s >= b, s >= 0
    P = np.zeros((6 + m, 6 + m))
    P[:6, :6] = H
    P[6:, 6:] = np.diag(rho)
    g = np.concatenate([f, np.zeros(m)])
    Ac = np.zeros((m, 6 + m))
    Ac[:, :6] = A
    Ac[:, 6:] = np.eye(m)
    bupper = np.concatenate([ub, np.full(m, 1e30), np.full(m, 1e30)])
    blower = np.concatenate([lb, np.zeros(m), b])
    x, _, flag, _ = daqp.solve(
        np.ascontiguousarray(P), np.ascontiguousarray(g), np.ascontiguousarray(Ac),
        np.ascontiguousarray(bupper), np.ascontiguousarray(blower),
    )
    if flag < 1:                       # no solution found -> protective stop
        return np.zeros(6), False
    qd = np.array(x[:6])
    speed = np.linalg.norm(Jv @ qd)    # the polyhedron is slightly wider than the sphere
    if speed > C.V_MAX:
        qd *= C.V_MAX / speed
    return qd, True


class CBFQPShield:
    """Adds barrier constraints to the control QP for every close 'link - body part' pair.

    Current state:      n^T J qd >= v_h_app - GAMMA * (d - C - margin - v_h_app (T_r+T_s))
    Predictive (HDT):   n^T J qd >= -(d_pred - r_conf - D_CRIT) / tau
    """

    def __init__(self, robot, conformal_radii=None):
        self.robot = robot
        self.radii = conformal_radii          # None -> reactive shield without prediction
        self.last_solve_ms = 0.0
        self.failures = 0

    def solve(self, H, f, q, tcp, Jv, Rs, os_, now, pred, qd_prev):
        """now = (d, n, points, v_h) current pairs; pred = (d, n, points, _) predicted pairs or None."""
        t0 = time.perf_counter()
        # + W_SMOOTH ||qd - qd_prev||^2 : against command chattering when constraints switch
        H = H + C.W_SMOOTH * np.eye(6)
        f = f - C.W_SMOOTH * qd_prev
        rows, rhs, soft = [], [], []
        blocks = [(now, False)]
        if self.radii is not None and pred is not None:
            blocks.append((pred, True))
        for (d, n, pts, vh), predictive in blocks:
            i, j = np.nonzero(d < C.ACTIVATE_DIST)
            if not len(i):
                continue
            J = self.robot.point_jacobians(Rs, os_, pts[i, j], self.robot.cap_link[i])
            nn = n[i, j]
            rows.append(np.einsum("ki,kij->kj", nn, J))
            if predictive:
                b = -(d[i, j] - self.radii[j] - C.D_CRIT) / C.TAU_PRED
            else:
                v_app = np.maximum((nn * vh[i, j]).sum(1), 0.0)
                h = d[i, j] - C.C_DIST - C.CBF_MARGIN - v_app * (C.T_R + C.T_S)
                b = v_app - C.GAMMA * h
            rhs.append(np.minimum(b, C.V_MAX))
            soft.append(np.full(len(i), C.RHO_PRED if predictive else C.RHO_HARD))
        qd, ok = solve_velocity_qp(H, f, q, tcp, Jv, rows, rhs, soft)
        self.failures += not ok
        self.last_solve_ms = (time.perf_counter() - t0) * 1000.0
        return qd
