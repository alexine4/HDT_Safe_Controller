"""Відстані між капсулами, реактивний SSM (baseline) та шар безпеки CBF-QP."""
import time

import daqp
import numpy as np

import config as C


def segment_closest(a0, a1, b0, b1):
    """Найближчі точки для всіх пар відрізків: a (n,3), b (m,3) -> (n,m,3), (n,m,3)."""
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
    s = np.where(e > 1e-12, s, np.clip(-c / a, 0, 1))      # другий відрізок вироджений у точку
    pa = a0[:, None, :] + d1 * s[..., None]
    pb = b0[None, :, :] + d2 * t[..., None]
    return pa, pb, t


def capsule_pairs(ra, rb, rr, ha, hb, hr, h_vel_a=None, h_vel_b=None):
    """Пари (ланка робота, частина тіла): відстань, нормаль від людини до робота, точка, швидкість людини."""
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
    """S_p за ISO/TS 15066 зі швидкостями, спроєктованими на напрямок зближення."""
    return v_h_app * (C.T_R + C.T_S) + v_r_app * (C.T_R + 0.5 * C.T_S) + C.C_DIST


def tracking_problem(Jv, Jw, v_des, w_des):
    """Квадратична форма ||Jv qd - v||^2 + W_ORI ||Jw qd - w||^2 + DAMPING ||qd||^2."""
    H = Jv.T @ Jv + C.W_ORI * Jw.T @ Jw + C.DAMPING * np.eye(6)
    f = -(Jv.T @ v_des + C.W_ORI * Jw.T @ w_des)
    return H, f


def ssm_scale(d, v_h_app, v_r_app):
    """Реактивний SSM: частка номінальної швидкості, що не порушує S_p (0 = захисна зупинка)."""
    # той самий запас на похибку оцінювання, що й у CBF-QP (чесне порівняння)
    reserve = d - C.C_DIST - C.CBF_MARGIN - v_h_app * (C.T_R + C.T_S)
    if np.any(reserve <= 0):
        return 0.0
    need = v_r_app * (C.T_R + 0.5 * C.T_S)
    k = np.where(need > 1e-9, reserve / np.maximum(need, 1e-9), 1.0)
    return float(np.clip(k.min(), 0.0, 1.0))


# напрямки для багатогранної апроксимації обмеження ||v_tcp|| <= V_MAX
_DIRS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], dtype=float)
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]


def solve_velocity_qp(H, f, q, tcp, Jv, rows=(), rhs=(), soft=()):
    """min 1/2 qd'H qd + f'qd + slack  за умов власних обмежень робота та (опційно) rows*qd >= rhs.

    Власні обмеження: межі суглобів, швидкість TCP <= V_MAX, робоча зона TCP.
    Повертає (qd, ok).
    """
    lb = np.clip(C.K_LIM * (np.array(C.Q_MIN) - q), -C.QD_MAX, C.QD_MAX)
    ub = np.clip(C.K_LIM * (np.array(C.Q_MAX) - q), -C.QD_MAX, C.QD_MAX)
    ws_low = np.minimum(C.K_LIM * (np.array(C.WS_LOW) - tcp), 0.5 * C.V_MAX)
    ws_high = np.minimum(C.K_LIM * (tcp - np.array(C.WS_HIGH)), 0.5 * C.V_MAX)
    A = np.vstack([Jv, -Jv, -_DIRS @ Jv, *rows])
    b = np.concatenate([ws_low, ws_high, np.full(len(_DIRS), -C.V_MAX), *rhs])
    rho = np.concatenate([np.full(6 + len(_DIRS), C.RHO_ROBOT), *soft])
    # обмеження, що виконуються при будь-якому допустимому qd, відкидаємо
    need = b > -np.abs(A).sum(1) * C.QD_MAX
    A, b, rho = A[need], b[need], rho[need]
    m = len(b)
    # змінні [qd, s]: A qd + s >= b, s >= 0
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
    if flag < 1:                       # розв'язок не знайдено -> захисна зупинка
        return np.zeros(6), False
    qd = np.array(x[:6])
    speed = np.linalg.norm(Jv @ qd)    # багатогранник трохи ширший за сферу
    if speed > C.V_MAX:
        qd *= C.V_MAX / speed
    return qd, True


class CBFQPShield:
    """Додає до QP керування бар'єрні обмеження для кожної близької пари 'ланка - частина тіла'.

    Поточні обмеження:   n^T J qd >= v_h_app - GAMMA * (d - C - margin - v_h_app (T_r+T_s))
    Прогнозні (HDT):     n^T J qd >= -(d_pred - r_conf - D_CRIT) / tau
    """

    def __init__(self, robot, conformal_radii=None):
        self.robot = robot
        self.radii = conformal_radii          # None -> реактивний щит без прогнозу
        self.last_solve_ms = 0.0
        self.failures = 0

    def solve(self, H, f, q, tcp, Jv, Rs, os_, now, pred, qd_prev):
        """now = (d, n, points, v_h) поточні пари; pred = (d, n, points, _) прогнозні або None."""
        t0 = time.perf_counter()
        # + W_SMOOTH ||qd - qd_prev||^2 : проти "брязкоту" команди при перемиканні обмежень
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
