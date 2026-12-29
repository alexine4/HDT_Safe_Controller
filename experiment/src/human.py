"""Operator digital twin (HDT): stochastic motion, RGB-D sensor, Kalman filter, prediction.

Human motion does NOT depend on the robot and is defined only by the scenario seed, so all
methods are compared on identical trajectories.
"""
import numpy as np

import config as C

# keypoints
SHOULDER, ELBOW, WRIST, HAND, HEAD = range(5)
N_KP = 5
L_UPPER, L_FORE, L_HAND = 0.32, 0.28, 0.06

# human capsules: (point a, point b, radius); the torso is static and defined by constants
TORSO_A = np.array([1.12, 0.0, -0.08])
TORSO_B = np.array([1.12, 0.0, 0.34])
CAPSULE_NAMES = ["upper_arm", "forearm", "hand", "head", "torso"]
CAPSULE_R = np.array([0.050, 0.042, 0.055, 0.110, 0.150])


def capsule_ends(kp):
    """Ends of the 5 capsules from keypoints (N_KP,3) -> (5,3), (5,3)."""
    a = np.array([kp[SHOULDER], kp[ELBOW], kp[HAND], kp[HEAD], TORSO_A])
    b = np.array([kp[ELBOW], kp[WRIST], kp[HAND], kp[HEAD], TORSO_B])
    return a, b


def _min_jerk(s):
    return s * s * s * (10 - 15 * s + 6 * s * s)


class HumanMotion:
    """Finite-state machine: idle -> reach into the shared zone -> work -> retract."""

    SHOULDER0 = np.array([1.05, 0.18, 0.38])
    HEAD0 = np.array([1.10, 0.0, 0.58])

    def __init__(self, seed):
        self.rng = np.random.default_rng([seed, 1])
        self.t = 0.0
        self.tremor = np.zeros(3)
        self.lean = 0.0
        self.hand_cmd = self._idle_point()
        self.phase = "idle"
        self.t0, self.T = 0.0, self.rng.uniform(0.2, 1.5)
        self.p0 = self.p1 = self.hand_cmd.copy()
        self.kp = self._pose()

    def _idle_point(self):
        return self.rng.uniform([0.78, 0.15, 0.05], [0.90, 0.38, 0.22])

    def _reach_point(self):
        return self.rng.uniform([0.38, -0.28, 0.10], [0.65, 0.30, 0.40])

    def _start(self, phase, target, T):
        self.phase, self.t0, self.T = phase, self.t, T
        self.p0, self.p1 = self.hand_cmd.copy(), target

    def _advance(self):
        u = self.rng
        if self.t - self.t0 >= self.T:
            if self.phase == "idle":
                self._start("reach", self._reach_point(), u.uniform(0.6, 1.3))
            elif self.phase == "reach":
                drift = self.hand_cmd + u.uniform(-0.04, 0.04, 3)
                self._start("work", drift, u.uniform(0.4, 1.8))
            elif self.phase == "work":
                if u.random() < 0.3:                     # move to another part
                    self._start("reach", self._reach_point(), u.uniform(0.6, 1.1))
                else:
                    self._start("retract", self._idle_point(), u.uniform(0.5, 1.2))
            else:
                self._start("idle", self.hand_cmd.copy(), u.uniform(0.3, 2.0))
        elif self.phase == "reach" and u.random() < 0.004:  # sudden change of intent
            self._start("reach", self._reach_point(), u.uniform(0.6, 1.1))
        s = min((self.t - self.t0) / self.T, 1.0)
        self.hand_cmd = self.p0 + (self.p1 - self.p0) * _min_jerk(s)

    def _pose(self):
        hand = self.hand_cmd + self.tremor
        # lean the torso forward when the hand reaches far
        need = np.clip((np.linalg.norm(hand - self.SHOULDER0) - 0.45) / 0.25, 0.0, 1.0)
        self.lean += (need - self.lean) * 0.08
        sh = self.SHOULDER0 + self.lean * np.array([-0.14, -0.02, -0.03])
        head = self.HEAD0 + self.lean * np.array([-0.10, 0.0, -0.03])

        # two-link inverse kinematics of the arm (elbow down and outward)
        l2 = L_FORE + L_HAND
        v = hand - sh
        d = np.linalg.norm(v)
        u = v / d
        d = np.clip(d, abs(L_UPPER - l2) + 0.02, L_UPPER + l2 - 0.005)
        hand = sh + u * d
        a = (L_UPPER ** 2 - l2 ** 2 + d * d) / (2 * d)
        rad = np.sqrt(max(L_UPPER ** 2 - a * a, 0.0))
        side = np.array([0.2, 0.6, -1.0])
        side -= u * (side @ u)
        side /= np.linalg.norm(side)
        elbow = sh + u * a + side * rad
        wrist = elbow + (hand - elbow) / l2 * L_FORE
        return np.array([sh, elbow, wrist, hand, head])

    def step(self):
        self.t += C.DT
        self._advance()
        # tremor: Ornstein-Uhlenbeck process
        self.tremor += -self.tremor * C.DT / 0.15 + 0.004 * np.sqrt(2 * C.DT / 0.15) * self.rng.standard_normal(3)
        prev = self.kp
        self.kp = self._pose()
        return self.kp, (self.kp - prev) / C.DT


class HDT:
    """RGB-D measurements (noise, delay, occlusions) -> Kalman filter (CV) -> prediction."""

    def __init__(self, seed, kp0):
        self.rng = np.random.default_rng([seed, 2])
        self.pos = kp0.copy()
        self.vel = np.zeros((N_KP, 3))
        self.P = np.tile(np.diag([C.SENSOR_STD ** 2, 0.25]), (N_KP, 1, 1))
        self.occ = np.zeros(N_KP)
        self.frame = 0
        self.t = 0.0
        self.history = [kp0.copy()] * (C.CAM_DELAY_STEPS + 1)
        dt, q = C.DT, C.KF_ACC_STD ** 2
        self.F = np.array([[1.0, dt], [0.0, 1.0]])
        self.Q = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])

    def step(self, kp_true):
        self.t += C.DT
        self.history = self.history[1:] + [kp_true.copy()]
        # state prediction
        self.pos = self.pos + C.DT * self.vel
        self.P = self.F @ self.P @ self.F.T + self.Q
        frame = int(self.t * C.CAM_HZ + 1e-9)
        if frame != self.frame:  # new camera frame
            self.frame = frame
            z = self.history[0] + self.rng.normal(0.0, C.SENSOR_STD, (N_KP, 3))
            start = self.rng.random(N_KP) < C.OCC_PROB
            dur = self.rng.uniform(*C.OCC_DUR, N_KP)
            self.occ = np.where(start & (self.occ <= self.t), self.t + dur, self.occ)
            seen = self.occ <= self.t
            S = self.P[:, 0, 0] + C.SENSOR_STD ** 2
            K = self.P[:, :, 0] / S[:, None] * seen[:, None]
            innov = z - self.pos
            self.pos = self.pos + K[:, 0:1] * innov
            self.vel = self.vel + K[:, 1:2] * innov
            self.P = self.P - K[:, :, None] * self.P[:, 0:1, :]
        return self.estimate()

    def _constrain(self, kp):
        """Biomechanical constraint: constant upper arm, forearm and hand lengths."""
        kp = kp.copy()
        for parent, child, L in ((SHOULDER, ELBOW, L_UPPER), (ELBOW, WRIST, L_FORE), (WRIST, HAND, L_HAND)):
            v = kp[child] - kp[parent]
            kp[child] = kp[parent] + v / max(np.linalg.norm(v), 1e-9) * L
        return kp

    def estimate(self):
        # the filter state corresponds to the capture time, so compensate the processing delay
        return self._constrain(self.pos + C.CAM_DELAY_STEPS * C.DT * self.vel), self.vel.copy()

    def predict(self, tau=C.TAU_PRED):
        return self._constrain(self.pos + (C.CAM_DELAY_STEPS * C.DT + tau) * self.vel)


def calibrate_conformal(n_episodes=200, tau=C.TAU_PRED, alpha=C.CONF_ALPHA, seed0=C.CALIB_SEED0, steps=500):
    """Prediction errors at horizon tau for elbow, wrist and hand -> quantiles (split conformal).

    Returns the radii for capsules [upper_arm, forearm, hand, head, torso] and the error array.
    """
    lag = int(round(tau / C.DT))
    errors = []
    for ep in range(n_episodes):
        motion = HumanMotion(seed0 + ep)
        hdt = HDT(seed0 + ep, motion.kp)
        preds, truth = [], []
        for _ in range(steps):
            kp, _ = motion.step()
            hdt.step(kp)
            preds.append(hdt.predict(tau))
            truth.append(kp)
        err = np.linalg.norm(np.array(preds[:-lag]) - np.array(truth[lag:]), axis=2)
        errors.append(err[25:])   # first 0.5 s: filter convergence
    errors = np.concatenate(errors)
    level = min(np.ceil((len(errors) + 1) * (1 - alpha)) / len(errors), 1.0)
    qk = np.quantile(errors, level, axis=0)
    radii = np.array([qk[ELBOW], max(qk[ELBOW], qk[WRIST]), qk[HAND], qk[HEAD], 0.0])
    return radii, errors
