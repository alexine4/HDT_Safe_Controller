"""All experiment parameters in one place (these are the ones reported in Section 4)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets" / "ur5e.urdf"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# --- time ---
DT = 0.02                 # control step, s (50 Hz)
MAX_STEPS = 750           # episode timeout: 15 s

# --- robot ---
V_MAX = 0.5               # max TCP speed, m/s
QD_MAX = 2.0              # max joint speed, rad/s (UR5e datasheet value: pi)
QDD_MAX = 10.0            # max joint acceleration, rad/s^2
TAU_ACT = 0.03            # actuator time constant, s
W_ORI = 0.05              # weight for keeping the tool orientation
DAMPING = 1e-3            # regularization ||qdot||^2

# --- the robot's own limits (identical for ALL methods, as in a cobot controller) ---
WS_LOW = (0.28, -0.50, 0.08)      # TCP workspace, m
WS_HIGH = (0.70, 0.50, 0.60)
Q_MIN = (-1.6, -2.5, 0.2, -3.3, -2.3, -3.3)   # joint limits, rad (no self-intersections)
Q_MAX = (1.2, -0.3, 2.6, -0.7, -0.8, 3.3)
K_LIM = 5.0                       # barrier steepness for the robot limits, 1/s
RHO_ROBOT = 1e5                   # slack penalty for the robot's own limits (practically hard)

# --- production task A -> B -> A ---
A_LOW, A_HIGH = (0.40, -0.35, 0.18), (0.52, -0.25, 0.30)
B_LOW, B_HIGH = (0.40, 0.25, 0.18), (0.52, 0.35, 0.30)
GOAL_TOL = 0.04           # m

# --- ISO/TS 15066, SSM ---
T_R = 0.05                # reaction time, s
T_S = 0.10                # stopping time, s
C_DIST = 0.15             # C + Z_d + Z_r, m
D_CRIT = 0.05             # critical distance, m

# --- CBF-QP ---
GAMMA = 6.0               # class-K coefficient (<= 1/(T_R + T_S/2) = 10)
CBF_MARGIN = 0.02         # margin for estimation error, m (CBF-QP and SSM)
RHO_HARD = 1e3            # slack penalty for current-state constraints
RHO_PRED = 10.0           # slack penalty for predictive constraints
W_SMOOTH = 0.0            # weight of ||qd - qd_prev||^2 in the shield QP (tested on validation, disabled)
ACTIVATE_DIST = 0.60      # pairs farther apart than this are not included in the QP

# --- HDT: sensor and prediction ---
CAM_HZ = 30.0             # RGB-D camera frame rate
CAM_DELAY_STEPS = 1       # frame processing delay (control steps)
SENSOR_STD = 0.010        # keypoint noise standard deviation, m
OCC_PROB = 0.01           # probability that an occlusion starts, per frame
OCC_DUR = (0.1, 0.4)      # occlusion duration, s
KF_ACC_STD = 4.0          # acceleration std in the process model, m/s^2
TAU_PRED = 0.20           # prediction horizon, s
CONF_ALPHA = 0.10         # conformal set level (90 % coverage)

# --- PPO training ---
TOTAL_STEPS = 2_000_000
N_ENVS = 8
N_STEPS = 512
BATCH = 64
LR = 3e-4
GAMMA_RL = 0.99
NET = [128, 128]
TRAIN_SEEDS = [0, 1, 2, 3, 4]

# --- evaluation ---
EVAL_EPISODES = 500
TEST_SEED0 = 10_000       # test scenarios (not used for training or tuning)
VAL_SEED0 = 5_000         # validation scenarios
CALIB_SEED0 = 20_000      # conformal set calibration

# Methods: key -> (name, shield type)
METHODS = {
    "ssm": ("ISO/TS 15066 SSM (реактивний)", None),
    "drl": ("PPO без шару безпеки", None),
    "cbf": ("PPO + CBF-QP (без прогнозу)", "reactive"),
    "proposed": ("Proactive Safe RL + HDT + CBF-QP", "predictive"),
}
