"""UR5e kinematics (from the URDF) and the capsule model of its links."""
import struct
import xml.etree.ElementTree as ET

import numpy as np

import config as C


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _origin(el):
    T = np.eye(4)
    if el is not None:
        T[:3, :3] = _rpy(*map(float, el.get("rpy", "0 0 0").split()))
        T[:3, 3] = list(map(float, el.get("xyz", "0 0 0").split()))
    return T


def _read_stl(path):
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    if len(data) == 84 + 50 * n:  # binary STL
        rec = np.frombuffer(data, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), offset=84)
        return rec["v"].reshape(-1, 3).astype(float)
    pts = [line.split()[1:4] for line in data.decode().splitlines() if line.strip().startswith("vertex")]
    return np.array(pts, dtype=float)


class UR5e:
    """Chain base -> tool0. Joint indices 0..5: shoulder_pan .. wrist_3."""

    # links that get capsules in the shield (the shoulder at the base barely moves relative to the human)
    CAPSULE_LINKS = [1, 2, 3, 4, 5]   # upper_arm, forearm, wrist_1, wrist_2, wrist_3

    def __init__(self, urdf=C.URDF):
        root = ET.parse(urdf).getroot()
        joints = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], "tool0"
        while link in joints:
            chain.append(joints[link])
            link = joints[link].find("parent").get("link")
        chain.reverse()

        # for each of the 6 joints: constant transform from the previous moving link
        self.pre, pending = [], np.eye(4)
        self.link_names = []
        for j in chain:
            pending = pending @ _origin(j.find("origin"))
            if j.get("type") == "revolute":
                self.pre.append(pending)
                self.link_names.append(j.find("child").get("link"))
                pending = np.eye(4)
        self.post = pending                      # wrist_3 -> tool0
        assert len(self.pre) == 6

        # capsules from the collision meshes (conservatively enclose each mesh)
        links = {l.get("name"): l for l in root.findall("link")}
        caps = []
        for i in self.CAPSULE_LINKS:
            col = links[self.link_names[i]].find("collision")
            path = (urdf.parent / col.find("geometry/mesh").get("filename")).resolve()
            T = _origin(col.find("origin"))
            v = _read_stl(path) @ T[:3, :3].T + T[:3, 3]
            mean = v.mean(0)
            axis = np.linalg.svd(v - mean, full_matrices=False)[2][0]
            s = (v - mean) @ axis
            radial = v - mean - np.outer(s, axis)
            center = (radial.max(0) + radial.min(0)) / 2
            r = float(np.linalg.norm(radial - center, axis=1).max())
            lo, hi = s.min(), s.max()
            inset = min(0.5 * r, 0.5 * (hi - lo))
            caps.append((mean + center + axis * (lo + inset), mean + center + axis * (hi - inset), r))
        self.cap_a = np.array([c[0] for c in caps])
        self.cap_b = np.array([c[1] for c in caps])
        self.cap_r = np.array([c[2] for c in caps])
        self.cap_link = np.array(self.CAPSULE_LINKS)

    def fk(self, q):
        """Returns (R[6], o[6], p_tcp, R_tcp): poses of the moving links in the world frame."""
        T = np.eye(4)
        Rs, os_ = np.empty((6, 3, 3)), np.empty((6, 3))
        for i in range(6):
            T = T @ self.pre[i]
            c, s = np.cos(q[i]), np.sin(q[i])
            Rz = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
            T = T @ Rz
            Rs[i], os_[i] = T[:3, :3], T[:3, 3]
        E = T @ self.post
        return Rs, os_, E[:3, 3].copy(), E[:3, :3].copy()

    @staticmethod
    def point_jacobians(Rs, os_, points, links):
        """Linear Jacobians (n,3,6) for `points` rigidly attached to links `links`."""
        z = Rs[:, :, 2]                                   # joint axes (6,3)
        r = points[:, None, :] - os_[None, :, :]          # (n,6,3)
        J = np.empty((len(points), 6, 3))
        J[..., 0] = z[:, 1] * r[..., 2] - z[:, 2] * r[..., 1]
        J[..., 1] = z[:, 2] * r[..., 0] - z[:, 0] * r[..., 2]
        J[..., 2] = z[:, 0] * r[..., 1] - z[:, 1] * r[..., 0]
        J *= (np.arange(6)[None, :] <= np.asarray(links)[:, None])[..., None]
        return J.transpose(0, 2, 1)

    def capsules(self, Rs, os_):
        a = np.einsum("nij,nj->ni", Rs[self.cap_link], self.cap_a) + os_[self.cap_link]
        b = np.einsum("nij,nj->ni", Rs[self.cap_link], self.cap_b) + os_[self.cap_link]
        return a, b

    def ik(self, pos, R_des, q0, iters=200):
        q = np.array(q0, dtype=float)
        for _ in range(iters):
            Rs, os_, p, R = self.fk(q)
            ep = pos - p
            eo = orientation_error(R, R_des)
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(eo) < 1e-3:
                break
            Jv = self.point_jacobians(Rs, os_, p[None], [5])[0]
            J = np.vstack([Jv, Rs[:, :, 2].T])
            e = np.concatenate([ep, eo])
            q += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e) * 0.5
        return q


def orientation_error(R, R_des):
    """Small rotation vector that takes R to R_des (world frame)."""
    return 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))


# tool pointing straight down
R_TOOL_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
Q_REF = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
