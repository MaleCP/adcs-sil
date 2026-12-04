"""Small math helpers. Quaternions are scalar-last: q = [qx, qy, qz, q4].
q maps the inertial frame into the body frame:  v_body = C(q) @ v_inertial.
Convention follows Markley & Crassidis (check against the course slides)."""
import numpy as np


def skew(v):
    """Cross-product matrix, skew(a) @ b = a x b."""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def cross3(a, b):
    """Cross product of two 3-vectors. Same result as np.cross but much faster for
    small arrays (np.cross has a lot of overhead, and we call it millions of times)."""
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def quat_normalize(q):
    return q / np.linalg.norm(q)


def quat_mult(q, p):
    """Quaternion product q (x) p, such that C(q (x) p) = C(q) C(p)."""
    qv, q4 = q[:3], q[3]
    pv, p4 = p[:3], p[3]
    return np.concatenate([q4 * pv + p4 * qv - cross3(qv, pv),
                           [q4 * p4 - qv @ pv]])


def quat_inv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_to_dcm(q):
    """Rotation matrix C(q) from inertial to body."""
    qv, q4 = q[:3], q[3]
    return (q4**2 - qv @ qv) * np.eye(3) + 2 * np.outer(qv, qv) - 2 * q4 * skew(qv)


def quat_from_axis_angle(axis, angle):
    """Quaternion (scalar last) of a rotation of `angle` [rad] about `axis`."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([axis * np.sin(angle / 2), [np.cos(angle / 2)]])


def dcm_to_quat(C):
    """Inverse of quat_to_dcm (Shepperd's method: it starts from the largest of the
    four components, so it stays accurate for any rotation)."""
    tr = np.trace(C)
    i = np.argmax([C[0, 0], C[1, 1], C[2, 2], tr])
    if i == 3:                                  # q4 is the largest
        q4 = 0.5 * np.sqrt(1 + tr)
        q = [(C[1, 2] - C[2, 1]) / (4 * q4),
             (C[2, 0] - C[0, 2]) / (4 * q4),
             (C[0, 1] - C[1, 0]) / (4 * q4), q4]
    elif i == 0:                                # q1 is the largest
        q1 = 0.5 * np.sqrt(1 + 2 * C[0, 0] - tr)
        q = [q1, (C[0, 1] + C[1, 0]) / (4 * q1),
             (C[0, 2] + C[2, 0]) / (4 * q1), (C[1, 2] - C[2, 1]) / (4 * q1)]
    elif i == 1:                                # q2 is the largest
        q2 = 0.5 * np.sqrt(1 + 2 * C[1, 1] - tr)
        q = [(C[0, 1] + C[1, 0]) / (4 * q2), q2,
             (C[1, 2] + C[2, 1]) / (4 * q2), (C[2, 0] - C[0, 2]) / (4 * q2)]
    else:                                       # q3 is the largest
        q3 = 0.5 * np.sqrt(1 + 2 * C[2, 2] - tr)
        q = [(C[0, 2] + C[2, 0]) / (4 * q3), (C[1, 2] + C[2, 1]) / (4 * q3),
             q3, (C[0, 1] - C[1, 0]) / (4 * q3)]
    return np.array(q)


def quat_xi(q):
    """Xi(q) such that q_dot = 0.5 * Xi(q) @ omega  (omega in body frame)."""
    qv, q4 = q[:3], q[3]
    return np.vstack([q4 * np.eye(3) + skew(qv), -qv])


def rk4_step(f, x, dt):
    """One Runge-Kutta 4 step for x_dot = f(x)."""
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def lvlh_dcm(r, v):
    """Rows are the LVLH axes (x radial, y along-track, z cross-track) written in
    the inertial frame, so rho_lvlh = D @ rho_inertial."""
    x = r / np.linalg.norm(r)
    z = np.cross(r, v)
    z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    return np.vstack([x, y, z])
