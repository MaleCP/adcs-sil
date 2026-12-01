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
