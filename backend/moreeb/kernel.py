"""Numba-compiled terrain queries + vehicle dynamics kernel (mirrors terrain.py exactly)."""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .terrain import MU_SCALE

G = 9.81


@njit(cache=True)
def height_grad(x, z, tc, rk, ra, rp, sz, sa, sc):
    u1 = (z - tc[1]) / tc[2]
    u2 = (z - tc[4]) / tc[2]
    sp1 = max(u1, 0.0) + math.log1p(math.exp(-abs(u1)))
    sp2 = max(u2, 0.0) + math.log1p(math.exp(-abs(u2)))
    h = tc[0] * tc[2] * (sp1 - sp2) + tc[3] * x * x
    gz = tc[0] * (1.0 / (1.0 + math.exp(-u1)) - 1.0 / (1.0 + math.exp(-u2)))
    gx = 2.0 * tc[3] * x
    for i in range(rk.shape[0]):
        ph = rk[i, 0] * x + rk[i, 1] * z + rp[i]
        h += ra[i] * math.sin(ph)
        c = ra[i] * math.cos(ph)
        gx += c * rk[i, 0]
        gz += c * rk[i, 1]
    for i in range(sz.shape[0]):
        a = (z - sz[i] - sc[i] * x) / tc[5]
        t = math.tanh(a)
        s2 = 1.0 - t * t
        h += sa[i] * t
        gz += sa[i] * s2 / tc[5]
        gx += -sc[i] * sa[i] * s2 / tc[5]
    return h, gx, gz


@njit(cache=True)
def friction(x, z, patch):
    mu = 0.66 + 0.08 * math.sin(0.11 * x + 0.045 * z + 1.0) * math.cos(0.07 * z - 0.05 * x)
    xc = 15.0 * math.sin(z / 36.0 + 0.6)
    mu += 0.30 * math.exp(-((x - xc) / 7.0) ** 2)
    s = 0.0
    for i in range(patch.shape[0]):
        s += math.exp(-(((x - patch[i, 0]) / patch[i, 2]) ** 2 + ((z - patch[i, 1]) / patch[i, 3]) ** 2))
    mu -= 0.25 * min(max(s, 0.0), 1.2)
    mu += 0.02 * math.sin(0.9 * x + 0.4 * z)
    return MU_SCALE * min(max(mu, 0.22), 1.1)


@njit(cache=True)
def _rot(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = np.empty((3, 3))
    R[0, 0] = 1 - 2 * (y * y + z * z); R[0, 1] = 2 * (x * y - z * w); R[0, 2] = 2 * (x * z + y * w)
    R[1, 0] = 2 * (x * y + z * w); R[1, 1] = 1 - 2 * (x * x + z * z); R[1, 2] = 2 * (y * z - x * w)
    R[2, 0] = 2 * (x * z - y * w); R[2, 1] = 2 * (y * z + x * w); R[2, 2] = 1 - 2 * (x * x + y * y)
    return R


@njit(cache=True)
def _mv(R, v):
    out = np.empty(3)
    for i in range(3):
        out[i] = R[i, 0] * v[0] + R[i, 1] * v[1] + R[i, 2] * v[2]
    return out


@njit(cache=True)
def _mtv(R, v):  # R^T v
    out = np.empty(3)
    for i in range(3):
        out[i] = R[0, i] * v[0] + R[1, i] * v[1] + R[2, i] * v[2]
    return out


@njit(cache=True)
def _cross(a, b):
    out = np.empty(3)
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]
    return out


@njit(cache=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def sim(nsub, dt, thr, steer, brk, pos, quat, vel, angv, omega, wang, sink,
        o_comp, o_kappa, o_mu, o_fn, o_flags, P, mounts, hull, I,
        tc, rk, ra, rp, sz, sa, sc, patch):
    mass = P[0]; Rw = P[1]; Iw = P[2]; Lsus = P[3]; trav = P[4]; ksp = P[5]; csp = P[6]
    kbump = P[7]; Tmax = P[8]; omf = P[9]; Tbmax = P[10]; crr = P[11]; drag = P[12]
    angd = P[13]; vmin = P[14]; Bx = P[15]; Cx = P[16]; By = P[17]; Cy = P[18]
    dig_rate = P[19]; dig_thr = P[20]; srec = P[21]; srecv = P[22]; smu = P[23]
    cs = math.cos(steer)
    sn = math.sin(steer)
    for _ in range(nsub):
        R = _rot(quat)
        up = np.array([R[0, 1], R[1, 1], R[2, 1]])
        speed = math.sqrt(_dot(vel, vel))
        F = np.empty(3)
        F[0] = -drag * speed * vel[0]
        F[1] = -mass * G - drag * speed * vel[1]
        F[2] = -drag * speed * vel[2]
        T = np.zeros(3)
        for i in range(4):
            rm = _mv(R, mounts[i])
            mx = pos[0] + rm[0]; my = pos[1] + rm[1]; mz = pos[2] + rm[2]
            h, hx, hz = height_grad(mx, mz, tc, rk, ra, rp, sz, sa, sc)
            nl = math.sqrt(hx * hx + 1.0 + hz * hz)
            n = np.array([-hx / nl, 1.0 / nl, -hz / nl])
            d = (my - h) * up[1]
            comp = Lsus - d
            vm = vel + _cross(angv, rm)
            dcdt = -_dot(vm, up)
            contact = comp > 0.0
            fs = ksp * comp + csp * dcdt + kbump * max(0.0, comp - trav)
            fn = max(fs, 0.0) if contact else 0.0
            if i < 2:
                loc = np.array([sn, 0.0, cs])
            else:
                loc = np.array([0.0, 0.0, 1.0])
            fw = _mv(R, loc)
            fdn = _dot(fw, n)
            f = fw - n * fdn
            f = f / math.sqrt(_dot(f, f))
            l = _cross(n, f)
            gp = np.array([mx, h, mz])
            rc = gp - pos
            vc = vel + _cross(angv, rc)
            vx = _dot(vc, f)
            vy = _dot(vc, l)
            mu_t = friction(mx, mz, patch)
            mu_e = mu_t * (1.0 - smu * sink[i])
            den = max(abs(vx), vmin)
            kappa = (omega[i] * Rw - vx) / den
            alpha = math.atan2(vy, max(abs(vx), 1.0))
            bx = Bx * kappa
            fxn = math.sin(Cx * math.atan(bx))
            fyn = math.sin(Cy * math.atan(By * alpha))
            lim = mu_e * fn
            Fx = lim * fxn
            Fy = -lim * fyn
            mag = math.sqrt(Fx * Fx + Fy * Fy)
            if mag > lim and mag > 1e-9:
                s = lim / mag
                Fx *= s
                Fy *= s
            Froll = -crr * fn * math.tanh(vx / 0.4)
            # implicit wheel spin
            Td = thr * Tmax * max(0.0, 1.0 - omega[i] / omf)
            th = math.tanh(omega[i] / 0.5)
            Tb = -brk * Tbmax * th
            Tbd = -brk * Tbmax / 0.5 * (1.0 - th * th)
            dFx = lim * max(0.0, Cx * Bx * math.cos(Cx * math.atan(bx)) / (1.0 + bx * bx)) * Rw / den
            dom = (Td + Tb - Rw * Fx) / (Iw / dt + Rw * dFx - Tbd)
            om = omega[i] + dom
            omega[i] = min(max(om, -omf), omf * 1.2)
            wang[i] += omega[i] * dt
            # sinkage
            slip_speed = abs(omega[i] * Rw - vx)
            dig = dig_rate * max(0.0, slip_speed - dig_thr) / 8.0 if contact else 0.0
            rec = srec + srecv * abs(vx)
            s_new = sink[i] + dt * (dig * (1.0 - sink[i]) - rec * sink[i])
            sink[i] = min(max(s_new, 0.0), 1.0)
            Fw = n * fn + f * (Fx + Froll) + l * Fy
            F += Fw
            T += _cross(rc, Fw)
            o_comp[i] = comp; o_kappa[i] = kappa; o_mu[i] = mu_t; o_fn[i] = fn
        # hull contacts
        o_flags[0] = 0.0
        for j in range(hull.shape[0]):
            hr = _mv(R, hull[j])
            hxw = pos[0] + hr[0]; hyw = pos[1] + hr[1]; hzw = pos[2] + hr[2]
            hh, hgx, hgz = height_grad(hxw, hzw, tc, rk, ra, rp, sz, sa, sc)
            pen = hh - hyw
            if pen > 0.0:
                o_flags[0] = 1.0
                nl = math.sqrt(hgx * hgx + 1.0 + hgz * hgz)
                nh = np.array([-hgx / nl, 1.0 / nl, -hgz / nl])
                vh = vel + _cross(angv, hr)
                vn = _dot(vh, nh)
                fnh = 90000.0 * pen + 9000.0 * max(0.0, -vn)
                vt = vh - nh * vn
                vtn = math.sqrt(_dot(vt, vt))
                Fh = nh * fnh - vt * (0.9 * fnh / (vtn + 0.5))
                F += Fh
                T += _cross(hr, Fh)
        # rigid body integration (angular part in body frame)
        wb = _mtv(R, angv)
        Tb_ = _mtv(R, T)
        Lb = np.array([I[0] * wb[0], I[1] * wb[1], I[2] * wb[2]])
        gyro = _cross(wb, Lb)
        ab = np.array([(Tb_[0] - gyro[0]) / I[0], (Tb_[1] - gyro[1]) / I[1], (Tb_[2] - gyro[2]) / I[2]])
        aw = _mv(R, ab)
        for k in range(3):
            angv[k] = angv[k] + aw[k] * dt - angv[k] * angd * dt
            vel[k] = vel[k] + F[k] / mass * dt
            pos[k] = pos[k] + vel[k] * dt
        qw, qx, qy, qz = quat[0], quat[1], quat[2], quat[3]
        wx, wy, wz = angv[0], angv[1], angv[2]
        dqw = 0.5 * (-wx * qx - wy * qy - wz * qz)
        dqx = 0.5 * (wx * qw + wy * qz - wz * qy)
        dqy = 0.5 * (-wx * qz + wy * qw + wz * qx)
        dqz = 0.5 * (wx * qy - wy * qx + wz * qw)
        quat[0] = qw + dqw * dt; quat[1] = qx + dqx * dt; quat[2] = qy + dqy * dt; quat[3] = qz + dqz * dt
        qn = math.sqrt(quat[0] ** 2 + quat[1] ** 2 + quat[2] ** 2 + quat[3] ** 2)
        for k in range(4):
            quat[k] /= qn
