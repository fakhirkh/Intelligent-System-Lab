#!/usr/bin/env python3
"""
Switching Kalman Filter for Quadcopter State Estimation - GUI lab application (v3, live 3D flight view)

Changes vs v1:
  * Measurement noise is boosted: sensor std-devs are multiplied by NOISE_BOOST (=10)
    relative to the lab sheet (0.5 m -> 5 m, 0.3 m -> 3 m, 3 deg -> 30 deg).
    The filters are told the true (boosted) R, so they stay consistent.
  * "Noise" everywhere now means a multiplier on the lab-sheet sensor std-dev.
  * New noise sweep tracks accuracy of
        1) drone position / orientation  (RMSE of x,y,z and roll,pitch,yaw)
        2) flight mode                   (mode accuracy, switch detection, delay)
    with Monte-Carlo mean +/- 1 std error bars, for KF and SKF.

Run GUI:       python skf_quadcopter_live.py
Run headless:  python skf_quadcopter_live.py --headless [n_runs]
               (saves noise_sweep.png and prints a results table)
"""
import sys
import threading

import numpy as np
import matplotlib

HEADLESS = "--headless" in sys.argv
if not HEADLESS:
    import tkinter as tk
    from tkinter import ttk
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
else:
    matplotlib.use("Agg")
from matplotlib.figure import Figure

# ----------------------------------------------------------------------------
# 0. Noise settings  (change these to retune the experiment)
# ----------------------------------------------------------------------------
NOISE_BOOST = 10.0                      # default multiplier on lab-sheet sensor std-dev
NOISE_LEVELS = [1, 2, 5, 10, 20]        # sweep: multipliers on lab-sheet std-dev

# ----------------------------------------------------------------------------
# 1. Model definition (Sections 2-10 of the lab sheet)
# ----------------------------------------------------------------------------
DT, G, T_STEPS = 0.1, 9.81, 160
MODES = ["H", "F", "T", "C"]
MODE_NAMES = ["Hover", "Forward", "Turn", "Climb"]
MODE_COLORS = ["#6c757d", "#2a9d8f", "#e76f51", "#7b2cbf"]
STATE_NAMES = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
STATE_UNITS = ["m", "m", "m", "m/s", "m/s", "m/s", "rad", "rad", "rad", "rad/s", "rad/s", "rad/s"]

ALPHA = [0.98, 0.995, 0.99, 0.995]
BETA = [0.80, 0.90, 0.97, 0.90]


def make_F(alpha, beta):
    F = np.eye(12)
    for i in range(3):
        F[i, i + 3] = DT
        F[i + 6, i + 9] = DT
        F[i + 3, i + 3] = alpha
        F[i + 9, i + 9] = beta
    F[3, 7] = G * DT
    F[4, 6] = -G * DT
    return F


def make_b(mode):
    b = np.zeros(12)
    if mode == 1: b[3] = 0.12
    if mode == 2: b[11] = 0.06
    if mode == 3: b[5] = 0.10
    return b


F_ALL = np.array([make_F(a, b) for a, b in zip(ALPHA, BETA)])
B_ALL = np.array([make_b(m) for m in range(4)])
Q_STD = np.array([
    [0.002]*3 + [0.02, 0.02, 0.02] + [0.001, 0.001, 0.002] + [0.005]*3,
    [0.003]*3 + [0.04, 0.03, 0.03] + [0.002, 0.003, 0.003] + [0.008]*3,
    [0.003]*3 + [0.04, 0.04, 0.03] + [0.003, 0.003, 0.004] + [0.01, 0.01, 0.015],
    [0.003]*3 + [0.03, 0.03, 0.05] + [0.002, 0.002, 0.003] + [0.008]*3,
])
Q_ALL = np.array([np.diag(s ** 2) for s in Q_STD])

H_MAT = np.zeros((4, 12))
H_MAT[0, 0] = H_MAT[1, 1] = H_MAT[2, 2] = H_MAT[3, 8] = 1.0
# Lab-sheet sensor noise (std-dev: 0.5 m, 0.5 m, 0.3 m, 3 deg). Scaled per run.
R_SHEET_STD = np.array([0.5, 0.5, 0.3, np.deg2rad(3.0)])

PI = np.array([[0.90, 0.08, 0.01, 0.01],
               [0.05, 0.90, 0.04, 0.01],
               [0.03, 0.04, 0.90, 0.03],
               [0.05, 0.02, 0.03, 0.90]])

X0 = np.array([0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], float)
SCHEDULE = [(0, 30), (1, 40), (2, 30), (3, 30), (0, 30)]
TRUE_MODES = np.concatenate([np.full(n, m) for m, n in SCHEDULE])
SWITCH_STEPS = np.cumsum([n for _, n in SCHEDULE])[:-1]       # 30, 70, 100, 130
TIME = np.arange(T_STEPS) * DT
POS_IDX, ATT_IDX = [0, 1, 2], [6, 7, 8]


# ----------------------------------------------------------------------------
# 2. Simulation, ordinary KF, Switching KF (IMM / GPB1-style mixing)
# ----------------------------------------------------------------------------
def make_R(noise_mult):
    """R for a given multiplier on the lab-sheet sensor std-dev."""
    return np.diag((R_SHEET_STD * noise_mult) ** 2)


def simulate(seed, noise_mult=NOISE_BOOST):
    rng = np.random.default_rng(seed)
    R = make_R(noise_mult)
    w = rng.standard_normal((T_STEPS, 12)) * Q_STD[TRUE_MODES]
    v = rng.standard_normal((T_STEPS, 4)) * np.sqrt(np.diag(R))
    X = np.empty((T_STEPS, 12))
    x = X0
    for t in range(T_STEPS):
        m = TRUE_MODES[t]
        x = F_ALL[m] @ x + B_ALL[m] + w[t]
        X[t] = x
    return X, X @ H_MAT.T + v, R


def run_kf(Z, R):
    """Ordinary KF: always assumes hover (F=F_H, Q=Q_H, no bias)."""
    F, Q = F_ALL[0], Q_ALL[0]
    x, P = X0.copy(), np.diag([0.1]*3 + [0.5]*3 + [0.05]*3 + [0.1]*3)
    out = np.empty((len(Z), 12))
    I = np.eye(12)
    for t, z in enumerate(Z):
        x = F @ x
        P = F @ P @ F.T + Q
        S = H_MAT @ P @ H_MAT.T + R
        K = np.linalg.solve(S, H_MAT @ P).T
        x = x + K @ (z - H_MAT @ x)
        P = (I - K @ H_MAT) @ P
        out[t] = x
    return out


def run_skf(Z, R):
    """Switching KF: bank of 4 mode-matched KFs with Markov mixing; returns
    moment-matched state estimate and filtered mode probabilities."""
    P0 = np.diag([0.1]*3 + [0.5]*3 + [0.05]*3 + [0.1]*3)
    xs = np.tile(X0, (4, 1))
    Ps = np.tile(P0, (4, 1, 1))
    mu = np.full(4, 0.25)
    I = np.eye(12)
    Xhat = np.empty((len(Z), 12))
    MU = np.empty((len(Z), 4))
    logdet2pi = 4 * np.log(2 * np.pi)
    for t, z in enumerate(Z):
        c = PI.T @ mu
        W = (PI * mu[:, None]) / c[None, :]
        x_mix = W.T @ xs
        d = xs[:, None, :] - x_mix[None, :, :]
        P_mix = np.einsum("ij,ijk,ijl->jkl", W, d, d) + np.einsum("ij,ikl->jkl", W, Ps)
        xp = np.einsum("jkl,jl->jk", F_ALL, x_mix) + B_ALL
        Pp = F_ALL @ P_mix @ F_ALL.transpose(0, 2, 1) + Q_ALL
        S = H_MAT @ Pp @ H_MAT.T + R
        PHt = Pp @ H_MAT.T
        K = np.linalg.solve(S, PHt.transpose(0, 2, 1)).transpose(0, 2, 1)
        innov = z - xp @ H_MAT.T
        xs = xp + np.einsum("jkl,jl->jk", K, innov)
        Ps = (I - K @ H_MAT) @ Pp
        Ps = 0.5 * (Ps + Ps.transpose(0, 2, 1))
        sol = np.linalg.solve(S, innov[..., None])[..., 0]
        maha = np.einsum("jk,jk->j", innov, sol)
        logL = -0.5 * (maha + np.linalg.slogdet(S)[1] + logdet2pi)
        lp = np.log(c) + logL
        lp -= lp.max()
        mu = np.exp(lp)
        mu = np.maximum(mu / mu.sum(), 1e-6)
        mu /= mu.sum()
        MU[t] = mu
        Xhat[t] = mu @ xs
    return Xhat, MU


def rmse(Xh, X):
    return np.sqrt(np.mean((Xh - X) ** 2, axis=0))


def detection_delays(MU):
    """Steps after each true switch until argmax == new mode (nan = never in segment)."""
    est = MU.argmax(1)
    bounds = list(SWITCH_STEPS) + [T_STEPS]
    out = []
    for i, k in enumerate(SWITCH_STEPS):
        new = TRUE_MODES[k]
        hit = np.where(est[k:bounds[i + 1]] == new)[0]
        out.append(float(hit[0]) if len(hit) else np.nan)
    return np.array(out)


def full_run(seed, noise_mult=NOISE_BOOST):
    X, Z, R = simulate(seed, noise_mult)
    Xkf = run_kf(Z, R)
    Xskf, MU = run_skf(Z, R)
    return dict(X=X, Z=Z, R=R, Xkf=Xkf, Xskf=Xskf, MU=MU,
                rm_kf=rmse(Xkf, X), rm_skf=rmse(Xskf, X),
                acc=float(np.mean(MU.argmax(1) == TRUE_MODES)),
                delays=detection_delays(MU))


# ----------------------------------------------------------------------------
# 3. Noise sweep (Monte-Carlo) - shared by GUI and headless mode
# ----------------------------------------------------------------------------
def noise_sweep(n_runs, seed0, levels=NOISE_LEVELS, progress=None):
    """For each noise multiplier run n_runs seeds. Returns dict of arrays (L, n_runs)."""
    L = len(levels)
    keys = ["pos_kf", "pos_skf", "att_kf", "att_skf", "acc", "det", "delay"]
    out = {k: np.full((L, n_runs), np.nan) for k in keys}
    out["levels"] = np.array(levels, float)
    for li, s in enumerate(levels):
        for k in range(n_runs):
            r = full_run(seed0 + k, s)
            out["pos_kf"][li, k] = r["rm_kf"][POS_IDX].mean()
            out["pos_skf"][li, k] = r["rm_skf"][POS_IDX].mean()
            out["att_kf"][li, k] = np.rad2deg(r["rm_kf"][ATT_IDX]).mean()
            out["att_skf"][li, k] = np.rad2deg(r["rm_skf"][ATT_IDX]).mean()
            out["acc"][li, k] = r["acc"] * 100
            out["det"][li, k] = np.mean(np.isfinite(r["delays"])) * 100
            out["delay"][li, k] = (np.nanmean(r["delays"]) * DT
                                   if np.isfinite(r["delays"]).any() else np.nan)
            if progress: progress(li * n_runs + k + 1, L * n_runs)
    return out


def sweep_table(sw):
    hdr = (f"{'Noise x':>8} {'pos std':>8} {'KF pos':>8} {'SKF pos':>8} {'KF att':>8} {'SKF att':>8} "
           f"{'Mode acc':>9} {'Detected':>9} {'Delay':>8}\n"
           f"{'':>8} {'(m)':>8} {'(m)':>8} {'(m)':>8} {'(deg)':>8} {'(deg)':>8} "
           f"{'(%)':>9} {'(%)':>9} {'(s)':>8}\n")
    rows = ""
    for i, s in enumerate(sw["levels"]):
        d = np.nanmean(sw["delay"][i]) if np.isfinite(sw["delay"][i]).any() else np.nan
        rows += (f"{s:>7g}x {0.5*s:8.2f} {sw['pos_kf'][i].mean():8.3f} {sw['pos_skf'][i].mean():8.3f} "
                 f"{sw['att_kf'][i].mean():8.2f} {sw['att_skf'][i].mean():8.2f} "
                 f"{sw['acc'][i].mean():9.1f} {sw['det'][i].mean():9.0f} {d:8.2f}\n")
    return hdr + rows


C_TRUE, C_MEAS, C_KF, C_SKF = "#111111", "#adb5bd", "#d62828", "#1d6fd1"


def plot_sweep(fig, sw):
    """2x2 figure: position, orientation, mode accuracy/detection, detection delay."""
    fig.clear()
    ax = fig.subplots(2, 2)
    lv = sw["levels"]
    xl = [f"{s:g}x" for s in lv]
    xi = np.arange(len(lv))

    def band(a, key, color, ls, label):
        m, sd = np.nanmean(sw[key], 1), np.nanstd(sw[key], 1)
        a.errorbar(xi, m, yerr=sd, color=color, ls=ls, lw=2.4, marker="o", ms=8,
                   capsize=4, label=label)

    band(ax[0, 0], "pos_kf", C_KF, "--", "Ordinary KF")
    band(ax[0, 0], "pos_skf", C_SKF, "-", "SKF")
    ax[0, 0].plot(xi, (0.5 + 0.5 + 0.3) / 3 * lv, color=C_MEAS, ls=":", lw=2, label="raw sensor std (mean x,y,z)")
    ax[0, 0].set_title("1a. Position tracking error (mean RMSE x,y,z)")
    ax[0, 0].set_ylabel("RMSE (m)")

    band(ax[0, 1], "att_kf", C_KF, "--", "Ordinary KF")
    band(ax[0, 1], "att_skf", C_SKF, "-", "SKF")
    ax[0, 1].set_title("1b. Orientation tracking error (mean RMSE roll,pitch,yaw)")
    ax[0, 1].set_ylabel("RMSE (deg)")

    band(ax[1, 0], "acc", "#2a9d8f", "-", "Mode accuracy (%)")
    band(ax[1, 0], "det", "#e76f51", "--", "Switches detected (%)")
    ax[1, 0].axhline(25, color=C_MEAS, ls=":", lw=2, label="chance (25%)")
    ax[1, 0].set_ylim(0, 105)
    ax[1, 0].set_title("2a. Flight-mode tracking accuracy (SKF)")
    ax[1, 0].set_ylabel("%")

    band(ax[1, 1], "delay", "#7b2cbf", "-", "Mean detection delay")
    ax[1, 1].set_title("2b. Mode-switch detection delay (SKF)")
    ax[1, 1].set_ylabel("seconds")

    for a in ax.ravel():
        a.set_xticks(xi)
        a.set_xticklabels(xl)
        a.set_xlabel("measurement noise (x lab-sheet std-dev)")
        a.legend(fontsize=10)
        a.grid(alpha=0.3)
        if BOOST_IDX(lv) is not None:
            a.axvspan(BOOST_IDX(lv) - 0.4, BOOST_IDX(lv) + 0.4, color="#ffd166", alpha=0.18, lw=0)
    n = sw["acc"].shape[1]
    fig.suptitle(f"Tracking accuracy vs sensor noise  ({n} Monte-Carlo runs, error bars = 1 std; "
                 f"yellow = {NOISE_BOOST:g}x default)", fontsize=13)


def BOOST_IDX(levels):
    idx = np.where(np.isclose(levels, NOISE_BOOST))[0]
    return int(idx[0]) if len(idx) else None


# ----------------------------------------------------------------------------
# 4. GUI
# ----------------------------------------------------------------------------
def shade_modes(ax):
    start = 0
    for m, n in SCHEDULE:
        ax.axvspan(start * DT, (start + n) * DT, color=MODE_COLORS[m], alpha=0.10, lw=0)
        start += n



# ----------------------------------------------------------------------------
# 4b. Live 3D flight view (pure matplotlib - used by the GUI tab and by --headless)
# ----------------------------------------------------------------------------
def rot_zyx(phi, theta, psi):
    """Body->world rotation, Rz(yaw) Ry(pitch) Rx(roll). +pitch tips the nose down."""
    cp, sp = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cy, sy = np.cos(psi), np.sin(psi)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class DroneArtist:
    """An X-frame quadcopter drawn with 3D lines: 2 arms, 4 rotor rings, spinning blades,
    a hub and a nose line. Front rotors/nose are orange so heading is always visible."""
    ANG = np.linspace(0, 2 * np.pi, 25)
    FRONT = "#ff9f1c"

    def __init__(self, ax, color, lw=2.4, alpha=1.0, blades=True):
        mk = lambda c, w, **kw: ax.plot([], [], [], color=c, lw=w, alpha=alpha, **kw)[0]
        self.arms = [mk(color, lw * 1.5, solid_capstyle="round") for _ in range(2)]
        self.rings = [mk(self.FRONT if k < 2 else color, lw) for k in range(4)]
        self.blades = [mk(color, lw * 0.7) for _ in range(4)] if blades else []
        self.nose = mk(self.FRONT, lw * 1.4, solid_capstyle="round")
        self.hub = ax.plot([], [], [], "o", color=color, ms=lw * 2.2, alpha=alpha)[0]

    def artists(self):
        return self.arms + self.rings + self.blades + [self.nose, self.hub]

    def set_visible(self, v):
        for a in self.artists():
            a.set_visible(v)

    def update(self, p, rpy, size, spin):
        R = rot_zyx(*rpy)
        a = size / np.sqrt(2)
        rr = 0.45 * size
        lift = np.array([0, 0, 0.06 * size])
        rotor = np.array([[a, -a, 0], [a, a, 0], [-a, a, 0], [-a, -a, 0]])   # FR FL BL BR
        W = lambda pts: (R @ np.asarray(pts, float).T).T + p
        P = W(rotor)
        for ln, (i, j) in zip(self.arms, [(0, 2), (1, 3)]):
            ln.set_data_3d(*zip(P[i], P[j]))
        circ = np.stack([rr * np.cos(self.ANG), rr * np.sin(self.ANG), np.zeros_like(self.ANG)], 1)
        for k, ring in enumerate(self.rings):
            C = W(rotor[k] + lift + circ)
            ring.set_data_3d(C[:, 0], C[:, 1], C[:, 2])
        for k, bl in enumerate(self.blades):
            ang = (spin if k % 2 == 0 else -spin) + k
            d = rr * np.array([np.cos(ang), np.sin(ang), 0.0])
            B = W([rotor[k] + lift - d, rotor[k] + lift + d])
            bl.set_data_3d(B[:, 0], B[:, 1], B[:, 2])
        N = W([[0, 0, 0], [1.3 * size, 0, 0]])
        self.nose.set_data_3d(N[:, 0], N[:, 1], N[:, 2])
        H = W([[0, 0, 0.03 * size]])
        self.hub.set_data_3d(H[:, 0], H[:, 1], H[:, 2])


class LiveFlight:
    """Big 3D view (true / SKF / KF quadcopters + trails) beside live mode-probability
    bars, mode-probability timeline, position-error and attitude-error panels.
    show(frame_float) redraws everything for that (interpolated) time step."""
    HALF_SPAN = 7.0          # half-width of the view (m) in follow-camera mode

    def __init__(self, fig, res):
        self.fig, self.r = fig, res
        self.follow, self.show_kf = True, True
        self._last_follow = None
        X, Xk, Xs = res["X"], res["Xkf"], res["Xskf"]
        allp = np.vstack([X[:, :3], Xk[:, :3], Xs[:, :3]])
        lo, hi = allp.min(0) - 1.0, allp.max(0) + 1.0
        c, rng = (lo + hi) / 2, hi - lo
        rng = np.maximum(rng, 0.35 * rng.max())          # keep a sensible box, no axis squashed
        self.lo, self.hi = c - rng / 2, c + rng / 2
        self._build()

    # ---- layout
    def _build(self):
        fig, r = self.fig, self.r
        fig.clear()
        gs = fig.add_gridspec(4, 2, width_ratios=[1.9, 1], height_ratios=[1, 1, 1, 1])
        ax = self.ax = fig.add_subplot(gs[:, 0], projection="3d")
        X = r["X"]
        ax.plot(X[:, 0], X[:, 1], X[:, 2], color=C_TRUE, lw=1.0, alpha=0.25)
        for k, nm in zip(SWITCH_STEPS, ["F", "T", "C", "H"]):
            m = TRUE_MODES[k]
            ax.plot([X[k, 0]], [X[k, 1]], [X[k, 2]], "o", ms=9, mfc="none", mec=MODE_COLORS[m], mew=2)
            ax.text(X[k, 0], X[k, 1], X[k, 2] + 0.4, f"{k*DT:.0f}s -> {nm}", color=MODE_COLORS[m],
                    fontsize=10, fontweight="bold")
        self.trail = {n: ax.plot([], [], [], color=c, lw=w, ls=ls)[0] for n, c, w, ls in
                      [("true", C_TRUE, 2.6, "-"), ("skf", C_SKF, 2.0, "-"), ("kf", C_KF, 1.8, "--")]}
        self.err = {n: ax.plot([], [], [], color=c, lw=1.2, ls=":", alpha=0.8)[0]
                    for n, c in [("skf", C_SKF), ("kf", C_KF)]}
        self.stem = ax.plot([], [], [], color="#555555", lw=1, ls="--")[0]
        self.foot = ax.plot([], [], [], "x", color="#555555", ms=9, mew=2)[0]
        self.drone = {"true": DroneArtist(ax, C_TRUE, 2.8, 1.0),
                      "skf": DroneArtist(ax, C_SKF, 2.2, 0.95, blades=False),
                      "kf": DroneArtist(ax, C_KF, 2.0, 0.75, blades=False)}
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
        ax.view_init(elev=24, azim=-58)
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([0], [0], color=C_TRUE, lw=3, label="True drone"),
                           Line2D([0], [0], color=C_SKF, lw=3, label="SKF estimate"),
                           Line2D([0], [0], color=C_KF, lw=3, ls="--", label="Ordinary KF estimate"),
                           Line2D([0], [0], color=DroneArtist.FRONT, lw=3, label="front rotors / nose")],
                  loc="upper left", fontsize=10)
        # --- 2D side panels
        self.axb = fig.add_subplot(gs[0, 1])
        self.bars = self.axb.bar(range(4), np.zeros(4), color=MODE_COLORS, edgecolor="k", linewidth=0)
        self.axb.set_xticks(range(4)); self.axb.set_xticklabels(MODE_NAMES)
        self.axb.set_ylim(0, 1.08)
        self.axb.set_title("SKF belief P(mode | z)  -  black outline = true mode", fontsize=11)
        self.btxt = self.axb.text(0.5, 0.97, "", transform=self.axb.transAxes, ha="center", va="top",
                                  fontsize=11, fontweight="bold")
        self.axm = fig.add_subplot(gs[1, 1])
        shade_modes(self.axm)
        for m in range(4):
            self.axm.plot(TIME, r["MU"][:, m], color=MODE_COLORS[m], lw=1.8, label=MODES[m])
        self.axm.set_ylim(-0.03, 1.05); self.axm.set_title("Mode probabilities over time", fontsize=11)
        self.axm.legend(ncol=4, loc="upper right", fontsize=9)
        self.axp = fig.add_subplot(gs[2, 1], sharex=self.axm)
        shade_modes(self.axp)
        self.e_raw = np.linalg.norm(r["Z"][:, :3] - X[:, :3], axis=1)
        self.e_kf = np.linalg.norm(r["Xkf"][:, :3] - X[:, :3], axis=1)
        self.e_skf = np.linalg.norm(r["Xskf"][:, :3] - X[:, :3], axis=1)
        for e, c, lab in [(self.e_raw, C_MEAS, "raw sensor"), (self.e_kf, C_KF, "KF"), (self.e_skf, C_SKF, "SKF")]:
            self.axp.plot(TIME, e, color=c, lw=1, alpha=0.25)
        self.pl = {n: self.axp.plot([], [], color=c, lw=2, label=lab)[0] for n, c, lab in
                   [("raw", C_MEAS, "raw sensor"), ("kf", C_KF, "KF"), ("skf", C_SKF, "SKF")]}
        self.axp.set_title("Position error |e| (m)", fontsize=11); self.axp.legend(ncol=3, fontsize=9, loc="upper left")
        self.axa = fig.add_subplot(gs[3, 1], sharex=self.axm)
        shade_modes(self.axa)
        da = lambda A: np.linalg.norm(np.rad2deg(A[:, 6:9] - X[:, 6:9]), axis=1)
        self.a_kf, self.a_skf = da(r["Xkf"]), da(r["Xskf"])
        for e, c in [(self.a_kf, C_KF), (self.a_skf, C_SKF)]:
            self.axa.plot(TIME, e, color=c, lw=1, alpha=0.25)
        self.pa = {"kf": self.axa.plot([], [], color=C_KF, lw=2, label="KF")[0],
                   "skf": self.axa.plot([], [], color=C_SKF, lw=2, label="SKF")[0]}
        self.axa.set_title("Attitude error (deg, roll/pitch/yaw)", fontsize=11)
        self.axa.set_xlabel("time (s)"); self.axa.legend(ncol=2, fontsize=9, loc="upper left")
        self.cursors = [a.axvline(0, color="k", lw=1.5) for a in (self.axm, self.axp, self.axa)]
        self.axm.set_xlim(0, TIME[-1])
        self.show(0.0)

    # ---- one frame
    def show(self, fi):
        r = self.r
        T = len(r["X"])
        fi = float(np.clip(fi, 0, T - 1))
        i0 = int(fi); i1 = min(i0 + 1, T - 1); f = fi - i0; i = int(round(fi))
        g = lambda A: A[i0] * (1 - f) + A[i1] * f
        ax = self.ax
        if self.follow:
            c = g(r["X"])[:3]
            lo, hi = c - self.HALF_SPAN, c + self.HALF_SPAN
            ax.set_box_aspect((1, 1, 1))
        else:
            lo, hi = self.lo, self.hi
            if self._last_follow is not False:
                ax.set_box_aspect(tuple(hi - lo))
        if self.follow or self._last_follow is not False:
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        self._last_follow = self.follow
        size = (0.075 if self.follow else 0.10) * float((hi - lo).max())
        spin = fi * 2.2
        P = {}
        for n, A in (("true", r["X"]), ("skf", r["Xskf"]), ("kf", r["Xkf"])):
            x = g(A)
            P[n] = x[:3]
            self.drone[n].update(x[:3], x[6:9], size, spin)
            tr = np.vstack([A[:i0 + 1, :3], x[:3]])
            self.trail[n].set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])
        for n in ("skf", "kf"):
            seg = np.vstack([P["true"], P[n]])
            self.err[n].set_data_3d(seg[:, 0], seg[:, 1], seg[:, 2])
        p = P["true"]
        self.stem.set_data_3d([p[0], p[0]], [p[1], p[1]], [p[2], lo[2]])
        self.foot.set_data_3d([p[0]], [p[1]], [lo[2]])
        for obj in (self.drone["kf"],):
            obj.set_visible(self.show_kf)
        self.trail["kf"].set_visible(self.show_kf); self.err["kf"].set_visible(self.show_kf)
        m = TRUE_MODES[i]; est = int(r["MU"][i].argmax())
        ok = (m == est)
        ax.set_title(f"t = {fi*DT:4.1f} s   |   true mode: {MODE_NAMES[m]}   |   "
                     f"SKF belief: {MODE_NAMES[est]} ({r['MU'][i, est]*100:.0f}%)  "
                     f"{'OK' if ok else 'wrong'}",
                     color=MODE_COLORS[m], fontsize=14, fontweight="bold")
        for k, b in enumerate(self.bars):
            b.set_height(r["MU"][i, k])
            b.set_linewidth(3.5 if k == m else 0)
        self.btxt.set_text(f"SKF says {MODE_NAMES[est]}  (true: {MODE_NAMES[m]})")
        self.btxt.set_color("#2a9d8f" if ok else "#d62828")
        for ln, e in ((self.pl["raw"], self.e_raw), (self.pl["kf"], self.e_kf), (self.pl["skf"], self.e_skf)):
            ln.set_data(TIME[:i + 1], e[:i + 1])
        self.pa["kf"].set_data(TIME[:i + 1], self.a_kf[:i + 1]); self.pa["skf"].set_data(TIME[:i + 1], self.a_skf[:i + 1])
        for c in self.cursors:
            c.set_xdata([fi * DT, fi * DT])
        for a_, ymax in ((self.axp, max(self.e_raw.max(), self.e_kf.max()) * 1.08),
                         (self.axa, max(self.a_kf.max(), self.a_skf.max()) * 1.08)):
            a_.set_ylim(0, ymax)


if not HEADLESS:
    matplotlib.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
                                "legend.fontsize": 11, "axes.grid": True, "grid.alpha": 0.3})

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("Switching Kalman Filter - Quadcopter State Estimation Lab (10x noise)")
            self.geometry("1500x950")
            self.minsize(1100, 750)
            self.res = None
            self.anim_job = None
            self.fi = 0.0
            self._slider_busy = False
            self._build_controls()
            self._build_tabs()
            self.after(100, self.run_main)
            self.nb.select(3)

        def _build_controls(self):
            bar = ttk.Frame(self, padding=6)
            bar.pack(side="top", fill="x")
            ttk.Label(bar, text="Seed:").pack(side="left")
            self.seed_var = tk.IntVar(value=7)
            ttk.Spinbox(bar, from_=0, to=99999, width=7, textvariable=self.seed_var).pack(side="left", padx=(2, 12))
            ttk.Label(bar, text="Noise (x sheet std):").pack(side="left")
            self.rs_var = tk.StringVar(value=f"{NOISE_BOOST:g}")
            ttk.Combobox(bar, width=4, state="readonly",
                         values=[f"{s:g}" for s in NOISE_LEVELS],
                         textvariable=self.rs_var).pack(side="left", padx=(2, 12))
            ttk.Button(bar, text="Run experiment", command=self.run_main).pack(side="left", padx=4)
            ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=10)
            ttk.Label(bar, text="Monte-Carlo runs:").pack(side="left")
            self.mc_var = tk.IntVar(value=10)
            ttk.Spinbox(bar, from_=1, to=200, width=5, textvariable=self.mc_var).pack(side="left", padx=(2, 8))
            self.ext_btn = ttk.Button(bar, text="Run noise sweep (tracking accuracy)", command=self.run_ext)
            self.ext_btn.pack(side="left", padx=4)
            self.status = tk.StringVar(value="Ready")
            ttk.Label(bar, textvariable=self.status, foreground="#1d6fd1").pack(side="right")

        def _build_tabs(self):
            self.nb = ttk.Notebook(self)
            self.nb.pack(fill="both", expand=True)
            self.figs = {}
            for key, title in [("pos", "A. Position"), ("hid", "B. Hidden states"),
                               ("mode", "C. Mode inference"), ("anim", "Live 3D flight")]:
                f = ttk.Frame(self.nb)
                self.nb.add(f, text=title)
                if key == "anim":
                    bb = ttk.Frame(f, padding=4)
                    bb.pack(side="bottom", fill="x")
                    ttk.Button(bb, text="Play", command=self.anim_play).pack(side="left", padx=3)
                    ttk.Button(bb, text="Pause", command=self.anim_pause).pack(side="left", padx=3)
                    ttk.Button(bb, text="Restart", command=self.anim_restart).pack(side="left", padx=3)
                    ttk.Label(bb, text="Speed:").pack(side="left", padx=(12, 2))
                    self.speed_var = tk.StringVar(value="1x")
                    sp = ttk.Combobox(bb, width=5, state="readonly", textvariable=self.speed_var,
                                      values=["0.25x", "0.5x", "1x", "2x", "4x"])
                    sp.pack(side="left")
                    self.follow_var = tk.BooleanVar(value=True)
                    self.kf_var = tk.BooleanVar(value=True)
                    ttk.Checkbutton(bb, text="Follow camera", variable=self.follow_var,
                                    command=self._opt_changed).pack(side="left", padx=10)
                    ttk.Checkbutton(bb, text="Show ordinary KF", variable=self.kf_var,
                                    command=self._opt_changed).pack(side="left", padx=4)
                    self.time_lbl = tk.StringVar(value="t = 0.0 s")
                    ttk.Label(bb, textvariable=self.time_lbl, width=18).pack(side="right", padx=6)
                    self.scrub = ttk.Scale(bb, from_=0, to=T_STEPS - 1, orient="horizontal",
                                           command=self._scrub)
                    self.scrub.pack(side="left", fill="x", expand=True, padx=10)
                fig = Figure(constrained_layout=True)
                canvas = FigureCanvasTkAgg(fig, master=f)
                NavigationToolbar2Tk(canvas, f).update()
                canvas.get_tk_widget().pack(fill="both", expand=True)
                self.figs[key] = (fig, canvas)
            mf = ttk.Frame(self.nb)
            self.nb.add(mf, text="D. Metrics")
            left = ttk.Frame(mf, padding=8)
            left.pack(side="left", fill="y")
            cols = ("state", "unit", "kf", "skf", "imp")
            self.tree = ttk.Treeview(left, columns=cols, show="headings", height=13)
            for c, t, w in [("state", "State", 70), ("unit", "Unit", 60), ("kf", "KF RMSE", 100),
                            ("skf", "SKF RMSE", 100), ("imp", "SKF gain", 90)]:
                self.tree.heading(c, text=t)
                self.tree.column(c, width=w, anchor="center")
            self.tree.pack(side="top")
            self.summary = tk.Text(left, width=52, height=14, font=("Consolas", 11), wrap="word")
            self.summary.pack(side="top", pady=8, fill="x")
            rf = ttk.Frame(mf)
            rf.pack(side="left", fill="both", expand=True)
            fig = Figure(constrained_layout=True)
            canvas = FigureCanvasTkAgg(fig, master=rf)
            NavigationToolbar2Tk(canvas, rf).update()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self.figs["met"] = (fig, canvas)
            ef = ttk.Frame(self.nb)
            self.nb.add(ef, text="Noise sweep: tracking accuracy")
            self.ext_text = tk.Text(ef, height=9, font=("Consolas", 11))
            self.ext_text.pack(side="bottom", fill="x")
            fig = Figure(constrained_layout=True)
            canvas = FigureCanvasTkAgg(fig, master=ef)
            NavigationToolbar2Tk(canvas, ef).update()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self.figs["ext"] = (fig, canvas)
            self.ext_text.insert("1.0", "Press 'Run noise sweep' to track position/orientation and flight mode "
                                        f"accuracy across noise levels {NOISE_LEVELS} x lab-sheet std-dev.")

        def run_main(self):
            self.anim_pause()
            self.status.set("Running...")
            self.update_idletasks()
            self.res = full_run(self.seed_var.get(), float(self.rs_var.get()))
            r = self.res
            self.plot_pos(r); self.plot_hidden(r); self.plot_mode(r)
            self.plot_metrics(r); self.setup_anim(r)
            self.status.set(f"Done | seed {self.seed_var.get()}, noise x{self.rs_var.get()} | "
                            f"SKF mode accuracy {r['acc']*100:.1f}%")

        def plot_pos(self, r):
            fig, canvas = self.figs["pos"]
            fig.clear()
            axs = fig.subplots(3, 1, sharex=True)
            for i, ax in enumerate(axs):
                shade_modes(ax)
                ax.plot(TIME, r["Z"][:, i], ".", color=C_MEAS, ms=5, label="Measurement")
                ax.plot(TIME, r["X"][:, i], color=C_TRUE, lw=2.6, label="True")
                ax.plot(TIME, r["Xkf"][:, i], color=C_KF, lw=2, ls="--", label="Ordinary KF")
                ax.plot(TIME, r["Xskf"][:, i], color=C_SKF, lw=2.2, label="SKF")
                ax.set_ylabel(f"{STATE_NAMES[i]} (m)")
            axs[0].set_title("Position estimation (shaded bands = true flight mode: "
                             "grey H, green F, orange T, purple C)")
            axs[0].legend(ncol=4, loc="upper left")
            axs[-1].set_xlabel("time (s)")
            canvas.draw_idle()

        def plot_hidden(self, r):
            fig, canvas = self.figs["hid"]
            fig.clear()
            idx = [3, 4, 5, 6, 7, 8]
            labels = ["vx (m/s)", "vy (m/s)", "vz (m/s)", "phi roll (rad)", "theta pitch (rad)", "psi yaw (rad)"]
            axs = fig.subplots(3, 2, sharex=True)
            for k, (i, lab) in enumerate(zip(idx, labels)):
                ax = axs[k % 3, k // 3]
                shade_modes(ax)
                if i == 8:
                    ax.plot(TIME, r["Z"][:, 3], ".", color=C_MEAS, ms=5, label="Measurement")
                ax.plot(TIME, r["X"][:, i], color=C_TRUE, lw=2.6, label="True")
                ax.plot(TIME, r["Xkf"][:, i], color=C_KF, lw=2, ls="--", label="Ordinary KF")
                ax.plot(TIME, r["Xskf"][:, i], color=C_SKF, lw=2.2, label="SKF")
                ax.set_ylabel(lab)
                if k % 3 == 2: ax.set_xlabel("time (s)")
            axs[0, 0].set_title("Linear velocity (not measured)")
            axs[0, 1].set_title("Attitude (only yaw measured)")
            axs[0, 0].legend(loc="upper left")
            canvas.draw_idle()

        def plot_mode(self, r):
            fig, canvas = self.figs["mode"]
            fig.clear()
            gs = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 1, 1.2])
            axs = [fig.add_subplot(gs[i]) for i in range(5)]
            for a in axs[1:]:
                a.sharex(axs[0])
            for m in range(4):
                ax = axs[m]
                ax.fill_between(TIME, 0, (TRUE_MODES == m).astype(float), step="mid",
                                color=MODE_COLORS[m], alpha=0.18, label="true mode active")
                ax.plot(TIME, r["MU"][:, m], color=MODE_COLORS[m], lw=2.6, label=f"P({MODES[m]}) - {MODE_NAMES[m]}")
                for k in SWITCH_STEPS: ax.axvline(k * DT, color="k", ls=":", lw=1)
                ax.set_ylim(-0.03, 1.05)
                ax.set_ylabel(f"P({MODES[m]})")
                ax.legend(loc="upper right", ncol=2)
                if m < 3: ax.tick_params(labelbottom=False)
            axs[0].set_title("SKF posterior mode probabilities P(s_t | z_1:t); dotted lines = true switches at 3, 7, 10, 13 s")
            ax = axs[4]
            ax.step(TIME, TRUE_MODES, where="mid", color=C_TRUE, lw=4, alpha=0.5, label="True mode")
            ax.step(TIME, r["MU"].argmax(1), where="mid", color=C_SKF, lw=2, label="SKF argmax")
            ax.set_yticks(range(4)); ax.set_yticklabels(MODES)
            ax.set_xlabel("time (s)"); ax.set_ylabel("mode")
            ax.legend(loc="upper right", ncol=2)
            canvas.draw_idle()

        def plot_metrics(self, r):
            for row in self.tree.get_children(): self.tree.delete(row)
            for i, n in enumerate(STATE_NAMES):
                kf, sk = r["rm_kf"][i], r["rm_skf"][i]
                self.tree.insert("", "end", values=(n, STATE_UNITS[i], f"{kf:.4f}", f"{sk:.4f}",
                                                    f"{(1 - sk / kf) * 100:+.0f}%"))
            d = r["delays"]
            sw_names = ["3.0 s  H->F", "7.0 s  F->T", "10.0 s T->C", "13.0 s C->H"]
            txt = f"Mode accuracy (SKF): {r['acc']*100:.1f}%\n"
            txt += f"Mean RMSE  KF: {r['rm_kf'].mean():.4f}   SKF: {r['rm_skf'].mean():.4f}\n\n"
            txt += "Mode detection delay (argmax = new mode)\n"
            for nm, dd in zip(sw_names, d):
                txt += f"  {nm}: " + ("not detected" if np.isnan(dd) else f"{int(dd)} steps ({dd*DT:.1f} s)") + "\n"
            self.summary.delete("1.0", "end"); self.summary.insert("1.0", txt)
            fig, canvas = self.figs["met"]
            fig.clear()
            ax = fig.add_subplot(111)
            xs = np.arange(12); w = 0.38
            ax.bar(xs - w/2, r["rm_kf"], w, color=C_KF, label="Ordinary KF")
            ax.bar(xs + w/2, r["rm_skf"], w, color=C_SKF, label="SKF")
            ax.set_yscale("log"); ax.set_xticks(xs); ax.set_xticklabels(STATE_NAMES)
            ax.set_ylabel("RMSE (log scale, native units)")
            ax.set_title("RMSE for all 12 state variables")
            ax.legend()
            canvas.draw_idle()

        # ---- live 3D flight replay
        def setup_anim(self, r):
            self.anim_pause()
            self.live = LiveFlight(self.figs["anim"][0], r)
            self.fi = 0.0
            self._render()
            self.anim_play()

        def _render(self):
            self.live.follow = bool(self.follow_var.get())
            self.live.show_kf = bool(self.kf_var.get())
            self.live.show(self.fi)
            self.figs["anim"][1].draw_idle()
            self._slider_busy = True
            self.scrub.set(self.fi)
            self._slider_busy = False
            self.time_lbl.set(f"t = {self.fi * DT:4.1f} / {(T_STEPS - 1) * DT:.1f} s")

        def _speed(self):
            return float(self.speed_var.get().rstrip("x"))

        def anim_play(self):
            if self.res is None or self.anim_job is not None:
                return
            if self.fi >= T_STEPS - 1:
                self.fi = 0.0
            self._tick()

        def _tick(self):
            # 33 ms per tick; real time = 0.1 s per filter step -> 0.33 steps per tick at 1x
            self.fi = min(self.fi + 0.33 * self._speed(), T_STEPS - 1)
            self._render()
            if self.fi < T_STEPS - 1:
                self.anim_job = self.after(33, self._tick)
            else:
                self.anim_job = None

        def anim_pause(self):
            if self.anim_job is not None:
                self.after_cancel(self.anim_job)
                self.anim_job = None

        def anim_restart(self):
            self.anim_pause()
            self.fi = 0.0
            self.anim_play()

        def _scrub(self, v):
            if self._slider_busy or self.res is None:
                return
            self.anim_pause()
            self.fi = float(v)
            self._render()

        def _opt_changed(self):
            if self.res is not None:
                self._render()

        # ---- noise sweep (background thread)
        def run_ext(self):
            self.ext_btn.state(["disabled"])
            n, seed0 = self.mc_var.get(), self.seed_var.get()
            self._ext_out = None
            self._ext_prog = (0, 1)
            self.status.set("Noise sweep running...")
            threading.Thread(target=self._ext_worker, args=(n, seed0), daemon=True).start()
            self.after(200, self._ext_poll)

        def _ext_worker(self, n, seed0):
            def prog(i, tot): self._ext_prog = (i, tot)
            self._ext_out = noise_sweep(n, seed0, NOISE_LEVELS, prog)

        def _ext_poll(self):
            if self._ext_out is None:
                i, tot = self._ext_prog
                self.status.set(f"Noise sweep running... {i}/{tot}")
                self.after(300, self._ext_poll); return
            fig, canvas = self.figs["ext"]
            plot_sweep(fig, self._ext_out)
            canvas.draw_idle()
            self.ext_text.delete("1.0", "end"); self.ext_text.insert("1.0", sweep_table(self._ext_out))
            self.ext_btn.state(["!disabled"])
            self.status.set("Noise sweep finished")
            self.nb.select(5)


if __name__ == "__main__":
    if HEADLESS:
        args = [a for a in sys.argv[1:] if a != "--headless"]
        n = int(args[0]) if args else 30
        sw = noise_sweep(n, 7)
        fig = Figure(figsize=(15, 9), constrained_layout=True)
        plot_sweep(fig, sw)
        fig.savefig("noise_sweep.png", dpi=130)
        # also a single-run overview at the default boosted noise
        r = full_run(7, NOISE_BOOST)
        f2 = Figure(figsize=(15, 10), constrained_layout=True)
        ax = f2.subplots(4, 2)
        for i in range(3):
            a = ax[i, 0]; shade_modes(a)
            a.plot(TIME, r["Z"][:, i], ".", color=C_MEAS, ms=4)
            a.plot(TIME, r["X"][:, i], color=C_TRUE, lw=2.4, label="True")
            a.plot(TIME, r["Xkf"][:, i], color=C_KF, ls="--", label="KF")
            a.plot(TIME, r["Xskf"][:, i], color=C_SKF, label="SKF")
            a.set_ylabel(STATE_NAMES[i] + " (m)")
        for j, i in enumerate(ATT_IDX):
            a = ax[j, 1]; shade_modes(a)
            a.plot(TIME, np.rad2deg(r["X"][:, i]), color=C_TRUE, lw=2.4)
            a.plot(TIME, np.rad2deg(r["Xkf"][:, i]), color=C_KF, ls="--")
            a.plot(TIME, np.rad2deg(r["Xskf"][:, i]), color=C_SKF)
            a.set_ylabel(STATE_NAMES[i] + " (deg)")
        ax[0, 0].legend(ncol=3); ax[0, 0].set_title(f"Position @ {NOISE_BOOST:g}x noise")
        ax[0, 1].set_title("Orientation")
        a = ax[3, 0]
        for m in range(4): a.plot(TIME, r["MU"][:, m], color=MODE_COLORS[m], label=f"P({MODES[m]})")
        a.legend(ncol=4); a.set_ylabel("P(mode)"); a.set_xlabel("time (s)")
        a = ax[3, 1]
        a.step(TIME, TRUE_MODES, where="mid", color=C_TRUE, lw=4, alpha=0.5, label="True")
        a.step(TIME, r["MU"].argmax(1), where="mid", color=C_SKF, label="SKF argmax")
        a.set_yticks(range(4)); a.set_yticklabels(MODES); a.legend(); a.set_xlabel("time (s)")
        f2.savefig("single_run_10x.png", dpi=110)
        f3 = Figure(figsize=(16, 9), constrained_layout=True)
        live = LiveFlight(f3, r)
        for tt in (2.0, 5.0, 8.5, 11.5):
            live.show(tt / DT)
            f3.savefig(f"live_frame_{tt:.1f}s.png", dpi=80)
        live.follow = False
        live.show(8.5 / DT)
        f3.savefig("live_frame_fullview_8.5s.png", dpi=80)
        print(sweep_table(sw))
        print(f"single run @ {NOISE_BOOST:g}x: mode acc {r['acc']*100:.1f}%, delays(steps) {r['delays']}")
    else:
        App().mainloop()
