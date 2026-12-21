"""
Live GUI: Kernel SVM (kernel trick) for quadcopter flight-mode recognition
STRAIGHT (0) vs GENTLE TURN (1).  Soft-margin SVM solved in the DUAL with SMO, trained live.

    f(x) = sum_i alpha_i y_i K(x_i, x) + b        decision boundary:  f(x) = 0   (margins: f = +/-1)

Kernels: RBF (Gaussian), Polynomial, Linear.  Only support vectors (alpha_i > 0) are used to evaluate f.

Tabs
  1. Live SVM training     decision boundary f(x)=0 + margins + support vectors drawn LARGE, dual/primal objective, accuracy
  2. Decision boundary 3D  decision surface f(phi, r) with the f=0 plane cut, boundary curve, margins, data, SV coefficients
  3. 3D quadcopter flight  dark-theme animated quadcopter (spinning rotors, tilt, trail), true vs SVM-predicted mode,
                           live position on the decision boundary, decision value f(t) timeline
  4. Data (Fig 1, 2)       trajectories of two flights + class distribution per split
  5. Features (Fig 6)      feature histograms, phi-vs-r scatter, kernel Gram matrix sorted by class
  6. Results (Fig 4, 5)    test confusion matrix, ROC curve, per-class precision/recall/F1
  7. Learning curve (Fig 7) test accuracy / ROC-AUC vs number of training flights

Requires: Python 3.9+, numpy, pandas, matplotlib, tkinter   (no scikit-learn needed: SMO is implemented here)
Run:      python quadcopter_svm_gui.py          (headless check:  python quadcopter_svm_gui.py --selftest [outdir])
"""
import sys, os, threading, queue, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="No contour levels were found")

DT, G = 0.1, 9.81
EXCL = 0.5
STATE = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
C_ST, C_TU = "#1f77b4", "#d62728"


# ============================================================ simulator
def sample_durations(rng, T):
    ns = [n for n in range(4, 8) if 4.0 <= T / n <= 7.0]
    n = int(rng.choice(ns))
    for _ in range(10000):
        d = rng.dirichlet(np.ones(n) * 8) * T
        if d.min() >= 3.0 and d.max() <= 8.0:
            return d
    return np.full(n, T / n)


def make_flight(rng, fid, noise=0.0):
    T = round(rng.uniform(30, 45), 1)
    d = sample_durations(rng, T)
    n = len(d)
    while True:
        modes = rng.integers(0, 2, n)
        if 0 < modes.sum() < n:
            break
    edges = np.round(np.concatenate([[0.0], np.cumsum(d)]) / DT) * DT
    edges[-1] = T
    om = np.where(modes == 1, rng.choice([-1, 1], n) * rng.uniform(0.05, 0.20, n),
                  rng.uniform(-0.02, 0.02, n))
    vh_seg = rng.uniform(2, 5, n)
    vz_seg = rng.uniform(-0.03, 0.03, n)
    t = np.arange(int(round(T / DT)) + 1) * DT
    N = len(t)

    def profile(vals):
        kt, kv = [0.0], [vals[0]]
        for i in range(1, n):
            r = rng.uniform(0.5, 1.0)
            kt += [edges[i] - r / 2, edges[i] + r / 2]
            kv += [vals[i - 1], vals[i]]
        kt.append(T); kv.append(vals[-1])
        return np.interp(t, kt, kv)

    omega, vh, vz = profile(om), profile(vh_seg), profile(vz_seg)
    psi_u = rng.uniform(-np.pi, np.pi) + np.concatenate([[0], np.cumsum(omega[:-1] * DT)])
    vx, vy = vh * np.cos(psi_u), vh * np.sin(psi_u)
    x = rng.uniform(-50, 50) + np.concatenate([[0], np.cumsum(vx[:-1] * DT)])
    y = rng.uniform(-50, 50) + np.concatenate([[0], np.cumsum(vy[:-1] * DT)])
    z = rng.uniform(2, 8) + np.concatenate([[0], np.cumsum(vz[:-1] * DT)])
    phi = np.arctan(vh * omega / G)
    theta = np.arctan2(vz, vh)
    p, q = np.gradient(phi, DT), np.gradient(theta, DT)
    r = np.gradient(psi_u, DT)
    psi = (psi_u + np.pi) % (2 * np.pi) - np.pi
    seg = np.searchsorted(edges[1:-1], t, side="right")
    label = modes[seg]
    dist = np.min(np.abs(t[:, None] - edges[1:-1][None, :]), axis=1)
    df = pd.DataFrame(dict(x=x, y=y, z=z, vx=vx, vy=vy, vz=vz, phi=phi, theta=theta, psi=psi,
                           p=p, q=q, r=r, label=label, flight_id=fid, time=t,
                           excluded=dist <= EXCL + 1e-9))
    if noise > 0:  # zero-mean Gaussian noise, different std per unit group; labels stay true
        std = dict(x=0.05, y=0.05, z=0.05, vx=0.05, vy=0.05, vz=0.05,
                   phi=0.002, theta=0.002, psi=0.002, p=0.005, q=0.005, r=0.005)
        for c in STATE:
            df[c] = df[c] + rng.normal(0, std[c] * noise, N)
    return df


def build_dataset(seed, n_flights, noise):
    rng = np.random.default_rng(seed)
    flights = [make_flight(rng, i, noise) for i in range(n_flights)]
    full = pd.concat(flights, ignore_index=True)
    kept = full[~full.excluded].reset_index(drop=True)
    n_tr = int(round(0.70 * n_flights)); n_va = int(round(0.15 * n_flights))
    cnt = kept.groupby("flight_id").label.agg(["sum", "count"])
    pool = lambda ids: cnt.loc[ids, "sum"].sum() / cnt.loc[ids, "count"].sum()
    rs = np.random.default_rng(seed + 7)
    best, bestdev = None, 9
    for _ in range(1000):                        # flight-level, roughly stratified split
        perm = rs.permutation(n_flights)
        tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
        dev = max(abs(pool(va) - pool(tr)), abs(pool(te) - pool(tr)))
        if dev < bestdev:
            bestdev, best = dev, (np.sort(tr), np.sort(va), np.sort(te))
    ids = dict(train=best[0], val=best[1], test=best[2])
    dfs = {k: kept[kept.flight_id.isin(v)].sample(frac=1.0, random_state=seed).reset_index(drop=True)
           for k, v in ids.items()}
    return flights, ids, dfs


# ============================================================ kernel SVM (dual, SMO)
KERNELS = {"RBF (Gaussian)": "rbf", "Polynomial": "poly", "Linear": "linear"}
FEATSETS = {"All 12 states": list(STATE),
            "Attitude, rates, vz": ["phi", "theta", "p", "q", "r", "vz"],
            "phi and r only": ["phi", "r"]}


def kernel(A, B, kind, g, deg):
    """Gram block K(A_i, B_j).  The kernel trick: inner products in feature space without ever forming phi(x)."""
    if kind == "linear":
        return A @ B.T
    if kind == "poly":
        return (g * (A @ B.T) + 1.0) ** deg
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)      # RBF: exp(-g ||a-b||^2)
    np.maximum(d, 0.0, out=d)
    return np.exp(-g * d, out=d)


def gamma_of(txt, kind, d):
    t = str(txt).strip().lower()
    if t in ("", "auto", "scale"):
        return (3.0 if kind == "rbf" else 1.0) / d
    return float(t)


def calc_rho(a, G, y, C):
    yG = y * G
    free = (a > 1e-10) & (a < C - 1e-10)
    if free.any():
        return float(yG[free].mean())
    ub_m = ((a >= C - 1e-10) & (y < 0)) | ((a <= 1e-10) & (y > 0))
    lb_m = ((a >= C - 1e-10) & (y > 0)) | ((a <= 1e-10) & (y < 0))
    ub = yG[ub_m].min() if ub_m.any() else 0.0
    lb = yG[lb_m].max() if lb_m.any() else 0.0
    return 0.5 * (ub + lb)


def smo(K, y, C, eps=1e-3, max_iter=20000, chunk=10, cb=None, stop=lambda: False):
    """Second-order SMO (LIBSVM style) on the precomputed Gram matrix K. y in {-1,+1}.
    min 1/2 a'Qa - e'a,  0<=a<=C,  y'a=0,  Q_ij = y_i y_j K_ij.  G = Qa - e is kept up to date incrementally."""
    n = len(y); a = np.zeros(n); G = -np.ones(n); KD = np.diag(K).copy()
    it, reason = 0, "iteration limit reached"
    while it < max_iter:
        if stop():
            reason = "stopped by user"; break
        m = -y * G
        up = ((y > 0) & (a < C)) | ((y < 0) & (a > 0))
        lo = ((y > 0) & (a > 0)) | ((y < 0) & (a < C))
        mu_ = np.where(up, m, -np.inf); i = int(mu_.argmax()); gmax = mu_[i]
        gap = gmax - np.where(lo, m, np.inf).min()
        if gap < eps:
            reason = "converged (KKT gap %.1e < tol %.0e)" % (gap, eps); break
        Ki = K[i]; b = gmax - m
        aij = np.maximum(KD[i] + KD - 2.0 * Ki, 1e-12)
        j = int(np.where(lo & (b > 0), -b * b / aij, np.inf).argmin())
        Qi = y[i] * y * Ki; Qj = y[j] * y * K[j]; Qij = Qi[j]
        ai, aj = a[i], a[j]; oi, oj = ai, aj
        if y[i] != y[j]:
            q = KD[i] + KD[j] + 2.0 * Qij; q = q if q > 0 else 1e-12
            dl = (-G[i] - G[j]) / q; diff = ai - aj; ai += dl; aj += dl
            if diff > 0:
                if aj < 0: aj = 0.0; ai = diff
            elif ai < 0: ai = 0.0; aj = -diff
            if diff > 0:
                if ai > C: ai = C; aj = C - diff
            elif aj > C: aj = C; ai = C + diff
        else:
            q = KD[i] + KD[j] - 2.0 * Qij; q = q if q > 0 else 1e-12
            dl = (G[i] - G[j]) / q; s = ai + aj; ai -= dl; aj += dl
            if s > C:
                if ai > C: ai = C; aj = s - C
            elif aj < 0: aj = 0.0; ai = s
            if s > C:
                if aj > C: aj = C; ai = s - C
            elif ai < 0: ai = 0.0; aj = s
        G += Qi * (ai - oi) + Qj * (aj - oj); a[i], a[j] = ai, aj
        it += 1
        if cb is not None and it % chunk == 0:
            cb(it, a, G)
    return a, G, it, reason


class SVMModel:
    """f(x) = sum_{i in SV} alpha_i y_i K(x_i, x) - rho.  Features are standardised with TRAINING statistics."""

    def __init__(self, kind, gamma, deg, C, feats, mu, sd):
        self.kind, self.gamma, self.deg, self.C = kind, gamma, deg, C
        self.feats, self.mu, self.sd = feats, mu, sd

    def set(self, Xs, ys, a, rho):
        self.Xs, self.ys, self.alpha, self.rho = Xs, ys, a, rho
        self.nz = np.flatnonzero(a > 1e-8)
        self.Xsv, self.cf = Xs[self.nz], (a * ys)[self.nz]
        return self

    def decision(self, Z, block=2048):
        out = np.empty(len(Z))
        for i in range(0, len(Z), block):
            out[i:i + block] = kernel(Z[i:i + block], self.Xsv, self.kind, self.gamma, self.deg) @ self.cf
        return out - self.rho

    def grid(self, ia, ib, gx, gy):
        """f on a 2-D slice (raw units gx, gy of features ia, ib); all other features at their training mean."""
        XX, YY = np.meshgrid(gx, gy)
        Z = np.zeros((XX.size, len(self.mu)))
        Z[:, ia] = (XX.ravel() - self.mu[ia]) / self.sd[ia]
        Z[:, ib] = (YY.ravel() - self.mu[ib]) / self.sd[ib]
        return self.decision(Z).reshape(XX.shape)


def auc_score(y, s):
    rk = pd.Series(s).rank().values
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def roc_curve(y, s):
    o = np.argsort(-s, kind="mergesort"); ys = y[o]
    return (np.concatenate([[0], np.cumsum(1 - ys) / max((1 - ys).sum(), 1)]),
            np.concatenate([[0], np.cumsum(ys) / max(ys.sum(), 1)]))


def prf(tp, fp, fn):
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def metrics(y, z, thr):
    pred = (z >= thr).astype(int)
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
    return dict(acc=(tn + tp) / len(y), hinge=float(np.mean(np.maximum(0, 1 - np.where(y == 1, z, -z)))),
                auc=auc_score(y, z), y=y, cm=np.array([[tn, fp], [fn, tp]]), z=z,
                st=prf(tn, fn, fp), tu=prf(tp, fp, fn))


def prepare(dfs, feats):
    A = {k: df[feats].values for k, df in dfs.items()}
    mu = A["train"].mean(0); sd = A["train"].std(0); sd[sd == 0] = 1.0           # training data only
    return list(feats), mu, sd, {k: (v - mu) / sd for k, v in A.items()}, {k: dfs[k].label.values for k in dfs}


def prepare_fit(dfs, P):
    """Standardise, draw a random training subsample (the Gram matrix is n x n) and pick gamma."""
    feats, mu, sd, X, y = prepare(dfs, P["feats"])
    rng = np.random.default_rng(P["seed"] + 1); n = len(X["train"])
    idx = np.sort(rng.choice(n, min(P["nmax"], n), replace=False))
    return dict(feats=feats, mu=mu, sd=sd, X=X, y=y, idx=idx, Xs=X["train"][idx],
                ys=np.where(y["train"][idx] == 1, 1.0, -1.0), gamma=gamma_of(P["gamma"], P["kind"], len(feats)))


def fit_core(pf, P, cb=None, stop=lambda: False):
    Xs, ys = pf["Xs"], pf["ys"]
    K = kernel(Xs, Xs, P["kind"], pf["gamma"], P["deg"])
    a, G, it, reason = smo(K, ys, P["C"], P["tol"], P["maxit"], P["chunk"], cb, stop)
    m = SVMModel(P["kind"], pf["gamma"], P["deg"], P["C"], pf["feats"], pf["mu"], pf["sd"]).set(Xs, ys, a, calc_rho(a, G, ys, P["C"]))
    return m, a, G, it, reason


def learning_curve(dfs, ids, P, reps, progress=lambda i, n: None, stop_fn=lambda: False, seed=99):
    """Train on growing subsets of the TRAINING FLIGHTS; test flights stay fixed."""
    rs = np.random.default_rng(seed)
    ntr = len(ids["train"])
    sizes = sorted({max(1, int(round(ntr * f))) for f in (0.2, 0.4, 0.6, 0.8, 1.0)})
    out = {s: dict(acc=[], auc=[]) for s in sizes}
    total, k = len(sizes) * reps, 0
    for s in sizes:
        for rep in range(reps):
            if stop_fn():
                return sizes, out
            sub = rs.choice(ids["train"], s, replace=False)
            d = dict(dfs); d["train"] = dfs["train"][dfs["train"].flight_id.isin(sub)]
            pf = prepare_fit(d, dict(P, seed=P["seed"] + rep))
            m = fit_core(pf, P)[0]
            te = metrics(pf["y"]["test"], m.decision(pf["X"]["test"]), P["thr"])
            out[s]["acc"].append(te["acc"]); out[s]["auc"].append(te["auc"])
            k += 1; progress(k, total)
    return sizes, out


def make_ctx(dfs, feats, idx, axx, axy):
    """Everything needed to draw the 2-D slice (raw units) of the decision boundary."""
    tr = dfs["train"]

    def lim(c):
        lo, hi = np.percentile(tr[c].values, [0.5, 99.5]); pad = 0.12 * (hi - lo) or 1e-3
        return float(lo - pad), float(hi + pad)
    return dict(names=(axx, axy), ia=feats.index(axx), ib=feats.index(axy), lims=(lim(axx), lim(axy)), idx=idx,
                px=tr[axx].values[idx], py=tr[axy].values[idx], pl=tr.label.values[idx])


# ============================================================ drawing (matplotlib only, no Tk)
S_ST, S_TU, S_NA = "#37b6ff", "#ff5560", "#9fb0e0"                  # scene colours: straight / turn / untrained
BG, PANE, TXT = "#0b1124", "#111a38", "#dbe4ff"
DARK_RC = {"axes.facecolor": PANE, "figure.facecolor": BG, "text.color": TXT, "axes.labelcolor": TXT,
           "axes.edgecolor": "#3a4a7a", "xtick.color": "#aab6dd", "ytick.color": "#aab6dd",
           "grid.color": "#2a3868", "axes.titlecolor": TXT}


def runs_of(label):
    runs, s = [], 0
    for k in range(1, len(label) + 1):
        if k == len(label) or label[k] != label[s]:
            runs.append((s, k, int(label[s]))); s = k
    return runs


def rot(phi, theta, psi):
    cr, sr, cp, sp, cy, sy = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def _rm(artist):
    try:
        artist.remove()
    except Exception:
        for c in getattr(artist, "collections", []):
            try: c.remove()
            except Exception: pass


CONT = dict(levels=[-1, 0, 1], colors=["#0b3c8c", "black", "#8c0b0b"], linewidths=[1.6, 3.4, 1.6], linestyles=["--", "-", "--"])


def contour_segments(XX, YY, Z, level):
    """Polylines of the level set Z = level (used to draw the decision boundary as real 3-D lines on top of the surface)."""
    from matplotlib.figure import Figure
    cs = Figure().add_subplot().contour(XX, YY, Z, levels=[level])
    try:
        return [np.asarray(s) for s in cs.allsegs[0] if len(s) > 1]
    except Exception:
        return [p.vertices for p in cs.get_paths() if len(p.vertices) > 1]


class Views:
    NAMES = ["live", "bnd", "scene", "info", "data", "feat", "res", "lc"]

    def __init__(self):
        from matplotlib.figure import Figure
        size = {"scene": (9.5, 8.0), "info": (4.6, 8.0)}
        self.figs = {n: Figure(figsize=size.get(n, (12.5, 8)), dpi=100) for n in self.NAMES}
        self.figs["scene"].set_facecolor(BG); self.figs["info"].set_facecolor(BG)
        self.fl = None; self.fval = None; self.spin = 0.0; self.model = None
        self.ctx = None; self.Zc = None; self.thr = 0.0; self.orbit = False; self.cs = []; self.hist = None
        self.reset_live()

    # ---------------- tab 1: live training
    def reset_live(self):
        f = self.figs["live"]; f.clf(); self.cs = []
        gs = f.add_gridspec(2, 3, hspace=0.30, wspace=0.26, left=0.055, right=0.985, top=0.945, bottom=0.075,
                            width_ratios=[1.3, 1.3, 1.0])
        a = self.a_sc = f.add_subplot(gs[:, :2])
        self.im = a.imshow(np.zeros((2, 2)), extent=(0, 1, 0, 1), origin="lower", cmap="RdBu_r", vmin=-2.5, vmax=2.5,
                           aspect="auto", interpolation="bilinear", alpha=0.55, zorder=0)
        self.sc0 = a.scatter([], [], s=16, color=C_ST, edgecolors="white", linewidths=0.35, alpha=0.8, zorder=2)
        self.sc1 = a.scatter([], [], s=16, color=C_TU, edgecolors="white", linewidths=0.35, alpha=0.8, zorder=2)
        self.sc_sv = a.scatter([], [], s=85, facecolors="none", edgecolors="black", linewidths=1.3, zorder=3)
        from matplotlib.lines import Line2D
        a.legend(handles=[Line2D([], [], marker="o", ls="", color=C_ST, label="STRAIGHT"),
                          Line2D([], [], marker="o", ls="", color=C_TU, label="GENTLE TURN"),
                          Line2D([], [], marker="o", ls="", mfc="none", mec="k", ms=9, label="support vectors"),
                          Line2D([], [], color="k", lw=3.4, label="decision boundary  f(x) = 0"),
                          Line2D([], [], color="#8c0b0b", lw=1.6, ls="--", label="margins  f(x) = +1 / -1")],
                 loc="upper right", fontsize=10, framealpha=0.92)
        a.text(0.012, 0.012, r"$f(x)=\sum_i \alpha_i\,y_i\,K(x_i,x)+b$", transform=a.transAxes, fontsize=13,
               bbox=dict(boxstyle="round", fc="white", ec="0.6", alpha=0.9), zorder=5)
        a.set_title("Decision boundary of the kernel SVM (slice: other features at their mean)", fontsize=12)
        a = self.a_obj = f.add_subplot(gs[0, 2])
        (self.l_dual,) = a.plot([], [], color="C2", lw=2, label="dual  D(alpha)")
        (self.l_prim,) = a.plot([], [], color="C3", lw=2, label="primal  P(w,b)")
        a.set_xlabel("SMO iteration"); a.set_ylabel("objective"); a.legend(fontsize=9); a.grid(alpha=.3)
        a.set_title("Primal / dual objective (gap closes)", fontsize=11)
        a = self.a_acc = f.add_subplot(gs[1, 2]); self.a_sv = a.twinx()
        (self.l_tra,) = a.plot([], [], color="C0", lw=2, label="train (subsample)")
        (self.l_vaa,) = a.plot([], [], color="C1", lw=2, label="validation")
        (self.l_nsv,) = self.a_sv.plot([], [], color="0.4", lw=1.6, ls="--", label="# support vectors")
        a.set_xlabel("SMO iteration"); a.set_ylabel("accuracy"); self.a_sv.set_ylabel("# SV")
        a.legend(handles=[self.l_tra, self.l_vaa, self.l_nsv], fontsize=9, loc="lower right"); a.grid(alpha=.3)
        a.set_title("Accuracy and support vectors", fontsize=11)

    def live_set_ctx(self, ctx):
        self.ctx = ctx; a = self.a_sc; (x0, x1), (y0, y1) = ctx["lims"]
        l = ctx["pl"] == 1; px, py = ctx["px"], ctx["py"]
        self.sc0.set_offsets(np.c_[px[~l], py[~l]]); self.sc1.set_offsets(np.c_[px[l], py[l]])
        self.sc_sv.set_offsets(np.empty((0, 2)))
        a.set_xlim(x0, x1); a.set_ylim(y0, y1); self.im.set_extent((x0, x1, y0, y1))
        a.set_xlabel("%s" % ctx["names"][0], fontsize=12); a.set_ylabel("%s" % ctx["names"][1], fontsize=12)
        a.grid(alpha=.25, zorder=1)

    def live_boundary(self, Z, nz):
        ctx = self.ctx; (x0, x1), (y0, y1) = ctx["lims"]
        self.im.set_data(Z); self.im.set_extent((x0, x1, y0, y1))
        for c in self.cs: _rm(c)
        self.cs = [self.a_sc.contour(np.linspace(x0, x1, Z.shape[1]), np.linspace(y0, y1, Z.shape[0]), Z, zorder=4, **CONT)]
        self.sc_sv.set_offsets(np.c_[ctx["px"][nz], ctx["py"][nz]] if len(nz) else np.empty((0, 2)))

    def live_chunk(self, H, Z, nz):
        e = H["it"]
        self.l_dual.set_data(e, H["dual"]); self.l_prim.set_data(e, H["primal"])
        self.l_tra.set_data(e, H["tra"]); self.l_vaa.set_data(e, H["vaa"]); self.l_nsv.set_data(e, H["nsv"])
        for a in (self.a_obj, self.a_acc, self.a_sv):
            a.relim(); a.autoscale_view()
        self.a_acc.set_ylim(min(0.45, H["vaa"].min() - 0.02), 1.02)
        self.live_boundary(Z, nz)
        self.a_sc.set_title("Decision boundary f(x)=0 | iteration %d | %d support vectors | val acc %.3f"
                            % (e[-1], len(nz), H["vaa"][-1]), fontsize=12)

    def live_final(self, Z, nz, model, it, reason):
        self.live_boundary(Z, nz)
        self.a_sc.set_title("FINAL decision boundary f(x)=0  |  %s kernel, gamma=%.3g, C=%g  |  %d SV  |  %s"
                            % (model.kind.upper(), model.gamma, model.C, len(nz), reason.split(" (")[0]), fontsize=12)

    # ---------------- tab 2: decision boundary 3D
    def draw_bnd3d(self, model, Xe, ye):
        from matplotlib.lines import Line2D
        ctx = self.ctx; ia, ib = ctx["ia"], ctx["ib"]; (x0, x1), (y0, y1) = ctx["lims"]
        f = self.figs["bnd"]; f.clf()
        gs = f.add_gridspec(2, 3, hspace=0.32, wspace=0.22, left=0.0, right=0.985, top=0.94, bottom=0.07,
                            width_ratios=[1.45, 1.45, 1.0])
        ax = f.add_subplot(gs[:, :2], projection="3d")
        gx, gy = np.linspace(x0, x1, 58), np.linspace(y0, y1, 58)
        Z = model.grid(ia, ib, gx, gy); XX, YY = np.meshgrid(gx, gy); Zc = np.clip(Z, -3, 3)
        ax.plot_surface(XX, YY, Zc, cmap="RdBu_r", vmin=-3, vmax=3, alpha=0.88, linewidth=0, antialiased=True, rcount=58, ccount=58)
        ax.plot_surface(XX, YY, np.zeros_like(Z), color="0.45", alpha=0.16, linewidth=0, shade=False)
        zf = -3.4
        ax.contourf(XX, YY, Z, levels=[-1e9, 0, 1e9], zdir="z", offset=zf, colors=[C_ST, C_TU], alpha=0.40)
        ax.contour(XX, YY, Z, levels=[0], zdir="z", offset=zf, colors="k", linewidths=3.0)
        for lvl, col, lw, ls in ((0, "k", 4.5, "-"), (-1, "#0b3c8c", 2.2, "--"), (1, "#8c0b0b", 2.2, "--")):
            for sg in contour_segments(XX, YY, Z, lvl):
                ax.plot(sg[:, 0], sg[:, 1], np.full(len(sg), float(lvl)), color=col, lw=lw, ls=ls, zorder=10)
        rs = np.random.default_rng(0); sel = rs.choice(len(Xe), min(450, len(Xe)), replace=False)
        fe = model.decision(Xe); fs = np.clip(fe[sel], -3, 3)
        rx = Xe[sel, ia] * model.sd[ia] + model.mu[ia]; ry = Xe[sel, ib] * model.sd[ib] + model.mu[ib]
        ax.scatter(rx, ry, fs, c=np.where(ye[sel] == 1, C_TU, C_ST), s=16, depthshade=False, edgecolors="white", linewidths=0.3)
        if len(model.nz):
            sv = model.Xsv; fsv = np.clip(model.decision(sv), -3, 3)
            ax.scatter(sv[:, ia] * model.sd[ia] + model.mu[ia], sv[:, ib] * model.sd[ib] + model.mu[ib], fsv,
                       s=70, facecolors="none", edgecolors="k", linewidths=1.0, depthshade=False)
        ax.set_zlim(zf, 3); ax.set_xlabel(ctx["names"][0], fontsize=11); ax.set_ylabel(ctx["names"][1], fontsize=11)
        ax.set_zlabel("decision value f(x)", fontsize=11); ax.view_init(elev=27, azim=-57); ax.set_box_aspect((1, 1, 0.62), zoom=1.12)
        ax.set_title("Decision surface f(x) over (%s, %s):  boundary = where the surface cuts the f = 0 plane\n"
                     "(floor: projected decision regions;  dots: eval flights at their true f(x);  rings: support vectors)"
                     % ctx["names"], fontsize=11)
        ax.legend(handles=[Line2D([], [], color="k", lw=4, label="boundary  f = 0"),
                           Line2D([], [], color="#8c0b0b", lw=2, ls="--", label="margin  f = +1"),
                           Line2D([], [], color="#0b3c8c", lw=2, ls="--", label="margin  f = -1")], loc="upper left", fontsize=9)
        a = f.add_subplot(gs[0, 2]); bins = np.linspace(-3.5, 3.5, 60)
        a.hist(fe[ye == 0], bins=bins, color=C_ST, alpha=0.65, label="STRAIGHT"); a.hist(fe[ye == 1], bins=bins, color=C_TU, alpha=0.65, label="GENTLE TURN")
        for xv, ls, lw in ((-1, "--", 1.5), (0, "-", 3), (1, "--", 1.5)): a.axvline(xv, color="k", ls=ls, lw=lw)
        a.set_xlabel("decision value f(x)"); a.set_ylabel("count (val + test)"); a.legend(fontsize=9, loc="upper left"); a.grid(alpha=.3)
        a.set_title("Distribution of f(x): margin at +/-1", fontsize=11)
        a = f.add_subplot(gs[1, 2]); al = model.alpha[model.nz] / model.C; ys = model.ys[model.nz]; o = np.argsort(-al, kind="stable")
        a.bar(np.arange(len(al)), al[o], width=1.0, color=np.where(ys[o] > 0, C_TU, C_ST))
        a.axhline(1, color="k", ls=":"); a.set_ylim(0, 1.08); a.set_xlabel("support vectors (sorted)"); a.set_ylabel("alpha_i / C")
        nb = int((model.alpha[model.nz] >= model.C - 1e-8).sum())
        a.set_title("SV weights: %d SV, %d at bound" % (len(al), nb), fontsize=11); a.grid(alpha=.3, axis="y")

    # ---------------- tab 6: results (Fig 4, 5)
    def draw_results(self, res, yte, model):
        f = self.figs["res"]; f.clf()
        gs = f.add_gridspec(1, 3, wspace=0.3, left=0.06, right=0.985, top=0.9, bottom=0.12)
        te = res["test"]; cm = te["cm"]; a = f.add_subplot(gs[0, 0]); a.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=22, color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks([0, 1]); a.set_xticklabels(["STRAIGHT (0)", "TURN (1)"]); a.set_yticks([0, 1]); a.set_yticklabels(["STRAIGHT (0)", "TURN (1)"])
        a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title("Fig 4  test confusion: acc %.3f" % te["acc"], fontsize=12)
        a = f.add_subplot(gs[0, 1])
        for k, c in (("val", "C1"), ("test", "C0")):
            fpr, tpr = roc_curve(res[k]["y"], res[k]["z"]); a.plot(fpr, tpr, lw=2.5, color=c, label="%s AUC %.3f" % (k, res[k]["auc"]))
        a.plot([0, 1], [0, 1], "k--", lw=1); a.set_xlabel("false positive rate"); a.set_ylabel("true positive rate")
        a.set_title("Fig 5  ROC (score = decision value f)", fontsize=12); a.legend(loc="lower right"); a.grid(alpha=.3)
        a = f.add_subplot(gs[0, 2]); xs = np.arange(3); wd = 0.38
        for k, (nm, col, key) in enumerate((("STRAIGHT", C_ST, "st"), ("GENTLE TURN", C_TU, "tu"))):
            v = te[key]; bars = a.bar(xs + (k - 0.5) * wd, v, wd, color=col, label=nm)
            for b_, vv in zip(bars, v): a.text(b_.get_x() + b_.get_width() / 2, vv + 0.01, "%.3f" % vv, ha="center", fontsize=9)
        a.set_xticks(xs); a.set_xticklabels(["precision", "recall", "F1"]); a.set_ylim(0, 1.12); a.legend(loc="lower right"); a.grid(alpha=.3, axis="y")
        a.set_title("Test per-class metrics", fontsize=12)

    # ---------------- tab 4: data (Fig 1, Fig 2)
    @staticmethod
    def plot_xy(ax, fl, title):
        lab = fl.label.values
        for s, e, l in runs_of(lab):
            seg = fl.iloc[max(s - 1, 0):e]; ax.plot(seg.x, seg.y, color=C_TU if l else C_ST, lw=2)
        ax.plot(fl.x.iloc[0], fl.y.iloc[0], "k^"); ax.set_title(title, fontsize=10)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=.3)

    @staticmethod
    def plot_z(ax, fl, title):
        lab = fl.label.values
        for s, e, l in runs_of(lab):
            seg = fl.iloc[max(s - 1, 0):e]; ax.plot(seg.time, seg.z, color=C_TU if l else C_ST, lw=2)
        ax.set_ylim(0, 10); ax.set_title(title, fontsize=10); ax.set_xlabel("time (s)"); ax.set_ylabel("z (m)"); ax.grid(alpha=.3)

    @staticmethod
    def mode_legend(ax):
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([0], [0], color=C_ST, lw=2, label="STRAIGHT"),
                           Line2D([0], [0], color=C_TU, lw=2, label="GENTLE TURN")], fontsize=8)

    def draw_data(self, flights, ids, dfs, i):
        f = self.figs["data"]; f.clf()
        gs = f.add_gridspec(2, 3, hspace=0.38, wspace=0.32, left=0.06, right=0.98, top=0.93, bottom=0.08)
        j = (i + 1) % len(flights)
        for row, k in enumerate((i, j)):
            ax = f.add_subplot(gs[row, 0]); self.plot_xy(ax, flights[k], "Fig 1: flight %d, x-y path" % k); self.mode_legend(ax)
            ax = f.add_subplot(gs[row, 1]); self.plot_z(ax, flights[k], "Fig 1: flight %d, altitude vs time" % k); self.mode_legend(ax)
        ax = f.add_subplot(gs[:, 2]); xs = np.arange(3); wd = 0.38
        c0 = [int((dfs[k].label == 0).sum()) for k in ("train", "val", "test")]
        c1 = [int((dfs[k].label == 1).sum()) for k in ("train", "val", "test")]
        b0 = ax.bar(xs - wd / 2, c0, wd, color=C_ST, label="STRAIGHT"); b1 = ax.bar(xs + wd / 2, c1, wd, color=C_TU, label="GENTLE TURN")
        for bars, cs in ((b0, c0), (b1, c1)):
            for bar, cc, tot in zip(bars, cs, [a_ + b_ for a_, b_ in zip(c0, c1)]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), "%d\n(%.1f%%)" % (cc, 100 * cc / tot), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs); ax.set_xticklabels(["Train\n%d flights" % len(ids["train"]), "Val\n%d" % len(ids["val"]), "Test\n%d" % len(ids["test"])])
        ax.set_ylim(0, max(c0 + c1) * 1.2); ax.set_ylabel("samples"); ax.set_title("Fig 2: class distribution per split", fontsize=10)
        ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")

    # ---------------- tab 5: features (Fig 6) + Gram matrix
    def draw_features(self, dfs, model):
        f = self.figs["feat"]; f.clf()
        gs = f.add_gridspec(2, 3, hspace=0.38, wspace=0.32, left=0.06, right=0.98, top=0.93, bottom=0.08)
        tr = dfs["train"]
        for k, (col, lab) in enumerate([("phi", "roll phi (rad)"), ("r", "yaw rate r (rad/s)"),
                                        ("vz", "vertical velocity vz (m/s)"), ("theta", "pitch theta (rad)")]):
            a = f.add_subplot(gs[k // 3, k % 3]); bins = np.linspace(tr[col].min(), tr[col].max(), 50)
            a.hist(tr[tr.label == 0][col], bins=bins, alpha=.6, color=C_ST, label="STRAIGHT")
            a.hist(tr[tr.label == 1][col], bins=bins, alpha=.6, color=C_TU, label="GENTLE TURN")
            a.set_xlabel(lab); a.set_ylabel("count"); a.set_title("Fig 6: " + col, fontsize=10); a.legend(fontsize=8); a.grid(alpha=.3)
        a = f.add_subplot(gs[1, 1]); sc = tr.sample(min(4000, len(tr)), random_state=0)
        for c, col, nm in ((0, C_ST, "STRAIGHT"), (1, C_TU, "GENTLE TURN")):
            g = sc[sc.label == c]; a.scatter(g.phi, g.r, s=5, alpha=.5, color=col, label=nm)
        a.axhline(0, color="k", lw=.5); a.axvline(0, color="k", lw=.5)
        a.set_xlabel("roll phi (rad)"); a.set_ylabel("yaw rate r (rad/s)"); a.set_title("Fig 6: phi vs r (not linearly separable)", fontsize=10); a.legend(fontsize=8); a.grid(alpha=.3)
        a = f.add_subplot(gs[1, 2])
        if model is None:
            a.text(0.5, 0.5, "train the SVM to see the Gram matrix", ha="center", va="center"); a.set_xticks([]); a.set_yticks([])
        else:
            rs = np.random.default_rng(1); ys = model.ys; i0 = np.flatnonzero(ys < 0); i1 = np.flatnonzero(ys > 0)
            sel = np.r_[rs.choice(i0, min(120, len(i0)), replace=False), rs.choice(i1, min(120, len(i1)), replace=False)]
            Ks = kernel(model.Xs[sel], model.Xs[sel], model.kind, model.gamma, model.deg); n0 = min(120, len(i0))
            im = a.imshow(Ks, cmap="viridis", aspect="auto"); a.axhline(n0 - .5, color="w", lw=1.5); a.axvline(n0 - .5, color="w", lw=1.5)
            a.set_xticks([n0 / 2, n0 + (len(sel) - n0) / 2]); a.set_xticklabels(["STRAIGHT", "TURN"]); a.set_yticks([n0 / 2, n0 + (len(sel) - n0) / 2])
            a.set_yticklabels(["STRAIGHT", "TURN"], rotation=90, va="center"); f.colorbar(im, ax=a, fraction=0.046)
        a.set_title("Gram matrix K(x_i, x_j), sorted by class", fontsize=10)

    # ---------------- tab 7: learning curve (Fig 7)
    def draw_lc(self, sizes, out):
        f = self.figs["lc"]; f.clf()
        gs = f.add_gridspec(1, 2, wspace=0.28, left=0.07, right=0.97, top=0.9, bottom=0.12)
        for k, (key, lab) in enumerate((("acc", "test accuracy"), ("auc", "test ROC-AUC"))):
            a = f.add_subplot(gs[0, k]); xs = [s for s in sizes if out[s][key]]
            if xs:
                a.errorbar(xs, [np.mean(out[s][key]) for s in xs], yerr=[np.std(out[s][key]) for s in xs], marker="o", capsize=4, lw=2)
            a.axhline(0.5, color="gray", ls=":"); a.set_xticks(sizes)
            a.set_xlabel("number of training flights"); a.set_ylabel(lab)
            a.set_title("Fig 7: %s vs training flights (mean +/- std)" % lab, fontsize=10); a.grid(alpha=.3)

    # ---------------- tab 3: 3D quadcopter animation
    def compute_pred(self, model):
        self.model = model
        if self.fl is None: return
        if model is None:
            self.fval = None; return
        self.fval = model.decision((self.fl[model.feats].values - model.mu) / model.sd)

    def setup_flight(self, i, flights, model):
        from matplotlib import rc_context
        from matplotlib.colors import to_rgba
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
        fl = flights[i]; self.fl = fl; self.fi = i
        self.t = fl.time.values; self.x, self.y, self.z = fl.x.values, fl.y.values, fl.z.values
        self.phi, self.theta, self.psi = fl.phi.values, fl.theta.values, fl.psi.values
        self.lab = fl.label.values; self.n = len(fl)
        self.compute_pred(model)
        self.cls = (self.fval >= self.thr).astype(int) if self.fval is not None else self.lab
        self.rgba = np.array([to_rgba(S_ST), to_rgba(S_TU)])
        # ---------- 3-D scene
        fs = self.figs["scene"]; fs.clf(); fs.set_facecolor(BG)
        with rc_context(DARK_RC):
            ax = self.a3 = fs.add_axes([0.0, 0.0, 1.0, 0.93], projection="3d")
        ax.set_facecolor(BG); ax.set_axis_off()
        cx, cy = (self.x.max() + self.x.min()) / 2, (self.y.max() + self.y.min()) / 2
        half = max(np.ptp(self.x), np.ptp(self.y), 30.0) * 0.58; self.half = half
        zt = max(10.0, self.z.max() + 1.5)
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_zlim(0, zt)
        ax.set_box_aspect((1, 1, 0.42), zoom=0.98)
        ax.view_init(elev=24, azim=-58)
        gnd = Poly3DCollection([[(cx - half, cy - half, 0), (cx + half, cy - half, 0), (cx + half, cy + half, 0), (cx - half, cy + half, 0)]],
                               facecolors="#16356b", edgecolors="#4a78d0", linewidths=1.4, alpha=0.55); ax.add_collection3d(gnd)
        stp = 10.0 if half < 90 else 20.0
        gl = np.arange(np.ceil((cx - half) / stp) * stp, cx + half, stp); gm = np.arange(np.ceil((cy - half) / stp) * stp, cy + half, stp)
        segs = [[(g, cy - half, 0), (g, cy + half, 0)] for g in gl] + [[(cx - half, g, 0), (cx + half, g, 0)] for g in gm]
        ax.add_collection3d(Line3DCollection(segs, colors="#5b86d6", linewidths=0.6, alpha=0.35))
        P = np.column_stack([self.x, self.y, self.z])
        ax.add_collection3d(Line3DCollection(np.stack([P[:-1], P[1:]], 1), colors=self.rgba[self.lab[1:]] * [1, 1, 1, 0.38], linewidths=2.0))
        ax.plot(self.x, self.y, np.zeros(self.n), color="#8aa0d6", lw=1.0, alpha=0.35)
        ax.plot([self.x[0]], [self.y[0]], [self.z[0]], "o", color="#4ade80", ms=9, mec="white", mew=1.2)
        ax.plot([self.x[-1]], [self.y[-1]], [self.z[-1]], "s", color="#fbbf24", ms=8, mec="white", mew=1.2)
        self.trail = Line3DCollection([[(0, 0, 0), (0, 0, 0)]], linewidths=3); ax.add_collection3d(self.trail)
        self.shadow = Poly3DCollection([np.zeros((20, 3))], facecolors="black", edgecolors="none", alpha=0.5); ax.add_collection3d(self.shadow)
        self.drop = ax.plot([], [], [], color="#8aa0d6", lw=1.2, ls=":", alpha=0.7)[0]
        self.body = Poly3DCollection([np.zeros((4, 3))] * 6, edgecolors="#10182f", linewidths=0.8); ax.add_collection3d(self.body)
        self.rotor = [Poly3DCollection([np.zeros((28, 3))], linewidths=1.8) for _ in range(4)]
        for p in self.rotor: ax.add_collection3d(p)
        self.blades = Line3DCollection([[(0, 0, 0), (0, 0, 0)]] * 8, colors="white", linewidths=2.0, alpha=0.8); ax.add_collection3d(self.blades)
        self.arms = [ax.plot([], [], [], color="#c9d2ee", lw=6, solid_capstyle="round")[0] for _ in range(2)]
        self.mot_f = ax.plot([], [], [], "o", color="#ffa94d", ms=9, mec="#10182f", mew=1.0)[0]
        self.mot_r = ax.plot([], [], [], "o", color="#eef2ff", ms=9, mec="#10182f", mew=1.0)[0]
        self.nose = ax.plot([], [], [], color="#ffa94d", lw=3.5)[0]
        self.led = ax.plot([], [], [], "o", ms=11, mec="white", mew=1.5)[0]
        self.glow = ax.plot([], [], [], lw=8, alpha=0.22)[0]; self.ring = ax.plot([], [], [], lw=2.4)[0]
        self.hud = fs.text(0.5, 0.965, "", ha="center", va="center", fontsize=14, fontweight="bold", color=TXT)
        self.hud2 = fs.text(0.5, 0.925, "", ha="center", va="center", fontsize=11, color="#aab6dd")
        fs.text(0.015, 0.02, "kernel SVM   |   blue = STRAIGHT    red = GENTLE TURN    (bank and pitch exaggerated)", fontsize=9, color="#aab6dd", va="center")
        # ---------- info panels (right)
        fi = self.figs["info"]; fi.clf(); fi.set_facecolor(BG); ctx = self.ctx
        with rc_context(DARK_RC):
            gs = fi.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.32, left=0.15, right=0.95, top=0.77, bottom=0.08)
            a = self.ia_ax = fi.add_subplot(gs[0]); b = self.if_ax = fi.add_subplot(gs[1])
        if ctx is not None:
            (x0, x1), (y0, y1) = ctx["lims"]
            if self.Zc is not None:
                a.imshow(self.Zc, extent=(x0, x1, y0, y1), origin="lower", cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto", interpolation="bilinear", alpha=0.9)
                gx, gy = np.linspace(x0, x1, self.Zc.shape[1]), np.linspace(y0, y1, self.Zc.shape[0])
                a.contour(gx, gy, self.Zc, levels=[-1, 1], colors="white", linestyles="--", linewidths=1.1, alpha=0.75)
                a.contour(gx, gy, self.Zc, levels=[0], colors="white", linewidths=3.0)
            sel = np.random.default_rng(0).choice(len(ctx["px"]), min(500, len(ctx["px"])), replace=False)
            a.scatter(ctx["px"][sel], ctx["py"][sel], c=np.where(ctx["pl"][sel] == 1, S_TU, S_ST), s=6, alpha=0.4, lw=0)
            a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_xlabel(ctx["names"][0]); a.set_ylabel(ctx["names"][1])
            ci = ctx["names"]; self.ia_cols = (fl[ci[0]].values, fl[ci[1]].values)
        a.set_title("Live position vs decision boundary (white line)", fontsize=10)
        self.fbig = fi.text(0.5, 0.945, "", ha="center", va="center", fontsize=26, fontweight="bold", color=TXT)
        self.fsub = fi.text(0.5, 0.885, "", ha="center", va="center", fontsize=10, color="#aab6dd")
        self.fbar = fi.add_axes([0.15, 0.835, 0.80, 0.025]); self.fbar.set_facecolor(PANE)
        self.fbar.set_xlim(-3, 3); self.fbar.set_ylim(0, 1); self.fbar.set_yticks([])
        self.fbar.tick_params(labelsize=7, colors="#aab6dd", length=2)
        for xv, ls in ((-1, "--"), (0, "-"), (1, "--")): self.fbar.axvline(xv, color="white", ls=ls, lw=1.2)
        self.fbar_mark = self.fbar.plot([0], [0.5], "o", ms=9, color="white", mec="black")[0]
        self.tr_line = a.plot([], [], "-", color="white", lw=1.6, alpha=0.7)[0]
        self.dot = a.plot([], [], "o", ms=16, mew=4)[0]
        t = self.t; b.set_xlim(0, t[-1]); b.set_xlabel("time (s)"); b.set_ylabel("decision value f(x)")
        if self.fval is not None:
            fv = self.fval; ym = float(np.clip(np.abs(fv).max() * 1.05, 2.0, 4.0)); fc = np.clip(fv, -ym, ym)
            b.fill_between(t, self.thr, fc, where=fv >= self.thr, color=S_TU, alpha=0.6, interpolate=True)
            b.fill_between(t, self.thr, fc, where=fv < self.thr, color=S_ST, alpha=0.6, interpolate=True)
            b.plot(t, fc, color="white", lw=1.2)
            for yv in (-1, 1): b.axhline(yv, color="#aab6dd", ls="--", lw=0.9)
            b.axhline(self.thr, color="white", lw=1.5)
            top = ym + 0.2; step = 0.3
            for lvl, (cls, nm) in enumerate(((self.cls, "SVM"), (self.lab, "true"))):
                y0r = top + lvl * (step + 0.08); m1 = cls == 1
                b.fill_between(t, y0r, y0r + step, where=m1, step="post", color=S_TU, lw=0)
                b.fill_between(t, y0r, y0r + step, where=~m1, step="post", color=S_ST, lw=0)
                b.text(-0.01 * t[-1], y0r + step / 2, nm, ha="right", va="center", fontsize=9, color=TXT)
            b.set_ylim(-ym, top + 2 * step + 0.1)
            b.set_title("f(x(t)) with SVM / true mode ribbons", fontsize=10)
        else:
            m1 = self.lab == 1
            b.fill_between(t, 0, 1, where=m1, step="post", color=S_TU, alpha=0.7); b.fill_between(t, 0, 1, where=~m1, step="post", color=S_ST, alpha=0.7)
            b.text(0.5, 0.5, "train the SVM to see f(x)", transform=b.transAxes, ha="center", va="center", fontsize=12, color="white")
            b.set_title("True mode (train the SVM for predictions)", fontsize=11)
        self.cur_f = b.axvline(0, color="white", lw=1.5)
        self.cur_dot = b.plot([], [], "o", ms=9, color="white", mec="black")[0]
        self.draw_frame(0, 5.0, 0.07); self.draw_info(0)

    def _geom(self, s):
        if getattr(self, "_gs", None) == s: return self._g
        d = s / np.sqrt(2); bx, by, bz = 0.34 * s, 0.24 * s, 0.09 * s
        c = np.array([[sx * bx, sy * by, sz * bz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)])
        faces = [c[[0, 1, 3, 2]], c[[4, 5, 7, 6]], c[[1, 3, 7, 5]], c[[0, 2, 6, 4]], c[[2, 3, 7, 6]], c[[0, 1, 5, 4]]]
        ang = np.linspace(0, 2 * np.pi, 28)
        self._g = dict(mot=np.array([[d, d, 0.0], [d, -d, 0.0], [-d, -d, 0.0], [-d, d, 0.0]]), faces=faces,
                       circ=np.column_stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)]), rr=0.55 * s, lift=0.14 * s,
                       ring=np.column_stack([1.45 * s * np.cos(ang), 1.45 * s * np.sin(ang), np.zeros_like(ang)]),
                       shd=np.column_stack([0.95 * s * np.cos(ang[:20] * 1.4), 0.95 * s * np.sin(ang[:20] * 1.4), np.zeros(20)]))
        self._gs = s
        return self._g

    def draw_frame(self, k, exag=5.0, size=0.05):
        if self.fl is None: return
        from matplotlib.colors import to_rgba
        k = int(np.clip(k, 0, self.n - 1)); self.spin += 0.62
        s = size * 2 * self.half; g = self._geom(s)
        pos = np.array([self.x[k], self.y[k], self.z[k]])
        R = rot(-self.phi[k] * exag, -self.theta[k] * exag, self.psi[k])      # bank INTO the turn, nose up when climbing
        W = lambda P: np.atleast_2d(P) @ R.T + pos
        col = S_NA if self.fval is None else (S_TU if self.cls[k] else S_ST)
        self.body.set_verts([W(fc) for fc in g["faces"]])
        self.body.set_facecolor(["#7b86a3", "#e8edf7", "#ffb347", "#aab4cf", "#aab4cf", "#aab4cf"])
        mw = W(g["mot"])
        for ln, (p, q) in zip(self.arms, ((0, 2), (1, 3))): ln.set_data_3d(*np.vstack([mw[p], mw[q]]).T)
        self.mot_f.set_data_3d(*mw[:2].T); self.mot_r.set_data_3d(*mw[2:].T)
        bl = []
        for i in range(4):
            c0 = g["mot"][i] + [0, 0, g["lift"]]; self.rotor[i].set_verts([W(c0 + g["rr"] * g["circ"])])
            self.rotor[i].set_facecolor(to_rgba(col, 0.28)); self.rotor[i].set_edgecolor(to_rgba(col, 0.95))
            a = self.spin * (1 if i % 2 == 0 else -1)
            for da in (0.0, np.pi / 2):
                e = g["rr"] * np.array([np.cos(a + da), np.sin(a + da), 0.0]); bl.append(W(np.vstack([c0 - e, c0 + e])))
        self.blades.set_segments(bl)
        nose = W(np.array([[0, 0, 0], [1.5 * s, 0, 0]])); self.nose.set_data_3d(*nose.T)
        self.led.set_data_3d(*nose[1:].T); self.led.set_color(col)
        rg = g["ring"] + pos
        for ln in (self.ring, self.glow): ln.set_data_3d(*rg.T); ln.set_color(col)
        self.shadow.set_verts([g["shd"] + [pos[0], pos[1], 0.05]]); self.drop.set_data_3d([pos[0]] * 2, [pos[1]] * 2, [0, pos[2]])
        j0 = max(0, k - 140); pts = np.column_stack([self.x[j0:k + 1], self.y[j0:k + 1], self.z[j0:k + 1]])
        if len(pts) < 2: pts = np.vstack([pts, pts])
        m = len(pts) - 1; cl = self.rgba[self.cls[j0 + 1:k + 1] if k > j0 else self.cls[:1]].copy()
        cl[:, 3] = np.linspace(0.08, 1.0, m)
        self.trail.set_segments(np.stack([pts[:-1], pts[1:]], 1)); self.trail.set_color(cl); self.trail.set_linewidth(np.linspace(0.8, 4.5, m))
        if self.orbit: self.a3.view_init(elev=24, azim=-58 + 0.45 * k)
        true = "GENTLE TURN" if self.lab[k] else "STRAIGHT"
        if self.fval is None:
            self.hud.set_text("true mode: %s   (SVM not trained yet)" % true); self.hud.set_color(TXT)
        else:
            pr = "GENTLE TURN" if self.cls[k] else "STRAIGHT"; ok = pr == true
            self.hud.set_text("true: %s     SVM: %s     %s" % (true, pr, "CORRECT" if ok else "WRONG")); self.hud.set_color("#4ade80" if ok else "#ff6b6b")
        self.hud2.set_text("t = %5.1f s    altitude %.1f m    roll %+.1f deg    yaw rate %+.3f rad/s%s"
                           % (self.t[k], self.z[k], np.degrees(self.phi[k]), self.fl.r.values[k],
                              "" if self.fval is None else "    f(x) = %+.2f" % self.fval[k]))

    def draw_info(self, k):
        if self.fl is None: return
        k = int(np.clip(k, 0, self.n - 1)); self.cur_f.set_xdata([self.t[k], self.t[k]])
        if self.fval is not None:
            fv = float(self.fval[k]); self.cur_dot.set_data([self.t[k]], [np.clip(fv, -4, 4)])
            cl = S_TU if self.cls[k] else S_ST
            self.fbig.set_text("f(x) = %+.3f" % fv); self.fbig.set_color(cl)
            reg = "inside margin (|f| < 1)" if abs(fv) < 1 else "outside margin (|f| >= 1)"
            self.fsub.set_text("%s  |  %s  |  boundary f = %g" % ("GENTLE TURN side" if self.cls[k] else "STRAIGHT side", reg, self.thr))
            self.fbar_mark.set_data([np.clip(fv, -3, 3)], [0.5]); self.fbar_mark.set_markerfacecolor(cl)
        else:
            self.fbig.set_text("f(x) = --"); self.fsub.set_text("train the SVM to see the decision value")
        if hasattr(self, "ia_cols"):
            cx, cy = self.ia_cols; j0 = max(0, k - 50)
            self.tr_line.set_data(cx[j0:k + 1], cy[j0:k + 1])
            col = S_NA if self.fval is None else (S_TU if self.cls[k] else S_ST)
            ok = self.fval is None or bool(self.cls[k] == self.lab[k])
            self.dot.set_data([cx[k]], [cy[k]]); self.dot.set_markerfacecolor("white"); self.dot.set_markeredgecolor(col); self.dot.set_markeredgewidth(4.0)


# ============================================================ Tk application
def run_gui():
    import tkinter as tk
    from tkinter import ttk
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    class App:
        def __init__(self, root):
            self.root = root
            root.title("Quadcopter flight-mode recognition - live kernel SVM")
            root.geometry("1720x960")
            self.q = queue.Queue(); self.stop_evt = threading.Event()
            self.flights = None; self.dfs = None; self.ids = None; self.model = None; self.ctx = None; self.pf = None
            self.playing = False; self.k = 0; self._seek = False; self._fr = 0
            self.views = Views(); self.canvases = {}
            self.build_controls(); self.build_tabs()
            self.log("Press 'Generate data' to simulate flights, then 'Train SVM'.\nThe 3D quadcopter tab works before and after training.")
            root.after(60, self.poll); root.after(40, self.tick)

        # ---------------- left controls
        def build_controls(self):
            f = ttk.Frame(self.root, padding=8); f.pack(side="left", fill="y")
            self.v = {}

            def row(label, key, default, width=9):
                fr = ttk.Frame(f); fr.pack(fill="x", pady=1)
                ttk.Label(fr, text=label, width=21).pack(side="left")
                var = tk.StringVar(value=str(default)); self.v[key] = var
                ttk.Entry(fr, textvariable=var, width=width).pack(side="left")

            def combo(label, key, values, default, width=19, cmd=None):
                fr = ttk.Frame(f); fr.pack(fill="x", pady=1)
                ttk.Label(fr, text=label, width=21).pack(side="left")
                var = tk.StringVar(value=default); self.v[key] = var
                cb = ttk.Combobox(fr, textvariable=var, values=values, width=width, state="readonly"); cb.pack(side="left")
                if cmd: cb.bind("<<ComboboxSelected>>", lambda e: cmd())
                return cb
            B = ("TkDefaultFont", 10, "bold")
            ttk.Label(f, text="Data", font=B).pack(anchor="w")
            row("Seed", "seed", 2026); row("Flights", "flights", 50)
            fr = ttk.Frame(f); fr.pack(fill="x", pady=1)
            ttk.Label(fr, text="Noise multiplier", width=21).pack(side="left")
            self.v["noise"] = tk.DoubleVar(value=0.0)
            ttk.Scale(fr, from_=0, to=5, variable=self.v["noise"], length=90).pack(side="left")
            self.noise_lbl = ttk.Label(fr, text="0.0", width=4); self.noise_lbl.pack(side="left")
            self.v["noise"].trace_add("write", lambda *a: self.noise_lbl.config(text="%.1f" % self.v["noise"].get()))
            ttk.Button(f, text="Generate data", command=self.on_generate).pack(fill="x", pady=4)
            ttk.Separator(f).pack(fill="x", pady=5)
            ttk.Label(f, text="Support vector machine", font=B).pack(anchor="w")
            combo("Kernel", "kernel", list(KERNELS), "RBF (Gaussian)")
            combo("Feature set", "fset", list(FEATSETS), "All 12 states", cmd=self.on_fset)
            row("C (soft margin)", "C", 1.0); row("gamma (auto or number)", "gamma", "auto"); row("poly degree", "deg", 3)
            row("Train samples (Gram n)", "nmax", 1500); row("KKT tolerance", "tol", 1e-3)
            row("Max SMO iterations", "maxit", 20000); row("Iterations / refresh", "chunk", 10)
            row("Decision threshold on f", "thr", 0.0)
            self.cb_x = combo("Boundary axis X", "ax_x", FEATSETS["All 12 states"], "phi", width=9, cmd=self.on_axes)
            self.cb_y = combo("Boundary axis Y", "ax_y", FEATSETS["All 12 states"], "r", width=9, cmd=self.on_axes)
            fr = ttk.Frame(f); fr.pack(fill="x", pady=1)
            ttk.Label(fr, text="Delay per refresh (ms)", width=21).pack(side="left")
            self.v["delay"] = tk.IntVar(value=40)
            ttk.Scale(fr, from_=0, to=300, variable=self.v["delay"], length=90).pack(side="left")
            bf = ttk.Frame(f); bf.pack(fill="x", pady=6)
            self.btn_train = ttk.Button(bf, text="Train SVM", command=self.on_train); self.btn_train.pack(side="left", expand=True, fill="x")
            self.btn_stop = ttk.Button(bf, text="Stop", command=lambda: self.stop_evt.set(), state="disabled"); self.btn_stop.pack(side="left", expand=True, fill="x")
            self.btn_exp = ttk.Button(f, text="Export figures + report", command=self.on_export); self.btn_exp.pack(fill="x")
            ttk.Separator(f).pack(fill="x", pady=5)
            self.txt = tk.Text(f, width=50, height=22, font=("Courier", 9), wrap="word")
            self.txt.pack(fill="both", expand=True)

        def log(self, s):
            self.txt.delete("1.0", "end"); self.txt.insert("end", s + "\n")

        def on_export(self):
            from tkinter import filedialog
            d = filedialog.askdirectory(title="Export folder")
            if not d: return
            names = {"live": "live_training", "bnd": "decision_boundary_3d", "scene": "flight_3d", "info": "flight_info",
                     "data": "data", "feat": "features", "res": "results", "lc": "learning_curve"}
            for n, f in self.views.figs.items():
                f.savefig(os.path.join(d, "svm_%s.png" % names.get(n, n)), dpi=130, facecolor=f.get_facecolor())
            open(os.path.join(d, "svm_report.txt"), "w", encoding="utf-8").write(self.txt.get("1.0", "end"))
            self.log(self.txt.get("1.0", "end").rstrip() + "\n\nExported to %s" % d)

        # ---------------- tabs
        def add_canvas(self, parent, name, toolbar=True):
            c = FigureCanvasTkAgg(self.views.figs[name], master=parent)
            if toolbar:
                tb = ttk.Frame(parent); tb.pack(side="bottom", fill="x"); NavigationToolbar2Tk(c, tb).update()
            c.get_tk_widget().pack(side="top", fill="both", expand=True)
            self.canvases[name] = c

        def add_tab(self, nb, name, title):
            fr = ttk.Frame(nb); nb.add(fr, text=title)
            top = ttk.Frame(fr); top.pack(side="top", fill="x")
            body = ttk.Frame(fr); body.pack(side="top", fill="both", expand=True)
            self.add_canvas(body, name)
            return top

        def build_tabs(self):
            nb = ttk.Notebook(self.root); nb.pack(side="right", fill="both", expand=True)
            self.add_tab(nb, "live", "1  Live SVM training")
            self.add_tab(nb, "bnd", "2  Decision boundary 3D")
            fr = ttk.Frame(nb); nb.add(fr, text="3  3D quadcopter flight")
            top = ttk.Frame(fr); top.pack(side="top", fill="x")
            body = ttk.Frame(fr); body.pack(side="top", fill="both", expand=True)
            body.columnconfigure(0, weight=3, minsize=320); body.columnconfigure(1, weight=2, minsize=400)
            body.rowconfigure(0, weight=1)
            left = ttk.Frame(body); left.grid(row=0, column=0, sticky="nsew")
            right = ttk.Frame(body); right.grid(row=0, column=1, sticky="nsew")
            self.add_canvas(left, "scene"); self.add_canvas(right, "info", toolbar=False)
            for nm in ("scene", "info"):            # figure pixel size must not dictate the layout
                self.canvases[nm].get_tk_widget().config(width=200, height=200)
            self.add_tab(nb, "data", "4  Data (Fig 1, 2)")
            self.add_tab(nb, "feat", "5  Features + Gram (Fig 6)")
            self.add_tab(nb, "res", "6  Results (Fig 4, 5)")
            top7 = self.add_tab(nb, "lc", "7  Learning curve (Fig 7)")
            ttk.Label(top, text="Flight").pack(side="left", padx=(6, 2))
            self.v["show"] = tk.IntVar(value=0)
            self.show_sp = ttk.Spinbox(top, from_=0, to=49, width=5, textvariable=self.v["show"], command=self.on_flight)
            self.show_sp.pack(side="left"); self.show_sp.bind("<Return>", lambda e: self.on_flight())
            self.btn_play = ttk.Button(top, text="Play", width=7, command=self.toggle_play); self.btn_play.pack(side="left", padx=4)
            ttk.Label(top, text="Speed").pack(side="left")
            self.v["speed"] = tk.IntVar(value=2); ttk.Scale(top, from_=1, to=8, variable=self.v["speed"], length=70).pack(side="left", padx=2)
            ttk.Label(top, text="Tilt x").pack(side="left", padx=(6, 2))
            self.v["exag"] = tk.DoubleVar(value=5.0); ttk.Scale(top, from_=1, to=12, variable=self.v["exag"], length=70).pack(side="left")
            ttk.Label(top, text="Drone size").pack(side="left", padx=(6, 2))
            self.v["size"] = tk.DoubleVar(value=0.07); ttk.Scale(top, from_=0.02, to=0.10, variable=self.v["size"], length=70, command=lambda v: self.refresh_frame()).pack(side="left")
            self.v["orbit"] = tk.BooleanVar(value=False)
            ttk.Checkbutton(top, text="Orbit camera", variable=self.v["orbit"]).pack(side="left", padx=6)
            ttk.Label(top, text="Time").pack(side="left", padx=(4, 2))
            self.tscale = tk.Scale(top, from_=0, to=100, orient="horizontal", length=260, showvalue=False, command=self.on_seek)
            self.tscale.pack(side="left", fill="x", expand=True, padx=4)
            ttk.Label(top7, text="Repeats per size").pack(side="left", padx=(6, 2))
            self.v["reps"] = tk.StringVar(value="5"); ttk.Entry(top7, textvariable=self.v["reps"], width=4).pack(side="left")
            self.btn_lc = ttk.Button(top7, text="Run learning-curve experiment", command=self.on_lc); self.btn_lc.pack(side="left", padx=6)
            self.lc_lbl = ttk.Label(top7, text="uses the SVM settings on the left"); self.lc_lbl.pack(side="left")

        def redraw(self, *names):
            for n in names: self.canvases[n].draw_idle()

        def feats_now(self):
            return FEATSETS[self.v["fset"].get()]

        def on_fset(self):
            fs = self.feats_now()
            for cb, key, dflt in ((self.cb_x, "ax_x", "phi"), (self.cb_y, "ax_y", "r")):
                cb.config(values=fs)
                if self.v[key].get() not in fs: self.v[key].set(dflt if dflt in fs else fs[0])
            if self.v["ax_x"].get() == self.v["ax_y"].get() and len(fs) > 1:
                self.v["ax_y"].set([c for c in fs if c != self.v["ax_x"].get()][0])
            self.on_axes()

        def make_ctx(self, idx=None):
            fs = self.feats_now()
            if idx is None:
                n = len(self.dfs["train"]); idx = np.sort(np.random.default_rng(0).choice(n, min(int(float(self.v["nmax"].get())), n), replace=False))
            return make_ctx(self.dfs, fs, idx, self.v["ax_x"].get(), self.v["ax_y"].get())

        def grid_Z(self, ctx, model, n):
            (x0, x1), (y0, y1) = ctx["lims"]
            return model.grid(ctx["ia"], ctx["ib"], np.linspace(x0, x1, n), np.linspace(y0, y1, n))

        def on_axes(self):
            if self.dfs is None: return
            busy = str(self.btn_train["state"]) == "disabled"
            if busy: return
            m = self.model
            idx = self.pf["idx"] if (self.pf is not None and m is not None) else None
            self.ctx = self.make_ctx(idx); self.views.ctx = self.ctx
            self.views.live_set_ctx(self.ctx)
            if m is not None and m.feats == self.feats_now():
                self.refresh_model_views()
            else:
                self.views.Zc = None; self.views.setup_flight(int(self.v["show"].get()), self.flights, None if m is None or m.feats != self.feats_now() else m)
            self.redraw("live", "bnd", "scene", "info")

        # ---------------- data
        def on_generate(self):
            try:
                seed = int(float(self.v["seed"].get())); nf = int(float(self.v["flights"].get()))
                if nf < 10: raise ValueError("use at least 10 flights")
            except Exception as e:
                self.log("Invalid data settings: %s" % e); return
            self.playing = False; self.btn_play.config(text="Play")
            self.flights, self.ids, self.dfs = build_dataset(seed, nf, self.v["noise"].get())
            self.model = None; self.pf = None; self.show_sp.config(to=nf - 1); self.v["show"].set(0)
            self.ctx = self.make_ctx(); self.views.ctx = self.ctx; self.views.Zc = None
            self.views.reset_live(); self.views.live_set_ctx(self.ctx)
            self.views.draw_data(self.flights, self.ids, self.dfs, 0); self.views.draw_features(self.dfs, None)
            self.views.setup_flight(0, self.flights, None); self.k = 0; self.sync_scale()
            self.redraw("live", "scene", "info", "data", "feat")
            L = ["Generated %d flights (noise x%.1f)" % (nf, self.v["noise"].get()), "Flight-level split, disjoint IDs:", ""]
            for k in ("train", "val", "test"):
                d = self.dfs[k]
                L.append("%-5s %2d flights %6d rows  S/T %d/%d" % (k, len(self.ids[k]), len(d), (d.label == 0).sum(), (d.label == 1).sum()))
            L += ["", "Train IDs: " + ",".join(map(str, self.ids["train"])), "Val IDs:   " + ",".join(map(str, self.ids["val"])),
                  "Test IDs:  " + ",".join(map(str, self.ids["test"]))]
            self.log("\n".join(L))

        def on_flight(self):
            if self.flights is None: return
            try: i = int(self.v["show"].get())
            except Exception: i = 0
            i = max(0, min(i, len(self.flights) - 1)); self.k = 0
            self.views.setup_flight(i, self.flights, self.model)
            self.views.draw_data(self.flights, self.ids, self.dfs, i)
            self.sync_scale(); self.redraw("scene", "info", "data")

        # ---------------- animation
        def sync_scale(self):
            n = self.views.n if self.views.fl is not None else 100
            self._seek = True; self.tscale.config(to=n - 1); self.tscale.set(self.k); self._seek = False

        def refresh_frame(self):
            if self.views.fl is not None and not self.playing:
                self.views.draw_frame(self.k, self.v["exag"].get(), self.v["size"].get()); self.redraw("scene")

        def toggle_play(self):
            if self.flights is None: self.on_generate()
            if self.flights is None: return
            self.playing = not self.playing; self.btn_play.config(text="Pause" if self.playing else "Play")

        def on_seek(self, val):
            if self._seek or self.views.fl is None: return
            self.k = int(float(val))
            if not self.playing:
                self.views.draw_frame(self.k, self.v["exag"].get(), self.v["size"].get()); self.views.draw_info(self.k); self.redraw("scene", "info")

        def tick(self):
            if self.playing and self.views.fl is not None:
                self.k += int(round(self.v["speed"].get()))
                if self.k >= self.views.n: self.k = 0
                self.views.orbit = self.v["orbit"].get()
                self.views.draw_frame(self.k, self.v["exag"].get(), self.v["size"].get()); self.redraw("scene")
                self._fr += 1
                if self._fr % 2 == 0: self.views.draw_info(self.k); self.redraw("info")
                self._seek = True; self.tscale.set(self.k); self._seek = False
            self.root.after(40, self.tick)

        # ---------------- training
        def read_params(self):
            return dict(seed=int(float(self.v["seed"].get())), kind=KERNELS[self.v["kernel"].get()], C=float(self.v["C"].get()),
                        gamma=self.v["gamma"].get(), deg=int(float(self.v["deg"].get())), nmax=max(50, int(float(self.v["nmax"].get()))),
                        tol=float(self.v["tol"].get()), maxit=int(float(self.v["maxit"].get())), chunk=max(1, int(float(self.v["chunk"].get()))),
                        thr=float(self.v["thr"].get()), delay=int(self.v["delay"].get()), feats=self.feats_now())

        def set_busy(self, busy):
            self.btn_train.config(state="disabled" if busy else "normal"); self.btn_lc.config(state="disabled" if busy else "normal")
            self.btn_stop.config(state="normal" if busy else "disabled")

        def on_train(self):
            if self.dfs is None:
                self.on_generate()
                if self.dfs is None: return
            try:
                P = self.read_params(); pf = prepare_fit(self.dfs, P)
            except Exception as e:
                self.log("Invalid SVM settings: %s" % e); return
            self.pf = pf; self.views.thr = P["thr"]
            self.ctx = make_ctx(self.dfs, pf["feats"], pf["idx"], self.v["ax_x"].get(), self.v["ax_y"].get()); self.views.ctx = self.ctx
            self.views.reset_live(); self.views.live_set_ctx(self.ctx)
            self.stop_evt.clear(); self.set_busy(True)
            self.log("Training %s-kernel SVM\nC=%g  gamma=%.4g  features=%d\nGram matrix %d x %d (random training subsample of %d rows)"
                     % (P["kind"].upper(), P["C"], pf["gamma"], len(pf["feats"]), len(pf["idx"]), len(pf["idx"]), len(pf["X"]["train"])))
            threading.Thread(target=self.worker, args=(P, pf, self.ctx), daemon=True).start()

        def worker(self, P, pf, ctx):
            Xs, ys, C = pf["Xs"], pf["ys"], P["C"]; kind, gam, deg = P["kind"], pf["gamma"], P["deg"]
            Kva = kernel(pf["X"]["val"], Xs, kind, gam, deg); yva = pf["y"]["val"] == 1; thr = P["thr"]
            tmp = SVMModel(kind, gam, deg, C, pf["feats"], pf["mu"], pf["sd"])
            gx, gy = np.linspace(*ctx["lims"][0], 72), np.linspace(*ctx["lims"][1], 72)
            H = dict(it=[], dual=[], primal=[], tra=[], vaa=[], nsv=[])

            def cb(it, a, G, sleep=True):
                rho = calc_rho(a, G, ys, C); qa = float(a @ (G + 1.0)); marg = (G + 1.0) - ys * rho      # y_i f(x_i) from the gradient
                H["it"].append(it); H["dual"].append(float(a.sum()) - 0.5 * qa)
                H["primal"].append(0.5 * qa + C * float(np.maximum(0.0, 1.0 - marg).sum()))
                H["tra"].append(float(np.mean(((ys * (G + 1.0) - rho) >= thr) == (ys > 0))))
                H["vaa"].append(float(np.mean(((Kva @ (a * ys) - rho) >= thr) == yva))); H["nsv"].append(int((a > 1e-8).sum()))
                tmp.set(Xs, ys, a, rho); Z = tmp.grid(ctx["ia"], ctx["ib"], gx, gy)
                self.q.put(("epoch", {k: np.array(v) for k, v in H.items()}, Z, tmp.nz.copy()))
                if sleep and P["delay"] > 0: time.sleep(P["delay"] / 1000.0)
            model, a, G, it, reason = fit_core(pf, P, cb, self.stop_evt.is_set)
            if not H["it"] or H["it"][-1] != it: cb(it, a, G, False)
            res = {k: metrics(pf["y"][k], model.decision(pf["X"][k]), P["thr"]) for k in ("train", "val", "test")}
            Zf = self.grid_Z(ctx, model, 140)
            self.q.put(("done", model, a, it, reason, {k: np.array(v) for k, v in H.items()}, res, Zf))

        def on_lc(self):
            if self.dfs is None:
                self.on_generate()
                if self.dfs is None: return
            try: P = self.read_params(); reps = max(1, int(float(self.v["reps"].get())))
            except Exception as e:
                self.log("Invalid settings: %s" % e); return
            self.stop_evt.clear(); self.set_busy(True)

            def run():
                sizes, out = learning_curve(self.dfs, self.ids, P, reps, lambda i, n: self.q.put(("lcprog", i, n)), self.stop_evt.is_set)
                self.q.put(("lcdone", sizes, out))
            threading.Thread(target=run, daemon=True).start()

        def poll(self):
            last, others = None, []
            try:
                while True:
                    m = self.q.get_nowait()
                    if m[0] == "epoch": last = m
                    else: others.append(m)
            except queue.Empty:
                pass
            if last is not None:
                _, H, Z, nz = last
                self.views.live_chunk(H, Z, nz); self.redraw("live")
                self.log("Training SVM ... iteration %d\ndual %.3f  primal %.3f\ntrain acc %.3f  val acc %.3f\nsupport vectors %d"
                         % (H["it"][-1], H["dual"][-1], H["primal"][-1], H["tra"][-1], H["vaa"][-1], H["nsv"][-1]))
            for m in others:
                if m[0] == "done": self.on_done(*m[1:])
                elif m[0] == "lcprog": self.lc_lbl.config(text="training models: %d / %d" % (m[1], m[2]))
                elif m[0] == "lcdone":
                    self.views.draw_lc(m[1], m[2]); self.redraw("lc"); self.set_busy(False)
                    self.lc_lbl.config(text="finished")
            self.root.after(60, self.poll)

        def refresh_model_views(self, Zf=None):
            m, ctx = self.model, self.ctx
            Zf = self.grid_Z(ctx, m, 140) if Zf is None else Zf
            self.views.Zc = Zf
            self.views.live_final(Zf, m.nz, m, self.last_it, self.last_reason)
            Xe = np.vstack([self.pf["X"]["val"], self.pf["X"]["test"]]); ye = np.r_[self.pf["y"]["val"], self.pf["y"]["test"]]
            self.views.draw_bnd3d(m, Xe, ye); self.views.draw_features(self.dfs, m)
            if self.flights is not None:
                self.views.setup_flight(int(self.v["show"].get()), self.flights, m); self.sync_scale()
            self.redraw("live", "bnd", "feat", "scene", "info")

        def on_done(self, model, a, it, reason, H, res, Zf):
            self.set_busy(False); self.model = model; self.last_it, self.last_reason = it, reason
            self.views.live_chunk(H, Zf, model.nz)
            self.refresh_model_views(Zf)
            self.views.draw_results(res, self.pf["y"]["test"], model); self.redraw("res")
            te = res["test"]; nb = int((a >= model.C - 1e-8).sum())
            L = ["Finished: %d SMO iterations, %s" % (it, reason), "Kernel %s  C=%g  gamma=%.4g" % (model.kind.upper(), model.C, model.gamma),
                 "Support vectors %d  (%d at bound alpha=C)  of %d" % (len(model.nz), nb, len(a)), "Bias b = %+.4f" % -model.rho, "",
                 "%-10s %8s %8s %8s" % ("", "train", "val", "test"),
                 "%-10s %8.4f %8.4f %8.4f" % ("accuracy", res["train"]["acc"], res["val"]["acc"], te["acc"]),
                 "%-10s %8.4f %8.4f %8.4f" % ("hinge", res["train"]["hinge"], res["val"]["hinge"], te["hinge"]),
                 "%-10s %8.4f %8.4f %8.4f" % ("ROC-AUC", res["train"]["auc"], res["val"]["auc"], te["auc"]), "",
                 "Test per class (P / R / F1):", "STRAIGHT    %.3f / %.3f / %.3f" % te["st"], "GENTLE TURN %.3f / %.3f / %.3f" % te["tu"], "",
                 "Decision rule:  f(x) = sum_i alpha_i y_i K(x_i,x) + b", "boundary f(x)=0, margins f(x)=+/-1"]
            self.log("\n".join(L))

    root = tk.Tk()
    root.app = App(root)
    root.mainloop()


# ============================================================ headless self-test (no Tk needed)
def selftest(outdir=None):
    import matplotlib
    matplotlib.use("Agg")
    flights, ids, dfs = build_dataset(2026, 50, 0.0)
    views = Views()
    for fset, kind in (("All 12 states", "rbf"), ("phi and r only", "rbf")):
        P = dict(seed=2026, kind=kind, C=1.0, gamma="auto", deg=3, nmax=1500, tol=1e-3, maxit=20000, chunk=10, thr=0.0, feats=FEATSETS[fset])
        pf = prepare_fit(dfs, P); t0 = time.time(); model, a, G, it, reason = fit_core(pf, P); dt = time.time() - t0
        res = {k: metrics(pf["y"][k], model.decision(pf["X"][k]), 0.0) for k in ("train", "val", "test")}
        ctx = make_ctx(dfs, pf["feats"], pf["idx"], "phi", "r"); views.ctx = ctx
        (x0, x1), (y0, y1) = ctx["lims"]; Z = model.grid(ctx["ia"], ctx["ib"], np.linspace(x0, x1, 140), np.linspace(y0, y1, 140)); views.Zc = Z
        views.reset_live(); views.live_set_ctx(ctx)
        H = dict(it=np.array([1, it]), dual=np.array([0, 1.0]), primal=np.array([5.0, 2.0]), tra=np.array([.5, res["train"]["acc"]]),
                 vaa=np.array([.5, res["val"]["acc"]]), nsv=np.array([10, len(model.nz)]))
        views.live_chunk(H, Z, model.nz); views.live_final(Z, model.nz, model, it, reason)
        Xe = np.vstack([pf["X"]["val"], pf["X"]["test"]]); ye = np.r_[pf["y"]["val"], pf["y"]["test"]]
        views.draw_bnd3d(model, Xe, ye); views.draw_features(dfs, model); views.draw_data(flights, ids, dfs, 0); views.draw_results(res, pf["y"]["test"], model)
        views.setup_flight(0, flights, model)
        t1 = time.time()
        for k in (0, 60, 150, 250): views.draw_frame(k, 5.0, 0.07); views.draw_info(k)
        views.figs["scene"].canvas.draw(); fps_t = time.time() - t1
        print("%s | %s | iters=%d (%s) SV=%d | train/val/test acc %.3f/%.3f/%.3f AUC %.3f | fit %.2fs | scene draw %.2fs"
              % (fset, kind, it, reason.split(" (")[0], len(model.nz), res["train"]["acc"], res["val"]["acc"], res["test"]["acc"], res["test"]["auc"], dt, fps_t))
        if outdir:
            tag = "all12" if len(pf["feats"]) > 2 else "phir"
            for n, f in views.figs.items():
                if n != "lc": f.savefig("%s/svm_%s_%s.png" % (outdir, n, tag), dpi=80)
    P = dict(seed=2026, kind="rbf", C=1.0, gamma="auto", deg=3, nmax=800, tol=1e-3, maxit=20000, chunk=10, thr=0.0, feats=FEATSETS["All 12 states"])
    sizes, out = learning_curve(dfs, ids, P, 2)
    views.draw_lc(sizes, out); print("learning curve sizes", sizes, {s: round(float(np.mean(out[s]["acc"])), 3) for s in sizes})
    if outdir: views.figs["lc"].savefig("%s/svm_lc.png" % outdir, dpi=80)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest"); selftest(sys.argv[i + 1] if len(sys.argv) > i + 1 else None)
    else:
        run_gui()