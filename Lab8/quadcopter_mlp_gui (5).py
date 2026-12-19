"""
Part (c): MLP classification for quadcopter flight-mode recognition  (STRAIGHT = 0, GENTLE TURN = 1)

Same simulator / flights / flight-level split / scaling as Parts (a) and (b).  Everything is plain numpy:
the MLP (forward + hand-written backprop + Adam + weight decay + early stopping) runs on one flat parameter vector,
so a full 300-epoch run takes seconds.  Logistic regression (a) and the linear SVM (b) are re-fitted on the SAME
data as comparison baselines (Newton/IRLS and full-batch hinge-loss Adam).

Models:  Logistic regression (a) | Linear SVM (b) | MLP 0 (12->1) | MLP 1 (12->16->1) | MLP 2 (12->16->16->1)
         | MLP 3 (optional) | Logistic regression + |r| (optional extension)

Tabs (GUI):
  1 Data                  phi-vs-r scatter (why a linear boundary fails) + class distribution per split
  2 Live training         BIG (phi, r) decision map updating while the network trains + loss / accuracy curves
  3 Fig 1  Learning curves  train / val BCE per depth, best epoch marked
  4 Fig 2  Validation comparison
  5 Fig 3  Test confusion matrices (rows = true, columns = predicted, GENTLE TURN = 1)
  6 Fig 4  Test metrics + ROC curves
  7 Fig 5  Decision-region slices (phi, r), other ten standardised inputs held at 0
  8 Report                results table, split check, hyper-parameters, selected model

Run:       python quadcopter_mlp_gui.py                       (opens the GUI window)
Headless:  python quadcopter_mlp_gui.py --selftest [outdir]   (trains everything, prints the table, saves PNGs)
Requires:  Python 3.9+, numpy, pandas, matplotlib, tkinter
"""
import sys, os, threading, queue, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="No contour levels were found")

DT, G, EXCL = 0.1, 9.81, 0.5
STATE = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
C_ST, C_TU = "#1f77b4", "#d62728"
FS = [1.0]                                   # global font scale (set from the display scaling by the GUI)
_f = lambda v: v * FS[0]


def apply_scale(ratio):
    """On a 125-200 % Windows display every point-size font gets bigger relative to the plot area; shrink all fonts to match."""
    import matplotlib
    FS[0] = max(0.5, 0.85 / ratio) if ratio > 1.05 else 1.0
    matplotlib.rcParams.update({"font.size": 10 * FS[0]})




# ============================================================ simulator (identical to Parts a / b)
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
    om = np.where(modes == 1, rng.choice([-1, 1], n) * rng.uniform(0.05, 0.20, n), rng.uniform(-0.02, 0.02, n))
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
                           p=p, q=q, r=r, label=label, flight_id=fid, time=t, excluded=dist <= EXCL + 1e-9))
    if noise > 0:
        std = dict(x=0.05, y=0.05, z=0.05, vx=0.05, vy=0.05, vz=0.05, phi=0.002, theta=0.002, psi=0.002,
                   p=0.005, q=0.005, r=0.005)
        for c in STATE:
            df[c] = df[c] + rng.normal(0, std[c] * noise, N)
    return df


def build_dataset(seed, n_flights, noise):
    """Flight-level split 70/15/15 (50 flights -> 35 / 7 / 8), roughly class-stratified, disjoint flight ids."""
    rng = np.random.default_rng(seed)
    flights = [make_flight(rng, i, noise) for i in range(n_flights)]
    full = pd.concat(flights, ignore_index=True)
    kept = full[~full.excluded].reset_index(drop=True)
    n_tr = int(round(0.70 * n_flights)); n_va = int(0.15 * n_flights)
    cnt = kept.groupby("flight_id").label.agg(["sum", "count"])
    pool = lambda ids: cnt.loc[ids, "sum"].sum() / cnt.loc[ids, "count"].sum()
    rs = np.random.default_rng(seed + 7)
    best, bestdev = None, 9
    for _ in range(1000):
        perm = rs.permutation(n_flights)
        tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
        dev = max(abs(pool(va) - pool(tr)), abs(pool(te) - pool(tr)))
        if dev < bestdev:
            bestdev, best = dev, (np.sort(tr), np.sort(va), np.sort(te))
    ids = dict(train=best[0], val=best[1], test=best[2])
    dfs = {k: kept[kept.flight_id.isin(v)].sample(frac=1.0, random_state=seed).reset_index(drop=True) for k, v in ids.items()}
    return flights, ids, dfs


def prepare(dfs, feats=STATE):
    """Mean / std from TRAINING rows only (std 0 -> scale 1); flight_id and time are never inputs."""
    A = {k: df[feats].values.astype(np.float64) for k, df in dfs.items()}
    mu = A["train"].mean(0); sd = A["train"].std(0); sd[sd == 0] = 1.0
    X = {k: ((v - mu) / sd).astype(np.float32) for k, v in A.items()}
    y = {k: dfs[k].label.values.astype(np.float32) for k in dfs}
    return list(feats), mu, sd, X, y


# ============================================================ metrics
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


def metrics(y, s, thr):
    pred = (s >= thr).astype(int); y = y.astype(int)
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
    st, tu = prf(tn, fn, fp), prf(tp, fp, fn)
    return dict(acc=(tn + tp) / len(y), auc=auc_score(y, s), cm=np.array([[tn, fp], [fn, tp]]), st=st, tu=tu,
                f1m=(st[2] + tu[2]) / 2, y=y, s=s)


# ============================================================ linear baselines (a) and (b)
sigmoid = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def fit_logreg(X, y, l2=1e-3, iters=60):
    """Part (a): L2-regularised logistic regression, Newton / IRLS (13 parameters, converges in a few steps)."""
    A = np.c_[X, np.ones(len(X))].astype(np.float64); y = y.astype(np.float64); n = len(A)
    w = np.zeros(A.shape[1]); R = l2 * np.eye(A.shape[1]); R[-1, -1] = 0
    for _ in range(iters):
        p = sigmoid(A @ w); g = A.T @ (p - y) / n + R @ w
        H = (A * (p * (1 - p) + 1e-9)[:, None]).T @ A / n + R + 1e-10 * np.eye(len(w))
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def fit_linsvm(X, y, lam=1e-3, steps=1500, lr=0.05):
    """Part (b): linear SVM, mean hinge loss + lam/2 ||w||^2, full-batch Adam with decaying step; score = w'x + b."""
    A = np.c_[X, np.ones(len(X))].astype(np.float64); ys = 2.0 * y - 1.0; n = len(A)
    th = np.zeros(A.shape[1]); m = np.zeros_like(th); v = np.zeros_like(th)
    for t in range(1, steps + 1):
        act = ys * (A @ th) < 1.0
        g = -(A.T @ (ys * act)) / n; g[:-1] += lam * th[:-1]
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        th -= lr / (1 + t / 300.0) * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return th


# ============================================================ MLP (numpy, flat parameter vector, Adam)
class MLP:
    """hidden = number of hidden layers (0 = logistic regression as a network).  ReLU after every hidden layer,
    one output logit, sigmoid -> P(GENTLE TURN | x).  All weights/biases live in ONE float32 vector (views per layer)."""

    def __init__(self, hidden, n_in=12, width=16, seed=0):
        sizes = [n_in] + [width] * hidden + [1]; rng = np.random.default_rng(seed)
        shp = list(zip(sizes[:-1], sizes[1:])); n = sum(a * b + b for a, b in shp)
        self.th = np.zeros(n, np.float32); self.g = np.zeros(n, np.float32); self.mask = np.zeros(n, np.float32)
        self.W, self.b, self.gW, self.gb = [], [], [], []; o = 0
        for k, (a, b) in enumerate(shp):
            W = self.th[o:o + a * b].reshape(a, b)
            W[:] = rng.standard_normal((a, b)) * np.sqrt((2.0 if k < len(shp) - 1 else 1.0) / a)     # He / Xavier-style
            self.W.append(W); self.gW.append(self.g[o:o + a * b].reshape(a, b)); self.mask[o:o + a * b] = 1.0; o += a * b
            self.b.append(self.th[o:o + b]); self.gb.append(self.g[o:o + b]); o += b
        self.L = len(shp)

    def forward(self, X):
        hs = [X]; a = X
        for i in range(self.L):
            a = a @ self.W[i] + self.b[i]
            if i < self.L - 1:
                a = np.maximum(a, 0.0)
            hs.append(a)
        return hs

    def logits(self, X):
        return self.forward(X)[-1][:, 0]

    def proba(self, X):
        return sigmoid(self.logits(X))

    def bce(self, X, y):
        z = self.logits(X).astype(np.float64)                      # logits-based BCE (numerically stable)
        return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))

    def backward(self, hs, y, wd):
        d = ((sigmoid(hs[-1][:, 0]) - y) / len(y)).astype(np.float32)[:, None]
        for i in range(self.L - 1, -1, -1):
            np.matmul(hs[i].T, d, out=self.gW[i]); self.gb[i][:] = d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * (hs[i] > 0)
        if wd:
            self.g += wd * self.mask * self.th                      # weight decay on weights only (not biases)


def train_mlp(hidden, X, y, P, seed, cb=None, stop=lambda: False):
    """Adam, BCE, mini-batches, early stopping on validation loss (patience), restore best-validation weights."""
    Xtr, ytr, Xva, yva = X["train"], y["train"], X["val"], y["val"]
    m = MLP(hidden, Xtr.shape[1], P["width"], seed); n = len(Xtr); bs = min(P["bs"], n)
    mo = np.zeros_like(m.th); ve = np.zeros_like(m.th); t = 0
    rng = np.random.default_rng(seed + 1000)
    H = dict(ep=[], trl=[], val=[], tra=[], vaa=[])
    best, best_ep, bad, best_th, thr = np.inf, 0, 0, m.th.copy(), P["thr"]
    lr, b1, b2 = P["lr"], 0.9, 0.999
    for ep in range(1, P["epochs"] + 1):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]; hs = m.forward(Xtr[idx]); m.backward(hs, ytr[idx], P["wd"]); t += 1
            mo *= b1; mo += (1 - b1) * m.g; ve *= b2; ve += (1 - b2) * m.g * m.g
            m.th -= lr * (mo / (1 - b1 ** t)) / (np.sqrt(ve / (1 - b2 ** t)) + 1e-8)
        ztr = m.logits(Xtr); zva = m.logits(Xva)
        trl = float(np.mean(np.maximum(ztr, 0) - ztr * ytr + np.log1p(np.exp(-np.abs(ztr)))))
        val = float(np.mean(np.maximum(zva, 0) - zva * yva + np.log1p(np.exp(-np.abs(zva)))))
        H["ep"].append(ep); H["trl"].append(trl); H["val"].append(val)
        H["tra"].append(float(np.mean((sigmoid(ztr) >= thr) == (ytr > 0)))); H["vaa"].append(float(np.mean((sigmoid(zva) >= thr) == (yva > 0))))
        if val < best - 1e-9:
            best, best_ep, bad = val, ep, 0; best_th[:] = m.th
        else:
            bad += 1
        if cb is not None and ep % P["refresh"] == 0:
            cb(ep, {k: np.array(v) for k, v in H.items()}, m)
        if bad >= P["patience"] or stop():
            break
    m.th[:] = best_th                                              # restore best-validation-loss weights
    H = {k: np.array(v) for k, v in H.items()}; H["best_ep"] = best_ep; H["last_ep"] = ep; H["best_val"] = best
    return m, H


# ============================================================ 2-D slice of the model (phi, r), other inputs at training mean
class Slicer:
    def __init__(self, dfs, feats, mu, sd, ext, n=100):
        tr = dfs["train"]

        def lim(c):
            lo, hi = np.percentile(tr[c].values, [0.5, 99.5]); pad = 0.12 * (hi - lo) or 1e-3
            return float(lo - pad), float(hi + pad)
        self.lims = (lim("phi"), lim("r")); self.n = n
        self.gx, self.gy = np.linspace(*self.lims[0], n), np.linspace(*self.lims[1], n)
        PHI, R = np.meshgrid(self.gx, self.gy); ia, ib = feats.index("phi"), feats.index("r")
        self.base = np.zeros((n * n, len(feats)), np.float32)           # all other standardised inputs = 0
        self.base[:, ia] = (PHI.ravel() - mu[ia]) / sd[ia]; self.base[:, ib] = (R.ravel() - mu[ib]) / sd[ib]
        self.base_ext = np.c_[self.base, (np.abs(R.ravel()) - ext[0]) / ext[1]].astype(np.float32)
        rs = np.random.default_rng(0)
        pts = lambda k, m: (lambda i: (tr if k == "train" else dfs[k])[["phi", "r", "label"]].values[i])(
            rs.choice(len(dfs[k]), min(m, len(dfs[k])), replace=False))
        self.tr_pts, self.va_pts = pts("train", 2500), pts("val", 700)

    def scores(self, fn, ext=False):
        return fn(self.base_ext if ext else self.base).reshape(self.n, self.n)


# ============================================================ whole experiment
NAMES = ["Logistic reg. (a)", "Linear SVM (b)", "MLP 0 (no hidden)", "MLP 1 (1 hidden)", "MLP 2 (2 hidden)",
         "MLP 3 (3 hidden)", "LR + |r| (ext.)"]
COLORS = dict(zip(NAMES, ["#7f7f7f", "#8c564b", "#9467bd", "#1f77b4", "#2ca02c", "#ff7f0e", "#e377c2"]))
DEFAULTS = dict(seed=2026, flights=50, noise=0.0, width=16, lr=1e-3, bs=64, epochs=300, patience=20, wd=1e-4, thr=0.5,
                mseed=0, refresh=2, delay=10, mlp3=True, ext=True, grid=100)


def run_experiment(dfs, ids, P, cb=None, stop=lambda: False):
    feats, mu, sd, X, y = prepare(dfs)
    absr = {k: np.abs(dfs[k]["r"].values) for k in dfs}
    mue, sde = absr["train"].mean(), (absr["train"].std() or 1.0)
    Xe = {k: np.c_[X[k], (absr[k] - mue) / sde].astype(np.float32) for k in X}
    sl = Slicer(dfs, feats, mu, sd, (mue, sde), P["grid"]); recs = []
    if cb: cb("ctx", sl)
    ident, squash = (lambda s: s), (lambda s: 0.5 + 0.5 * np.tanh(s))

    def add(rec):
        rec["Z"] = sl.scores(rec["score"], rec["ext"]); recs.append(rec)
        if cb: cb("model", rec)

    t0 = time.time(); w = fit_logreg(X["train"], y["train"])
    add(dict(name=NAMES[0], kind="lin", ext=False, X=X, thr=0.5, disp=ident, hist=None, secs=time.time() - t0,
             score=lambda A, w=w: sigmoid(A @ w[:-1] + w[-1])))
    t0 = time.time(); w = fit_linsvm(X["train"], y["train"])
    add(dict(name=NAMES[1], kind="svm", ext=False, X=X, thr=0.0, disp=squash, hist=None, secs=time.time() - t0,
             score=lambda A, w=w: A @ w[:-1] + w[-1]))
    depths = [0, 1, 2] + ([3] if P["mlp3"] else [])
    for h in depths:
        if stop():
            return recs, sl, True
        name = NAMES[2 + h]; t0 = time.time()
        ecb = (lambda ep, H, m, name=name: cb("epoch", name, H, sl.scores(m.proba), ep)) if cb else None
        m, H = train_mlp(h, X, y, P, P["mseed"] + h, ecb, stop)
        add(dict(name=name, kind="mlp", hidden=h, ext=False, X=X, thr=P["thr"], disp=ident, hist=H, model=m,
                 secs=time.time() - t0, score=m.proba))
    if P["ext"] and not stop():
        t0 = time.time(); w = fit_logreg(Xe["train"], y["train"])
        add(dict(name=NAMES[6], kind="lin", ext=True, X=Xe, thr=0.5, disp=ident, hist=None, secs=time.time() - t0,
                 score=lambda A, w=w: sigmoid(A @ w[:-1] + w[-1])))
    return recs, sl, stop()


def evaluate(recs, y):
    """Validation for model selection, test ONCE at the end.  Standard rule: prob >= 0.5 / SVM score >= 0."""
    return {r["name"]: {k: metrics(y[k], r["score"](r["X"][k]), r["thr"]) for k in ("val", "test")} for r in recs}


def select_depth(recs):
    """Choose the MLP depth (>= 1 hidden layer) by lowest best-validation BCE; the test set plays no role."""
    c = [r for r in recs if r["kind"] == "mlp" and r["hidden"] >= 1]
    return min(c, key=lambda r: r["hist"]["best_val"])["name"] if c else None


def report_text(P, ids, dfs, recs, res, sel):
    L = _layer_lines(recs, P["width"]) + ["", "=== DATASET ===", "generation seed %d, %d flights, noise multiplier %.1f, excluded +/-%.1f s around mode switches"
         % (P["seed"], P["flights"], P["noise"], EXCL), "inputs: 12 state variables (flight_id / time / segment never used); labels 0 = STRAIGHT, 1 = GENTLE TURN",
         "standardisation: mean/std from TRAINING rows only"]
    for k in ("train", "val", "test"):
        d = dfs[k]; L.append("%-5s %2d flights %6d rows  STRAIGHT/TURN %d/%d  ids %s" % (k, len(ids[k]), len(d), (d.label == 0).sum(), (d.label == 1).sum(), ",".join(map(str, ids[k]))))
    s = {k: set(map(int, v)) for k, v in ids.items()}
    L.append("disjoint flight ids:  train&val=%d  train&test=%d  val&test=%d   -> %s" % (
        len(s["train"] & s["val"]), len(s["train"] & s["test"]), len(s["val"] & s["test"]),
        "OK" if not (s["train"] & s["val"] or s["train"] & s["test"] or s["val"] & s["test"]) else "OVERLAP!"))
    L += ["", "=== TRAINING RECORD ===",
          "hidden width %d, activation ReLU, output 1 logit + sigmoid, loss BCE (logits form), Adam lr %g, batch %d, weight decay %g (weights only),"
          % (P["width"], P["lr"], P["bs"], P["wd"]),
          "max epochs %d, early stopping on val loss patience %d, best-val weights restored, threshold %.2f, model seed %d (+ depth), no dropout / batchnorm"
          % (P["epochs"], P["patience"], P["thr"], P["mseed"]), ""]
    for r in recs:
        if r["kind"] == "mlp":
            h = r["hist"]; L.append("%-18s best epoch %3d (val BCE %.4f), stopped at %3d, train BCE at best %.4f, %.1fs" % (
                r["name"], h["best_ep"], h["best_val"], h["last_ep"], h["trl"][h["best_ep"] - 1], r["secs"]))
    L += ["", "=== VALIDATION (used for selection) ===", "%-18s %7s %7s %7s" % ("model", "acc", "macroF1", "AUC")]
    for r in recs:
        v = res[r["name"]]["val"]; L.append("%-18s %7.4f %7.4f %7.4f" % (r["name"], v["acc"], v["f1m"], v["auc"]))
    L += ["", "MLP depth selected by validation loss: %s" % sel, "", "=== TEST (evaluated once, nothing re-tuned) ==="]
    names = [r["name"] for r in recs]; w = 19
    L.append("%-26s" % "" + "".join("%*s" % (w, n) for n in names))
    row = lambda lab, f: L.append("%-26s" % lab + "".join("%*s" % (w, f(res[n]["test"])) for n in names))
    row("Test accuracy", lambda t: "%.4f" % t["acc"])
    row("STRAIGHT  P / R / F1", lambda t: "%.3f/%.3f/%.3f" % t["st"])
    row("GENTLE TURN P / R / F1", lambda t: "%.3f/%.3f/%.3f" % t["tu"])
    row("Test ROC-AUC", lambda t: "%.4f" % t["auc"])
    L.append("confusion [[TN FP][FN TP]]".ljust(26) + "".join("%*s" % (w, str(res[n]["test"]["cm"].ravel().tolist())) for n in names))
    return "\n".join(L)


def results_csv(recs, res, path):
    rows = []
    for r in recs:
        for sp in ("val", "test"):
            t = res[r["name"]][sp]; tn, fp, fn, tp = t["cm"].ravel()
            rows.append(dict(model=r["name"], split=sp, accuracy=t["acc"], straight_P=t["st"][0], straight_R=t["st"][1], straight_F1=t["st"][2],
                             turn_P=t["tu"][0], turn_R=t["tu"][1], turn_F1=t["tu"][2], roc_auc=t["auc"], TN=tn, FP=fp, FN=fn, TP=tp))
    pd.DataFrame(rows).to_csv(path, index=False)


# ============================================================ drawing (matplotlib only, no Tk)
def _rm(artist):
    try:
        artist.remove()
    except Exception:
        for c in getattr(artist, "collections", []):
            try: c.remove()
            except Exception: pass


def nodes_of(r):
    """number of hidden nodes (perceptrons) of a record"""
    return r["hidden"] * int(r["model"].W[0].shape[1]) if r.get("kind") == "mlp" and r["hidden"] else 0


def layers_short(r):
    h = r.get("hidden", 0)
    return "%d hidden | %d trainable layer%s | %d hidden nodes" % (h, h + 1, "s" if h else "", nodes_of(r))


def _layer_lines(recs, width):
    L = ["=== MODELS AND LAYERS ===",
         "trainable layers = hidden layers + 1 output layer (the input values are not counted as a layer); every hidden layer has %d nodes (perceptrons, each = weighted sum + bias + ReLU),"
         % width, "the output layer is 1 node (logit + sigmoid); layer sizes below list nodes per layer, input first", ""]
    for r in recs:
        if r["kind"] == "mlp":
            h = r["hidden"]; sz = [12] + [width] * h + [1]; npar = int(r["model"].th.size)
        else:
            nin = 13 if r["ext"] else 12; sz = [nin, 1]; npar = nin + 1
        L.append("%-18s %d hidden | %d trainable layer%s | %-24s | %2d hidden nodes (perceptrons), %d nodes incl. output | %d parameters" % (
            r["name"], r.get("hidden", 0), r.get("hidden", 0) + 1, "s" if r.get("hidden", 0) else " ", " -> ".join(map(str, sz)),
            r.get("hidden", 0) * width, r.get("hidden", 0) * width + 1, npar))
    return L


def arch_str(hidden, width=16, n_in=12):
    """e.g. '2 hidden / 3 trainable layers:  12-16-16-1'"""
    return "%d hidden / %d trainable layer%s, %d hidden nodes (perceptrons):  %s" % (hidden, hidden + 1, "s" if hidden else "", hidden * width, "-".join(map(str, [n_in] + [width] * hidden + [1])))


class Views:
    FIGS = ["data", "live", "curves", "valcmp", "cms", "testm", "slices"]

    def __init__(self):
        from matplotlib.figure import Figure
        self.figs = {n: Figure(figsize=(12, 7.5), dpi=100) for n in self.FIGS}
        self.reset_live()

    # ---------------- tab 2: live training (map drawn large)
    def reset_live(self):
        from matplotlib.lines import Line2D
        f = self.figs["live"]; f.clf(); self.cs = []
        gs = f.add_gridspec(2, 2, width_ratios=[1.65, 1], hspace=0.30, wspace=0.20, left=0.06, right=0.985, top=0.93, bottom=0.08)
        a = self.a_map = f.add_subplot(gs[:, 0])
        self.im = a.imshow(np.full((2, 2), 0.5), extent=(0, 1, 0, 1), origin="lower", cmap="RdBu_r", vmin=0, vmax=1,
                           aspect="auto", interpolation="bilinear", alpha=0.62, zorder=0)
        self.sc0 = a.scatter([], [], s=22, color=C_ST, edgecolors="white", linewidths=0.4, alpha=0.85, zorder=2)
        self.sc1 = a.scatter([], [], s=22, color=C_TU, edgecolors="white", linewidths=0.4, alpha=0.85, zorder=2)
        a.legend(handles=[Line2D([], [], marker="o", ls="", color=C_ST, label="STRAIGHT (train sample)"),
                          Line2D([], [], marker="o", ls="", color=C_TU, label="GENTLE TURN (train sample)"),
                          Line2D([], [], color="k", lw=3.2, label="decision boundary  P(turn) = 0.5")], loc="upper right", fontsize=_f(11), framealpha=0.92)
        a.set_xlabel("roll angle phi (rad)", fontsize=_f(13)); a.set_ylabel("yaw rate r (rad/s)", fontsize=_f(13))
        a.set_title("Press 'Generate data', then 'Run all models'", fontsize=_f(13))
        a = self.a_loss = f.add_subplot(gs[0, 1]); self.curves = {}
        a.set_xlabel("epoch"); a.set_ylabel("binary cross-entropy"); a.grid(alpha=.3)
        a.set_title("Loss  (solid = train, dashed = validation, star = best epoch)", fontsize=_f(11))
        a = self.a_acc = f.add_subplot(gs[1, 1])
        a.set_xlabel("epoch"); a.set_ylabel("accuracy"); a.grid(alpha=.3); a.set_ylim(0.3, 1.02)
        a.set_title("Accuracy  (solid = train, dashed = validation)", fontsize=_f(11))
        self.gx = self.gy = None

    def live_ctx(self, sl):
        self.gx, self.gy = sl.gx, sl.gy; a = self.a_map; (x0, x1), (y0, y1) = sl.lims
        P = sl.tr_pts; l = P[:, 2] == 1
        self.sc0.set_offsets(P[~l, :2]); self.sc1.set_offsets(P[l, :2])
        a.set_xlim(x0, x1); a.set_ylim(y0, y1); self.im.set_extent((x0, x1, y0, y1)); a.grid(alpha=.25, zorder=1)

    def _map(self, D):
        self.im.set_data(D)
        for c in self.cs: _rm(c)
        self.cs = [self.a_map.contour(self.gx, self.gy, D, levels=[0.5], colors="k", linewidths=3.2, zorder=4)]

    def live_update(self, name, H, Z, disp=lambda s: s, final=False, arch=""):
        ep = H["ep"]; self._map(disp(Z))
        if name not in self.curves:                      # one colour per network, curves of finished models stay visible
            c = COLORS[name]; al, aa = self.a_loss, self.a_acc
            self.curves[name] = (al.plot([], [], color=c, lw=2.4, label=name)[0], al.plot([], [], color=c, lw=2.4, ls="--")[0],
                                 al.plot([], [], "*", ms=15, color=c, mec="k")[0],
                                 aa.plot([], [], color=c, lw=2.4, label=name)[0], aa.plot([], [], color=c, lw=2.4, ls="--")[0])
            al.legend(fontsize=_f(9)); aa.legend(fontsize=_f(9), loc="lower right")
        l1, l2, st, l3, l4 = self.curves[name]
        l1.set_data(ep, H["trl"]); l2.set_data(ep, H["val"]); l3.set_data(ep, H["tra"]); l4.set_data(ep, H["vaa"])
        b = int(np.argmin(H["val"])); st.set_data([ep[b]], [H["val"][b]])
        self.a_loss.relim(); self.a_loss.autoscale_view(); self.a_acc.relim(); self.a_acc.autoscale_view(scalex=True, scaley=False)
        self.a_map.set_title("%s   [%s]\nepoch %d | val BCE %.4f | val acc %.3f%s" % (
            name, arch, ep[-1], H["val"][-1], H["vaa"][-1], "  |  FINAL (best-val weights restored)" if final else ""), fontsize=_f(12))

    def live_baseline(self, name, Z, disp, acc, arch=""):
        self._map(disp(Z))                                # curves of the MLPs trained so far are kept
        self.a_map.set_title("%s   [%s]\nno epochs (convex fit)  |  val acc %.3f" % (name, arch, acc), fontsize=_f(12))

    # ---------------- tab 1: data
    def draw_data(self, dfs, ids):
        f = self.figs["data"]; f.clf()
        gs = f.add_gridspec(1, 2, width_ratios=[1.4, 1], wspace=0.2, left=0.06, right=0.985, top=0.92, bottom=0.09)
        a = f.add_subplot(gs[0, 0]); tr = dfs["train"].sample(min(6000, len(dfs["train"])), random_state=0)
        for c, col, nm in ((0, C_ST, "STRAIGHT"), (1, C_TU, "GENTLE TURN")):
            g = tr[tr.label == c]; a.scatter(g.phi, g.r, s=9, alpha=.5, color=col, label=nm)
        a.axhline(0, color="k", lw=.6); a.axvline(0, color="k", lw=.6)
        a.set_xlabel("roll angle phi (rad)", fontsize=_f(13)); a.set_ylabel("yaw rate r (rad/s)", fontsize=_f(13)); a.legend(fontsize=_f(12), markerscale=2.5); a.grid(alpha=.3)
        a.set_title("Training data: left AND right turns lie on both sides of the\nstraight band, so no single line separates the classes", fontsize=_f(11))
        a = f.add_subplot(gs[0, 1]); xs = np.arange(3); wd = 0.38
        c0 = [int((dfs[k].label == 0).sum()) for k in ("train", "val", "test")]; c1 = [int((dfs[k].label == 1).sum()) for k in ("train", "val", "test")]
        b0 = a.bar(xs - wd / 2, c0, wd, color=C_ST, label="STRAIGHT"); b1 = a.bar(xs + wd / 2, c1, wd, color=C_TU, label="GENTLE TURN")
        for bars, cs in ((b0, c0), (b1, c1)):
            for bar, cc, tot in zip(bars, cs, [p + q for p, q in zip(c0, c1)]):
                a.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), "%d\n%.1f%%" % (cc, 100 * cc / tot), ha="center", va="bottom", fontsize=_f(8))
        a.set_xticks(xs); a.set_xticklabels(["Train\n%d flights" % len(ids["train"]), "Val\n%d flights" % len(ids["val"]), "Test\n%d flights" % len(ids["test"])], fontsize=_f(11))
        a.set_ylim(0, max(c0 + c1) * 1.22); a.set_ylabel("samples"); a.legend(fontsize=_f(11)); a.grid(alpha=.3, axis="y"); a.set_title("Class distribution per split", fontsize=_f(12))

    # ---------------- tab 3: Fig 1 learning curves
    def draw_curves(self, recs):
        f = self.figs["curves"]; f.clf(); mlps = [r for r in recs if r["kind"] == "mlp"]
        gs = f.add_gridspec(2, 2, hspace=0.55, wspace=0.2, left=0.075, right=0.985, top=0.83, bottom=0.08)
        f.suptitle("Fig 1 - MLP learning curves (BCE)\nstar = best validation-loss epoch (weights restored)", fontsize=_f(13))
        for k, r in enumerate(mlps[:4]):
            a = f.add_subplot(gs[k // 2, k % 2]); H = r["hist"]
            a.plot(H["ep"], H["trl"], color="C0", lw=2.4, label="train"); a.plot(H["ep"], H["val"], color="C1", lw=2.4, label="validation")
            b = H["best_ep"]; a.axvline(b, color="k", ls="--", lw=1.3); a.plot([b], [H["best_val"]], "*", ms=20, color="k", zorder=5, label="best epoch %d" % b)
            a.set_title("%s\n%s\nbest val BCE %.4f" % (r["name"], arch_str(r["hidden"], r["model"].W[0].shape[1] if r["hidden"] else 16), H["best_val"]), fontsize=_f(10)); a.set_xlabel("epoch"); a.set_ylabel("BCE")
            a.legend(fontsize=_f(10)); a.grid(alpha=.3)

    # ---------------- helpers for grouped bars
    @staticmethod
    def _bars(a, groups, recs, getter, ylim=(0, 1.1), fs=8, sel=None):
        n = len(recs); wd = 0.84 / n; xs = np.arange(len(groups))
        for i, r in enumerate(recs):
            v = [getter(r["name"], g) for g in range(len(groups))]
            bars = a.bar(xs + (i - (n - 1) / 2) * wd, v, wd, color=COLORS[r["name"]], label=r["name"] + (" *selected" if r["name"] == sel else ""))
            for b_, vv in zip(bars, v):
                a.text(b_.get_x() + b_.get_width() / 2, vv + 0.008, "%.3f" % vv, ha="center", va="bottom", fontsize=_f(fs), rotation=90)
        a.set_xticks(xs); a.set_xticklabels(groups, fontsize=_f(10)); a.set_ylim(*ylim); a.grid(alpha=.3, axis="y")

    # ---------------- tab 4: Fig 2 validation comparison
    def draw_valcmp(self, recs, res, sel):
        f = self.figs["valcmp"]; f.clf(); a = f.add_axes([0.06, 0.2, 0.925, 0.68])
        self._bars(a, ["validation accuracy", "validation macro-F1", "validation ROC-AUC"], recs,
                   lambda n, g: (res[n]["val"]["acc"], res[n]["val"]["f1m"], res[n]["val"]["auc"])[g], ylim=(0, 1.15), fs=10, sel=sel)
        h, l = a.get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=4, fontsize=_f(11), frameon=False); a.set_ylabel("score", fontsize=_f(12))
        a.set_title("Fig 2 - Validation comparison (MLP depth chosen by validation loss, not by test results)", fontsize=_f(14))

    # ---------------- tab 5: Fig 3 confusion matrices
    def draw_cms(self, recs, res):
        f = self.figs["cms"]; f.clf(); n = len(recs); nc = 4; nr = (n + nc - 1) // nc
        gs = f.add_gridspec(nr, nc, hspace=0.7, wspace=0.45, left=0.06, right=0.985, top=0.82, bottom=0.1)
        f.suptitle("Fig 3 - Test confusion matrices\nrows = true label, columns = predicted;  GENTLE TURN = 1, STRAIGHT = 0", fontsize=_f(12))
        for k, r in enumerate(recs):
            a = f.add_subplot(gs[k // nc, k % nc]); t = res[r["name"]]["test"]; cm = t["cm"]; a.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    a.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=_f(22), fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else "black")
            a.set_xticks([0, 1]); a.set_xticklabels(["STRAIGHT\n(0)", "TURN\n(1)"], fontsize=_f(10)); a.set_yticks([0, 1]); a.set_yticklabels(["STRAIGHT (0)", "TURN (1)"], fontsize=_f(10), rotation=90, va="center")
            a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title("%s\n%d trainable layer%s, %d hidden nodes\nacc %.3f" % (r["name"], r.get("hidden", 0) + 1, "s" if r.get("hidden", 0) else "", nodes_of(r), t["acc"]), fontsize=_f(9))

    # ---------------- tab 6: Fig 4 test metrics + ROC
    def draw_testm(self, recs, res):
        f = self.figs["testm"]; f.clf()
        gs = f.add_gridspec(1, 2, width_ratios=[2.3, 1], wspace=0.18, left=0.05, right=0.985, top=0.9, bottom=0.25)
        a = f.add_subplot(gs[0, 0]); grp = ["accuracy", "STRAIGHT\nprec.", "STRAIGHT\nrecall", "STRAIGHT\nF1", "TURN\nprec.", "TURN\nrecall", "TURN\nF1", "ROC-AUC"]
        get = lambda n, g: (lambda t: (t["acc"], *t["st"], *t["tu"], t["auc"])[g])(res[n]["test"])
        self._bars(a, grp, recs, get, ylim=(0, 1.15), fs=7); h, l = a.get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=4, fontsize=_f(10), frameon=False); a.set_title("Fig 4 - Test metrics", fontsize=_f(13))
        a = f.add_subplot(gs[0, 1])
        for r in recs:
            t = res[r["name"]]["test"]; fpr, tpr = roc_curve(t["y"], t["s"]); a.plot(fpr, tpr, lw=2.3, color=COLORS[r["name"]], label="%s  %.3f" % (r["name"], t["auc"]))
        a.plot([0, 1], [0, 1], "k--", lw=1); a.set_xlabel("false positive rate"); a.set_ylabel("true positive rate"); a.grid(alpha=.3)
        a.set_title("Test ROC curves\n(colours as in legend)", fontsize=_f(11))

    # ---------------- tab 7: Fig 5 decision-region slices
    def draw_slices(self, recs, sl):
        f = self.figs["slices"]; f.clf(); n = len(recs); nc = 4; nr = (n + nc - 1) // nc
        gs = f.add_gridspec(nr, nc, hspace=0.4, wspace=0.34, left=0.06, right=0.985, top=0.85, bottom=0.07)
        f.suptitle("Fig 5 - (phi, r) slice of each full 12-D model (other ten standardised inputs = 0)\n"
                   "colour = P(GENTLE TURN), black line = decision boundary, SVM shown as 0.5 + 0.5*tanh(f)", fontsize=_f(12))
        (x0, x1), (y0, y1) = sl.lims; P = sl.va_pts; l = P[:, 2] == 1
        for k, r in enumerate(recs):
            a = f.add_subplot(gs[k // nc, k % nc]); D = r["disp"](r["Z"])
            a.imshow(D, extent=(x0, x1, y0, y1), origin="lower", cmap="RdBu_r", vmin=0, vmax=1, aspect="auto", interpolation="bilinear", alpha=0.7)
            a.contour(sl.gx, sl.gy, D, levels=[0.5], colors="k", linewidths=3.0)
            a.scatter(P[~l, 0], P[~l, 1], s=9, color=C_ST, edgecolors="white", linewidths=0.25); a.scatter(P[l, 0], P[l, 1], s=9, color=C_TU, edgecolors="white", linewidths=0.25)
            a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_title("%s\n(%s)" % (r["name"], layers_short(r)), fontsize=_f(10)); a.set_xlabel("phi (rad)"); a.set_ylabel("r (rad/s)"); a.grid(alpha=.25)

    def draw_results(self, recs, res, sel, sl):
        self.draw_curves(recs); self.draw_valcmp(recs, res, sel); self.draw_cms(recs, res); self.draw_testm(recs, res); self.draw_slices(recs, sl)


# ============================================================ Tk application
def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    class App:
        def __init__(self, root):
            self.root = root
            try: ratio = round(float(root.tk.call("tk", "scaling")) / (96 / 72), 2)
            except Exception: ratio = 1.0
            apply_scale(ratio)
            root.title("Quadcopter flight-mode recognition - Part (c): MLP vs linear models"); root.geometry("%dx%d" % (min(1760, root.winfo_screenwidth() - 40), min(980, root.winfo_screenheight() - 90)))
            self.q = queue.Queue(); self.stop_evt = threading.Event()
            self.flights = self.dfs = self.ids = None; self.recs = []; self.res = None; self.sl = None; self.P = None
            self.views = Views(); self.canvases = {}
            self.build_controls(); self.build_tabs()
            self.log("1) Generate data\n2) Run all models (live training view)\n3) Look at the figure tabs and the Report tab\n4) Export figures + CSV")
            root.after(60, self.poll)

        def build_controls(self):
            f = ttk.Frame(self.root, padding=8); f.pack(side="left", fill="y"); self.v = {}

            def row(label, key, default, w=9):
                fr = ttk.Frame(f); fr.pack(fill="x", pady=1); ttk.Label(fr, text=label, width=22).pack(side="left")
                self.v[key] = tk.StringVar(value=str(default)); ttk.Entry(fr, textvariable=self.v[key], width=w).pack(side="left")
            B = ("TkDefaultFont", 10, "bold")
            ttk.Label(f, text="Data (same as Parts a, b)", font=B).pack(anchor="w")
            row("Seed", "seed", DEFAULTS["seed"]); row("Flights", "flights", DEFAULTS["flights"])
            fr = ttk.Frame(f); fr.pack(fill="x", pady=1); ttk.Label(fr, text="Noise multiplier", width=22).pack(side="left")
            self.v["noise"] = tk.DoubleVar(value=0.0); ttk.Scale(fr, from_=0, to=5, variable=self.v["noise"], length=90).pack(side="left")
            self.noise_lbl = ttk.Label(fr, text="0.0", width=4); self.noise_lbl.pack(side="left")
            self.v["noise"].trace_add("write", lambda *a: self.noise_lbl.config(text="%.1f" % self.v["noise"].get()))
            ttk.Button(f, text="Generate data", command=self.on_generate).pack(fill="x", pady=4)
            ttk.Separator(f).pack(fill="x", pady=5); ttk.Label(f, text="MLP training", font=B).pack(anchor="w")
            row("Hidden width", "width", 16); row("Learning rate (Adam)", "lr", "0.001"); row("Mini-batch size", "bs", 64)
            row("Max epochs", "epochs", 300); row("Early-stop patience", "patience", 20); row("Weight decay", "wd", "1e-4")
            row("Decision threshold", "thr", 0.5); row("Model seed", "mseed", 0); row("Epochs / live refresh", "refresh", 2)
            fr = ttk.Frame(f); fr.pack(fill="x", pady=1); ttk.Label(fr, text="Delay per refresh (ms)", width=22).pack(side="left")
            self.v["delay"] = tk.IntVar(value=DEFAULTS["delay"]); ttk.Scale(fr, from_=0, to=200, variable=self.v["delay"], length=90).pack(side="left")
            self.v["mlp3"] = tk.BooleanVar(value=True); self.v["ext"] = tk.BooleanVar(value=True)
            ttk.Checkbutton(f, text="Also train MLP 3 (3 hidden layers)", variable=self.v["mlp3"]).pack(anchor="w")
            ttk.Checkbutton(f, text="Also train LR + |r| (extension)", variable=self.v["ext"]).pack(anchor="w")
            bf = ttk.Frame(f); bf.pack(fill="x", pady=6)
            self.btn_run = ttk.Button(bf, text="Run all models", command=self.on_run); self.btn_run.pack(side="left", expand=True, fill="x")
            self.btn_stop = ttk.Button(bf, text="Stop", command=lambda: self.stop_evt.set(), state="disabled"); self.btn_stop.pack(side="left", expand=True, fill="x")
            self.btn_exp = ttk.Button(f, text="Export figures + CSV + report", command=self.on_export, state="disabled"); self.btn_exp.pack(fill="x")
            ttk.Separator(f).pack(fill="x", pady=5)
            self.txt = tk.Text(f, width=52, height=24, font=("Courier", 9), wrap="word"); self.txt.pack(fill="both", expand=True)

        def log(self, s):
            self.txt.delete("1.0", "end"); self.txt.insert("end", s + "\n")

        def build_tabs(self):
            nb = ttk.Notebook(self.root); nb.pack(side="right", fill="both", expand=True); self.nb = nb
            for name, title in (("data", "1  Data"), ("live", "2  Live training"), ("curves", "3  Fig 1 Learning curves"), ("valcmp", "4  Fig 2 Validation"),
                                ("cms", "5  Fig 3 Confusion"), ("testm", "6  Fig 4 Test metrics"), ("slices", "7  Fig 5 Decision regions")):
                fr = ttk.Frame(nb); nb.add(fr, text=title)
                c = FigureCanvasTkAgg(self.views.figs[name], master=fr)
                tb = ttk.Frame(fr); tb.pack(side="bottom", fill="x"); NavigationToolbar2Tk(c, tb).update()
                c.get_tk_widget().pack(side="top", fill="both", expand=True); self.canvases[name] = c
            fr = ttk.Frame(nb); nb.add(fr, text="8  Report")
            self.rep = tk.Text(fr, font=("Courier", 10), wrap="none"); sy = ttk.Scrollbar(fr, command=self.rep.yview); sx = ttk.Scrollbar(fr, orient="horizontal", command=self.rep.xview)
            self.rep.config(yscrollcommand=sy.set, xscrollcommand=sx.set); sy.pack(side="right", fill="y"); sx.pack(side="bottom", fill="x"); self.rep.pack(fill="both", expand=True)

        def redraw(self, *names):
            for n in names: self.canvases[n].draw_idle()

        def params(self):
            v = self.v
            return dict(seed=int(float(v["seed"].get())), flights=int(float(v["flights"].get())), noise=float(v["noise"].get()), width=int(float(v["width"].get())),
                        lr=float(v["lr"].get()), bs=int(float(v["bs"].get())), epochs=int(float(v["epochs"].get())), patience=int(float(v["patience"].get())),
                        wd=float(v["wd"].get()), thr=float(v["thr"].get()), mseed=int(float(v["mseed"].get())), refresh=max(1, int(float(v["refresh"].get()))),
                        delay=int(v["delay"].get()), mlp3=bool(v["mlp3"].get()), ext=bool(v["ext"].get()), grid=DEFAULTS["grid"])

        def on_generate(self):
            try:
                P = self.params()
                if P["flights"] < 10: raise ValueError("use at least 10 flights")
            except Exception as e:
                self.log("Invalid settings: %s" % e); return
            self.flights, self.ids, self.dfs = build_dataset(P["seed"], P["flights"], P["noise"]); self.recs = []; self.res = None
            self.views.draw_data(self.dfs, self.ids); self.redraw("data"); self.btn_exp.config(state="disabled")
            L = ["Generated %d flights (noise x%.1f)" % (P["flights"], P["noise"]), "Flight-level split with disjoint ids:", ""]
            for k in ("train", "val", "test"):
                d = self.dfs[k]; L.append("%-5s %2d flights %6d rows  S/T %d/%d" % (k, len(self.ids[k]), len(d), (d.label == 0).sum(), (d.label == 1).sum()))
            self.log("\n".join(L)); self.nb.select(0)

        def on_run(self):
            if self.dfs is None: self.on_generate()
            if self.dfs is None: return
            try: P = self.params()
            except Exception as e:
                self.log("Invalid settings: %s" % e); return
            self.P = P; self.stop_evt.clear(); self.btn_run.config(state="disabled"); self.btn_stop.config(state="normal"); self.btn_exp.config(state="disabled")
            self.views.reset_live(); self.nb.select(1); self.live_ready = False
            threading.Thread(target=self.worker, args=(P,), daemon=True).start()

        def worker(self, P):
            try:
                def cb(kind, *a):
                    self.q.put((kind,) + a)
                    if kind == "epoch" and P["delay"] > 0: time.sleep(P["delay"] / 1000.0)
                recs, sl, stopped = run_experiment(self.dfs, self.ids, P, cb, self.stop_evt.is_set)
                y = {k: self.dfs[k].label.values.astype(np.float32) for k in self.dfs}
                res = evaluate(recs, y); sel = select_depth(recs)
                self.q.put(("done", recs, sl, res, sel, stopped))
            except Exception as e:
                import traceback; self.q.put(("error", traceback.format_exc()))

        def poll(self):
            try:
                last, others, V = None, [], self.views
                try:
                    while True:
                        m = self.q.get_nowait()
                        if m[0] == "ctx": V.live_ctx(m[1])
                        elif m[0] == "epoch": last = m
                        else: others.append(m)
                except queue.Empty:
                    pass
                if last is not None and V.gx is not None:
                    _, name, H, Z, ep = last; V.live_update(name, H, Z, arch=arch_str(int(name[4]), self.P["width"])); self.redraw("live")
                    self.log("Training %s ...\nepoch %d  train BCE %.4f  val BCE %.4f\ntrain acc %.3f  val acc %.3f" % (name, ep, H["trl"][-1], H["val"][-1], H["tra"][-1], H["vaa"][-1]))
                for m in others:
                    if m[0] == "model":
                        rec = m[1]; vacc = float(np.mean((rec["score"](rec["X"]["val"]) >= rec["thr"]) == (self.dfs["val"].label.values == 1)))
                        if rec["kind"] == "mlp":
                            H = rec["hist"]; V.live_update(rec["name"], H, rec["Z"], final=True, arch=arch_str(rec["hidden"], self.P["width"]))
                            self.log("%s done: best epoch %d, val BCE %.4f, val acc %.3f (%.1fs)" % (rec["name"], H["best_ep"], H["best_val"], vacc, rec["secs"]))
                        else:
                            V.live_baseline(rec["name"], rec["Z"], rec["disp"], vacc, "linear model: 0 hidden layers, 1 trainable layer"); self.log("%s fitted: val acc %.3f (%.1fs)" % (rec["name"], vacc, rec["secs"]))
                        self.redraw("live")
                    elif m[0] == "done": self.on_done(*m[1:])
                    elif m[0] == "error":
                        self.btn_run.config(state="normal"); self.btn_stop.config(state="disabled"); self.log(m[1])
            except Exception:
                import traceback; self.log("GUI error:\n" + traceback.format_exc())
            self.root.after(60, self.poll)

        def on_done(self, recs, sl, res, sel, stopped):
            self.recs, self.sl, self.res, self.sel = recs, sl, res, sel
            self.btn_run.config(state="normal"); self.btn_stop.config(state="disabled")
            if len(recs) < 2: return
            self.views.draw_results(recs, res, sel, sl); self.redraw("curves", "valcmp", "cms", "testm", "slices")
            self.txt_rep = report_text(self.P, self.ids, self.dfs, recs, res, sel)
            self.rep.delete("1.0", "end"); self.rep.insert("end", self.txt_rep)
            self.btn_exp.config(state="normal"); self.log(("STOPPED early - partial results\n\n" if stopped else "All models finished.\n\n") + "Selected MLP depth (val loss): %s\n\nSee the figure tabs and the Report tab." % sel)

        def on_export(self):
            d = filedialog.askdirectory(title="Export folder")
            if not d: return
            for n, f in self.views.figs.items(): f.savefig(os.path.join(d, "mlp_%s.png" % n), dpi=130)
            results_csv(self.recs, self.res, os.path.join(d, "mlp_results.csv"))
            open(os.path.join(d, "mlp_report.txt"), "w").write(self.txt_rep); self.log("Exported to %s" % d)

    root = tk.Tk(); root.app = App(root); root.mainloop()


# ============================================================ headless self-test
def selftest(outdir=None, seeds=1):
    import matplotlib
    matplotlib.use("Agg")
    P = dict(DEFAULTS); flights, ids, dfs = build_dataset(P["seed"], P["flights"], P["noise"])
    t0 = time.time(); recs, sl, _ = run_experiment(dfs, ids, P)
    y = {k: dfs[k].label.values.astype(np.float32) for k in dfs}; res = evaluate(recs, y); sel = select_depth(recs)
    print(report_text(P, ids, dfs, recs, res, sel)); print("\ntotal %.1fs" % (time.time() - t0))
    if outdir:
        os.makedirs(outdir, exist_ok=True); v = Views(); v.draw_data(dfs, ids); v.draw_results(recs, res, sel, sl)
        v.live_ctx(sl); m = [r for r in recs if r["name"] == sel][0]; v.live_update(m["name"], m["hist"], m["Z"], final=True)
        for n, f in v.figs.items(): f.savefig("%s/mlp_%s.png" % (outdir, n), dpi=80)
        results_csv(recs, res, "%s/mlp_results.csv" % outdir); open("%s/mlp_report.txt" % outdir, "w").write(report_text(P, ids, dfs, recs, res, sel))
    if seeds > 1:                                   # robustness: repeat with different model seeds (same data / split)
        print("\nrobustness over %d model seeds (test acc / AUC):" % seeds)
        acc = {r["name"]: [] for r in recs}
        for s in range(seeds):
            Q = dict(P, mseed=100 * (s + 1)); rr, _, _ = run_experiment(dfs, ids, Q); rs_ = evaluate(rr, y)
            for r in rr: acc[r["name"]].append((rs_[r["name"]]["test"]["acc"], rs_[r["name"]]["test"]["auc"]))
        for k, v in acc.items(): a = np.array(v); print("%-18s acc %.4f +/- %.4f   AUC %.4f +/- %.4f" % (k, a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 1].std()))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest"); a = sys.argv[i + 1] if len(sys.argv) > i + 1 and not sys.argv[i + 1].startswith("--") else None
        selftest(a, seeds=5 if "--seeds" in sys.argv else 1)
    else:
        run_gui()
