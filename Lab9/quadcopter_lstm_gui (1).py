"""
Option-1: Temporal maneuver recognition of a quadcopter with an LSTM  (sequence-to-one, 5 classes)

Reads the SUPPLIED files (no regenerated data, no re-split):
    quadcopter_option1_sequences.csv      1,800 labelled windows  (20 x 12 each), fixed flight-level split 28 / 6 / 6
    quadcopter_option1_raw_flights.csv    optional, only used to draw flight trajectories

Models (all plain numpy, hand-written back-propagation, no PyTorch / scikit-learn needed):
    1. Current-state MLP        X[:, -1, :]  (12) -> 32 ReLU -> 5          required baseline
    2. LSTM                     (20, 12) -> LSTM(hidden 32, 1 layer, zero initial h/c) -> last output -> Linear(32, 5)
    3. Flattened-sequence MLP   (240) -> 32 ReLU -> 5                      optional extension
Training protocol of the manual: Adam lr 1e-3, batch 64, max 30 epochs, early stopping on validation loss (patience 4),
best-validation weights restored, cross-entropy on logits, scaler fitted on TRAINING time steps only, test used once at the end.

GUI tabs
  1 Data              mean |r| profiles, final-r distributions, raw flight trajectory
  2 Live training     validation confusion matrix updating every epoch + loss / accuracy curves (drawn large)
  3 Fig 1 History     LSTM train / validation loss with best epoch marked (+ both MLPs)
  4 Fig 2 Confusion   test confusion matrices (counts and row-normalised) - LSTM first
  5 Fig 3 Comparison  accuracy and macro-F1 of the models, per-class F1
  6 Fig 4 Examples    roll and yaw rate r across the 20 observations, one example per class
  7 Fig 5 Timeline    true vs predicted maneuver per window for every test flight (chronological)
  8 LSTM memory       hidden state h_t and cell state c_t while the LSTM reads one sequence per class
  9 Study             (whiteboard) test accuracy / macro-F1 vs number of layers (MLP, flattened MLP, CNN) and vs hidden-state size (RNN, LSTM)
 10 Family comparison best configuration of MLP / CNN / RNN / LSTM / flattened MLP, chosen on validation loss only
 11 Report            shapes, class counts, all metrics, reflection answers, architecture-study tables

Run:       python quadcopter_lstm_gui.py [--seq path/to/sequences.csv] [--raw path/to/raw_flights.csv]
Headless:  python quadcopter_lstm_gui.py --selftest [outdir]        (gradient check + full run + PNGs)
Requires:  Python 3.9+, numpy, pandas, matplotlib, tkinter
"""
import sys, os, threading, queue, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FEATURES = ["x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "p", "q", "r"]
CLASSES = ["STRAIGHT", "TURN_ENTRY", "STEADY_TURN", "TURN_EXIT", "S_TURN"]
SPLITS = ("train", "validation", "test")
T, F, K = 20, 12, 5
CCOL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]          # class colours (as in the manual's figure 1)
MCOL = {"Current-state MLP": "#8c564b", "LSTM (32 units)": "#1f77b4", "Flattened-seq. MLP": "#2ca02c"}
FS = [1.0]                                                              # global font scale (set from display scaling)
_f = lambda v: v * FS[0]


def apply_scale(ratio):
    """On a 125-200 % Windows display every point-size font gets bigger relative to the plot area; shrink all fonts to match."""
    import matplotlib
    FS[0] = max(0.5, 0.85 / ratio) if ratio > 1.05 else 1.0
    matplotlib.rcParams.update({"font.size": 10 * FS[0]})


# ============================================================ data
def find_file(name, extra=None):
    for d in ([extra] if extra else []) + [os.path.dirname(os.path.abspath(__file__)), os.getcwd(), "/mnt/user-data/uploads"]:
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return ""


def load_data(seq_path, raw_path=""):
    df = pd.read_csv(seq_path)
    cols = [f"t{k:02d}_{f}" for k in range(T) for f in FEATURES]            # t00_x ... t19_r  (oldest -> newest)
    miss = [c for c in cols + ["flight_id", "split", "window_order", "end_time_s", "label", "class_id"] if c not in df.columns]
    if miss:
        raise ValueError("sequence CSV lacks columns, e.g. %s" % miss[:4])
    D = {}
    for sp in SPLITS:
        d = df[df.split == sp]
        D[sp] = dict(X=d[cols].to_numpy(dtype="float32").reshape(-1, T, F), y=d.class_id.to_numpy(dtype="int64"),
                     meta=d[["sample_id", "flight_id", "window_order", "start_time_s", "end_time_s", "label", "class_id"]].reset_index(drop=True))
    mu = D["train"]["X"].reshape(-1, F).mean(0); sd = D["train"]["X"].reshape(-1, F).std(0); sd[sd == 0] = 1.0   # TRAINING time steps only
    for sp in SPLITS:
        D[sp]["Xs"] = ((D[sp]["X"] - mu) / sd).astype("float32")
    raw = pd.read_csv(raw_path) if raw_path and os.path.exists(raw_path) else None
    fl = {sp: set(D[sp]["meta"].flight_id) for sp in SPLITS}
    return dict(D=D, mu=mu, sd=sd, raw=raw, flights=fl, seq_path=seq_path, raw_path=raw_path if raw is not None else "")


# ============================================================ models (numpy, flat parameter vector, hand-written backprop)
def alloc(spec, dtype):
    n = sum(int(np.prod(s)) for _, s in spec)
    th, g = np.zeros(n, dtype), np.zeros(n, dtype); P, G = {}, {}; o = 0
    for name, s in spec:
        k = int(np.prod(s)); P[name] = th[o:o + k].reshape(s); G[name] = g[o:o + k].reshape(s); o += k
    return th, g, P, G


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ce(logits, y):
    z = logits.astype(np.float64); m = z.max(1, keepdims=True)
    return float(np.mean(m[:, 0] + np.log(np.exp(z - m).sum(1)) - z[np.arange(len(y)), y]))


sig = lambda z: 1.0 / (1.0 + np.exp(-z))


class MLPc:
    """mode 'last' : newest observation only  (N, 12)      ->  hidden ReLU -> 5 logits   (required baseline)
       mode 'flat' : whole window flattened   (N, 240)     ->  hidden ReLU -> 5 logits   (optional extension)"""

    def __init__(self, mode="last", hidden=32, seed=0, dtype=np.float32):
        self.mode = mode; self.n_in = F if mode == "last" else T * F; self.H = hidden; self.dtype = dtype
        self.th, self.g, self.P, self.G = alloc([("W1", (self.n_in, hidden)), ("b1", (hidden,)), ("W2", (hidden, K)), ("b2", (K,))], dtype)
        rng = np.random.default_rng(seed)
        for nm, fan in (("W1", self.n_in), ("b1", self.n_in), ("W2", hidden), ("b2", hidden)):          # PyTorch Linear default
            self.P[nm][...] = rng.uniform(-1 / np.sqrt(fan), 1 / np.sqrt(fan), self.P[nm].shape)

    def prep(self, X):
        return (X[:, -1, :] if self.mode == "last" else X.reshape(len(X), -1)).astype(self.dtype, copy=False)

    def logits(self, X):
        A = self.prep(X); return np.maximum(A @ self.P["W1"] + self.P["b1"], 0) @ self.P["W2"] + self.P["b2"]

    def loss_grad(self, X, y):
        A = self.prep(X); z1 = A @ self.P["W1"] + self.P["b1"]; h = np.maximum(z1, 0); lo = h @ self.P["W2"] + self.P["b2"]
        p = softmax(lo); d = p.copy(); d[np.arange(len(y)), y] -= 1; d /= len(y)
        self.G["W2"][...] = h.T @ d; self.G["b2"][...] = d.sum(0)
        dh = (d @ self.P["W2"].T) * (z1 > 0); self.G["W1"][...] = A.T @ dh; self.G["b1"][...] = dh.sum(0)
        return ce(lo, y)


class LSTMc:
    """One LSTM layer (input 12, hidden 32, zero initial h and c for every sequence, gate order i,f,g,o as in PyTorch)
    followed by Linear(32, 5) on the LAST time-step output.  Back-propagation through time is written out explicitly."""

    def __init__(self, hidden=32, seed=0, dtype=np.float32):
        H = hidden; self.H = H; self.dtype = dtype
        self.th, self.g, self.P, self.G = alloc([("Wx", (F, 4 * H)), ("Wh", (H, 4 * H)), ("bih", (4 * H,)), ("bhh", (4 * H,)),
                                                 ("Wc", (H, K)), ("bc", (K,))], dtype)
        rng = np.random.default_rng(seed); k = 1 / np.sqrt(H)
        for nm in self.P:
            self.P[nm][...] = rng.uniform(-k, k, self.P[nm].shape)

    def forward(self, X, keep=False, trace=False):
        B, H = len(X), self.H; X = X.astype(self.dtype, copy=False)
        XW = (X.reshape(B * T, F) @ self.P["Wx"]).reshape(B, T, 4 * H) + (self.P["bih"] + self.P["bhh"]); Wh = self.P["Wh"]
        h = np.zeros((B, H), self.dtype); c = np.zeros((B, H), self.dtype); cache, hs, cs = [], [], []
        for t in range(T):
            z = XW[:, t] + h @ Wh
            i, f, g, o = sig(z[:, :H]), sig(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), sig(z[:, 3 * H:])
            c_new = f * c + i * g; tc = np.tanh(c_new)
            if keep: cache.append((h, c, i, f, g, o, tc))
            h, c = o * tc, c_new
            if trace: hs.append(h); cs.append(c)
        lo = h @ self.P["Wc"] + self.P["bc"]
        return (lo, cache, h) if keep else ((lo, np.stack(hs, 1), np.stack(cs, 1)) if trace else lo)

    def logits(self, X):
        return self.forward(X)

    def trace(self, X):
        return self.forward(X, trace=True)

    def loss_grad(self, X, y):
        B, H = len(X), self.H; X = X.astype(self.dtype, copy=False)
        lo, cache, hT = self.forward(X, keep=True); p = softmax(lo); d = p.copy(); d[np.arange(B), y] -= 1; d /= B
        self.G["Wc"][...] = hT.T @ d; self.G["bc"][...] = d.sum(0)
        dh = d @ self.P["Wc"].T; dc = np.zeros_like(dh); dZ = np.empty((B, T, 4 * H), self.dtype); dWh = np.zeros_like(self.P["Wh"]); Wh = self.P["Wh"]
        for t in range(T - 1, -1, -1):
            h_prev, c_prev, i, f, g, o, tc = cache[t]
            do = dh * tc; dc = dc + dh * o * (1 - tc * tc)
            dz = np.concatenate([dc * g * i * (1 - i), dc * c_prev * f * (1 - f), dc * i * (1 - g * g), do * o * (1 - o)], 1)
            dZ[:, t] = dz; dWh += h_prev.T @ dz; dh = dz @ Wh.T; dc = dc * f
        self.G["Wx"][...] = X.reshape(B * T, F).T @ dZ.reshape(B * T, 4 * H); self.G["Wh"][...] = dWh
        db = dZ.sum((0, 1)); self.G["bih"][...] = db; self.G["bhh"][...] = db
        return ce(lo, y)


class RNNc:
    """Plain (Elman) RNN, h_t = tanh(W_x x_t + W_h h_{t-1} + b); last h -> Linear(H, 5).  Hidden state only, no cell state / gates."""

    def __init__(self, hidden=32, seed=0, dtype=np.float32):
        H = hidden; self.H = H; self.dtype = dtype
        self.th, self.g, self.P, self.G = alloc([("Wx", (F, H)), ("Wh", (H, H)), ("b", (H,)), ("Wc", (H, K)), ("bc", (K,))], dtype)
        rng = np.random.default_rng(seed); k = 1 / np.sqrt(H)
        for nm in self.P: self.P[nm][...] = rng.uniform(-k, k, self.P[nm].shape)

    def forward(self, X, keep=False):
        B, H = len(X), self.H; X = X.astype(self.dtype, copy=False); Wh = self.P["Wh"]
        XW = (X.reshape(B * T, F) @ self.P["Wx"]).reshape(B, T, H) + self.P["b"]; h = np.zeros((B, H), self.dtype); hs = [h]
        for t in range(T):
            h = np.tanh(XW[:, t] + h @ Wh); hs.append(h)
        lo = h @ self.P["Wc"] + self.P["bc"]
        return (lo, hs) if keep else lo

    def logits(self, X):
        return self.forward(X)

    def loss_grad(self, X, y):
        B, H = len(X), self.H; X = X.astype(self.dtype, copy=False); lo, hs = self.forward(X, True)
        d = softmax(lo); d[np.arange(B), y] -= 1; d /= B; self.G["Wc"][...] = hs[-1].T @ d; self.G["bc"][...] = d.sum(0)
        dh = d @ self.P["Wc"].T; dZ = np.empty((B, T, H), self.dtype); dWh = np.zeros_like(self.P["Wh"]); Wh = self.P["Wh"]
        for t in range(T - 1, -1, -1):
            dz = dh * (1 - hs[t + 1] ** 2); dZ[:, t] = dz; dWh += hs[t].T @ dz; dh = dz @ Wh.T
        self.G["Wx"][...] = X.reshape(B * T, F).T @ dZ.reshape(B * T, H); self.G["Wh"][...] = dWh; self.G["b"][...] = dZ.sum((0, 1))
        return ce(lo, y)


class CNN1D:
    """1-D convolution over the 20 time steps (12 input channels), kernel 3, ReLU; n_conv stacked layers; flatten -> Linear(., 5).
    Each filter looks at 3 neighbouring datums, so it captures LOCAL correlations between them (slopes, curvature)."""

    def __init__(self, n_conv=1, filters=16, k=3, seed=0, dtype=np.float32):
        self.n, self.fl, self.k, self.dtype = n_conv, filters, k, dtype; spec = []; cin = F
        for i in range(n_conv): spec += [("Wc%d" % i, (cin * k, filters)), ("bc%d" % i, (filters,))]; cin = filters
        self.Lo = T - n_conv * (k - 1); spec += [("Wo", (self.Lo * filters, K)), ("bo", (K,))]
        self.th, self.g, self.P, self.G = alloc(spec, dtype); rng = np.random.default_rng(seed); cin = F
        for i in range(n_conv):
            b = 1 / np.sqrt(cin * k)
            for nm in ("Wc%d" % i, "bc%d" % i): self.P[nm][...] = rng.uniform(-b, b, self.P[nm].shape)
            cin = filters
        b = 1 / np.sqrt(self.Lo * filters)
        for nm in ("Wo", "bo"): self.P[nm][...] = rng.uniform(-b, b, self.P[nm].shape)

    def forward(self, X, keep=False):
        a = X.astype(self.dtype, copy=False); cache = []
        for i in range(self.n):
            cols = np.lib.stride_tricks.sliding_window_view(a, self.k, axis=1); B, Lo, C, _ = cols.shape; cols = cols.reshape(B, Lo, C * self.k)
            z = cols @ self.P["Wc%d" % i] + self.P["bc%d" % i]; cache.append((a, cols, z)); a = np.maximum(z, 0)
        flat = a.reshape(len(a), -1); lo = flat @ self.P["Wo"] + self.P["bo"]
        return (lo, cache, flat) if keep else lo

    def logits(self, X):
        return self.forward(X)

    def loss_grad(self, X, y):
        lo, cache, flat = self.forward(X, True); B = len(y); d = softmax(lo); d[np.arange(B), y] -= 1; d /= B
        self.G["Wo"][...] = flat.T @ d; self.G["bo"][...] = d.sum(0); da = (d @ self.P["Wo"].T).reshape(B, self.Lo, self.fl)
        for i in range(self.n - 1, -1, -1):
            a, cols, z = cache[i]; dz = da * (z > 0); Lo, C = dz.shape[1], a.shape[2]; dz2 = dz.reshape(-1, self.fl)
            self.G["Wc%d" % i][...] = cols.reshape(-1, C * self.k).T @ dz2; self.G["bc%d" % i][...] = dz2.sum(0)
            if i > 0:
                dc = (dz2 @ self.P["Wc%d" % i].T).reshape(B, Lo, C, self.k); dA = np.zeros_like(a)
                for j in range(self.k): dA[:, j:j + Lo, :] += dc[..., j]
                da = dA
        return ce(lo, y)


class DeepMLP:
    """MLP with n_hidden ReLU layers of `width` units (0 = plain linear softmax).  mode 'last': newest datum (12); 'flat': all 20 datums side by side (240)."""

    def __init__(self, mode="last", n_hidden=1, width=32, seed=0, dtype=np.float32):
        self.mode, self.dtype = mode, dtype; n_in = F if mode == "last" else T * F; sz = [n_in] + [width] * n_hidden + [K]; self.L = len(sz) - 1; spec = []
        for i in range(self.L): spec += [("W%d" % i, (sz[i], sz[i + 1])), ("b%d" % i, (sz[i + 1],))]
        self.th, self.g, self.P, self.G = alloc(spec, dtype); rng = np.random.default_rng(seed)
        for i in range(self.L):
            b = 1 / np.sqrt(sz[i])
            for nm in ("W%d" % i, "b%d" % i): self.P[nm][...] = rng.uniform(-b, b, self.P[nm].shape)

    def fwd(self, X):
        a = (X[:, -1, :] if self.mode == "last" else X.reshape(len(X), -1)).astype(self.dtype, copy=False); hs = [a]
        for i in range(self.L):
            a = a @ self.P["W%d" % i] + self.P["b%d" % i]
            if i < self.L - 1: a = np.maximum(a, 0)
            hs.append(a)
        return hs

    def logits(self, X):
        return self.fwd(X)[-1]

    def loss_grad(self, X, y):
        hs = self.fwd(X); lo = hs[-1]; d = softmax(lo); d[np.arange(len(y)), y] -= 1; d /= len(y)
        for i in range(self.L - 1, -1, -1):
            self.G["W%d" % i][...] = hs[i].T @ d; self.G["b%d" % i][...] = d.sum(0)
            if i > 0: d = (d @ self.P["W%d" % i].T) * (hs[i] > 0)
        return ce(lo, y)


def gradcheck(seed=0, n=5, n_par=60):
    """Analytic gradients versus central finite differences (float64).  Returns the largest relative error per model."""
    rng = np.random.default_rng(seed); X = rng.standard_normal((n, T, F)); y = rng.integers(0, K, n); out = {}
    for name, m in (("LSTM", LSTMc(8, seed, np.float64)), ("MLP last", MLPc("last", 8, seed, np.float64)), ("MLP flat", MLPc("flat", 8, seed, np.float64)),
                    ("RNN", RNNc(8, seed, np.float64)), ("CNN 2 conv", CNN1D(2, 4, 3, seed, np.float64)), ("Deep MLP 3", DeepMLP("flat", 3, 8, seed, np.float64))):
        m.loss_grad(X, y); g = m.g.copy(); worst = 0.0
        for i in rng.choice(len(g), min(n_par, len(g)), replace=False):
            old = m.th[i]; m.th[i] = old + 1e-6; lp = m.loss_grad(X, y); m.th[i] = old - 1e-6; lm = m.loss_grad(X, y); m.th[i] = old
            num = (lp - lm) / 2e-6; worst = max(worst, abs(num - g[i]) / max(1e-8, abs(num) + abs(g[i])))
        out[name] = worst
    return out


# ============================================================ metrics + training
def clf_metrics(y, pred):
    cm = np.zeros((K, K), int); np.add.at(cm, (y, pred), 1); tp = np.diag(cm).astype(float)
    pr = tp / np.maximum(cm.sum(0), 1); rc = tp / np.maximum(cm.sum(1), 1); f1 = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0.0)
    return dict(acc=float(tp.sum() / cm.sum()), cm=cm, prec=pr, rec=rc, f1=f1, mP=float(pr.mean()), mR=float(rc.mean()), mF1=float(f1.mean()))


def evaluate(model, X, y):
    lo = model.logits(X); return ce(lo, y), float((lo.argmax(1) == y).mean()), lo


def train_model(model, X, y, P, seed, cb=None, stop=lambda: False):
    """Adam, mini-batches (shuffled each epoch), validation-loss early stopping, best-validation weights restored."""
    Xtr, ytr, Xva, yva = X["train"], y["train"], X["validation"], y["validation"]; n = len(Xtr); rng = np.random.default_rng(seed)
    mo, ve = np.zeros_like(model.th), np.zeros_like(model.th); t = 0; lr, b1, b2 = P["lr"], 0.9, 0.999
    H = dict(ep=[], trl=[], val=[], tra=[], vaa=[]); best, best_ep, bad, best_th = np.inf, 0, 0, model.th.copy()
    for ep in range(1, P["epochs"] + 1):
        perm = rng.permutation(n)
        for s in range(0, n, P["bs"]):
            idx = perm[s:s + P["bs"]]; model.loss_grad(Xtr[idx], ytr[idx]); t += 1
            mo *= b1; mo += (1 - b1) * model.g; ve *= b2; ve += (1 - b2) * model.g * model.g
            model.th -= lr * (mo / (1 - b1 ** t)) / (np.sqrt(ve / (1 - b2 ** t)) + 1e-8)
        ltr, atr, _ = evaluate(model, Xtr, ytr); lva, ava, lov = evaluate(model, Xva, yva)
        for k, v in zip(("ep", "trl", "val", "tra", "vaa"), (ep, ltr, lva, atr, ava)): H[k].append(v)
        if lva < best - 1e-9: best, best_ep, bad = lva, ep, 0; best_th[:] = model.th
        else: bad += 1
        if cb: cb(ep, {k: np.array(v) for k, v in H.items()}, clf_metrics(yva, lov.argmax(1))["cm"])
        if bad >= P["patience"] or stop(): break
    model.th[:] = best_th
    H = {k: np.array(v) for k, v in H.items()}; H.update(best_ep=best_ep, last_ep=ep, best_val=best); return H


DEFAULTS = dict(seed=42, hidden=32, lr=1e-3, bs=64, epochs=30, patience=4, delay=120, flat=True, sseeds=3)


def run_experiment(data, P, cb=None, stop=lambda: False):
    D = data["D"]; X = {s: D[s]["Xs"] for s in SPLITS}; y = {s: D[s]["y"] for s in SPLITS}; recs = []
    specs = [("Current-state MLP", "mlp-last", lambda s: MLPc("last", P["hidden"], s)), ("LSTM (32 units)", "lstm", lambda s: LSTMc(P["hidden"], s))]
    if P["flat"]: specs.append(("Flattened-seq. MLP", "mlp-flat", lambda s: MLPc("flat", P["hidden"], s)))
    for k, (name, kind, mk) in enumerate(specs):
        if stop(): break
        t0 = time.time(); m = mk(P["seed"] + k)
        H = train_model(m, X, y, P, P["seed"] + 100 + k, (lambda ep, H, cm, name=name: cb("epoch", name, H, cm)) if cb else None, stop)
        lo_v = m.logits(X["validation"]); lo_t = m.logits(X["test"])                      # test touched only after model selection
        rec = dict(name=name, kind=kind, model=m, hist=H, val=clf_metrics(y["validation"], lo_v.argmax(1)), test=clf_metrics(y["test"], lo_t.argmax(1)),
                   pred=lo_t.argmax(1), prob=softmax(lo_t.astype(np.float64)), nparams=int(m.th.size), secs=time.time() - t0)
        recs.append(rec)
        if cb: cb("model", rec)
    return recs


# ============================================================ architecture study (whiteboard)
FAM_ORDER = ["MLP (current datum)", "CNN", "RNN", "LSTM", "Flattened MLP"]
FCOL = {"MLP (current datum)": "#8c564b", "CNN": "#ff7f0e", "RNN": "#9467bd", "LSTM": "#1f77b4", "Flattened MLP": "#2ca02c"}
CAPT = {"MLP (current datum)": "sees only the newest datum: no temporal or spatial correlation", "CNN": "local correlations between neighbouring datums (sliding filters)",
        "RNN": "temporal correlation through a hidden state carried along the sequence", "LSTM": "temporal correlation through gated hidden + cell state (internal memory)",
        "Flattened MLP": "all 20 datums side by side in one 240-vector, fully connected"}
SHORT = {"MLP (current datum)": "MLP\ncurrent datum only", "CNN": "CNN\nlocal correlations", "RNN": "RNN\nhidden state", "LSTM": "LSTM\ngated memory", "Flattened MLP": "Flattened MLP\nall 20 datums at once"}
UNIT = {"MLP (current datum)": "hidden layers", "Flattened MLP": "hidden layers", "CNN": "conv layers", "RNN": "hidden units", "LSTM": "hidden units"}
PTITLE = {"MLP (current datum)": "MLP, current datum only", "Flattened MLP": "Flattened MLP, all 20 datums", "CNN": "CNN, local correlations"}
STUDY = [("MLP (current datum)", [0, 1, 2, 3, 4], lambda n, s: DeepMLP("last", n, 32, s)), ("Flattened MLP", [0, 1, 2, 3, 4], lambda n, s: DeepMLP("flat", n, 32, s)),
         ("CNN", [1, 2, 3], lambda n, s: CNN1D(n, 16, 3, s)), ("RNN", [4, 8, 16, 32, 64, 128], lambda n, s: RNNc(n, s)), ("LSTM", [4, 8, 16, 32, 64, 128], lambda n, s: LSTMc(n, s))]


def run_study(data, P, cb=None, stop=lambda: False):
    """Every configuration is trained with the SAME protocol (Adam, batch 64, <= 30 epochs, patience 4) for several seeds; test is only read after training."""
    D = data["D"]; X = {s: D[s]["Xs"] for s in SPLITS}; y = {s: D[s]["y"] for s in SPLITS}; rows = []; total = sum(len(v) for _, v, _ in STUDY) * P["sseeds"]; done = 0
    for fam, vals, mk in STUDY:
        for v in vals:
            for sd in range(P["sseeds"]):
                if stop(): return rows
                t0 = time.time(); m = mk(v, P["seed"] + 17 * sd + 3); H = train_model(m, X, y, P, P["seed"] + 500 + sd)
                tm = clf_metrics(y["test"], m.logits(X["test"]).argmax(1)); vm = clf_metrics(y["validation"], m.logits(X["validation"]).argmax(1)); done += 1
                rows.append(dict(family=fam, value=v, seed=sd, params=int(m.th.size), epochs=H["last_ep"], best_ep=H["best_ep"], val_loss=H["best_val"], val_acc=vm["acc"],
                                 test_acc=tm["acc"], test_f1=tm["mF1"], secs=time.time() - t0))
            if cb: cb("study", rows, done, total)
    return rows


def study_table(rows):
    df = pd.DataFrame(rows)
    g = df.groupby(["family", "value"], sort=False).agg(params=("params", "first"), epochs=("epochs", "mean"), val_loss=("val_loss", "mean"), val_acc=("val_acc", "mean"),
                                                       acc=("test_acc", "mean"), acc_sd=("test_acc", "std"), f1=("test_f1", "mean"), f1_sd=("test_f1", "std")).reset_index()
    g[["acc_sd", "f1_sd"]] = g[["acc_sd", "f1_sd"]].fillna(0.0); sel = g.loc[g.groupby("family", sort=False).val_loss.idxmin()]
    return g, sel


def study_text(rows, P):
    g, sel = study_table(rows); n = len(set(r["seed"] for r in rows))
    L = ["=== ARCHITECTURE STUDY (whiteboard: more layers / larger internal memory / CNN / flattened MLP) ===",
         "same data, split and protocol as above (Adam %g, batch %d, <= %d epochs, patience %d); each configuration trained with %d seeds, mean +/- std; '*' = lowest mean validation loss" % (P["lr"], P["bs"], P["epochs"], P["patience"], n), ""]
    for fam in FAM_ORDER:
        d = g[g.family == fam]
        if d.empty: continue
        L += ["%s - %s" % (fam, CAPT[fam]), "  %-14s %9s %7s %9s %8s %16s %16s" % (UNIT[fam], "params", "epochs", "val loss", "val acc", "test accuracy", "test macro-F1")]
        best = d.val_loss.idxmin()
        for i, r in d.iterrows():
            L.append("%s %-14s %9d %7.1f %9.4f %8.3f %9.3f +/- %.3f %9.3f +/- %.3f" % ("*" if i == best else " ", int(r.value), r.params, r.epochs, r.val_loss, r.val_acc, r.acc, r.acc_sd, r.f1, r.f1_sd))
        a = d.acc.values; L.append("  -> accuracy from %.3f (%d) to %.3f (%d); best test accuracy %.3f at %d; %s" % (a[0], d.value.values[0], a[-1], d.value.values[-1], a.max(), d.value.values[int(a.argmax())],
                                                                                "rises at every step" if np.all(np.diff(a) > 0) else "no consistent rise with more %s" % UNIT[fam]))
        L.append("")
    L += ["Selected configuration per family (lowest mean validation loss), test result:", "  %-20s %-18s %16s %16s" % ("family", "chosen", "test accuracy", "test macro-F1")]
    for fam in FAM_ORDER:
        r = sel[sel.family == fam]
        if len(r): r = r.iloc[0]; L.append("  %-20s %-18s %9.3f +/- %.3f %9.3f +/- %.3f" % (fam, "%d %s" % (r.value, UNIT[fam]), r.acc, r.acc_sd, r.f1, r.f1_sd))
    L += ["", "Reading guide: for the current-datum MLP the first hidden layer adds nonlinearity, but more layers cannot recover history it never receives; models that see the 20-step history",
          "separate the turning classes. A larger hidden state / more layers helps only until the pattern is representable, after that results flatten or become noisy (the seed std shows how much is noise)."]
    return "\n".join(L)


# ============================================================ report
def confusions(cm, top=3):
    pairs = [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(K) for j in range(K) if i != j and cm[i, j] > 0]
    return sorted(pairs, reverse=True)[:top]


def report_text(data, P, recs):
    D = data["D"]; L = ["=== DATA (files supplied, fixed flight-level split, nothing regenerated) ===", "sequences: %s" % data["seq_path"],
                        "raw flights: %s" % (data["raw_path"] or "(not loaded)"), ""]
    for sp, nm in (("train", "X_train"), ("validation", "X_val"), ("test", "X_test")):
        L.append("%-8s shape %-16s y shape %-8s flights %2d" % (nm, str(D[sp]["Xs"].shape), str(D[sp]["y"].shape), len(data["flights"][sp])))
    ok = not (data["flights"]["train"] & data["flights"]["validation"] or data["flights"]["train"] & data["flights"]["test"] or data["flights"]["validation"] & data["flights"]["test"])
    L += ["flight ids disjoint across splits: %s" % ("YES" if ok else "NO - OVERLAP!"),
          "scaler: mean/std per feature from all TRAINING time steps (%d x 12), applied unchanged to validation and test" % (len(D["train"]["X"]) * T),
          "metadata (sample_id, flight_id, split, window_order, start/end time, label, class_id) never used as model input", "",
          "Class counts      " + "".join("%13s" % c for c in CLASSES) + "        total"]
    for sp in SPLITS:
        c = np.bincount(D[sp]["y"], minlength=K); L.append("%-17s " % sp + "".join("%13d" % v for v in c) + "%13d" % c.sum())
    L += ["", "=== MODELS AND TRAINING ===",
          "Adam lr %g, batch %d, max %d epochs, early stopping on validation loss (patience %d), best-validation weights restored, cross-entropy on logits, seed %d"
          % (P["lr"], P["bs"], P["epochs"], P["patience"], P["seed"]),
          "LSTM: 1 layer, input 12, hidden %d (h_t and c_t are %d-dim, zero-initialised for every sequence), last output -> Linear(%d, 5); MLPs: 1 hidden layer of %d ReLU units" % ((P["hidden"],) * 4), ""]
    for r in recs:
        h = r["hist"]; L.append("%-20s %6d parameters | best epoch %2d (val loss %.4f) | stopped after %2d epochs | %.1fs" % (r["name"], r["nparams"], h["best_ep"], h["best_val"], h["last_ep"], r["secs"]))
    names = [r["name"] for r in recs]; w = 20
    L += ["", "=== TEST RESULTS (evaluated once on the 6 held-out test flights) ===", "%-24s" % "" + "".join("%*s" % (w, n) for n in names)]
    row = lambda lab, f: L.append("%-24s" % lab + "".join("%*s" % (w, f(r)) for r in recs))
    row("validation accuracy", lambda r: "%.4f" % r["val"]["acc"]); row("test accuracy", lambda r: "%.4f" % r["test"]["acc"])
    row("macro precision", lambda r: "%.4f" % r["test"]["mP"]); row("macro recall", lambda r: "%.4f" % r["test"]["mR"]); row("macro F1", lambda r: "%.4f" % r["test"]["mF1"])
    L += ["", "per-class precision / recall / F1 (test)"]
    for k, c in enumerate(CLASSES):
        row(c, lambda r, k=k: "%.2f/%.2f/%.2f" % (r["test"]["prec"][k], r["test"]["rec"][k], r["test"]["f1"][k]))
    for r in recs:
        L += ["", "confusion matrix, test, %s  (rows = true, columns = predicted; order %s)" % (r["name"], ", ".join(CLASSES))]
        for k in range(K): L.append("%-13s" % CLASSES[k] + "".join("%6d" % v for v in r["test"]["cm"][k]))
    by = {r["kind"]: r for r in recs}; cur, lst, flt = by.get("mlp-last"), by.get("lstm"), by.get("mlp-flat")
    L += ["", "=== REFLECTION ANSWERS ===",
          "(1) An LSTM reads one observation per time step, so its input is (20, 12): 20 chronological observations of 12 features. The class is defined by how the yaw rate and bank angle",
          "    evolve over the window (rise, level, fall, reverse sign); a single (12,) snapshot cannot show that evolution.",
          "(2) h_t is the 32-number short-term output and c_t the 32-number long-term cell memory, both re-written at every step from the new observation and the previous h, c.",
          "    They are learned internal summaries - neither the maneuver label nor the physical state. Only the final h_20 goes to Linear(32,5), which turns it into 5 logits."]
    if cur: L += ["(3) Current-state MLP: test accuracy %.1f%%. Largest confusions: %s." % (100 * cur["test"]["acc"], "; ".join("%s->%s (%d)" % (b, c, a) for a, b, c in confusions(cur["test"]["cm"]))),
                  "    The four turning classes share almost the same final yaw rate and roll, so the last snapshot cannot say whether the turn is building, steady, fading or reversing."]
    if lst: L += ["(4) LSTM: test accuracy %.1f%%. Largest confusions: %s." % (100 * lst["test"]["acc"], "; ".join("%s->%s (%d)" % (b, c, a) for a, b, c in confusions(lst["test"]["cm"]))
                                                                            if (lst["test"]["cm"].sum() - np.trace(lst["test"]["cm"])) else "none")]
    L.append("(5) No. A feedforward network that receives the whole 240-value window can match or beat an LSTM on a short fixed window; recurrence helps mainly with longer / variable-length")
    if flt and lst: L.append("    histories. Here the flattened-sequence MLP reached %.1f%% against %.1f%% for the LSTM (one seeded run)." % (100 * flt["test"]["acc"], 100 * lst["test"]["acc"]))
    L += ["", "Note: synthetic data; results come from one seeded run and do not show that an LSTM beats every feedforward network."]
    return "\n".join(L)


def results_csv(recs, path):
    rows = []
    for r in recs:
        for sp in ("val", "test"):
            m = r[sp]; rows.append(dict(model=r["name"], split=sp, accuracy=m["acc"], macro_precision=m["mP"], macro_recall=m["mR"], macro_f1=m["mF1"],
                                        **{"f1_" + c: m["f1"][k] for k, c in enumerate(CLASSES)}, **{"prec_" + c: m["prec"][k] for k, c in enumerate(CLASSES)},
                                        **{"rec_" + c: m["rec"][k] for k, c in enumerate(CLASSES)}))
    pd.DataFrame(rows).to_csv(path, index=False)


# ============================================================ drawing (matplotlib only, no Tk)
class Views:
    FIGS = ["data", "live", "hist", "cm", "cmp", "ex", "tl", "mem", "study", "fam"]

    def __init__(self):
        from matplotlib.figure import Figure
        self.figs = {n: Figure(figsize=(12, 7.5), dpi=100) for n in self.FIGS}; self.reset_live()

    @staticmethod
    def cm_axes(a, cm, title, norm=False, small=False):
        v = cm / np.maximum(cm.sum(1, keepdims=True), 1) if norm else cm
        a.imshow(v, cmap="Blues", vmin=0, vmax=1 if norm else max(cm.max(), 1))
        for i in range(K):
            for j in range(K):
                a.text(j, i, ("%.2f" % v[i, j]) if norm else str(v[i, j]), ha="center", va="center", fontsize=_f(9 if small else 12), fontweight="bold",
                       color="white" if v[i, j] > (0.5 if norm else cm.max() / 2) else "black")
        a.set_xticks(range(K)); a.set_yticks(range(K)); lab = [c.replace("_", " ") for c in CLASSES]
        a.set_xticklabels(lab, fontsize=_f(7.5), rotation=35, ha="right", rotation_mode="anchor"); a.set_yticklabels(lab, fontsize=_f(7.5)); a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(title, fontsize=_f(10))

    # ---------------- tab 2: live training
    def reset_live(self):
        f = self.figs["live"]; f.clf(); self.curves = {}
        gs = f.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.34, wspace=0.28, left=0.07, right=0.985, top=0.9, bottom=0.09)
        a = self.a_cm = f.add_subplot(gs[:, 0]); self.im = a.imshow(np.zeros((K, K)), cmap="Blues", vmin=0, vmax=54)
        self.txt = [[a.text(j, i, "", ha="center", va="center", fontsize=_f(22), fontweight="bold") for j in range(K)] for i in range(K)]
        a.set_xticks(range(K)); a.set_yticks(range(K)); lab = [c.replace("_", "\n") for c in CLASSES]
        a.set_xticklabels(lab, fontsize=_f(10)); a.set_yticklabels(lab, fontsize=_f(10)); a.set_xlabel("predicted", fontsize=_f(12)); a.set_ylabel("true", fontsize=_f(12))
        a.set_title("Press 'Run all models'", fontsize=_f(12))
        a = self.a_loss = f.add_subplot(gs[0, 1]); a.set_xlabel("epoch"); a.set_ylabel("cross-entropy"); a.grid(alpha=.3)
        a.set_title("Loss (solid = train, dashed = validation, star = best)", fontsize=_f(10))
        a = self.a_acc = f.add_subplot(gs[1, 1]); a.set_xlabel("epoch"); a.set_ylabel("accuracy"); a.grid(alpha=.3); a.set_ylim(0, 1.02)
        a.set_title("Accuracy (solid = train, dashed = validation)", fontsize=_f(10))

    def live_update(self, name, H, cm, final=False, arch=""):
        ep = H["ep"]; c = MCOL[name]
        if name not in self.curves:
            al, aa = self.a_loss, self.a_acc
            self.curves[name] = (al.plot([], [], color=c, lw=2.4, label=name)[0], al.plot([], [], color=c, lw=2.4, ls="--")[0], al.plot([], [], "*", ms=_f(15), color=c, mec="k")[0],
                                 aa.plot([], [], color=c, lw=2.4, label=name)[0], aa.plot([], [], color=c, lw=2.4, ls="--")[0])
            al.legend(fontsize=_f(8)); aa.legend(fontsize=_f(8), loc="lower right")
        l1, l2, st, l3, l4 = self.curves[name]; l1.set_data(ep, H["trl"]); l2.set_data(ep, H["val"]); l3.set_data(ep, H["tra"]); l4.set_data(ep, H["vaa"])
        b = int(np.argmin(H["val"])); st.set_data([ep[b]], [H["val"][b]]); self.a_loss.relim(); self.a_loss.autoscale_view(); self.a_acc.relim(); self.a_acc.autoscale_view(scalex=True, scaley=False)
        self.im.set_data(cm)
        for i in range(K):
            for j in range(K): self.txt[i][j].set_text(str(cm[i, j])); self.txt[i][j].set_color("white" if cm[i, j] > 27 else "black")
        self.a_cm.set_title("%s%s\nvalidation confusion matrix | epoch %d | val loss %.3f | val acc %.3f%s" % (name, arch, ep[-1], H["val"][-1], H["vaa"][-1], "  | FINAL (best epoch restored)" if final else ""), fontsize=_f(11))

    # ---------------- tab 1: data
    def draw_data(self, data):
        f = self.figs["data"]; f.clf(); D = data["D"]; X, y = D["train"]["X"], D["train"]["y"]; tt = np.arange(T) * 0.1
        gs = f.add_gridspec(2, 2, hspace=0.42, wspace=0.24, left=0.07, right=0.985, top=0.89, bottom=0.08)
        f.suptitle("Data: %d sequences = %d flights x 45 windows, 20 steps at 10 Hz; flight-level split %d / %d / %d flights"
                   % (sum(len(D[s]["y"]) for s in SPLITS), sum(len(data["flights"][s]) for s in SPLITS), *[len(data["flights"][s]) for s in SPLITS]), fontsize=_f(11))
        a = f.add_subplot(gs[0, 0]); ir = FEATURES.index("r")
        for k in range(K):
            v = np.abs(X[y == k][:, :, ir]); m, s = v.mean(0), v.std(0); a.plot(tt, m, color=CCOL[k], lw=2.4, label=CLASSES[k]); a.fill_between(tt, m - s, m + s, color=CCOL[k], alpha=.13)
        a.set_xlabel("time within sequence (s)"); a.set_ylabel("mean |yaw rate r| (rad/s)"); a.grid(alpha=.3); a.set_title("Temporal signatures (train sequences)", fontsize=_f(10))
        a.legend(fontsize=_f(7), ncol=2, loc="upper right")
        a = f.add_subplot(gs[0, 1]); a.boxplot([X[y == k][:, -1, ir] for k in range(1, K)]); a.set_xticks(range(1, K)); a.set_xticklabels([c.replace("_", "\n") for c in CLASSES[1:]])
        a.set_ylabel("final yaw rate r (rad/s)"); a.grid(alpha=.3); a.set_title("Final r overlaps across the 4 turning classes", fontsize=_f(10))
        raw = data["raw"]
        if raw is not None:
            fl = raw[raw.flight_id == sorted(data["flights"]["train"])[0]]; a = f.add_subplot(gs[1, 0]); a2 = f.add_subplot(gs[1, 1]); lab = fl.label.values
            s = 0
            for k in range(1, len(fl) + 1):
                if k == len(fl) or lab[k] != lab[s]:
                    seg = fl.iloc[max(s - 1, 0):k]; c = CCOL[CLASSES.index(lab[s])] if lab[s] in CLASSES else "#999999"
                    a.plot(seg.x, seg.y, color=c, lw=2); a2.plot(seg.time_s, seg.r, color=c, lw=1.4); s = k
            a.plot(fl.x.iloc[0], fl.y.iloc[0], "k^", ms=_f(9)); a.set_xlabel("x (m)"); a.set_ylabel("y (m)"); a.set_aspect("equal", adjustable="datalim"); a.grid(alpha=.3)
            a.set_title("Raw flight %s, x-y path (colour = maneuver, grey = transition)" % fl.flight_id.iloc[0], fontsize=_f(10))
            a2.set_xlabel("time (s)"); a2.set_ylabel("yaw rate r (rad/s)"); a2.grid(alpha=.3); a2.set_title("Same flight: yaw rate over time", fontsize=_f(10))
        else:
            a = f.add_subplot(gs[1, :]); a.text(0.5, 0.5, "raw flights file not loaded (optional)", ha="center", va="center"); a.set_axis_off()

    # ---------------- tab 3: Fig 1 training history
    def draw_hist(self, recs):
        f = self.figs["hist"]; f.clf(); by = {r["kind"]: r for r in recs}
        gs = f.add_gridspec(2, 2, width_ratios=[1.5, 1], hspace=0.5, wspace=0.22, left=0.07, right=0.985, top=0.86, bottom=0.09)
        f.suptitle("Fig 1 - Training history (cross-entropy); star / dashed line = best validation epoch (weights restored)", fontsize=_f(12))
        for kind, sl in (("lstm", gs[:, 0]), ("mlp-last", gs[0, 1]), ("mlp-flat", gs[1, 1])):
            if kind not in by: continue
            r = by[kind]; H = r["hist"]; a = f.add_subplot(sl); b = H["best_ep"]
            a.plot(H["ep"], H["trl"], color="C0", lw=2.6, label="train"); a.plot(H["ep"], H["val"], color="C1", lw=2.6, label="validation")
            a.axvline(b, color="k", ls="--", lw=1.3); a.plot([b], [H["best_val"]], "*", ms=_f(20), color="k", zorder=5, label="best epoch %d" % b)
            a.set_xlabel("epoch"); a.set_ylabel("cross-entropy"); a.grid(alpha=.3); a.legend(fontsize=_f(9))
            a.set_title("%s%s\nbest val loss %.4f, stopped after epoch %d" % (r["name"], "  (required figure)" if kind == "lstm" else "", H["best_val"], H["last_ep"]), fontsize=_f(10))

    # ---------------- tab 4: Fig 2 confusion matrices
    def draw_cm(self, recs):
        f = self.figs["cm"]; f.clf(); order = sorted(recs, key=lambda r: r["kind"] != "lstm"); n = len(order)
        gs = f.add_gridspec(2, n, hspace=0.75, wspace=0.55, left=0.08, right=0.97, top=0.82, bottom=0.12)
        f.suptitle("Fig 2 - Test confusion matrices (rows = true, columns = predicted); top: raw counts, bottom: row-normalised", fontsize=_f(12))
        for k, r in enumerate(order):
            cm = r["test"]["cm"]; t = "%s\nacc %.3f  macro-F1 %.3f" % (r["name"] + (" (required)" if r["kind"] == "lstm" else ""), r["test"]["acc"], r["test"]["mF1"])
            self.cm_axes(f.add_subplot(gs[0, k]), cm, t); self.cm_axes(f.add_subplot(gs[1, k]), cm, "row-normalised (recall per class)", norm=True)

    # ---------------- tab 5: Fig 3 model comparison
    def draw_cmp(self, recs):
        f = self.figs["cmp"]; f.clf(); n = len(recs)
        gs = f.add_gridspec(1, 2, width_ratios=[1, 1.7], wspace=0.16, left=0.07, right=0.985, top=0.88, bottom=0.2)
        f.suptitle("Fig 3 - Model comparison on the held-out test flights", fontsize=_f(12)); wd = 0.8 / n
        a = f.add_subplot(gs[0, 0]); xs = np.arange(2)
        for i, r in enumerate(recs):
            v = [r["test"]["acc"], r["test"]["mF1"]]; bars = a.bar(xs + (i - (n - 1) / 2) * wd, v, wd, color=MCOL[r["name"]], label=r["name"])
            for b_, vv in zip(bars, v): a.text(b_.get_x() + b_.get_width() / 2, vv + 0.01, "%.3f" % vv, ha="center", fontsize=_f(9))
        a.set_xticks(xs); a.set_xticklabels(["test accuracy", "test macro-F1"]); a.set_ylim(0, 1.12); a.grid(alpha=.3, axis="y"); a.set_title("Accuracy and macro-F1", fontsize=_f(10))
        a = f.add_subplot(gs[0, 1]); xs = np.arange(K); wd = 0.8 / n
        for i, r in enumerate(recs): a.bar(xs + (i - (n - 1) / 2) * wd, r["test"]["f1"], wd, color=MCOL[r["name"]])
        a.set_xticks(xs); a.set_xticklabels([c.replace("_", "\n") for c in CLASSES]); a.set_ylim(0, 1.1); a.grid(alpha=.3, axis="y"); a.set_ylabel("F1"); a.set_title("Per-class F1", fontsize=_f(10))
        h, l = f.axes[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=3, fontsize=_f(10), frameon=False)

    # ---------------- tab 6: Fig 4 temporal examples
    def examples(self, data):
        D = data["D"]["test"]; return [int(np.flatnonzero(D["y"] == k)[0]) for k in range(K)]

    def draw_ex(self, data, recs):
        f = self.figs["ex"]; f.clf(); D = data["D"]["test"]; idx = self.examples(data); tt = np.arange(T) * 0.1; by = {r["kind"]: r for r in recs}
        gs = f.add_gridspec(2, K, hspace=0.32, wspace=0.32, left=0.07, right=0.985, top=0.78, bottom=0.14)
        f.suptitle("Fig 4 - Temporal examples (one test sequence per class): roll and yaw rate r over the 20 observations\n"
                   "oldest -> newest (left to right);  LSTM prediction shown above each column", fontsize=_f(11))
        ir, iy = FEATURES.index("roll"), FEATURES.index("r"); lim = [np.abs(D["X"][:, :, i]).max() * 1.1 for i in (ir, iy)]
        for k, i in enumerate(idx):
            p = CLASSES[by["lstm"]["pred"][i]] if "lstm" in by else ""
            for row, (j, nm, lm) in enumerate(((ir, "roll (rad)", lim[0]), (iy, "yaw rate r (rad/s)", lim[1]))):
                a = f.add_subplot(gs[row, k]); a.plot(tt, D["X"][i, :, j], "o-", color=CCOL[k], lw=2.4, ms=_f(4)); a.axhline(0, color="k", lw=.6); a.set_ylim(-lm, lm); a.grid(alpha=.3)
                a.annotate("", xy=(1.9, -lm * 0.88), xytext=(0.0, -lm * 0.88), arrowprops=dict(arrowstyle="->", color="0.4", lw=1.2))
                if row == 0: a.set_title("true: %s\nLSTM: %s%s" % (CLASSES[k], p, " (ok)" if p == CLASSES[k] else " (wrong)"), fontsize=_f(9))
                if k == 0: a.set_ylabel(nm)
                if row == 1: a.set_xlabel("time in window (s)")

    # ---------------- tab 7: Fig 5 tracking timeline
    def draw_tl(self, data, recs):
        f = self.figs["tl"]; f.clf(); M = data["D"]["test"]["meta"]; by = {r["kind"]: r for r in recs}
        if "lstm" not in by: return
        pred = by["lstm"]["pred"]; fl = sorted(M.flight_id.unique()); nr = (len(fl) + 1) // 2
        gs = f.add_gridspec(nr, 2, hspace=0.62, wspace=0.14, left=0.1, right=0.985, top=0.86, bottom=0.12)
        f.suptitle("Fig 5 - Tracking timeline on the test flights: true vs LSTM-predicted maneuver per two-second window (chronological)", fontsize=_f(11))
        for k, fid in enumerate(fl):
            a = f.add_subplot(gs[k // 2, k % 2]); m = M[M.flight_id == fid].sort_values("window_order"); ii = m.index.values; t = m.end_time_s.values; yt = m.class_id.values; yp = pred[ii]
            a.step(t, yt, where="mid", color="k", lw=1.2, alpha=.5); a.scatter(t, yt, s=_f(70), facecolors="none", edgecolors="k", linewidths=1.4, zorder=3)
            ok = yt == yp; a.scatter(t[ok], yp[ok], s=_f(22), color="#2ca02c", zorder=4); a.scatter(t[~ok], yp[~ok], s=_f(55), marker="x", color="#d62728", linewidths=2, zorder=5)
            a.set_yticks(range(K)); a.set_yticklabels(CLASSES, fontsize=_f(7)); a.set_ylim(-0.6, K - 0.4); a.grid(alpha=.3); a.set_title("%s: %d / %d windows correct" % (fid, ok.sum(), len(ok)), fontsize=_f(9))
            if k // 2 == nr - 1: a.set_xlabel("window end time (s)")
        from matplotlib.lines import Line2D
        f.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec="k", ms=_f(9), label="true class"), Line2D([], [], marker="o", ls="", color="#2ca02c", ms=_f(6), label="LSTM correct"),
                          Line2D([], [], marker="x", ls="", color="#d62728", ms=_f(8), label="LSTM wrong")], loc="lower center", ncol=3, fontsize=_f(10), frameon=False)

    # ---------------- tab 8: LSTM memory
    def draw_mem(self, data, recs):
        f = self.figs["mem"]; f.clf(); by = {r["kind"]: r for r in recs}
        if "lstm" not in by: return
        m = by["lstm"]["model"]; D = data["D"]["test"]; idx = self.examples(data); _, hs, cs = m.trace(D["Xs"][idx])
        gs = f.add_gridspec(2, K, hspace=0.42, wspace=0.3, left=0.07, right=0.985, top=0.8, bottom=0.1)
        f.suptitle("LSTM internal memory while reading one test sequence per class (columns)\nhidden state h_t (top) and cell state c_t (bottom): %d units x 20 time steps, oldest -> newest" % m.H, fontsize=_f(11))
        for k in range(K):
            for row, (A, nm) in enumerate(((hs, "h_t  (hidden state)"), (cs, "c_t  (cell state)"))):
                a = f.add_subplot(gs[row, k]); v = A[k].T; lm = max(np.abs(v).max(), 1e-6)
                a.imshow(v, aspect="auto", cmap="RdBu_r", vmin=-lm, vmax=lm, origin="lower", extent=(0.5, T + 0.5, 0.5, m.H + 0.5))
                if row == 0: a.set_title(CLASSES[k], fontsize=_f(9), color=CCOL[k])
                if k == 0: a.set_ylabel(nm + "\nunit")
                if row == 1: a.set_xlabel("time step")


def _draw_study(self, rows):
    f = self.figs["study"]; f.clf()
    if not rows: return
    g, sel = study_table(rows)
    gs = f.add_gridspec(2, 2, hspace=0.55, wspace=0.22, left=0.075, right=0.985, top=0.83, bottom=0.14)
    f.suptitle("Architecture study (whiteboard): effect of more layers and of a larger internal memory\ntest accuracy (solid) and macro-F1 (dashed), mean +/- std over seeds; star = chosen by validation loss", fontsize=_f(11))
    panels = [(["MLP (current datum)"], "number of hidden layers (0 = linear)"), (["Flattened MLP"], "number of hidden layers (0 = linear)"),
              (["CNN"], "number of convolution layers (kernel 3, 16 filters)"), (["RNN", "LSTM"], "hidden-state size = internal memory units")]
    for k, (fams, xl) in enumerate(panels):
        a = f.add_subplot(gs[k // 2, k % 2])
        for fam in fams:
            d = g[g.family == fam].reset_index(drop=True)
            if d.empty: continue
            c = FCOL[fam]; xs = np.arange(len(d)); pos = int(np.argmin(d.val_loss.values))
            a.errorbar(xs, d.acc, yerr=d.acc_sd, color=c, lw=2.4, marker="o", ms=_f(5), capsize=4, label=fam); a.plot(xs, d.f1, color=c, lw=1.6, ls="--", marker="s", ms=_f(4))
            a.plot([pos], [d.acc[pos]], "*", ms=_f(18), color=c, mec="k", zorder=5); a.set_xticks(xs); a.set_xticklabels([str(int(v)) for v in d.value])
        a.axhline(0.2, color="gray", ls=":", lw=1); a.set_ylim(0, 1.05); a.grid(alpha=.3); a.set_xlabel(xl, fontsize=_f(9)); a.set_ylabel("test score")
        a.set_title(" vs ".join(fams) + " (recurrent, hidden state)" if len(fams) > 1 else PTITLE[fams[0]], fontsize=_f(9))
        if len(fams) > 1: a.legend(fontsize=_f(9), loc="lower right")


def _draw_family(self, rows):
    f = self.figs["fam"]; f.clf()
    if not rows: return
    g, sel = study_table(rows); order = [fam for fam in FAM_ORDER if fam in set(sel.family)]; xs = np.arange(len(order)); wd = 0.38
    a = f.add_axes([0.07, 0.2, 0.915, 0.63]); f.suptitle("Model families compared (each at the configuration with the lowest validation loss; test result, mean +/- std over seeds)", fontsize=_f(11))
    for i, fam in enumerate(order):
        r = sel[sel.family == fam].iloc[0]; c = FCOL[fam]
        a.bar(i - wd / 2, r.acc, wd, yerr=r.acc_sd, color=c, capsize=4); a.bar(i + wd / 2, r.f1, wd, yerr=r.f1_sd, color=c, alpha=.5, capsize=4)
        a.text(i - wd / 2, r.acc + r.acc_sd + 0.02, "%.3f" % r.acc, ha="center", fontsize=_f(9)); a.text(i + wd / 2, r.f1 + r.f1_sd + 0.02, "%.3f" % r.f1, ha="center", fontsize=_f(9))
        a.text(i, 1.12, "%d %s" % (r.value, UNIT[fam]), ha="center", fontsize=_f(8), color="0.3")
    a.set_xticks(xs); a.set_xticklabels([SHORT[x] for x in order], fontsize=_f(9)); a.set_ylim(0, 1.22); a.grid(alpha=.3, axis="y"); a.set_ylabel("test score")
    from matplotlib.patches import Patch
    f.legend(handles=[Patch(color="0.35", label="test accuracy (solid)"), Patch(color="0.35", alpha=.5, label="test macro-F1 (light)")], loc="lower center", ncol=2, fontsize=_f(10), frameon=False)


Views.draw_study = _draw_study; Views.draw_family = _draw_family


# ============================================================ Tk application
def run_gui(seq_arg="", raw_arg=""):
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
            root.title("Option-1: quadcopter temporal maneuver recognition - LSTM vs MLP")
            root.geometry("%dx%d" % (min(1760, root.winfo_screenwidth() - 40), min(980, root.winfo_screenheight() - 90)))
            self.q = queue.Queue(); self.stop_evt = threading.Event(); self.data = None; self.recs = []; self.P = None; self.study_rows = []; self.study_txt = ""; self.report = ""
            self.views = Views(); self.canvases = {}; self.build_controls(); self.build_tabs()
            self.log("1) Load data (CSV paths above)\n2) Run all models - watch the live tab\n3) Open Fig 1-5, LSTM memory and Report tabs\n4) Export")
            root.after(60, self.poll)
            if self.v["seq"].get(): root.after(200, self.on_load)

        def build_controls(self):
            f = ttk.Frame(self.root, padding=8); f.pack(side="left", fill="y"); self.v = {}; B = ("TkDefaultFont", 10, "bold")

            def row(label, key, default, w=9):
                fr = ttk.Frame(f); fr.pack(fill="x", pady=1); ttk.Label(fr, text=label, width=22).pack(side="left")
                self.v[key] = tk.StringVar(value=str(default)); ttk.Entry(fr, textvariable=self.v[key], width=w).pack(side="left")

            def path(label, key, default):
                fr = ttk.Frame(f); fr.pack(fill="x", pady=1); ttk.Label(fr, text=label, width=10).pack(side="left")
                self.v[key] = tk.StringVar(value=default); ttk.Entry(fr, textvariable=self.v[key], width=24).pack(side="left")
                ttk.Button(fr, text="...", width=3, command=lambda: self.v[key].set(filedialog.askopenfilename(filetypes=[("CSV", "*.csv")]) or self.v[key].get())).pack(side="left")
            ttk.Label(f, text="Data files (supplied, not re-split)", font=B).pack(anchor="w")
            path("sequences", "seq", seq_arg or find_file("quadcopter_option1_sequences.csv")); path("raw flights", "raw", raw_arg or find_file("quadcopter_option1_raw_flights.csv"))
            ttk.Button(f, text="Load data", command=self.on_load).pack(fill="x", pady=4)
            ttk.Separator(f).pack(fill="x", pady=5); ttk.Label(f, text="Training (manual defaults)", font=B).pack(anchor="w")
            row("Random seed", "seed", DEFAULTS["seed"]); row("Hidden units (LSTM / MLP)", "hidden", DEFAULTS["hidden"]); row("Learning rate (Adam)", "lr", "0.001")
            row("Batch size", "bs", DEFAULTS["bs"]); row("Max epochs", "epochs", DEFAULTS["epochs"]); row("Early-stop patience", "patience", DEFAULTS["patience"])
            fr = ttk.Frame(f); fr.pack(fill="x", pady=1); ttk.Label(fr, text="Delay per epoch (ms)", width=22).pack(side="left")
            self.v["delay"] = tk.IntVar(value=DEFAULTS["delay"]); ttk.Scale(fr, from_=0, to=800, variable=self.v["delay"], length=90).pack(side="left")
            self.v["flat"] = tk.BooleanVar(value=True); ttk.Checkbutton(f, text="Also train flattened-sequence MLP (optional)", variable=self.v["flat"]).pack(anchor="w")
            row("Study seeds / config", "sseeds", DEFAULTS["sseeds"])
            bf = ttk.Frame(f); bf.pack(fill="x", pady=6)
            self.btn_run = ttk.Button(bf, text="Run all models", command=self.on_run, state="disabled"); self.btn_run.pack(side="left", expand=True, fill="x")
            self.btn_stop = ttk.Button(bf, text="Stop", command=lambda: self.stop_evt.set(), state="disabled"); self.btn_stop.pack(side="left", expand=True, fill="x")
            self.btn_study = ttk.Button(f, text="Run architecture study (layers / memory / CNN)", command=self.on_study, state="disabled"); self.btn_study.pack(fill="x", pady=2)
            self.btn_exp = ttk.Button(f, text="Export figures + CSV + report", command=self.on_export, state="disabled"); self.btn_exp.pack(fill="x")
            ttk.Separator(f).pack(fill="x", pady=5); self.txt = tk.Text(f, width=52, height=24, font=("Courier", 9), wrap="word"); self.txt.pack(fill="both", expand=True)

        def log(self, s):
            self.txt.delete("1.0", "end"); self.txt.insert("end", s + "\n")

        def build_tabs(self):
            nb = ttk.Notebook(self.root); nb.pack(side="right", fill="both", expand=True); self.nb = nb
            for name, title in (("data", "1  Data"), ("live", "2  Live training"), ("hist", "3  Fig 1 History"), ("cm", "4  Fig 2 Confusion"), ("cmp", "5  Fig 3 Comparison"),
                                ("ex", "6  Fig 4 Examples"), ("tl", "7  Fig 5 Timeline"), ("mem", "8  LSTM memory"), ("study", "9  Study: layers & memory"), ("fam", "10  Family comparison")):
                fr = ttk.Frame(nb); nb.add(fr, text=title); c = FigureCanvasTkAgg(self.views.figs[name], master=fr)
                tb = ttk.Frame(fr); tb.pack(side="bottom", fill="x"); NavigationToolbar2Tk(c, tb).update(); c.get_tk_widget().pack(side="top", fill="both", expand=True); self.canvases[name] = c
            fr = ttk.Frame(nb); nb.add(fr, text="11  Report")
            self.rep = tk.Text(fr, font=("Courier", 10), wrap="none"); sy = ttk.Scrollbar(fr, command=self.rep.yview); sx = ttk.Scrollbar(fr, orient="horizontal", command=self.rep.xview)
            self.rep.config(yscrollcommand=sy.set, xscrollcommand=sx.set); sy.pack(side="right", fill="y"); sx.pack(side="bottom", fill="x"); self.rep.pack(fill="both", expand=True)

        def redraw(self, *names):
            for n in names: self.canvases[n].draw_idle()

        def params(self):
            v = self.v
            return dict(seed=int(float(v["seed"].get())), hidden=int(float(v["hidden"].get())), lr=float(v["lr"].get()), bs=int(float(v["bs"].get())), epochs=int(float(v["epochs"].get())),
                        patience=int(float(v["patience"].get())), delay=int(v["delay"].get()), flat=bool(v["flat"].get()), sseeds=max(1, int(float(v["sseeds"].get()))))

        def on_load(self):
            try:
                self.data = load_data(self.v["seq"].get(), self.v["raw"].get())
            except Exception as e:
                self.log("Could not load data: %s" % e); return
            D = self.data["D"]; self.views.draw_data(self.data); self.redraw("data"); self.btn_run.config(state="normal"); self.btn_study.config(state="normal"); self.recs = []; self.btn_exp.config(state="disabled")
            L = ["Loaded %s" % os.path.basename(self.data["seq_path"]), ""] + ["%-10s X %-14s flights %d  per class %s" % (s, D[s]["Xs"].shape, len(self.data["flights"][s]), np.bincount(D[s]["y"]).tolist()) for s in SPLITS]
            self.log("\n".join(L)); self.nb.select(0)

        def on_run(self):
            try: P = self.params()
            except Exception as e:
                self.log("Invalid settings: %s" % e); return
            self.P = P; self.stop_evt.clear(); self.btn_run.config(state="disabled"); self.btn_study.config(state="disabled"); self.btn_stop.config(state="normal"); self.btn_exp.config(state="disabled")
            self.views.reset_live(); self.nb.select(1); threading.Thread(target=self.worker, args=(P,), daemon=True).start()

        def worker(self, P):
            try:
                def cb(kind, *a):
                    self.q.put((kind,) + a)
                    if kind == "epoch" and P["delay"] > 0: time.sleep(P["delay"] / 1000.0)
                self.q.put(("done", run_experiment(self.data, P, cb, self.stop_evt.is_set)))
            except Exception:
                import traceback; self.q.put(("error", traceback.format_exc()))

        def poll(self):
            try:
                last, others = None, []
                try:
                    while True:
                        m = self.q.get_nowait()
                        if m[0] == "epoch": last = m
                        else: others.append(m)
                except queue.Empty:
                    pass
                V = self.views; arch = lambda n: "  [%s]" % {"Current-state MLP": "12 -> %d ReLU -> 5" % self.P["hidden"], "LSTM (32 units)": "20 x 12 -> LSTM(%d) -> 5" % self.P["hidden"],
                                                           "Flattened-seq. MLP": "240 -> %d ReLU -> 5" % self.P["hidden"]}[n]
                if last is not None:
                    _, name, H, cm = last; V.live_update(name, H, cm, arch=arch(name)); self.redraw("live")
                    self.log("Training %s ...\nepoch %d  train loss %.4f  val loss %.4f\ntrain acc %.3f  val acc %.3f" % (name, H["ep"][-1], H["trl"][-1], H["val"][-1], H["tra"][-1], H["vaa"][-1]))
                for m in others:
                    if m[0] == "model":
                        r = m[1]; V.live_update(r["name"], r["hist"], r["val"]["cm"], final=True, arch=arch(r["name"])); self.redraw("live")
                        self.log("%s done: best epoch %d, val acc %.3f, test acc %.3f (%.1fs)" % (r["name"], r["hist"]["best_ep"], r["val"]["acc"], r["test"]["acc"], r["secs"]))
                    elif m[0] == "done": self.on_done(m[1])
                    elif m[0] == "study": self.views.draw_study(m[1]); self.views.draw_family(m[1]); self.redraw("study", "fam"); self.log("Architecture study: %d / %d models trained" % (m[2], m[3]))
                    elif m[0] == "study_done": self.on_study_done(m[1])
                    elif m[0] == "error": self.btn_run.config(state="normal"); self.btn_stop.config(state="disabled"); self.log(m[1])
            except Exception:
                import traceback; self.log("GUI error:\n" + traceback.format_exc())
            self.root.after(60, self.poll)

        def on_study(self):
            try: P = self.params()
            except Exception as e:
                self.log("Invalid settings: %s" % e); return
            self.P = P; self.stop_evt.clear(); self.btn_run.config(state="disabled"); self.btn_study.config(state="disabled"); self.btn_stop.config(state="normal"); self.nb.select(8)
            threading.Thread(target=self.study_worker, args=(P,), daemon=True).start()

        def study_worker(self, P):
            try:
                self.q.put(("study_done", run_study(self.data, P, lambda k, rows, done, total: self.q.put(("study", list(rows), done, total)), self.stop_evt.is_set)))
            except Exception:
                import traceback; self.q.put(("error", traceback.format_exc()))

        def on_study_done(self, rows):
            self.study_rows = rows; self.btn_run.config(state="normal"); self.btn_study.config(state="normal"); self.btn_stop.config(state="disabled")
            if not rows: return
            V = self.views; V.draw_study(rows); V.draw_family(rows); self.redraw("study", "fam"); self.study_txt = study_text(rows, self.P)
            self.rep.delete("1.0", "end"); self.rep.insert("end", (self.report + "\n\n" if self.report else "") + self.study_txt); self.btn_exp.config(state="normal")
            g, sel = study_table(rows); self.log("Architecture study finished (%d models).\n\n" % len(rows) + "\n".join("%-20s %d %s: acc %.3f" % (r.family, r.value, UNIT[r.family], r.acc) for r in sel.itertuples()))

        def on_done(self, recs):
            self.recs = recs; self.btn_run.config(state="normal"); self.btn_study.config(state="normal"); self.btn_stop.config(state="disabled")
            if not recs: return
            V = self.views; V.draw_hist(recs); V.draw_cm(recs); V.draw_cmp(recs); V.draw_ex(self.data, recs); V.draw_tl(self.data, recs); V.draw_mem(self.data, recs)
            self.redraw("hist", "cm", "cmp", "ex", "tl", "mem"); self.report = report_text(self.data, self.P, recs); self.rep.delete("1.0", "end"); self.rep.insert("end", self.report + ("\n\n" + self.study_txt if self.study_txt else ""))
            self.btn_exp.config(state="normal"); self.log("All models finished. Open the figure tabs and the Report tab.\n\n" + "\n".join("%-20s test acc %.3f  macro-F1 %.3f" % (r["name"], r["test"]["acc"], r["test"]["mF1"]) for r in recs))

        def on_export(self):
            d = filedialog.askdirectory(title="Export folder")
            if not d: return
            for n, f in self.views.figs.items(): f.savefig(os.path.join(d, "lstm_%s.png" % n), dpi=130)
            if self.recs: results_csv(self.recs, os.path.join(d, "lstm_results.csv"))
            if self.study_rows: pd.DataFrame(self.study_rows).to_csv(os.path.join(d, "lstm_study.csv"), index=False)
            open(os.path.join(d, "lstm_report.txt"), "w", encoding="utf-8").write(self.report + ("\n\n" + self.study_txt if self.study_txt else "")); self.log("Exported to %s" % d)

    root = tk.Tk(); root.app = App(root); root.mainloop()


# ============================================================ headless self-test
def selftest(outdir, seq, raw, scale=None, study=False):
    import matplotlib
    matplotlib.use("Agg")
    if scale: apply_scale(scale)
    print("gradient check (max relative error, float64):", {k: "%.1e" % v for k, v in gradcheck().items()})
    data = load_data(seq, raw); P = dict(DEFAULTS); t0 = time.time(); recs = run_experiment(data, P)
    print(report_text(data, P, recs)); print("\ntotal %.1fs" % (time.time() - t0))
    if outdir:
        os.makedirs(outdir, exist_ok=True); v = Views()
        if scale:
            for f in v.figs.values(): f.set_size_inches(7.3, 4.6)
        v.draw_data(data); v.draw_hist(recs); v.draw_cm(recs); v.draw_cmp(recs); v.draw_ex(data, recs); v.draw_tl(data, recs); v.draw_mem(data, recs)
        r = [r for r in recs if r["kind"] == "lstm"][0]; v.live_update(r["name"], r["hist"], r["val"]["cm"], final=True, arch="  [20 x 12 -> LSTM(32) -> 5]")
        for n, f in v.figs.items(): f.savefig("%s/lstm_%s.png" % (outdir, n), dpi=110)
        results_csv(recs, "%s/lstm_results.csv" % outdir); open("%s/lstm_report.txt" % outdir, "w", encoding="utf-8").write(report_text(data, P, recs))
    if study:
        t0 = time.time(); rows = run_study(data, P); print("\n" + study_text(rows, P)); print("\nstudy %.1fs" % (time.time() - t0))
        if outdir:
            v = Views(); pd.DataFrame(rows).to_csv("%s/lstm_study.csv" % outdir, index=False)
            if scale:
                for f in v.figs.values(): f.set_size_inches(7.3, 4.6)
            v.draw_study(rows); v.draw_family(rows)
            for n in ("study", "fam"): v.figs[n].savefig("%s/lstm_%s.png" % (outdir, n), dpi=110)
            open("%s/lstm_report.txt" % outdir, "a", encoding="utf-8").write("\n\n" + study_text(rows, P))
    return recs


if __name__ == "__main__":
    arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv and sys.argv.index(k) + 1 < len(sys.argv) else ""
    if "--selftest" in sys.argv:
        o = arg("--selftest"); selftest(None if o.startswith("--") else o or None, arg("--seq") or find_file("quadcopter_option1_sequences.csv"), arg("--raw") or find_file("quadcopter_option1_raw_flights.csv"),
                                        float(arg("--scale")) if arg("--scale") else None, "--study" in sys.argv)
    else:
        run_gui(arg("--seq"), arg("--raw"))
