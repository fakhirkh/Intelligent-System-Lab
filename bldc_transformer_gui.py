#!/usr/bin/env python3
"""
Lab 10 - Transformer-based fault diagnosis of a BLDC motor (flattened MLP vs LSTM vs Transformer Encoder)

Uses the SUPPLIED dataset  bldc_synthetic_sequences.npz  (X: 7200 x 128 x 4, 3 classes, session-level split, nothing re-split).
Everything is plain numpy with hand-written back-propagation (no PyTorch needed); the three architectures follow the manual /
reference script exactly, including the trainable-parameter counts  MLP 74,115 | LSTM 51,395 | Transformer 67,587:
  Flattened MLP   512 -> 128 ReLU -> dropout .25 -> 64 ReLU -> dropout .15 -> 3
  LSTM            2 layers, input 4, hidden 64, dropout .10 between layers, final hidden of layer 2 -> dropout .10 -> Linear(64, 3)
  Transformer     Linear(4,64) + sinusoidal positions, 2 pre-LN encoder blocks (4 heads, FF 128, dropout .10), LayerNorm, mean-pool, Linear(64, 3)
Training protocol: Adam lr 1e-3, weight decay 1e-4, batch 128, <= 60 epochs, early stopping on validation loss (patience 10), gradient
clipping 1.0, best-validation checkpoint restored, channel statistics from TRAINING data only, seeds 17 / 29 / 41, test read only at the end.

GUI tabs:  1 Data & checks (Fig 1) | 2 Live training | 3 Fig 2 learning curves | 4 Fig 3 confusion matrices | 5 Fig 4 model comparison
           | 6 Fig 5 attention maps | 7 Extra experiments A / B / C | 8 Report (tables, split check, interpretation answers)

Run:       python bldc_transformer_gui.py [--data bldc_synthetic_sequences.npz]
Headless:  python bldc_transformer_gui.py --selftest                      (gradient checks + 1-epoch smoke run)
           python bldc_transformer_gui.py --run OUTDIR [--budget 270] [--models MLP LSTM Transformer] [--seeds 17 29 41]
              resumable full protocol; re-run the same command until it prints 'ALL DONE', then results are assembled in OUTDIR
Requires:  Python 3.9+, numpy, pandas, matplotlib, tkinter
"""
import sys, os, json, time, pickle, threading, queue, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

T, C, K = 128, 4, 3
CLASS_NAMES = ["HEALTHY", "MECHANICAL_FAULT", "ELECTRICAL_FAULT"]
CLASS_SHORT = ["Healthy", "Mechanical", "Electrical"]
CHANNELS = ["Front vibration envelope", "Rear vibration envelope", "Current deviation", "Speed deviation"]
SPLITS = ("train", "validation", "test")
CCOL = ["#1f77b4", "#ff7f0e", "#d62728"]
MODELS = ["MLP", "LSTM", "Transformer"]
MCOL = {"MLP": "#8c564b", "LSTM": "#1f77b4", "Transformer": "#2ca02c", "Transformer (no PE)": "#d62728"}
SCOL = ["#1f77b4", "#ff7f0e", "#9467bd", "#17becf", "#8c564b"]
FS = [1.0]
_f = lambda v: v * FS[0]


def apply_scale(ratio):
    """On a 125-200 % Windows display point-size fonts become large relative to the plot area; shrink them to match."""
    import matplotlib
    FS[0] = max(0.5, 0.85 / ratio) if ratio > 1.05 else 1.0
    matplotlib.rcParams.update({"font.size": 10 * FS[0]})


# ============================================================ data
def find_file(name):
    for d in (os.path.dirname(os.path.abspath(__file__)), os.getcwd(), "/mnt/user-data/uploads"):
        if os.path.exists(os.path.join(d, name)): return os.path.join(d, name)
    return ""


def make_data(X, y, sid, rpm, load, idx, meta, path=""):
    mu = X[idx["train"]].mean(axis=(0, 1), keepdims=True); sd = X[idx["train"]].std(axis=(0, 1), keepdims=True); sd = np.where(sd < 1e-8, 1.0, sd)   # TRAINING data only
    Xs = ((X - mu) / sd).astype(np.float32)
    D = {s: dict(X=Xs[idx[s]], y=y[idx[s]], sid=sid[idx[s]], idx=idx[s]) for s in SPLITS}
    return dict(X=X, y=y, sid=sid, rpm=rpm, load=load, idx=idx, mu=mu[0, 0], sd=sd[0, 0], D=D, meta=meta, path=path)


def load_data(path):
    z = np.load(path, allow_pickle=False)
    return make_data(z["X"].astype(np.float32), z["y"].astype(np.int64), z["session_id"], z["rpm"], z["load"],
                     dict(train=z["train_idx"], validation=z["val_idx"], test=z["test_idx"]), json.loads(str(z["metadata_json"])), path)


def verify_data(data):
    X, y, sid, idx = data["X"], data["y"], data["sid"], data["idx"]; L = []
    L.append("X shape %s %s, y shape %s; each sequence = %d time steps x %d channels" % (X.shape, X.dtype, y.shape, X.shape[1], X.shape[2]))
    L.append("NaN / inf values in X: %s" % ("none" if np.isfinite(X).all() else "FOUND"))
    L.append("windows per session: %s" % sorted(set(np.bincount(sid)[np.bincount(sid) > 0].tolist())))
    L.append("%-11s %9s %9s %9s %9s %9s" % ("split", "sequences", "HEALTHY", "MECH.", "ELEC.", "sessions"))
    ss = {}
    for s in SPLITS:
        c = np.bincount(y[idx[s]], minlength=K); ss[s] = set(sid[idx[s]].tolist()); L.append("%-11s %9d %9d %9d %9d %9d" % (s, len(idx[s]), *c, len(ss[s])))
    ov = (len(ss["train"] & ss["validation"]), len(ss["train"] & ss["test"]), len(ss["validation"] & ss["test"]))
    L.append("session-ID overlap train&val / train&test / val&test: %d / %d / %d  -> %s" % (*ov, "OK, disjoint" if sum(ov) == 0 else "LEAKAGE!"))
    L.append("all three classes present in every split: %s" % all(len(np.unique(y[idx[s]])) == K for s in SPLITS))
    L.append("channel means (train): " + ", ".join("%.3f" % v for v in data["mu"]) + "   stds: " + ", ".join("%.3f" % v for v in data["sd"]))
    L.append("rpm / load / session_id are metadata only and are never given to a classifier")
    return L


# ============================================================ numpy neural-network building blocks
def alloc(spec, dtype):
    n = sum(int(np.prod(s)) for _, s in spec); th, g = np.zeros(n, dtype), np.zeros(n, dtype); P, G = {}, {}; o = 0
    for name, s in spec:
        k = int(np.prod(s)); P[name] = th[o:o + k].reshape(s); G[name] = g[o:o + k].reshape(s); o += k
    return th, g, P, G


def softmax_last(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def ce(lo, y):
    z = lo.astype(np.float64); m = z.max(1, keepdims=True)
    return float(np.mean(m[:, 0] + np.log(np.exp(z - m).sum(1)) - z[np.arange(len(y)), y]))


sig = lambda z: 1.0 / (1.0 + np.exp(-z))


def drop(x, p, rng, train):
    if not train or p <= 0: return x, None
    m = (rng.random(x.shape, dtype=np.float32) >= p).astype(x.dtype) * (1.0 / (1.0 - p)); return x * m, m


dm = lambda d, m: d if m is None else d * m


def lin(a, W, b=None):
    s = a.shape; o = a.reshape(-1, s[-1]) @ W
    if b is not None: o += b
    return o.reshape(*s[:-1], W.shape[1])


def uinit(P, rng, name, fan):
    b = 1.0 / np.sqrt(fan); P[name][...] = rng.uniform(-b, b, P[name].shape)


class FlatMLP:
    """Flattened MLP: (B,128,4) -> 512 -> 128 ReLU -> dropout -> 64 ReLU -> dropout -> 3 logits."""

    def __init__(self, seed=0, dtype=np.float32, T_=T, h1=128, h2=64, p1=0.25, p2=0.15):
        self.n_in = T_ * C; self.p1, self.p2, self.dtype = p1, p2, dtype
        self.th, self.g, self.P, self.G = alloc([("W1", (self.n_in, h1)), ("b1", (h1,)), ("W2", (h1, h2)), ("b2", (h2,)), ("W3", (h2, K)), ("b3", (K,))], dtype)
        rng = np.random.default_rng(seed)
        for nm, fan in (("W1", self.n_in), ("b1", self.n_in), ("W2", h1), ("b2", h1), ("W3", h2), ("b3", h2)): uinit(self.P, rng, nm, fan)

    def logits(self, X):
        a = X.reshape(len(X), -1).astype(self.dtype, copy=False); h = np.maximum(a @ self.P["W1"] + self.P["b1"], 0); h = np.maximum(h @ self.P["W2"] + self.P["b2"], 0)
        return h @ self.P["W3"] + self.P["b3"]

    def loss_grad(self, X, y, rng):
        P, G = self.P, self.G; a0 = X.reshape(len(X), -1).astype(self.dtype, copy=False)
        z1 = a0 @ P["W1"] + P["b1"]; h1 = np.maximum(z1, 0); h1d, m1 = drop(h1, self.p1, rng, True)
        z2 = h1d @ P["W2"] + P["b2"]; h2 = np.maximum(z2, 0); h2d, m2 = drop(h2, self.p2, rng, True); lo = h2d @ P["W3"] + P["b3"]
        d = softmax_last(lo); d[np.arange(len(y)), y] -= 1; d /= len(y); self.correct = int((lo.argmax(1) == y).sum())
        G["W3"][...] = h2d.T @ d; G["b3"][...] = d.sum(0); dz2 = dm(d @ P["W3"].T, m2) * (z2 > 0)
        G["W2"][...] = h1d.T @ dz2; G["b2"][...] = dz2.sum(0); dz1 = dm(dz2 @ P["W2"].T, m1) * (z1 > 0)
        G["W1"][...] = a0.T @ dz1; G["b1"][...] = dz1.sum(0)
        return ce(lo, y)


class LSTM2:
    """2-layer LSTM (PyTorch gate order i,f,g,o and two bias vectors per layer), dropout between layers, final hidden of layer 2 -> dropout -> Linear."""

    def __init__(self, seed=0, dtype=np.float32, hidden=64, p_layers=0.10, p_out=0.10, n_in=C):
        H = hidden; self.H, self.p_l, self.p_o, self.dtype = H, p_layers, p_out, dtype
        spec = []
        for l, nin in enumerate((n_in, H)): spec += [("Wi%d" % l, (nin, 4 * H)), ("Wh%d" % l, (H, 4 * H)), ("bi%d" % l, (4 * H,)), ("bh%d" % l, (4 * H,))]
        spec += [("Wc", (H, K)), ("bc", (K,))]
        self.th, self.g, self.P, self.G = alloc(spec, dtype); rng = np.random.default_rng(seed)
        for nm in self.P: uinit(self.P, rng, nm, H)

    def layer(self, l, inp, keep):
        B, Tn, _ = inp.shape; H = self.H; Wh = self.P["Wh%d" % l]; b = self.P["bi%d" % l] + self.P["bh%d" % l]
        XW = lin(inp, self.P["Wi%d" % l], b); hs = np.zeros((B, Tn, H), self.dtype); h = np.zeros((B, H), self.dtype); c = np.zeros((B, H), self.dtype)
        if keep: act = np.empty((Tn, B, 4 * H), self.dtype); C_ = np.empty((Tn + 1, B, H), self.dtype); TC = np.empty((Tn, B, H), self.dtype); C_[0] = 0
        for t in range(Tn):
            z = XW[:, t] + h @ Wh; i, f, g, o = sig(z[:, :H]), sig(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), sig(z[:, 3 * H:])
            c = f * c + i * g; tc = np.tanh(c); h = o * tc; hs[:, t] = h
            if keep: act[t, :, :H], act[t, :, H:2 * H], act[t, :, 2 * H:3 * H], act[t, :, 3 * H:] = i, f, g, o; C_[t + 1] = c; TC[t] = tc
        return (hs, (act, C_, TC)) if keep else hs

    def back_layer(self, l, inp, hs, cache, dhs):
        act, C_, TC = cache; B, Tn, _ = inp.shape; H = self.H; Wh = self.P["Wh%d" % l]
        dZ = np.empty((B, Tn, 4 * H), self.dtype); dWh = np.zeros_like(Wh); dh_n = np.zeros((B, H), self.dtype); dc_n = np.zeros((B, H), self.dtype)
        for t in range(Tn - 1, -1, -1):
            dh = dhs[:, t] + dh_n; i, f, g, o = act[t, :, :H], act[t, :, H:2 * H], act[t, :, 2 * H:3 * H], act[t, :, 3 * H:]; tc = TC[t]
            do = dh * tc; dc = dc_n + dh * o * (1 - tc * tc); dc_n = dc * f
            dz = np.concatenate([dc * g * i * (1 - i), dc * C_[t] * f * (1 - f), dc * i * (1 - g * g), do * o * (1 - o)], 1); dZ[:, t] = dz
            if t > 0: dWh += hs[:, t - 1].T @ dz
            dh_n = dz @ Wh.T
        d2 = dZ.reshape(B * Tn, 4 * H); self.G["Wi%d" % l][...] = inp.reshape(B * Tn, -1).T @ d2; self.G["Wh%d" % l][...] = dWh
        db = d2.sum(0); self.G["bi%d" % l][...] = db; self.G["bh%d" % l][...] = db
        return (d2 @ self.P["Wi%d" % l].T).reshape(B, Tn, -1)

    def logits(self, X):
        X = X.astype(self.dtype, copy=False); h2 = self.layer(1, self.layer(0, X, False), False); return h2[:, -1] @ self.P["Wc"] + self.P["bc"]

    def loss_grad(self, X, y, rng):
        X = X.astype(self.dtype, copy=False); B, Tn, _ = X.shape; H = self.H
        hs1, c1 = self.layer(0, X, True); in2, m1 = drop(hs1, self.p_l, rng, True); hs2, c2 = self.layer(1, in2, True)
        hl, mo = drop(hs2[:, -1], self.p_o, rng, True); lo = hl @ self.P["Wc"] + self.P["bc"]
        d = softmax_last(lo); d[np.arange(B), y] -= 1; d /= B; self.correct = int((lo.argmax(1) == y).sum())
        self.G["Wc"][...] = hl.T @ d; self.G["bc"][...] = d.sum(0); dhl = dm(d @ self.P["Wc"].T, mo)
        dh2 = np.zeros((B, Tn, H), self.dtype); dh2[:, -1] = dhl; din2 = self.back_layer(1, in2, hs2, c2, dh2); self.back_layer(0, X, hs1, c1, dm(din2, m1))
        return ce(lo, y)


def ln_fwd(x, g, b, eps=1e-5):
    xc = x - x.mean(-1, keepdims=True); rstd = 1.0 / np.sqrt((xc * xc).mean(-1, keepdims=True) + eps); xh = xc * rstd
    return xh * g + b, (xh, rstd)


def ln_bwd(dy, cache, g):
    xh, rstd = cache; ax = tuple(range(dy.ndim - 1)); dxh = dy * g
    return rstd * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True)), (dy * xh).sum(ax), dy.sum(ax)


_GC = float(np.sqrt(2.0 / np.pi))          # python float: a numpy float64 scalar would silently upcast float32 arrays under NumPy 2


def gelu(x):
    t = np.tanh(_GC * (x + 0.044715 * x * x * x)); return 0.5 * x * (1.0 + t), t


def gelu_grad(x, t):
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * (_GC * (1 + 0.134145 * x * x))


class Transformer:
    """Pre-LN Transformer encoder classifier (full bidirectional self-attention, sinusoidal positions, mean pooling)."""

    def __init__(self, seed=0, dtype=np.float32, T_=T, d=64, heads=4, ff=128, blocks=2, p=0.10, posenc=True, n_in=C):
        self.T, self.d, self.h, self.ff, self.nb, self.p, self.posenc, self.dtype, self.n_in = T_, d, heads, ff, blocks, p, posenc, dtype, n_in
        self.dk = d // heads; self.scale = float(1.0 / np.sqrt(self.dk)); spec = [("We", (n_in, d)), ("be", (d,))]
        for b in range(blocks):
            q = "b%d_" % b
            spec += [(q + "g1", (d,)), (q + "be1", (d,)), (q + "Win", (d, 3 * d)), (q + "bin", (3 * d,)), (q + "Wo", (d, d)), (q + "bo", (d,)), (q + "g2", (d,)), (q + "be2", (d,)),
                     (q + "W1", (d, ff)), (q + "b1", (ff,)), (q + "W2", (ff, d)), (q + "b2", (d,))]
        spec += [("gf", (d,)), ("bf", (d,)), ("Wc", (d, K)), ("bc", (K,))]
        self.th, self.g, self.P, self.G = alloc(spec, dtype); P = self.P; rng = np.random.default_rng(seed)
        uinit(P, rng, "We", n_in); uinit(P, rng, "be", n_in)
        for b in range(blocks):
            q = "b%d_" % b; lim = np.sqrt(6.0 / (d + 3 * d)); P[q + "Win"][...] = rng.uniform(-lim, lim, P[q + "Win"].shape)      # MHA in_proj: xavier, zero bias
            P[q + "g1"][...] = 1; P[q + "g2"][...] = 1; uinit(P, rng, q + "Wo", d)
            uinit(P, rng, q + "W1", d); uinit(P, rng, q + "b1", d); uinit(P, rng, q + "W2", ff); uinit(P, rng, q + "b2", ff)
        P["gf"][...] = 1; uinit(P, rng, "Wc", d); uinit(P, rng, "bc", d)
        pos = np.arange(T_)[:, None]; div = np.exp(np.arange(0, d, 2) * (-np.log(10000.0) / d)); pe = np.zeros((T_, d)); pe[:, 0::2] = np.sin(pos * div); pe[:, 1::2] = np.cos(pos * div)
        self.pe = pe.astype(dtype)

    def block(self, b, x, train, rng, keep):
        P = self.P; q = "b%d_" % b; B, Tn, d = x.shape; H, dk = self.h, self.dk
        n1, c1 = ln_fwd(x, P[q + "g1"], P[q + "be1"]); qkv = lin(n1, P[q + "Win"], P[q + "bin"])
        sp = lambda a: a.reshape(B, Tn, H, dk).transpose(0, 2, 1, 3)
        Q, Kk, V = sp(qkv[..., :d]), sp(qkv[..., d:2 * d]), sp(qkv[..., 2 * d:])
        A = softmax_last(np.matmul(Q, Kk.transpose(0, 1, 3, 2)) * self.scale); Ad, mA = drop(A, self.p, rng, train)
        ctxm = np.matmul(Ad, V).transpose(0, 2, 1, 3).reshape(B, Tn, d); ao = lin(ctxm, P[q + "Wo"], P[q + "bo"]); aod, m1 = drop(ao, self.p, rng, train); x1 = x + aod
        n2, c2 = ln_fwd(x1, P[q + "g2"], P[q + "be2"]); z1 = lin(n2, P[q + "W1"], P[q + "b1"]); ga, tz = gelu(z1); ad, m2 = drop(ga, self.p, rng, train)
        fd, m3 = drop(lin(ad, P[q + "W2"], P[q + "b2"]), self.p, rng, train); x2 = x1 + fd
        return x2, ((n1, c1, Q, Kk, V, A, Ad, mA, ctxm, m1, n2, c2, z1, ad, m2, m3, tz) if keep else None)

    def block_back(self, b, dx2, c):
        P, G = self.P, self.G; q = "b%d_" % b; n1, c1, Q, Kk, V, A, Ad, mA, ctxm, m1, n2, c2, z1, ad, m2, m3, tz = c; B, Tn, d = dx2.shape; H, dk = self.h, self.dk
        flat = lambda a: a.reshape(-1, a.shape[-1])
        df = dm(dx2, m3); G[q + "W2"][...] = flat(ad).T @ flat(df); G[q + "b2"][...] = flat(df).sum(0)
        dz1 = dm(lin(df, P[q + "W2"].T), m2) * gelu_grad(z1, tz); G[q + "W1"][...] = flat(n2).T @ flat(dz1); G[q + "b1"][...] = flat(dz1).sum(0)
        dn2 = lin(dz1, P[q + "W1"].T); dx1_l, dg, db = ln_bwd(dn2, c2, P[q + "g2"]); G[q + "g2"][...] = dg; G[q + "be2"][...] = db; dx1 = dx2 + dx1_l
        dao = dm(dx1, m1); G[q + "Wo"][...] = flat(ctxm).T @ flat(dao); G[q + "bo"][...] = flat(dao).sum(0)
        dctx = lin(dao, P[q + "Wo"].T).reshape(B, Tn, H, dk).transpose(0, 2, 1, 3)
        dAd = np.matmul(dctx, V.transpose(0, 1, 3, 2)); dV = np.matmul(Ad.transpose(0, 1, 3, 2), dctx); dA = dm(dAd, mA)
        dS = A * (dA - (dA * A).sum(-1, keepdims=True)) * self.scale; dQ = np.matmul(dS, Kk); dK = np.matmul(dS.transpose(0, 1, 3, 2), Q)
        mg = lambda a: a.transpose(0, 2, 1, 3).reshape(B, Tn, d); dqkv = np.concatenate([mg(dQ), mg(dK), mg(dV)], -1)
        G[q + "Win"][...] = flat(n1).T @ flat(dqkv); G[q + "bin"][...] = flat(dqkv).sum(0)
        dn1 = lin(dqkv, P[q + "Win"].T); dxl, dg1, db1 = ln_bwd(dn1, c1, P[q + "g1"]); G[q + "g1"][...] = dg1; G[q + "be1"][...] = db1
        return dx1 + dxl

    def forward(self, X, train, rng, keep):
        P = self.P; X = X.astype(self.dtype, copy=False); z = lin(X, P["We"], P["be"])
        if self.posenc: z = z + self.pe[:X.shape[1]]
        caches = []
        for b in range(self.nb):
            z, c = self.block(b, z, train, rng, keep); caches.append(c)
        zn, cf = ln_fwd(z, P["gf"], P["bf"]); pooled = zn.mean(1)
        return pooled @ P["Wc"] + P["bc"], (X, caches, cf, zn, pooled)

    def logits(self, X):
        return self.forward(X, False, None, False)[0]

    def attention(self, x1):
        """Attention weights of one sequence: list over layers of (heads, 128, 128) arrays (eval mode, no dropout)."""
        _, (_, caches, _, _, _) = self.forward(x1[None], False, None, True); return [c[5][0] for c in caches]

    def loss_grad(self, X, y, rng):
        P, G = self.P, self.G; lo, (Xc, caches, cf, zn, pooled) = self.forward(X, True, rng, True); B, Tn, d = zn.shape
        dl = softmax_last(lo); dl[np.arange(B), y] -= 1; dl /= B; self.correct = int((lo.argmax(1) == y).sum())
        G["Wc"][...] = pooled.T @ dl; G["bc"][...] = dl.sum(0); dz, dg, db = ln_bwd(np.broadcast_to((dl @ P["Wc"].T)[:, None, :] / Tn, zn.shape), cf, P["gf"]); G["gf"][...] = dg; G["bf"][...] = db
        for b in range(self.nb - 1, -1, -1): dz = self.block_back(b, dz, caches[b])
        G["We"][...] = Xc.reshape(-1, self.n_in).T @ dz.reshape(-1, d); G["be"][...] = dz.sum((0, 1))
        return ce(lo, y)


MAKERS = {"MLP": lambda s: FlatMLP(s), "LSTM": lambda s: LSTM2(s), "Transformer": lambda s: Transformer(s), "Transformer (no PE)": lambda s: Transformer(s, posenc=False)}


def gradcheck(seed=0, n=4, n_par=40):
    """Analytic gradients versus central finite differences (float64, dropout off, small sizes); returns the worst relative error per model."""
    rng = np.random.default_rng(seed); X = rng.standard_normal((n, 16, C)); y = rng.integers(0, K, n); out = {}
    cands = (("MLP", FlatMLP(seed, np.float64, 16, 8, 6, 0, 0)), ("LSTM", LSTM2(seed, np.float64, 6, 0, 0)),
             ("Transformer", Transformer(seed, np.float64, 16, 8, 2, 12, 2, 0.0)), ("Transformer (no PE)", Transformer(seed, np.float64, 16, 8, 2, 12, 2, 0.0, False)))
    for name, m in cands:
        m.loss_grad(X, y, rng); g = m.g.copy(); worst = 0.0
        for i in rng.choice(len(g), min(n_par, len(g)), replace=False):
            o = m.th[i]; m.th[i] = o + 1e-6; lp = m.loss_grad(X, y, rng); m.th[i] = o - 1e-6; lm = m.loss_grad(X, y, rng); m.th[i] = o
            num = (lp - lm) / 2e-6; worst = max(worst, abs(num - g[i]) / max(1e-8, abs(num) + abs(g[i])))
        out[name] = worst
    return out


# ============================================================ metrics + training
def clf_metrics(y, pred):
    cm = np.zeros((K, K), int); np.add.at(cm, (y, pred), 1); tp = np.diag(cm).astype(float)
    pr = tp / np.maximum(cm.sum(0), 1); rc = tp / np.maximum(cm.sum(1), 1); f1 = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0.0)
    return dict(acc=float(tp.sum() / cm.sum()), cm=cm, prec=pr, rec=rc, f1=f1, mP=float(pr.mean()), mR=float(rc.mean()), mF1=float(f1.mean()))


def evaluate(model, X, y, chunk=256):
    lo = np.concatenate([model.logits(X[i:i + chunk]) for i in range(0, len(X), chunk)]); return ce(lo, y), float((lo.argmax(1) == y).mean()), lo


class Budget(Exception):
    pass


DEFAULTS = dict(epochs=60, patience=10, bs=128, lr=1e-3, wd=1e-4, clip=1.0, seeds=[17, 29, 41], delay=0)


def train_model(model, D, P, seed, cb=None, stop=lambda: False, state_path=None, budget=None, t_call=None):
    """Adam (+L2 weight decay), shuffled mini-batches, gradient clipping, early stopping on validation loss, best checkpoint restored.
    With state_path the full training state is saved after every epoch so a run can be resumed (used by the headless runner)."""
    Xtr, ytr, Xva, yva = D["train"]["X"], D["train"]["y"], D["validation"]["X"], D["validation"]["y"]; n = len(Xtr)
    rng = np.random.default_rng(seed + 1000); drng = np.random.default_rng(seed + 2000)
    mo, ve = np.zeros_like(model.th), np.zeros_like(model.th); t = 0; ep0 = 0; secs = 0.0
    H = dict(ep=[], trl=[], val=[], tra=[], vaa=[]); best, best_ep, bad, best_th = np.inf, 0, 0, model.th.copy()
    if state_path and os.path.exists(state_path):
        s = pickle.load(open(state_path, "rb")); model.th[:] = s["th"]; mo, ve, t, ep0, secs, H, best, best_ep, bad, best_th = s["mo"], s["ve"], s["t"], s["ep"], s["secs"], s["H"], s["best"], s["best_ep"], s["bad"], s["best_th"]
        rng.bit_generator.state = s["rng"]; drng.bit_generator.state = s["drng"]
    b1, b2 = 0.9, 0.999; t_call = t_call or time.time(); reason = "reached maximum epochs (%d)" % P["epochs"]; ep = ep0
    for ep in range(ep0 + 1, P["epochs"] + 1):
        te = time.time(); perm = rng.permutation(n); tl = 0.0; corr = 0
        for s0 in range(0, n, P["bs"]):
            idx = perm[s0:s0 + P["bs"]]; tl += model.loss_grad(Xtr[idx], ytr[idx], drng) * len(idx); corr += model.correct; g = model.g
            gn = float(np.sqrt((g.astype(np.float64) ** 2).sum()))
            if gn > P["clip"]: g *= P["clip"] / (gn + 1e-6)
            if P["wd"]: g += P["wd"] * model.th
            t += 1; mo *= b1; mo += (1 - b1) * g; ve *= b2; ve += (1 - b2) * g * g
            model.th -= P["lr"] * (mo / (1 - b1 ** t)) / (np.sqrt(ve / (1 - b2 ** t)) + 1e-8)
        lva, ava, lov = evaluate(model, Xva, yva); secs += time.time() - te
        for k, v in zip(("ep", "trl", "val", "tra", "vaa"), (ep, tl / n, lva, corr / n, ava)): H[k].append(v)
        if lva < best - 1e-4: best, best_ep, bad = lva, ep, 0; best_th[:] = model.th
        else: bad += 1
        if cb: cb(ep, {k: np.array(v) for k, v in H.items()}, clf_metrics(yva, lov.argmax(1))["cm"])
        done = bad >= P["patience"]
        if done: reason = "early stopping (no validation-loss improvement for %d epochs)" % P["patience"]
        if state_path and not done and ep < P["epochs"]:
            pickle.dump(dict(th=model.th, mo=mo, ve=ve, t=t, ep=ep, secs=secs, H=H, best=best, best_ep=best_ep, bad=bad, best_th=best_th, rng=rng.bit_generator.state, drng=drng.bit_generator.state), open(state_path, "wb"))
        if done: break
        if stop(): reason = "stopped by user"; break
        if budget and time.time() - t_call > budget and ep < P["epochs"]: raise Budget()
    model.th[:] = best_th
    H = {k: np.array(v) for k, v in H.items()}; H.update(best_ep=best_ep, last_ep=ep, best_val=best, reason=reason, secs=secs)
    if state_path and os.path.exists(state_path): os.remove(state_path)
    return H


def run_models(D, P, names, seeds, cb=None, stop=lambda: False, out=None, budget=None, tag=""):
    """Train every (model, seed); the test split is only touched after the best-validation checkpoint is restored."""
    recs = []; t_call = time.time()
    for name in names:
        for seed in seeds:
            if stop(): return recs
            rp = os.path.join(out, "rec_%s%s_%d.pkl" % (tag, name.replace(" ", "_").replace("(", "").replace(")", ""), seed)) if out else None
            m = MAKERS[name](seed)
            if rp and os.path.exists(rp):
                r = pickle.load(open(rp, "rb")); m.th[:] = r["th"]; r["model"] = m; recs.append(r)
                if cb: cb("rec", r)
                continue
            H = train_model(m, D, P, seed, (lambda ep, H, cm, name=name, seed=seed: cb("epoch", (name, seed), H, cm)) if cb else None, stop,
                            os.path.join(out, "state_%s%s_%d.pkl" % (tag, name.replace(" ", "_").replace("(", "").replace(")", ""), seed)) if out else None, budget, t_call)
            lo_v = np.concatenate([m.logits(D["validation"]["X"][i:i + 256]) for i in range(0, len(D["validation"]["X"]), 256)])
            lo_t = np.concatenate([m.logits(D["test"]["X"][i:i + 256]) for i in range(0, len(D["test"]["X"]), 256)])
            pt = softmax_last(lo_t.astype(np.float64)).astype(np.float32)
            r = dict(name=name, seed=seed, th=m.th.copy(), hist=H, val=clf_metrics(D["validation"]["y"], lo_v.argmax(1)), test=clf_metrics(D["test"]["y"], lo_t.argmax(1)),
                     pred=lo_t.argmax(1), prob=pt, nparams=int(m.th.size), secs=H["secs"])
            if rp: pickle.dump(r, open(rp, "wb"))
            r["model"] = m; recs.append(r)
            if cb: cb("rec", r)
    return recs


# ============================================================ extra experiments (manual section 12)
def rpm_split(data, test_lo=2100.0, seed=7):
    """Experiment C: sessions with nominal RPM >= test_lo form the test set; remaining sessions are split train/validation (stratified, session level)."""
    y, sid, rpm = data["y"], data["sid"], data["rpm"]; rng = np.random.default_rng(seed); tr, va, te = [], [], []
    for c in range(K):
        s = np.unique(sid[y == c]); r = np.array([rpm[sid == i][0] for i in s]); t_ = s[r >= test_lo]; rest = s[r < test_lo].copy(); rng.shuffle(rest); nv = int(round(0.18 * len(rest)))
        te += t_.tolist(); va += rest[:nv].tolist(); tr += rest[nv:].tolist()
    idx = {k: np.flatnonzero(np.isin(sid, v)) for k, v in (("train", tr), ("validation", va), ("test", te))}
    return make_data(data["X"], y, sid, rpm, data["load"], idx, data["meta"], data["path"])


def _pulse(length, centre, width, amplitude, kind):
    t = np.arange(length, dtype=np.float32); u = t - float(centre)
    if kind == "vibration": shape = 0.75 * np.exp(-0.5 * (u / width) ** 2) + 0.25 * np.where(u >= 0, np.exp(-u / (2.7 * width)), 0.0)
    elif kind == "current": shape = np.where(u >= 0, np.exp(-u / (3.2 * width)), 0.0) * np.exp(-0.5 * (np.maximum(-u, 0) / width) ** 2)
    else: shape = np.exp(-0.5 * (u / (1.7 * width)) ** 2)
    return (amplitude * shape).astype(np.float32)


def _positions(rng, label, lo, hi):
    for _ in range(10000):
        pos = rng.integers(9, 119, size=4).tolist()
        if min(abs(pos[i] - pos[j]) for i in range(4) for j in range(i + 1, 4)) < 7: continue
        if label == 0:
            if not any(lo <= pos[3] - pos[i] <= hi for i in range(3)): return pos
        else:
            lag = int(rng.integers(lo, hi + 1)); src = int(rng.integers(8, 119 - lag)); speed = src + lag; linked = int(rng.integers(0, 2)) if label == 1 else 2
            pos = [0, 0, 0, speed]; pos[linked] = src; ok = True
            for ch in [c for c in (0, 1, 2) if c != linked]:
                cand = [p for p in range(8, 120) if abs(p - speed) >= 7 and not (lo <= speed - p <= hi)]
                if not cand: ok = False; break
                pos[ch] = int(rng.choice(cand))
            if ok and len(set(pos)) == 4: return pos
    raise RuntimeError("could not sample event positions")


def generate_data(seed=20261213, lag=(28, 55), sessions_per_class=300, windows_per_session=8):
    """Faithful copy of the supplied generator with a configurable source-to-speed delay range (lag=(28,55) reproduces the supplied dataset)."""
    rng = np.random.default_rng(seed); Xl, yl, sl, rl, ll = [], [], [], [], []; sc = 0; lo, hi = lag
    for label in range(K):
        for _ in range(sessions_per_class):
            sc += 1; rpm = float(rng.uniform(900, 2400)); load = float(rng.uniform(0.20, 0.80)); ns = rng.uniform(0.65, 1.05, size=C).astype(np.float32)
            bias = rng.normal(0, 0.12, size=C).astype(np.float32); phase = rng.uniform(0, 2 * np.pi, size=C); drift = rng.uniform(0.03, 0.10, size=C)
            for _w in range(windows_per_session):
                pos = _positions(rng, label, lo, hi); t = np.arange(T, dtype=np.float32); x = np.zeros((T, C), np.float32)
                for ch in range(C):
                    f1 = rng.uniform(0.7, 2.8); f2 = rng.uniform(3.0, 8.0)
                    base = drift[ch] * np.sin(2 * np.pi * f1 * t / 100.0 + phase[ch]) + 0.035 * np.sin(2 * np.pi * f2 * t / 100.0 + phase[ch] / 2) + bias[ch]
                    x[:, ch] = base + rng.normal(0, 0.11 * ns[ch], size=T)
                widths = [1.7, 1.7, 2.4, 3.0]; kinds = ["vibration", "vibration", "current", "speed"]
                for ch in range(C):
                    amp = float(rng.uniform(1.75, 2.65) * ns[ch]); sign = float(rng.choice([-1.0, 1.0])) if ch >= 2 else 1.0
                    x[:, ch] += sign * _pulse(T, pos[ch], widths[ch], amp, kinds[ch]); dpos = int(rng.integers(8, 120))
                    while abs(dpos - pos[ch]) < 12: dpos = int(rng.integers(8, 120))
                    x[:, ch] += _pulse(T, dpos, widths[ch] * 1.2, float(rng.uniform(0.25, 0.60) * ns[ch]), kinds[ch])
                x *= rng.uniform(0.93, 1.07, size=C).astype(np.float32)[None, :]; x += rng.normal(0, 0.025, size=x.shape).astype(np.float32)
                Xl.append(x); yl.append(label); sl.append(sc); rl.append(rpm); ll.append(load)
    X = np.stack(Xl).astype(np.float32); y = np.asarray(yl, np.int64); sid = np.asarray(sl, np.int64); srng = np.random.default_rng(seed + 1); tr, va, te = [], [], []
    for label in range(K):
        s = np.unique(sid[y == label]); srng.shuffle(s); n = len(s); a = int(round(0.70 * n)); b = int(round(0.15 * n)); tr += s[:a].tolist(); va += s[a:a + b].tolist(); te += s[a + b:].tolist()
    idx = {k: np.flatnonzero(np.isin(sid, v)) for k, v in (("train", tr), ("validation", va), ("test", te))}
    return make_data(X, y, sid, np.asarray(rl, np.float32), np.asarray(ll, np.float32), idx, dict(seed=seed, event_lag_range_steps=[lo, hi]))


# ============================================================ report
def mean_std(recs, name, f):
    v = np.array([f(r) for r in recs if r["name"] == name], float); return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0) if len(v) else (np.nan, np.nan)


def top_conf(cm, k=2):
    pr = sorted(((cm[i, j], CLASS_SHORT[i], CLASS_SHORT[j]) for i in range(K) for j in range(K) if i != j and cm[i, j] > 0), reverse=True)[:k]
    return "; ".join("%s->%s (%d)" % (b, c, a) for a, b, c in pr) if pr else "none"


def report_text(data, P, recs, exp=None):
    L = ["=== DATASET AND SPLIT CHECK (supplied file, nothing regenerated or re-split) ==="] + verify_data(data)
    meta = data["meta"]; L += ["generation settings: seed %s, %s sessions/class, %s windows/session, event delay range %s steps, sampling %s Hz (from metadata)" % (
        meta.get("seed"), meta.get("sessions_per_class"), meta.get("windows_per_session"), meta.get("event_lag_range_steps"), meta.get("sampling_rate_hz")),
        "channels: " + ", ".join(CHANNELS), "classes: 0 HEALTHY, 1 MECHANICAL_FAULT, 2 ELECTRICAL_FAULT", ""]
    names = [n for n in MODELS if any(r["name"] == n for r in recs)]
    seeds = sorted({r["seed"] for r in recs}); first = seeds[0] if seeds else None
    L += ["=== ARCHITECTURES AND TRAINING ===", "Adam lr %g, weight decay %g, batch %d, max %d epochs, early stopping on validation loss (patience %d, min delta 1e-4), gradient clipping %.1f, best-validation checkpoint restored, seeds %s" % (
        P["lr"], P["wd"], P["bs"], P["epochs"], P["patience"], P["clip"], seeds),
        "normalisation: per-channel mean/std from TRAINING sequences only, applied unchanged to validation and test", ""]
    desc = {"MLP": "flatten 128x4 -> 512 | 128 ReLU, dropout .25 | 64 ReLU, dropout .15 | 3 logits", "LSTM": "2 layers, input 4, hidden 64, dropout .10 between layers, last hidden of layer 2, dropout .10, Linear(64,3)",
            "Transformer": "Linear(4,64) + sinusoidal positions | 2 pre-LN blocks, 4 heads, FF 128, dropout .10 | LayerNorm | mean over 128 tokens | Linear(64,3)"}
    ref = {"MLP": 74115, "LSTM": 51395, "Transformer": 67587}
    for n in names:
        r = [r for r in recs if r["name"] == n][0]; L.append("%-12s %6d trainable parameters (manual: %s)  %s" % (n, r["nparams"], "{:,}".format(ref[n]), desc[n]))
    cnt = {n: sum(1 for r in recs if r["name"] == n) for n in names}
    L += ["", "=== RESULTS, mean +/- std over the initialisation seeds run (seeds per model: %s; std needs >= 2 seeds); test split, evaluated once after model selection ===" % ", ".join("%s %d" % (n, cnt[n]) for n in names),
          "%-26s" % "" + "".join("%22s" % n for n in names)]

    def row(lab, f, fmt):
        L.append("%-26s" % lab + "".join("%22s" % ((fmt % mean_std(recs, n, f)) if cnt[n] > 1 else (fmt.split(" ")[0] % mean_std(recs, n, f)[0] + " (1 seed)")) for n in names))
    row("Test accuracy", lambda r: r["test"]["acc"], "%.4f +/- %.4f"); row("Macro precision", lambda r: r["test"]["mP"], "%.4f +/- %.4f"); row("Macro recall", lambda r: r["test"]["mR"], "%.4f +/- %.4f")
    row("Macro-F1", lambda r: r["test"]["mF1"], "%.4f +/- %.4f"); row("Validation accuracy", lambda r: r["val"]["acc"], "%.4f +/- %.4f")
    L.append("%-26s" % "Trainable parameters" + "".join("%22s" % "{:,}".format([r for r in recs if r["name"] == n][0]["nparams"]) for n in names))
    row("Training time (s)", lambda r: r["secs"], "%.1f +/- %.1f"); row("Best validation epoch", lambda r: r["hist"]["best_ep"], "%.1f +/- %.1f")
    L += ["", "per-seed details:", "%-12s %5s %9s %9s %9s %9s %7s %8s  %s" % ("model", "seed", "test acc", "macro-P", "macro-R", "macro-F1", "best ep", "time s", "stopping reason")]
    for r in sorted(recs, key=lambda r: (MODELS.index(r["name"]) if r["name"] in MODELS else 9, r["seed"])):
        t = r["test"]; L.append("%-12s %5d %9.4f %9.4f %9.4f %9.4f %7d %8.1f  %s" % (r["name"], r["seed"], t["acc"], t["mP"], t["mR"], t["mF1"], r["hist"]["best_ep"], r["secs"], r["hist"]["reason"]))
    L += ["", "per-class precision / recall / F1 (test, seed %s):" % first]
    for n in names:
        r = [r for r in recs if r["name"] == n and r["seed"] == first][0]
        for k in range(K): L.append("  %-12s %-17s %.3f / %.3f / %.3f" % (n if k == 0 else "", CLASS_NAMES[k], r["test"]["prec"][k], r["test"]["rec"][k], r["test"]["f1"][k]))
    for n in names:
        for r in [r for r in recs if r["name"] == n]:
            L += ["", "confusion matrix, test, %s seed %d (rows = true, columns = predicted: %s)" % (n, r["seed"], ", ".join(CLASS_SHORT))] + ["  %-11s" % CLASS_SHORT[i] + "".join("%7d" % v for v in r["test"]["cm"][i]) for i in range(K)]
    if exp:
        L += ["", "=== ADDITIONAL INVESTIGATIONS ==="]
        for tag, v in exp.items(): L += v["text"]
    # ---------------- interpretation answers
    acc = {n: mean_std(recs, n, lambda r: r["test"]["acc"]) for n in names}; best = max(names, key=lambda n: acc[n][0]) if names else None
    L += ["", "=== ANSWERS TO THE INTERPRETATION QUESTIONS ===",
          "1. Each label is defined by a RELATIONSHIP between events at different times (does a vibration or current event precede the speed event by 28-55 samples?). One time step (snapshot)",
          "   contains no such relationship, and the class does not change the mean sensor level, so the problem needs the whole 128-step sequence.",
          "2. The flattened MLP receives all 128 x 4 = 512 values, but as one fixed-position vector: the weight on input 37 is tied to 'channel c at step 9'. It has no notion of 'earlier' or 'later'.",
          "3. The same event relationship can occur at any absolute position, so the MLP must learn the pairing separately for every (source position, speed position) combination; with only 5,040",
          "   training sequences it cannot see all of them and generalises poorly to positions not covered in training.",
          "4. The LSTM reads one step at a time; its cell state c_t is changed by a forget gate (keep / erase), an input gate (write) and an output gate, so a source event can be written into c_t and",
          "   carried until the speed event arrives. The information must survive 28-55 steps of other inputs, which is why it can still be hard to train.",
          "5. The embedding projects the 4 raw channel values of each step into a 64-dimensional vector, giving the attention layers a richer space in which to compare steps (a token representation).",
          "6. Self-attention treats its input as an unordered set; without positional encoding step 10 and step 90 would be indistinguishable, so the 'precedes by 28-55 steps' relation would be invisible.",
          "7. Query = what a time step is looking for, Key = what a step offers to be matched, Value = the information passed on. Here a speed-event step can form a query that matches the key of a source event.",
          "8. The attention weight between any two positions is a direct dot-product, so a speed event can read from a source event 50 steps away in one layer, independent of what lies between them."]
    if names:
        s = "; ".join("%s %.3f +/- %.3f" % (n, *acc[n]) for n in names)
        L += ["9. Measured test accuracy: " + s + ". Best mean: %s." % best, "   Compare the learning curves (Fig 2) and the seed std: differences smaller than about two std are not reliable. The Transformer is not guaranteed to win."]
    ea = (exp or {}).get("A")
    L.append("10. Removing positional encoding: " + (ea["answer"] if ea else "run 'Experiment A' in the app to record the measured result; theoretically the model can no longer tell lag direction or distance."))
    L += ["11. An attention map shows which positions exchange information in one head; it does not prove that a highlighted time step caused the prediction, other heads/layers and the later layers also matter.",
          "12. Real motor data would add sensor synchronisation errors, different sampling rates, operating-speed and load changes, strongly imbalanced fault classes and recording-session leakage",
          "    (neighbouring windows from the same recording must stay in one split), plus no guarantee that faults produce an event pair with a fixed delay.", "",
          "=== CONCLUSION ===",
          "The flattened MLP uses fixed-position dense connections, the LSTM carries information through a recurrent state, and the Transformer relates positions directly through self-attention. On this synthetic",
          "benchmark the measured ranking is: " + (" > ".join(sorted(names, key=lambda n: -acc[n][0])) if names else "(no results yet)") + ". The data are a designed teaching benchmark, so this does not show that Transformers are",
          "universally better than LSTMs or MLPs."]
    return "\n".join(L)


def results_csv(recs, path):
    rows = []
    for r in recs:
        t = r["test"]; tn = {"model": r["name"], "seed": r["seed"], "test_accuracy": t["acc"], "macro_precision": t["mP"], "macro_recall": t["mR"], "macro_f1": t["mF1"], "val_accuracy": r["val"]["acc"],
                             "trainable_parameters": r["nparams"], "training_time_s": r["secs"], "best_epoch": r["hist"]["best_ep"], "epochs_run": r["hist"]["last_ep"], "stop_reason": r["hist"]["reason"]}
        for k in range(K): tn.update({"prec_" + CLASS_SHORT[k]: t["prec"][k], "rec_" + CLASS_SHORT[k]: t["rec"][k], "f1_" + CLASS_SHORT[k]: t["f1"][k]})
        rows.append(tn)
    pd.DataFrame(rows).to_csv(path, index=False)


# ============================================================ drawing (matplotlib only, no Tk)
class Views:
    FIGS = ["data", "live", "curves", "cm", "cmp", "attn", "exp"]

    def __init__(self):
        from matplotlib.figure import Figure
        self.figs = {n: Figure(figsize=(12, 7.5), dpi=100) for n in self.FIGS}; self.reset_live()

    @staticmethod
    def cm_axes(a, cm, title, norm=False, big=False):
        v = cm / np.maximum(cm.sum(1, keepdims=True), 1) if norm else cm; a.imshow(v, cmap="Blues", vmin=0, vmax=1 if norm else max(cm.max(), 1))
        for i in range(K):
            for j in range(K): a.text(j, i, ("%.2f" % v[i, j]) if norm else str(v[i, j]), ha="center", va="center", fontsize=_f(24 if big else 12), fontweight="bold", color="white" if v[i, j] > (0.5 if norm else cm.max() / 2) else "black")
        a.set_xticks(range(K)); a.set_yticks(range(K)); a.set_xticklabels(CLASS_SHORT, rotation=20, ha="right", fontsize=_f(10 if big else 8)); a.set_yticklabels(CLASS_SHORT, fontsize=_f(10 if big else 8))
        a.set_xlabel("predicted class"); a.set_ylabel("true class"); a.set_title(title, fontsize=_f(11 if big else 9))

    # ---------------- tab 2: live training
    def reset_live(self):
        f = self.figs["live"]; f.clf(); self.curves = {}
        gs = f.add_gridspec(2, 2, width_ratios=[1.1, 1.2], hspace=0.36, wspace=0.28, left=0.08, right=0.985, top=0.9, bottom=0.09)
        a = self.a_cm = f.add_subplot(gs[:, 0]); self.im = a.imshow(np.zeros((K, K)), cmap="Blues", vmin=0, vmax=360)
        self.txt = [[a.text(j, i, "", ha="center", va="center", fontsize=_f(26), fontweight="bold") for j in range(K)] for i in range(K)]
        a.set_xticks(range(K)); a.set_yticks(range(K)); a.set_xticklabels(CLASS_SHORT, fontsize=_f(11)); a.set_yticklabels(CLASS_SHORT, fontsize=_f(11)); a.set_xlabel("predicted class", fontsize=_f(12)); a.set_ylabel("true class", fontsize=_f(12))
        a.set_title("Press 'Run all models'", fontsize=_f(12))
        a = self.a_loss = f.add_subplot(gs[0, 1]); a.set_xlabel("epoch"); a.set_ylabel("cross-entropy"); a.grid(alpha=.3); a.set_title("Loss (solid = train, dashed = validation, star = best)", fontsize=_f(10))
        a = self.a_acc = f.add_subplot(gs[1, 1]); a.set_xlabel("epoch"); a.set_ylabel("accuracy"); a.grid(alpha=.3); a.set_ylim(0.3, 1.02); a.set_title("Accuracy (solid = train, dashed = validation)", fontsize=_f(10))

    def live_update(self, key, H, cm, final=False):
        name, seed = key; ep = H["ep"]; c = MCOL[name]
        if key not in self.curves:
            al, aa = self.a_loss, self.a_acc; first = not any(k[0] == name for k in self.curves); al_ = 0.95 if first else 0.55
            self.curves[key] = (al.plot([], [], color=c, lw=2.2, alpha=al_, label=name if first else None)[0], al.plot([], [], color=c, lw=2.2, ls="--", alpha=al_)[0], al.plot([], [], "*", ms=_f(14), color=c, mec="k")[0],
                                aa.plot([], [], color=c, lw=2.2, alpha=al_, label=name if first else None)[0], aa.plot([], [], color=c, lw=2.2, ls="--", alpha=al_)[0])
            if first: al.legend(fontsize=_f(8)); aa.legend(fontsize=_f(8), loc="lower right")
        l1, l2, st, l3, l4 = self.curves[key]; l1.set_data(ep, H["trl"]); l2.set_data(ep, H["val"]); l3.set_data(ep, H["tra"]); l4.set_data(ep, H["vaa"])
        b = int(np.argmin(H["val"])); st.set_data([ep[b]], [H["val"][b]])
        self.a_loss.relim(); self.a_loss.autoscale_view(); self.a_acc.relim(); self.a_acc.autoscale_view(scalex=True, scaley=False)
        self.im.set_data(cm); self.im.set_clim(0, max(cm.sum(1).max(), 1))
        for i in range(K):
            for j in range(K): self.txt[i][j].set_text(str(cm[i, j])); self.txt[i][j].set_color("white" if cm[i, j] > cm.sum(1).max() / 2 else "black")
        self.a_cm.set_title("%s, seed %d%s\nvalidation confusion matrix | epoch %d | val loss %.3f | val acc %.3f" % (name, seed, "  - FINAL (best epoch restored)" if final else "", ep[-1], H["val"][-1], H["vaa"][-1]), fontsize=_f(10))

    # ---------------- tab 1: Fig 1 sensor examples
    def draw_data(self, data):
        f = self.figs["data"]; f.clf(); X, y = data["X"], data["y"]; tt = np.arange(T) / 100.0; idx = data["idx"]["train"]; ytr = y[idx]
        gs = f.add_gridspec(6, 4, hspace=0.5, wspace=0.28, left=0.075, right=0.985, top=0.9, bottom=0.07)
        f.suptitle("Fig 1 - Synthetic BLDC sensor examples: two training sequences per condition (4 channels, 128 steps at 100 Hz)", fontsize=_f(11))
        for c in range(K):
            ii = idx[np.flatnonzero(ytr == c)]; picks = [ii[0], ii[int(np.flatnonzero(data["sid"][ii] != data["sid"][ii[0]])[0])]]
            for e, i in enumerate(picks):
                for ch in range(C):
                    a = f.add_subplot(gs[2 * c + e, ch]); a.plot(tt, X[i, :, ch], color=CCOL[c], lw=1.3); a.grid(alpha=.3); a.tick_params(labelsize=_f(7))
                    if c == 0 and e == 0: a.set_title(CHANNELS[ch], fontsize=_f(9))
                    if ch == 0: a.set_ylabel("%s\nex. %d" % (CLASS_SHORT[c], e + 1), fontsize=_f(8))
                    if 2 * c + e == 5: a.set_xlabel("time (s)", fontsize=_f(8))

    # ---------------- tab 3: Fig 2 learning curves
    def draw_curves(self, recs):
        f = self.figs["curves"]; f.clf(); names = [n for n in MODELS if any(r["name"] == n for r in recs)]
        if not names: return
        gs = f.add_gridspec(1, len(names), wspace=0.22, left=0.06, right=0.985, top=0.8, bottom=0.2)
        f.suptitle("Fig 2 - Learning curves: training (solid) and validation (dashed) cross-entropy per seed; star = best validation epoch", fontsize=_f(11))
        for k, n in enumerate(names):
            a = f.add_subplot(gs[0, k])
            for j, r in enumerate([r for r in recs if r["name"] == n]):
                H = r["hist"]; c = SCOL[j % len(SCOL)]; a.plot(H["ep"], H["trl"], color=c, lw=2); a.plot(H["ep"], H["val"], color=c, lw=2, ls="--"); a.plot([H["best_ep"]], [H["best_val"]], "*", ms=_f(16), color=c, mec="k", zorder=5)
            a.set_xlabel("epoch"); a.set_ylabel("cross-entropy loss"); a.grid(alpha=.3); a.set_title(n, fontsize=_f(11), color=MCOL[n])
        from matplotlib.lines import Line2D
        f.legend(handles=[Line2D([], [], color=SCOL[j % len(SCOL)], lw=2.4, label="seed %d" % s) for j, s in enumerate(sorted({r["seed"] for r in recs}))] + [Line2D([], [], color="k", lw=2, ls="--", label="validation"), Line2D([], [], color="k", lw=2, label="training")],
                 loc="lower center", ncol=6, fontsize=_f(10), frameon=False)

    # ---------------- tab 4: Fig 3 confusion matrices
    def draw_cm(self, recs):
        f = self.figs["cm"]; f.clf(); names = [n for n in MODELS if any(r["name"] == n for r in recs)]
        if not names: return
        gs = f.add_gridspec(2, len(names), hspace=0.62, wspace=0.5, left=0.08, right=0.97, top=0.8, bottom=0.12); first = min(r["seed"] for r in recs)
        f.suptitle("Fig 3 - Test confusion matrices (rows = true class, columns = predicted; seed %d); top: counts, bottom: row-normalised" % first, fontsize=_f(11))
        for k, n in enumerate(names):
            r = [r for r in recs if r["name"] == n and r["seed"] == first][0]; t = r["test"]
            self.cm_axes(f.add_subplot(gs[0, k]), t["cm"], "%s\nacc %.3f  macro-F1 %.3f" % (n, t["acc"], t["mF1"])); self.cm_axes(f.add_subplot(gs[1, k]), t["cm"], "row-normalised (recall per class)", norm=True)

    # ---------------- tab 5: Fig 4 model comparison
    def draw_cmp(self, recs):
        f = self.figs["cmp"]; f.clf(); names = [n for n in MODELS if any(r["name"] == n for r in recs)]
        if not names: return
        gs = f.add_gridspec(2, 2, width_ratios=[1.7, 1], hspace=0.5, wspace=0.22, left=0.07, right=0.985, top=0.85, bottom=0.17); n = len(names); wd = 0.8 / n
        f.suptitle("Fig 4 - Model comparison (test split, mean +/- std over seeds)", fontsize=_f(12)); a = f.add_subplot(gs[:, 0]); xs = np.arange(4)
        fns = [lambda r: r["test"]["acc"], lambda r: r["test"]["mP"], lambda r: r["test"]["mR"], lambda r: r["test"]["mF1"]]
        for i, nm in enumerate(names):
            ms = [mean_std(recs, nm, fn) for fn in fns]; bars = a.bar(xs + (i - (n - 1) / 2) * wd, [m[0] for m in ms], wd, yerr=[m[1] for m in ms], color=MCOL[nm], capsize=3, label=nm)
            for b_, m in zip(bars, ms): a.text(b_.get_x() + b_.get_width() / 2, m[0] + m[1] + 0.012, "%.3f" % m[0], ha="center", fontsize=_f(8), rotation=90)
        a.set_xticks(xs); a.set_xticklabels(["accuracy", "macro precision", "macro recall", "macro-F1"]); a.set_ylim(0, 1.2); a.grid(alpha=.3, axis="y"); a.set_title("Test metrics", fontsize=_f(10))
        a = f.add_subplot(gs[0, 1]); pv = [[r for r in recs if r["name"] == nm][0]["nparams"] for nm in names]; bars = a.bar(range(n), pv, color=[MCOL[nm] for nm in names])
        for b_, v in zip(bars, pv): a.text(b_.get_x() + b_.get_width() / 2, v, "{:,}".format(v), ha="center", va="bottom", fontsize=_f(8))
        a.set_xticks(range(n)); a.set_xticklabels(names, fontsize=_f(8)); a.set_title("Trainable parameters", fontsize=_f(10)); a.set_ylim(0, max(pv) * 1.18); a.grid(alpha=.3, axis="y")
        a = f.add_subplot(gs[1, 1]); tm = [mean_std(recs, nm, lambda r: r["secs"]) for nm in names]; be = [mean_std(recs, nm, lambda r: r["hist"]["best_ep"]) for nm in names]
        bars = a.bar(range(n), [t[0] for t in tm], yerr=[t[1] for t in tm], color=[MCOL[nm] for nm in names], capsize=3)
        for b_, t, e in zip(bars, tm, be): a.text(b_.get_x() + b_.get_width() / 2, t[0] + t[1], "%.0f s\nbest ep %.0f" % (t[0], e[0]), ha="center", va="bottom", fontsize=_f(8))
        a.set_xticks(range(n)); a.set_xticklabels(names, fontsize=_f(8)); a.set_title("Training time (numpy, CPU)", fontsize=_f(10)); a.set_ylim(0, max(t[0] + t[1] for t in tm) * 1.35); a.grid(alpha=.3, axis="y")
        h, l = f.axes[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=3, fontsize=_f(10), frameon=False)

    # ---------------- tab 6: Fig 5 attention maps
    def attn_picks(self, data, recs, manual=None):
        r = [r for r in recs if r["name"] == "Transformer"]
        if not r: return None, []
        r = sorted(r, key=lambda r: r["seed"])[0]; y = data["D"]["test"]["y"]; pred = r["pred"]; ok = np.flatnonzero(pred == y); bad = np.flatnonzero(pred != y); pr = r["prob"]
        a = int(manual) if manual is not None else (int(ok[0]) if len(ok) else int(bad[0]))
        b = int(bad[0]) if len(bad) else int(np.argmin(pr.max(1)))
        return r, [(a, "correct" if pred[a] == y[a] else "incorrect"), (b, "incorrect" if len(bad) else "least confident (no test error)")]

    def draw_attn(self, data, recs, manual=None):
        f = self.figs["attn"]; f.clf(); r, picks = self.attn_picks(data, recs, manual)
        if r is None: return
        m = r["model"]; Xt = data["D"]["test"]["X"]; y = data["D"]["test"]["y"]; gs = f.add_gridspec(5, 4, height_ratios=[1, 1, 0.42, 1, 1], hspace=0.85, wspace=0.28, left=0.1, right=0.9, top=0.86, bottom=0.07)
        f.suptitle("Fig 5 - Transformer attention maps (seed %d): 2 layers x 4 heads, x = key time step, y = query time step" % r["seed"], fontsize=_f(11)); im = None
        for e, (i, kind) in enumerate(picks):
            A = m.attention(Xt[i]); p = r["prob"][i]
            f.text(0.5, 0.905 if e == 0 else gs[2, 0].get_position(f).y0 + 0.01, "test sample %d (%s): true %s, predicted %s (p = %.2f)" % (i, kind, CLASS_SHORT[y[i]], CLASS_SHORT[r["pred"][i]], p.max()), ha="center", fontsize=_f(9), fontweight="bold")
            for l in range(2):
                for h in range(4):
                    a = f.add_subplot(gs[3 * e + l, h]); im = a.imshow(A[l][h], aspect="auto", origin="lower", cmap="viridis", extent=(0, T, 0, T)); a.tick_params(labelsize=_f(7))
                    a.set_title("layer %d, head %d" % (l + 1, h + 1), fontsize=_f(8)); a.set_xlabel("key step", fontsize=_f(7)); a.set_ylabel("query step", fontsize=_f(7))
        cax = f.add_axes([0.915, 0.15, 0.015, 0.6]); cb = f.colorbar(im, cax=cax); cb.set_label("attention weight", fontsize=_f(8)); cb.ax.tick_params(labelsize=_f(7))

    # ---------------- tab 7: extra experiments
    def draw_exp(self, exp):
        f = self.figs["exp"]; f.clf(); gs = f.add_gridspec(1, 3, wspace=0.28, left=0.06, right=0.985, top=0.82, bottom=0.2)
        f.suptitle("Additional investigations (manual section 12): test accuracy, mean +/- std over the seeds used", fontsize=_f(11))
        for k, (tag, title) in enumerate((("A", "A: positional encoding removed"), ("B", "B: shorter / longer event delay"), ("C", "C: unseen RPM range as test set"))):
            a = f.add_subplot(gs[0, k]); a.set_title(title, fontsize=_f(10)); e = (exp or {}).get(tag)
            if not e: a.text(0.5, 0.5, "not run yet", ha="center", va="center", transform=a.transAxes); a.set_axis_off(); continue
            groups = e["groups"]; names = e["names"]; n = len(names); wd = 0.8 / n; xs = np.arange(len(groups))
            for i, nm in enumerate(names):
                ms = [g["vals"].get(nm, (np.nan, 0)) for g in groups]; bars = a.bar(xs + (i - (n - 1) / 2) * wd, [m[0] for m in ms], wd, yerr=[m[1] for m in ms], color=MCOL.get(nm, "#999"), capsize=3, label=nm)
                for b_, m in zip(bars, ms):
                    if not np.isnan(m[0]): a.text(b_.get_x() + b_.get_width() / 2, m[0] + m[1] + 0.01, "%.2f" % m[0], ha="center", fontsize=_f(8))
            a.set_xticks(xs); a.set_xticklabels([g["label"] for g in groups], fontsize=_f(8)); a.set_ylim(0, 1.15); a.grid(alpha=.3, axis="y"); a.set_ylabel("test accuracy")
            a.legend(fontsize=_f(7), loc="lower right")

    def draw_results(self, data, recs, manual=None):
        self.draw_curves(recs); self.draw_cm(recs); self.draw_cmp(recs); self.draw_attn(data, recs, manual)


def exp_summary(tag, groups, names, title, lines, answer=""):
    return dict(groups=groups, names=names, text=["", title] + lines, answer=answer)


def acc_ms(recs, name):
    v = [r["test"]["acc"] for r in recs if r["name"] == name]; return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) if v else (np.nan, 0.0)


def summarize_A(main_recs, recs):
    seeds = sorted({r["seed"] for r in recs}); base = [r for r in main_recs if r["name"] == "Transformer" and r["seed"] in seeds]
    allr = base + recs; a0, a1 = acc_ms(allr, "Transformer"), acc_ms(allr, "Transformer (no PE)")
    lines = ["Experiment A - Transformer without positional encoding (same seeds %s)" % seeds, "  with PE   : test accuracy %.4f +/- %.4f" % a0, "  without PE : test accuracy %.4f +/- %.4f" % a1]
    ans = "measured test accuracy %.3f (with PE) versus %.3f (without PE); " % (a0[0], a1[0]) + ("removing the positions lowered accuracy, because attention alone cannot tell how far apart two events are." if a1[0] < a0[0] - 0.02 else
                                                                                                    "the drop is small in this run - without PE the model may still use position-dependent embeddings/pooling or other cues; record this honestly rather than assuming a fixed outcome.")
    return exp_summary("A", [dict(label="positional encoding", vals={"Transformer": a0, "Transformer (no PE)": a1})], ["Transformer", "Transformer (no PE)"], "", lines[:1], ans) | dict(text=[""] + lines, answer=ans)


# ============================================================ Tk application
def run_gui(data_arg=""):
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
            root.title("Lab 10 - BLDC fault diagnosis: flattened MLP vs LSTM vs Transformer")
            root.geometry("%dx%d" % (min(1760, root.winfo_screenwidth() - 40), min(980, root.winfo_screenheight() - 90)))
            self.q = queue.Queue(); self.stop_evt = threading.Event(); self.data = None; self.recs = []; self.P = None; self.exp = {}; self.report = ""
            self.views = Views(); self.canvases = {}; self.build_controls(); self.build_tabs()
            self.log("1) Load data  2) Run all models (watch the live tab; the Transformer is the slowest)\n3) Open Fig 2-5 and the Report\n4) Optional: extra experiments A / B / C\n5) Export")
            root.after(60, self.poll)
            if self.v["data"].get(): root.after(200, self.on_load)

        def build_controls(self):
            f = ttk.Frame(self.root, padding=8); f.pack(side="left", fill="y"); self.v = {}; B = ("TkDefaultFont", 10, "bold")

            def row(label, key, default, w=10):
                fr = ttk.Frame(f); fr.pack(fill="x", pady=1); ttk.Label(fr, text=label, width=22).pack(side="left")
                self.v[key] = tk.StringVar(value=str(default)); ttk.Entry(fr, textvariable=self.v[key], width=w).pack(side="left")
            ttk.Label(f, text="Dataset (supplied npz, fixed split)", font=B).pack(anchor="w")
            fr = ttk.Frame(f); fr.pack(fill="x"); self.v["data"] = tk.StringVar(value=data_arg or find_file("bldc_synthetic_sequences.npz")); ttk.Entry(fr, textvariable=self.v["data"], width=30).pack(side="left")
            ttk.Button(fr, text="...", width=3, command=lambda: self.v["data"].set(filedialog.askopenfilename(filetypes=[("npz", "*.npz")]) or self.v["data"].get())).pack(side="left")
            ttk.Button(f, text="Load data", command=self.on_load).pack(fill="x", pady=4); ttk.Separator(f).pack(fill="x", pady=4)
            ttk.Label(f, text="Training (manual defaults)", font=B).pack(anchor="w")
            row("Seeds (space separated)", "seeds", "17 29 41"); row("Max epochs", "epochs", DEFAULTS["epochs"]); row("Early-stop patience", "patience", DEFAULTS["patience"]); row("Batch size", "bs", DEFAULTS["bs"])
            row("Learning rate", "lr", "0.001"); row("Weight decay", "wd", "0.0001")
            self.mv = {}
            for m in MODELS: self.mv[m] = tk.BooleanVar(value=True); ttk.Checkbutton(f, text="Train " + m, variable=self.mv[m]).pack(anchor="w")
            bf = ttk.Frame(f); bf.pack(fill="x", pady=4)
            self.btn_run = ttk.Button(bf, text="Run all models", command=self.on_run, state="disabled"); self.btn_run.pack(side="left", expand=True, fill="x")
            self.btn_stop = ttk.Button(bf, text="Stop", command=lambda: self.stop_evt.set(), state="disabled"); self.btn_stop.pack(side="left", expand=True, fill="x")
            ttk.Separator(f).pack(fill="x", pady=4); ttk.Label(f, text="Additional investigations", font=B).pack(anchor="w")
            row("Seeds for experiments", "eseeds", "17"); row("Experiment B: delay min / max", "lag", "10 25", 10)
            self.btn_exp = []
            for tag, txt in (("A", "A: remove positional encoding"), ("B", "B: change event-delay range"), ("C", "C: unseen RPM test set")):
                b = ttk.Button(f, text="Run experiment " + txt, command=lambda t=tag: self.on_exp(t), state="disabled"); b.pack(fill="x", pady=1); self.btn_exp.append(b)
            row("Attention: test sample #", "asamp", "", 6); ttk.Button(f, text="Show attention for this sample", command=self.on_attn).pack(fill="x", pady=1)
            self.btn_save = ttk.Button(f, text="Export figures + CSV + report", command=self.on_export, state="disabled"); self.btn_save.pack(fill="x", pady=3)
            self.txt = tk.Text(f, width=54, height=14, font=("Courier", 9), wrap="word"); self.txt.pack(fill="both", expand=True)

        def log(self, s):
            self.txt.delete("1.0", "end"); self.txt.insert("end", s + "\n")

        def build_tabs(self):
            nb = ttk.Notebook(self.root); nb.pack(side="right", fill="both", expand=True); self.nb = nb
            for name, title in (("data", "1  Data (Fig 1)"), ("live", "2  Live training"), ("curves", "3  Fig 2 Learning curves"), ("cm", "4  Fig 3 Confusion"), ("cmp", "5  Fig 4 Comparison"),
                                ("attn", "6  Fig 5 Attention"), ("exp", "7  Experiments A/B/C")):
                fr = ttk.Frame(nb); nb.add(fr, text=title); c = FigureCanvasTkAgg(self.views.figs[name], master=fr)
                tb = ttk.Frame(fr); tb.pack(side="bottom", fill="x"); NavigationToolbar2Tk(c, tb).update(); c.get_tk_widget().pack(side="top", fill="both", expand=True); self.canvases[name] = c
            fr = ttk.Frame(nb); nb.add(fr, text="8  Report"); self.rep = tk.Text(fr, font=("Courier", 10), wrap="none")
            sy = ttk.Scrollbar(fr, command=self.rep.yview); sx = ttk.Scrollbar(fr, orient="horizontal", command=self.rep.xview); self.rep.config(yscrollcommand=sy.set, xscrollcommand=sx.set)
            sy.pack(side="right", fill="y"); sx.pack(side="bottom", fill="x"); self.rep.pack(fill="both", expand=True)

        def redraw(self, *names):
            for n in names: self.canvases[n].draw_idle()

        def params(self):
            v = self.v; seeds = [int(s) for s in v["seeds"].get().split()]
            if not seeds: raise ValueError("give at least one seed")
            return dict(epochs=int(float(v["epochs"].get())), patience=int(float(v["patience"].get())), bs=int(float(v["bs"].get())), lr=float(v["lr"].get()), wd=float(v["wd"].get()), clip=1.0, seeds=seeds)

        def on_load(self):
            try: self.data = load_data(self.v["data"].get())
            except Exception as e:
                self.log("Could not load data: %s" % e); return
            self.views.draw_data(self.data); self.redraw("data"); self.btn_run.config(state="normal"); [b.config(state="normal") for b in self.btn_exp]; self.recs = []; self.exp = {}
            self.rep.delete("1.0", "end"); self.rep.insert("end", "\n".join(verify_data(self.data))); self.log("\n".join(verify_data(self.data))); self.nb.select(0)

        def busy(self, on):
            st = "disabled" if on else "normal"; self.btn_run.config(state=st); [b.config(state=st) for b in self.btn_exp]; self.btn_stop.config(state="normal" if on else "disabled")

        def start(self, target, *args):
            self.stop_evt.clear(); self.busy(True); self.views.reset_live(); threading.Thread(target=target, args=args, daemon=True).start()

        def on_run(self):
            try: P = self.params()
            except Exception as e:
                self.log("Invalid settings: %s" % e); return
            names = [m for m in MODELS if self.mv[m].get()]
            if not names: self.log("Select at least one model."); return
            self.P = P; self.btn_save.config(state="disabled"); self.nb.select(1); self.start(self.worker, P, names)

        def cbq(self, kind, *a):
            self.q.put((kind,) + a)

        def worker(self, P, names):
            try: self.q.put(("done", run_models(self.data["D"], P, names, P["seeds"], self.cbq, self.stop_evt.is_set)))
            except Exception:
                import traceback; self.q.put(("error", traceback.format_exc()))

        def on_exp(self, tag):
            try: P = self.params(); seeds = [int(s) for s in self.v["eseeds"].get().split()]; lag = tuple(int(s) for s in self.v["lag"].get().split())
            except Exception as e:
                self.log("Invalid settings: %s" % e); return
            self.P = P; self.nb.select(1); self.start(self.exp_worker, tag, P, seeds, lag)

        def exp_worker(self, tag, P, seeds, lag):
            try:
                self.q.put(("log", "Experiment %s running ..." % tag)); main = [r for r in self.recs]
                if tag == "A":
                    recs = run_models(self.data["D"], P, ["Transformer (no PE)"], seeds, self.cbq, self.stop_evt.is_set); e = summarize_A(main, recs)
                elif tag == "B":
                    self.q.put(("log", "Generating dataset with delay range %s (about a minute) ..." % (lag,))); d2 = generate_data(lag=lag)
                    recs = run_models(d2["D"], P, MODELS, seeds, self.cbq, self.stop_evt.is_set); names = [n for n in MODELS if any(r["name"] == n for r in recs)]
                    groups = [dict(label="delay %d-%d" % lag, vals={n: acc_ms(recs, n) for n in names})]; base = [r for r in main if r["seed"] in seeds]
                    if base: groups.insert(0, dict(label="delay 28-55 (supplied)", vals={n: acc_ms(base, n) for n in names}))
                    e = dict(groups=groups, names=names, text=["", "Experiment B - event delay range %s (same sessions, class balance and split procedure; seeds %s)" % (lag, seeds)] +
                             ["  %-24s " % g["label"] + "  ".join("%s %.3f" % (n, g["vals"][n][0]) for n in names) for g in groups], answer="")
                else:
                    d3 = rpm_split(self.data); recs = run_models(d3["D"], P, MODELS, seeds, self.cbq, self.stop_evt.is_set); names = [n for n in MODELS if any(r["name"] == n for r in recs)]
                    base = [r for r in main if r["seed"] in seeds]; groups = [dict(label="random-session test (supplied)", vals={n: acc_ms(base, n) for n in names})] if base else []
                    groups.append(dict(label="RPM >= 2100 as test", vals={n: acc_ms(recs, n) for n in names}))
                    e = dict(groups=groups, names=names, text=["", "Experiment C - sessions with nominal RPM >= 2100 reserved for test (train/val from lower RPM), %d test sessions; seeds %s" % (len(set(d3["sid"][d3["idx"]["test"]])), seeds)] +
                             ["  %-30s " % g["label"] + "  ".join("%s %.3f" % (n, g["vals"][n][0]) for n in names) for g in groups] +
                             ["  note: in the supplied generator rpm and load do not change the signals, so little change is expected; this tests the evaluation procedure, not real speed dependence."], answer="")
                self.q.put(("expdone", tag, e))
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
                except queue.Empty: pass
                V = self.views
                if last is not None:
                    _, key, H, cm = last; V.live_update(key, H, cm); self.redraw("live")
                    self.log("Training %s (seed %d)\nepoch %d  train loss %.4f  val loss %.4f\ntrain acc %.3f  val acc %.3f" % (key[0], key[1], H["ep"][-1], H["trl"][-1], H["val"][-1], H["tra"][-1], H["vaa"][-1]))
                for m in others:
                    if m[0] == "rec":
                        r = m[1]; V.live_update((r["name"], r["seed"]), r["hist"], r["val"]["cm"], final=True); self.redraw("live")
                        self.log("%s seed %d done: best epoch %d, val acc %.3f, test acc %.3f (%.0f s)\n%s" % (r["name"], r["seed"], r["hist"]["best_ep"], r["val"]["acc"], r["test"]["acc"], r["secs"], r["hist"]["reason"]))
                    elif m[0] == "log": self.log(m[1])
                    elif m[0] == "done": self.on_done(m[1])
                    elif m[0] == "expdone": self.on_expdone(m[1], m[2])
                    elif m[0] == "error": self.busy(False); self.log(m[1])
            except Exception:
                import traceback; self.log("GUI error:\n" + traceback.format_exc())
            self.root.after(60, self.poll)

        def refresh_report(self):
            if self.recs: self.report = report_text(self.data, self.P, self.recs, self.exp); self.rep.delete("1.0", "end"); self.rep.insert("end", self.report)

        def on_done(self, recs):
            self.busy(False); self.recs = recs
            if not recs: return
            self.views.draw_results(self.data, recs); self.redraw("curves", "cm", "cmp", "attn"); self.refresh_report(); self.btn_save.config(state="normal")
            names = [n for n in MODELS if any(r["name"] == n for r in recs)]
            self.log("All runs finished. Mean test accuracy:\n" + "\n".join("%-12s %.4f +/- %.4f" % ((n,) + acc_ms(recs, n)) for n in names) + "\n\nOpen Fig 2-5 and the Report tab.")

        def on_expdone(self, tag, e):
            self.busy(False); self.exp[tag] = e; self.views.draw_exp(self.exp); self.redraw("exp"); self.refresh_report(); self.nb.select(6)
            self.log("Experiment %s finished.\n" % tag + "\n".join(e["text"])); self.btn_save.config(state="normal" if self.recs else "disabled")

        def on_attn(self):
            if not self.recs or not any(r["name"] == "Transformer" for r in self.recs): self.log("Train the Transformer first."); return
            s = self.v["asamp"].get().strip()
            try: manual = int(s) if s else None
            except Exception: self.log("Enter an integer test sample index 0..%d" % (len(self.data["D"]["test"]["y"]) - 1)); return
            self.views.draw_attn(self.data, self.recs, manual); self.redraw("attn"); self.nb.select(5)

        def on_export(self):
            d = filedialog.askdirectory(title="Export folder")
            if not d: return
            for n, f in self.views.figs.items(): f.savefig(os.path.join(d, "bldc_%s.png" % n), dpi=130)
            results_csv(self.recs, os.path.join(d, "bldc_results.csv")); open(os.path.join(d, "bldc_report.txt"), "w", encoding="utf-8").write(self.report); self.log("Exported to %s" % d)

    root = tk.Tk(); root.app = App(root); root.mainloop()


# ============================================================ headless
def assemble(data, P, recs, out, exp=None):
    import matplotlib
    matplotlib.use("Agg"); v = Views(); v.draw_data(data); v.draw_results(data, recs); v.draw_exp(exp or {}); results_csv(recs, os.path.join(out, "bldc_results.csv"))
    txt = report_text(data, P, recs, exp); open(os.path.join(out, "bldc_report.txt"), "w", encoding="utf-8").write(txt)
    r = [r for r in recs if r["name"] == "MLP"]
    for n, f in v.figs.items(): f.savefig(os.path.join(out, "bldc_%s.png" % n), dpi=110)
    return txt


def selftest():
    import matplotlib
    matplotlib.use("Agg")
    print("gradient check (max relative error, float64):", {k: "%.1e" % v for k, v in gradcheck().items()})
    print("parameter counts:", {k: int(MAKERS[k](0).th.size) for k in MAKERS}, "(manual: MLP 74115, LSTM 51395, Transformer 67587)")
    data = load_data(find_file("bldc_synthetic_sequences.npz")); print("\n".join(verify_data(data)))
    P = dict(DEFAULTS, epochs=1, seeds=[17]); t0 = time.time(); recs = run_models(data["D"], P, MODELS, [17])
    for r in recs: print("%-12s 1 epoch: %.1fs  val acc %.3f" % (r["name"], r["secs"], r["val"]["acc"]))
    v = Views(); v.draw_data(data); v.draw_results(data, recs); print("figures drawn, total %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv and sys.argv.index(k) + 1 < len(sys.argv) else ""
    def lst(k):
        out = []
        for a in (sys.argv[sys.argv.index(k) + 1:] if k in sys.argv else []):
            if a.startswith("--"): break
            out.append(a)
        return out
    if "--selftest" in sys.argv: selftest()
    elif "--run" in sys.argv:
        out = arg("--run"); os.makedirs(out, exist_ok=True); data = load_data(arg("--data") or find_file("bldc_synthetic_sequences.npz"))
        P = dict(DEFAULTS); names = lst("--models") or MODELS; seeds = [int(s) for s in lst("--seeds")] or P["seeds"]; P["seeds"] = seeds
        if arg("--epochs"): P["epochs"] = int(arg("--epochs"))
        try:
            recs = run_models(data["D"], P, names, seeds, None, lambda: False, out, float(arg("--budget")) if arg("--budget") else None)
            print("ALL DONE"); print(assemble(data, P, recs, out))
        except Budget:
            done = [f for f in os.listdir(out) if f.startswith("rec_")]; print("time budget reached - %d runs finished, state saved; run the same command again to continue" % len(done))
    else: run_gui(arg("--data"))
