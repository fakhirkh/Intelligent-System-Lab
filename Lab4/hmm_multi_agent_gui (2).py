"""
Lab 4 - Tracking Multiple Agents (data association)   -   live GUI
===================================================================
Run:   python hmm_multi_agent_gui.py        (needs: numpy; tkinter comes with Python)

SETUP (from the lab sheet)
  * the same 4x16 map, two INDISTINGUISHABLE robots A and B, each walking from its own
    start cell S to its own goal cell G along a shortest path (replanned after a noisy move)
  * at every time t the system receives two 4-bit readings e1_t, e2_t but does not know
    which robot produced which  ->  hypothesis  wx: (1->A, 2->B)   wy: (2->A, 1->B)
  * the system knows neither start, goal nor the commands - only e1, e2, the map, eps_M, eps_S

MODELS
  motion  P(x_t | x_t-1, u):  commanded direction with 1-eps_M, the other FREE neighbours
          share eps_M equally (eps_M/3 each when all 3 are free); obstacles are never entered
  sensor  each of the 4 bits flips with eps_S:  P(e|x) = (1-eps_S)^(4-d) * eps_S^d
  joint   P(e1,e2 | xA,xB) = 1/2 [ P(e1|xA)P(e2|xB)  +  P(e1|xB)P(e2|xA) ]
          (the hypothesis is summed out; the posterior of wx is shown as well)

TRACKERS (choose with the radio buttons)
  HMM filtering    exact filter over the 42x42 joint state:
                       F  <-  normalise( O * (T^T F T) )          (no 1764x1764 matrix needed)
                   the two paths = most probable unordered pair at every t (labels follow
                   the previous step)
  HMM + Viterbi    the same model decoded with max-product (factored, 2 x 42^3 per step)
  HMM smoothing    forward-backward: P(x_k | e_1..e_t) for every k <= t, i.e. the past is
                   corrected with later observations:  gamma_k ~ alpha_k * beta_k,
                   beta_(k-1) = T (O_k * beta_k) T^T   (again factored, no 1764x1764 matrix)
  Particle filter  3000 particles (pair of cells + weight), systematic resampling

HYPOTHESIS is a sequence w_t (one coin flip per time step, summed out at every step).  Because A and
         B are indistinguishable the system cannot say "e1 came from A" (that probability is always
         0.5 by symmetry); it says "e1_t came from inferred track 1 / track 2".  The strip at the
         bottom compares this per-step decision with the hidden coin of every t.

DISPLAY  ground truth (hidden from the system) | system belief + inferred paths
         4-path comparison (2 true dashed + 2 inferred solid) | error graph / evaluation
         hypothesis timeline (truth vs system, one box per time step)
         Inferred points are joined by a line ONLY when they are neighbouring cells; a jump
         (filter picks a far-away cell) is shown as separate dots, never as a line through walls.
"""
import threading
import tkinter as tk
import numpy as np

MAP = ["....#.....#...#.",
       "##..#.##.#.#.###",
       "#...#.##.....##.",
       "..#...#....#...."]
DIRS = [(0, 1), (-1, 0), (0, -1), (1, 0)]                 # E, N, W, S
STAY = 0.05          # system-side probability that a robot stays (it may have stopped at its goal)
N_PARTICLES = 3000
TMAX = 150

# (start A, goal A, start B, goal B) - checked on this map
SCENARIOS = {
    "1 No overlap": ((0, 0), (0, 5), (0, 9), (2, 15)),
    "2 Overlapping": ((0, 2), (3, 9), (2, 11), (3, 3)),
    "3 Close start & goal": ((0, 0), (0, 6), (0, 1), (0, 7)),
    "Random": None,
}


def safe_log(a):
    with np.errstate(divide="ignore"):
        return np.log(a)


# =============================================================================
class World:
    def __init__(self, grid):
        self.R, self.C = len(grid), len(grid[0])
        free = lambda r, c: 0 <= r < self.R and 0 <= c < self.C and grid[r][c] == "."
        self.states = [(r, c) for r in range(self.R) for c in range(self.C) if free(r, c)]
        self.idx = {s: i for i, s in enumerate(self.states)}
        self.N = N = len(self.states)
        self.xy = np.array(self.states)
        self.nb = np.full((N, 4), -1)                     # neighbour index per direction
        for i, (r, c) in enumerate(self.states):
            for d, (dr, dc) in enumerate(DIRS):
                if free(r + dr, c + dc):
                    self.nb[i, d] = self.idx[(r + dr, c + dc)]
        blocked = np.where(self.nb < 0, 1, 0)             # bits [E,N,W,S]: 1 = obstacle/boundary
        k = np.arange(16)
        self.all_obs = np.stack([(k >> 3) & 1, (k >> 2) & 1, (k >> 1) & 1, k & 1], 1)
        self.dham = (blocked[:, None, :] != self.all_obs[None, :, :]).sum(2)   # N x 16
        # shortest-path distance field D[g, x]  (BFS from every cell, -1 = unreachable)
        self.D = np.full((N, N), -1)
        for g in range(N):
            self.D[g, g] = 0; q = [g]
            for i in q:
                for j in self.nb[i]:
                    if j >= 0 and self.D[g, j] < 0:
                        self.D[g, j] = self.D[g, i] + 1; q.append(j)
        self.main = [i for i in range(N) if (self.D[0] >= 0)[i]]   # component of cell (0,0)


class Model:
    """All probability tables for one (eps_M, eps_S) pair."""
    def __init__(self, w, eps_m, eps_s):
        self.w, self.eps_m, self.eps_s = w, eps_m, eps_s
        N = w.N
        self.P = (1 - eps_s) ** (4 - w.dham) * eps_s ** w.dham       # P[x,e], rows sum to 1
        self.cumP = self.P.cumsum(1)
        Tu = np.zeros((4, N, N))                                     # Tu[u,i,j] = P(j | i, command u)
        for i in range(N):
            free = [d for d in range(4) if w.nb[i, d] >= 0]
            for u in range(4):
                if not free:
                    Tu[u, i, i] = 1; continue
                if u in free:
                    others = [d for d in free if d != u]
                    if others:
                        Tu[u, i, w.nb[i, u]] = 1 - eps_m
                        for d in others:
                            Tu[u, i, w.nb[i, d]] += eps_m / len(others)
                    else:
                        Tu[u, i, w.nb[i, u]] = 1
                else:                                                # commanded cell is an obstacle
                    for d in free:
                        Tu[u, i, w.nb[i, d]] += 1 / len(free)
        self.Tu, self.cumTu = Tu, Tu.cumsum(2)
        # what the SYSTEM assumes: commands unknown -> average over u, plus a small "stay"
        self.T = (1 - STAY) * Tu.mean(0) + STAY * np.eye(N)
        self.cumT = self.T.cumsum(1)
        self.logT = safe_log(self.T)


# =============================================================================
def draw(cum, rng):
    return min(int(np.searchsorted(cum, rng.random(), side="right")), len(cum) - 1)


class Data:
    pass


def simulate(m, sA, gA, sB, gB, rng):
    """Ground truth: both robots walk to their goals; the sensor returns e1,e2 each step.
    A fair coin decides every step which robot is reported as e1 (hidden hypothesis)."""
    w = m.w
    pos = [sA, sB]; goals = [gA, gB]
    xA, xB, e1, e2, om = [sA], [sB], [], [], []

    def sense():
        eA, eB = draw(m.cumP[pos[0]], rng), draw(m.cumP[pos[1]], rng)
        if rng.random() < 0.5:                       # hypothesis wx : (1)->A, (2)->B
            e1.append(eA); e2.append(eB); om.append(True)
        else:                                        # hypothesis wy : (2)->A, (1)->B
            e1.append(eB); e2.append(eA); om.append(False)

    sense()
    while (pos[0] != gA or pos[1] != gB) and len(xA) < TMAX:
        for k in (0, 1):
            i, g = pos[k], goals[k]
            if i != g:
                cand = [d for d in range(4) if w.nb[i, d] >= 0 and w.D[g, w.nb[i, d]] == w.D[g, i] - 1]
                u = cand[int(rng.integers(len(cand)))]               # next step of a shortest path
                pos[k] = draw(m.cumTu[u, i], rng)                    # noisy execution
        xA.append(pos[0]); xB.append(pos[1]); sense()
    d = Data()
    d.xA, d.xB = np.array(xA), np.array(xB)
    d.e1, d.e2, d.om = np.array(e1), np.array(e2), np.array(om)
    d.goal = (gA, gB); d.reached = (pos[0] == gA and pos[1] == gB)
    return d


# =============================================================================
def order_pair(xy, q1, q2, a, b):
    """Return (a,b) or (b,a): whichever keeps track 1 closer to its previous cell q1, track 2 to q2."""
    keep = np.abs(xy[q1] - xy[a]).sum() + np.abs(xy[q2] - xy[b]).sum()
    swap = np.abs(xy[q1] - xy[b]).sum() + np.abs(xy[q2] - xy[a]).sum()
    return (b, a) if swap < keep else (a, b)


class Tracker:
    """Common part: label the two (unordered) estimates so that each follows its own path."""
    def __init__(self, m):
        self.m, self.w = m, m.w
        self.l1, self.l2 = [], []
        self._cache = None

    def _label(self, a, b):
        if self.l1:
            a, b = order_pair(self.w.xy, self.l1[-1], self.l2[-1], a, b)
        self.l1.append(a); self.l2.append(b)

    def paths(self):
        return np.array(self.l1), np.array(self.l2)


class HMMTracker(Tracker):
    def __init__(self, m, mode="filter"):                # mode: filter | viterbi | smooth
        super().__init__(m)
        N = m.w.N
        self.F = np.full((N, N), 1.0 / N ** 2)           # joint belief over (xA, xB), uniform prior
        self.mode, self.t, self.post_wx = mode, -1, 0.5
        self.mv, self.arg1, self.arg2 = None, [None], [None]
        self.alpha, self.Os = [], []                     # stored for smoothing

    def update(self, e1, e2):
        m, F = self.m, self.F
        self.t += 1
        self._cache = None
        if self.t > 0:
            F = m.T.T @ F @ m.T                          # predict (both robots independently)
        p1, p2 = m.P[:, e1], m.P[:, e2]
        Ox = 0.5 * np.outer(p1, p2)                      # hypothesis wx: 1->A, 2->B
        O = Ox + Ox.T                                    # + hypothesis wy
        G = F * O
        s = G.sum()
        if s <= 1e-300:                                  # observation impossible: restart belief
            F = np.full_like(F, 1.0 / F.size); G = F * O; s = G.sum()
        self.post_wx = float((F * Ox).sum() / s)         # P(wx | e_1:t)
        self.F = G / s
        if self.mode == "viterbi":
            logO = safe_log(O)
            if self.t == 0:
                self.mv = logO - 2 * np.log(m.w.N)
            else:
                tmp = self.mv[:, :, None] + m.logT[None, :, :]        # (a, b, b')
                a1 = tmp.argmax(1); M1 = tmp.max(1)                   # best b   -> (a, b')
                tmp = M1[:, None, :] + m.logT[:, :, None]             # (a, a', b')
                a2 = tmp.argmax(0); M2 = tmp.max(0)                   # best a   -> (a', b')
                self.mv = M2 + logO
                self.arg1.append(a1); self.arg2.append(a2)
            if not np.isfinite(self.mv).any():
                self.mv = logO
        elif self.mode == "smooth":
            self.alpha.append(self.F); self.Os.append(O)              # filtered belief + O_t
        else:
            self._label(*self._map_pair(self.F))

    @staticmethod
    def _map_pair(F):
        S = np.triu(F + F.T)                                          # unordered pair {a,b}
        S[np.diag_indices_from(S)] = np.diag(F)
        a, b = np.unravel_index(int(S.argmax()), S.shape)
        return int(a), int(b)

    def _smooth(self):
        """Forward-backward on the joint state:  gamma_k ~ alpha_k * beta_k  for every k <= t."""
        T, n, xy = self.m.T, len(self.alpha), self.w.xy
        beta = np.ones_like(self.F)
        pairs = [None] * n
        for k in range(n - 1, -1, -1):
            pairs[k] = self._map_pair(self.alpha[k] * beta)           # MAP of P(x_k | e_1..e_t)
            if k > 0:
                beta = T @ (self.Os[k] * beta) @ T.T                  # beta_(k-1)
                beta /= beta.max()
        l1, l2 = [pairs[0][0]], [pairs[0][1]]
        for a, b in pairs[1:]:
            a, b = order_pair(xy, l1[-1], l2[-1], a, b)
            l1.append(a); l2.append(b)
        return np.array(l1), np.array(l2)

    def marginal(self):
        return 0.5 * (self.F.sum(0) + self.F.sum(1))

    def paths(self):
        if self._cache is None:
            if self.mode == "filter":
                self._cache = super().paths()
            elif self.mode == "smooth":
                self._cache = self._smooth()
            else:
                a, b = np.unravel_index(int(self.mv.argmax()), self.mv.shape)
                pa, pb = [int(a)], [int(b)]
                for s in range(self.t, 0, -1):
                    a_prev = self.arg2[s][a, b]
                    b = self.arg1[s][a_prev, b]; a = a_prev
                    pa.append(int(a)); pb.append(int(b))
                self._cache = (np.array(pa[::-1]), np.array(pb[::-1]))
        return self._cache


class PFTracker(Tracker):
    def __init__(self, m, rng):
        super().__init__(m)
        N = m.w.N
        self.rng = rng
        self.a = rng.integers(N, size=N_PARTICLES); self.b = rng.integers(N, size=N_PARTICLES)
        self.wt = np.full(N_PARTICLES, 1.0 / N_PARTICLES)
        self.t, self.post_wx = -1, float("nan")

    def _move(self, x):
        u = self.rng.random(len(x))
        return np.minimum((self.m.cumT[x] < u[:, None]).sum(1), self.m.w.N - 1)

    def update(self, e1, e2):
        m, N, rng = self.m, self.m.w.N, self.rng
        self.t += 1
        self._cache = None
        if self.t > 0:                                   # predict: move every particle
            self.a, self.b = self._move(self.a), self._move(self.b)
        p1, p2 = m.P[:, e1], m.P[:, e2]
        wt = self.wt * 0.5 * (p1[self.a] * p2[self.b] + p2[self.a] * p1[self.b])
        s = wt.sum()
        if s <= 1e-300:                                  # all particles died: re-seed
            self.a = rng.integers(N, size=N_PARTICLES); self.b = rng.integers(N, size=N_PARTICLES)
            wt = 0.5 * (p1[self.a] * p2[self.b] + p2[self.a] * p1[self.b]); s = wt.sum()
            if s <= 0:
                wt = np.ones(N_PARTICLES); s = N_PARTICLES
        self.wt = wt / s
        key = np.minimum(self.a, self.b) * N + np.maximum(self.a, self.b)
        hist = np.bincount(key, weights=self.wt, minlength=N * N)
        self._hist = hist
        self._label(*divmod(int(hist.argmax()), N))
        if 1.0 / (self.wt ** 2).sum() < N_PARTICLES / 2:  # resample (systematic) when ESS is low
            pos = (rng.random() + np.arange(N_PARTICLES)) / N_PARTICLES
            ix = np.minimum(np.searchsorted(self.wt.cumsum(), pos), N_PARTICLES - 1)
            self.a, self.b = self.a[ix], self.b[ix]
            self.wt = np.full(N_PARTICLES, 1.0 / N_PARTICLES)

    def marginal(self):
        N = self.m.w.N
        return 0.5 * (np.bincount(self.a, self.wt, minlength=N) + np.bincount(self.b, self.wt, minlength=N))

    def paths(self):
        if self._cache is None:
            self._cache = super().paths()
        return self._cache


def make_tracker(method, m, rng):
    if method == "pf":
        return PFTracker(m, rng)
    return HMMTracker(m, {"hmm": "filter", "vit": "viterbi", "smo": "smooth"}[method])


def best_metrics(w, p1, p2, xA, xB):
    """Robots are indistinguishable: use the better of the two assignments (over the whole path)."""
    n = len(p1)
    xy = w.xy
    dk = np.abs(xy[p1] - xy[xA[:n]]).sum(1) + np.abs(xy[p2] - xy[xB[:n]]).sum(1)
    ds = np.abs(xy[p1] - xy[xB[:n]]).sum(1) + np.abs(xy[p2] - xy[xA[:n]]).sum(1)
    swapped = bool(ds.sum() < dk.sum())
    if swapped:
        dk = ds; hit = (p1 == xB[:n]).sum() + (p2 == xA[:n]).sum()
    else:
        hit = (p1 == xA[:n]).sum() + (p2 == xB[:n]).sum()
    return dk.sum() / (2 * n), hit / (2 * n), swapped


def association(m, p1, p2, e1, e2):
    """Hypothesis at EACH time t:  P(e1_t came from inferred track 1)  (and e2_t from track 2)
       = Lx / (Lx + Ly),   Lx = P(e1|p1)P(e2|p2),  Ly = P(e1|p2)P(e2|p1)."""
    n = len(p1)
    Lx = m.P[p1, e1[:n]] * m.P[p2, e2[:n]]
    Ly = m.P[p2, e1[:n]] * m.P[p1, e2[:n]]
    s = Lx + Ly
    return np.where(s > 0, Lx / np.where(s > 0, s, 1.0), 0.5)


# =============================================================================
class App:
    C_A, C_B, C_1, C_2 = "#e0262b", "#1f5fd0", "#ff8c00", "#12a05c"

    def __init__(self, root):
        self.root = root
        root.title("Lab 4 - Tracking multiple agents (HMM filtering / Viterbi / particle filter)")
        self.w = World(MAP)
        self.rng = np.random.default_rng()
        self.auto = False
        self._dims(self.auto_cs())
        self.t, self.L = 0, 0
        self.err_hist = []
        self.eval = None
        self.worker = None
        self.eval_msg = ""

        top = tk.Frame(root); top.pack(padx=6, pady=(6, 0))
        mk = lambda p: tk.Canvas(p, width=self.PW, height=self.PH, bg="white",
                                 highlightthickness=1, highlightbackground="#aaa")
        r1 = tk.Frame(top); r1.pack()
        self.cv_gt = mk(r1); self.cv_gt.pack(side="left", padx=3, pady=3)
        self.cv_sys = mk(r1); self.cv_sys.pack(side="left", padx=3, pady=3)
        r2 = tk.Frame(top); r2.pack()
        self.cv_cmp = mk(r2); self.cv_cmp.pack(side="left", padx=3, pady=3)
        self.cv_met = mk(r2); self.cv_met.pack(side="left", padx=3, pady=3)

        self.cv_hyp = tk.Canvas(top, width=2 * self.PW + 12, height=self.HH, bg="white",
                                highlightthickness=1, highlightbackground="#aaa")
        self.cv_hyp.pack(padx=3, pady=3)
        self.info1 = tk.Label(root, font=("Consolas", max(10, int(10 * self.z))), anchor="w"); self.info1.pack()
        self.info2 = tk.Label(root, font=("Consolas", max(10, int(10 * self.z))), anchor="w", fg="#1f4fbf"); self.info2.pack()

        c1 = tk.Frame(root); c1.pack(pady=2)
        self.scen = tk.StringVar(value="1 No overlap")
        for k in SCENARIOS:
            tk.Radiobutton(c1, text=k, variable=self.scen, value=k, command=self.new_run).pack(side="left", padx=3)
        tk.Button(c1, text="New run", width=8, command=self.new_run).pack(side="left", padx=4)
        tk.Button(c1, text="Step", width=6, command=self.step).pack(side="left", padx=2)
        self.auto_btn = tk.Button(c1, text="Auto", width=6, command=self.toggle_auto)
        self.auto_btn.pack(side="left", padx=2)
        tk.Label(c1, text="speed").pack(side="left")
        self.speed = tk.Scale(c1, from_=40, to=800, orient="horizontal", length=90, showvalue=False)
        self.speed.set(220); self.speed.pack(side="left")

        c2 = tk.Frame(root); c2.pack(pady=2)
        self.sl_m = self.slider(c2, "eps_M (motion)", 0.3)
        self.sl_s = self.slider(c2, "eps_S (sensor)", 0.1)
        self.method = tk.StringVar(value="hmm")
        for txt, v in (("HMM filtering", "hmm"), ("HMM smoothing", "smo"), ("HMM + Viterbi", "vit"),
                       (f"Particle filter ({N_PARTICLES})", "pf")):
            tk.Radiobutton(c2, text=txt, variable=self.method, value=v, command=self.replay).pack(side="left", padx=3)

        c3 = tk.Frame(root); c3.pack(pady=2)
        tk.Label(c3, text="Evaluate over eps_S x eps_M, runs:").pack(side="left")
        self.runs_e = tk.Entry(c3, width=5); self.runs_e.insert(0, "60"); self.runs_e.pack(side="left", padx=3)
        tk.Button(c3, text="Evaluate", command=self.evaluate).pack(side="left", padx=3)
        tk.Button(c3, text="Show live graph", command=self.show_live).pack(side="left", padx=3)
        tk.Label(c3, text="   map / graph size").pack(side="left")
        self.zoom = tk.Scale(c3, from_=28, to=72, orient="horizontal", length=140, showvalue=False)
        self.zoom.set(self.CS); self.zoom.pack(side="left")
        self.zoom.bind("<ButtonRelease-1>", lambda e: self.set_zoom(int(self.zoom.get())))
        self.evlab = tk.Label(root, font=("Consolas", 9), justify="left", fg="#555"); self.evlab.pack()

        self.new_run()
        self.poll()
        root.after(400, self.toggle_auto)

    # ---- size / zoom ---------------------------------------------------------------
    def _dims(self, cs):
        self.CS, self.z = cs, cs / 34.0
        self.HDR = int(round(22 * self.z))
        self.PW, self.PH = 16 * cs, 4 * cs + self.HDR
        self.HH = int(round(94 * self.z))

    def auto_cs(self):
        """Largest cell size that fits the screen (maps + graphs + controls)."""
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        for cs in range(64, 33, -1):
            z = cs / 34.0
            if 32 * cs + 90 <= sw and 8 * cs + 2 * 22 * z + 94 * z + 360 <= sh:
                return cs
        return 34

    def set_zoom(self, cs):
        self._dims(cs)
        for cv in (self.cv_gt, self.cv_sys, self.cv_cmp, self.cv_met):
            cv.config(width=self.PW, height=self.PH)
        self.cv_hyp.config(width=2 * self.PW + 12, height=self.HH)
        self.redraw()

    def f(self, n, bold=False):
        sz = max(7, int(round(n * self.z)))
        return ("Arial", sz, "bold") if bold else ("Arial", sz)

    def w_(self, wd):
        return max(1, int(round(wd * self.z)))

    def slider(self, parent, text, val):
        tk.Label(parent, text=text).pack(side="left")
        s = tk.Scale(parent, from_=0.0, to=0.5, resolution=0.01, orient="horizontal", length=130)
        s.set(val); s.pack(side="left", padx=(2, 10))
        s.bind("<ButtonRelease-1>", lambda e: self.new_run())
        return s

    # ---- run control --------------------------------------------------------
    def scenario_cells(self, name=None, rng=None):
        sc = SCENARIOS[name or self.scen.get()]
        rng = rng or self.rng
        if sc is None:
            main = self.w.main
            while True:
                a, b, c, d = (int(x) for x in rng.choice(main, 4, replace=False))
                if self.w.D[a, b] >= 8 and self.w.D[c, d] >= 8:
                    return a, b, c, d
        return tuple(self.w.idx[c] for c in sc)

    def new_run(self):
        self.auto = False; self.auto_btn.config(text="Auto")
        self.eval = None
        self.model = Model(self.w, float(self.sl_m.get()), float(self.sl_s.get()))
        sA, gA, sB, gB = self.scenario_cells()
        self.gt = simulate(self.model, sA, gA, sB, gB, self.rng)
        self.starts, self.goals = (sA, sB), (gA, gB)
        self.L = len(self.gt.xA) - 1
        self.t = -1
        self.restart(0)

    def replay(self):
        """Method changed: same ground truth, tracker restarts and replays up to the current t."""
        self.restart(max(self.t, 0))

    def restart(self, upto):
        self.tracker = make_tracker(self.method.get(), self.model, self.rng)
        self.t, self.err_hist = -1, []
        for _ in range(upto + 1):
            self.advance()
        self.redraw()

    def advance(self):
        if self.t >= self.L:
            return False
        self.t += 1
        self.tracker.update(int(self.gt.e1[self.t]), int(self.gt.e2[self.t]))
        p1, p2 = self.tracker.paths()
        self.err_hist.append(best_metrics(self.w, p1, p2, self.gt.xA, self.gt.xB)[0])
        self.p1, self.p2 = p1, p2
        return True

    def step(self):
        if self.advance():
            self.redraw()

    def toggle_auto(self):
        self.auto = not self.auto
        self.auto_btn.config(text="Pause" if self.auto else "Auto")
        if self.auto:
            self.loop()

    def loop(self):
        if self.auto:
            if self.advance():
                self.redraw()
                self.root.after(int(self.speed.get()), self.loop)
            else:
                self.auto = False; self.auto_btn.config(text="Auto")

    def show_live(self):
        self.eval = None; self.redraw()

    # ---- evaluation (many runs, several eps_S / eps_M) ---------------------------
    def evaluate(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            runs = max(1, int(self.runs_e.get()))
        except ValueError:
            runs = 60
        self.eval = {"runs": runs, "method": self.method.get(), "scen": self.scen.get(),
                     "curves": {}, "done": False}
        self.worker = threading.Thread(target=self.eval_work, args=(self.eval,), daemon=True)
        self.worker.start()

    def eval_work(self, ev):
        rng = np.random.default_rng(1)
        for em in (0.0, 0.15, 0.3):
            pts = []
            for es in (0.0, 0.1, 0.2, 0.3, 0.5):
                m = Model(self.w, em, es)
                errs, accs = [], []
                for r in range(ev["runs"]):
                    sA, gA, sB, gB = self.scenario_cells(ev["scen"], rng)
                    d = simulate(m, sA, gA, sB, gB, rng)
                    tr = make_tracker(ev["method"], m, rng)
                    for t in range(len(d.xA)):
                        tr.update(int(d.e1[t]), int(d.e2[t]))
                    e, a, _ = best_metrics(self.w, *tr.paths(), d.xA, d.xB)
                    errs.append(e); accs.append(a)
                pts.append((es, float(np.mean(errs)), float(np.mean(accs))))
                ev["curves"][em] = list(pts)
                ev["msg"] = f"eps_M={em:.2f}  eps_S={es:.2f}  done"
        ev["done"] = True

    def poll(self):
        ev = self.eval
        if ev is not None:
            if not ev["done"]:
                self.evlab.config(text=ev.get("msg", "evaluating ..."))
                self.draw_metrics()
            elif ev.get("shown") is None:
                ev["shown"] = True
                lines = [f"evaluation ({ev['runs']} runs, scenario '{ev['scen']}', method {ev['method']}): "
                         "mean error (cells) / exact accuracy"]
                for em, pts in sorted(ev["curves"].items()):
                    lines.append(f"  eps_M={em:.2f}: " + "   ".join(f"S{es:.1f}: {e:.2f}/{a:.2f}" for es, e, a in pts))
                self.evlab.config(text="\n".join(lines))
                self.draw_metrics()
        self.root.after(300, self.poll)

    # ---- drawing -----------------------------------------------------------------
    def cc(self, i, off=0.0):
        r, c = self.w.states[i]
        off *= self.z
        return c * self.CS + self.CS / 2 + off, self.HDR + r * self.CS + self.CS / 2 + off

    def base(self, cv, title, heat=None, marks=False):
        cv.delete("all")
        cv.create_text(self.PW / 2, self.HDR / 2, text=title, font=self.f(9, True))
        w, cs = self.w, self.CS
        free = set(w.states)
        mx = heat.max() if heat is not None else 1
        for r in range(w.R):
            for c in range(w.C):
                if (r, c) not in free:
                    col = "#2b2b2b"
                elif heat is not None:
                    v = heat[w.idx[(r, c)]] / mx if mx > 0 else 0
                    col = f"#{int(40 + 215 * v):02x}{int(40 + 200 * v):02x}{int(140 * (1 - v) + 60):02x}"
                else:
                    col = "#f1f1f1"
                cv.create_rectangle(c * cs, self.HDR + r * cs, (c + 1) * cs, self.HDR + (r + 1) * cs,
                                    fill=col, outline="#bbb")
        if marks:
            for k, (s, g, col, nm) in enumerate(zip(self.starts, self.goals, (self.C_A, self.C_B), "AB")):
                x, y = self.cc(s); cv.create_text(x, y, text=f"S{nm}", fill=col, font=self.f(8, True))
                x, y = self.cc(g); cv.create_text(x, y, text=f"G{nm}", fill=col, font=self.f(8, True))

    def poly(self, cv, path, col, wd, dash=(), off=0.0):
        pts = []
        for i in path:
            pts += list(self.cc(int(i), off))
        if len(pts) >= 4:
            cv.create_line(*pts, fill=col, width=self.w_(wd), dash=tuple(int(d * self.z) for d in dash),
                           joinstyle="round")

    def track(self, cv, path, col, wd, off=0.0):
        """Inferred points: join two consecutive ones ONLY if they are neighbouring (or equal) cells;
        a jump is left open (never a line through walls). Every estimate gets a small dot."""
        xy = self.w.xy
        for k, i in enumerate(path):
            x, y = self.cc(int(i), off)
            r = max(2, int(2 * self.z))
            cv.create_oval(x - r, y - r, x + r, y + r, fill=col, outline="")
            if k and np.abs(xy[int(i)] - xy[int(path[k - 1])]).sum() <= 1:
                x0, y0 = self.cc(int(path[k - 1]), off)
                cv.create_line(x0, y0, x, y, fill=col, width=self.w_(wd))

    def dot(self, cv, i, col, txt, rad=11, off=0.0, ring=False):
        x, y = self.cc(int(i), off)
        rad *= self.z
        if ring:
            cv.create_oval(x - rad, y - rad, x + rad, y + rad, outline=col, width=self.w_(3))
        else:
            cv.create_oval(x - rad, y - rad, x + rad, y + rad, fill=col, outline="white", width=self.w_(2))
        cv.create_text(x, y, text=txt, fill="white" if not ring else col, font=self.f(9, True))

    def redraw(self):
        g, t = self.gt, self.t
        trA, trB = g.xA[:t + 1], g.xB[:t + 1]
        p1, p2 = self.tracker.paths()
        # ground truth
        self.base(self.cv_gt, "GROUND TRUTH (hidden from the system)", marks=True)
        self.poly(self.cv_gt, trA, self.C_A, 3, (6, 3), -2.5); self.poly(self.cv_gt, trB, self.C_B, 3, (6, 3), 2.5)
        self.dot(self.cv_gt, trA[-1], self.C_A, "A"); self.dot(self.cv_gt, trB[-1], self.C_B, "B")
        # system view
        self.base(self.cv_sys, f"SYSTEM: belief + inferred paths ({self.method.get()})", heat=self.tracker.marginal())
        self.track(self.cv_sys, p1, self.C_1, 3); self.track(self.cv_sys, p2, self.C_2, 3)
        self.dot(self.cv_sys, p1[-1], self.C_1, "1", ring=True, rad=12)
        self.dot(self.cv_sys, p2[-1], self.C_2, "2", ring=True, rad=9)
        # comparison of the 4 paths
        self.base(self.cv_cmp, "4 PATHS: dashed = truth A(red) B(blue), solid = inferred 1(orange) 2(green)", marks=True)
        for path, col, off in ((trA, self.C_A, -4.5), (trB, self.C_B, -1.5)):
            self.poly(self.cv_cmp, path, col, 2, (6, 3), off)
        self.track(self.cv_cmp, p1, self.C_1, 2, 1.5); self.track(self.cv_cmp, p2, self.C_2, 2, 4.5)
        self.dot(self.cv_cmp, trA[-1], self.C_A, "A", rad=7, off=-3); self.dot(self.cv_cmp, trB[-1], self.C_B, "B", rad=7, off=3)
        self.draw_metrics()
        # text
        d = g
        who = "e1<-A, e2<-B" if d.om[t] else "e1<-B, e2<-A"
        err, acc, swapped = best_metrics(self.w, p1, p2, g.xA, g.xB)
        post = association(self.model, p1, p2, g.e1, g.e2)           # one value per time step
        self.draw_hyp(post, swapped)
        dec = abs(post - 0.5) > 1e-9
        truth1 = np.where(swapped, ~g.om[:len(post)], g.om[:len(post)])    # "e1 came from track 1"
        hacc = float(((post > 0.5) == truth1)[dec].mean()) if dec.any() else float("nan")
        self.info1.config(text=f"t={t:3d}/{self.L}  eps_M={self.model.eps_m:.2f} eps_S={self.model.eps_s:.2f}   "
                               f"e1={self.w.all_obs[d.e1[t]]} e2={self.w.all_obs[d.e2[t]]}   hidden coin: {who}")
        self.info2.config(text=f"system: P(e1_t from track 1)={post[-1]:.2f}   est 1={self.w.states[p1[-1]]} "
                               f"2={self.w.states[p2[-1]]}   path error={err:.2f} cells   exact acc={acc:.2f}   "
                               f"hypothesis acc over t={'n/a' if hacc != hacc else f'{hacc:.2f}'}"
                               + ("" if d.reached else "   (goal not reached in time limit)"))

    def draw_hyp(self, post, swapped):
        """One box per time step t: hidden coin w_t (top) vs the system's decision for that t (bottom)."""
        cv = self.cv_hyp; cv.delete("all")
        z = self.z
        W = 2 * self.PW + 12
        x0, bw = 80 * z, min(26.0 * z, (W - 90 * z) / (self.L + 1))
        cv.create_text(W / 2, 9 * z, font=self.f(9, True),
                       text="HYPOTHESIS w_t at every time step  (green = e1<-A, e2<-B   orange = e1<-B, e2<-A   "
                            "grey = undecided   red frame = wrong)")
        y1, y2, bh = 22 * z, 50 * z, 24 * z
        cv.create_text(40 * z, y1 + bh / 2, text="truth (coin)", font=self.f(8))
        cv.create_text(40 * z, y2 + bh / 2, text="system", font=self.f(8))
        col = lambda from_a: "#8fd19e" if from_a else "#f3b562"
        for k in range(len(self.gt.om)):
            x = x0 + k * bw
            known = k <= self.t
            cv.create_rectangle(x, y1, x + bw - 1, y1 + bh, fill=col(self.gt.om[k]) if known else "#eee", outline="#999")
            if known:
                if abs(post[k] - 0.5) < 1e-9:
                    cv.create_rectangle(x, y2, x + bw - 1, y2 + bh, fill="#d0d0d0", outline="#999")
                else:
                    from_a = (post[k] > 0.5) != swapped      # track1<->A unless the best assignment is swapped
                    wrong = from_a != bool(self.gt.om[k])
                    cv.create_rectangle(x, y2, x + bw - 1, y2 + bh, fill=col(from_a),
                                        outline="#e00000" if wrong else "#999", width=self.w_(2) if wrong else 1)
            if bw >= 14 * z and k % 5 == 0:
                cv.create_text(x + bw / 2, y2 + bh + 9 * z, text=str(k), font=self.f(7))
        if 0 <= self.t < len(self.gt.om):
            x = x0 + self.t * bw + bw / 2
            cv.create_line(x, y1 - 4 * z, x, y2 + bh + 3 * z, fill="#1f4fbf", width=self.w_(2))

    def draw_metrics(self):
        cv = self.cv_met; cv.delete("all")
        W, H = self.PW, self.PH
        L, B, T_, R = (int(v * self.z) for v in (46, 30, 26, 12))
        ev = self.eval
        if ev is None:
            title, xmax = "mean path error so far (cells)", max(self.L, 10)
            series = [(self.err_hist, "#444", 2, "live run")]; xs = lambda i: i
            ymax = max(4.0, float(np.ceil(max(self.err_hist + [0]))))
            xlab = "t"
        else:
            title = f"mean path error vs eps_S  ({ev['runs']} runs, {ev['method']})"
            xmax = 0.5; xlab = "eps_S"
            cols = {0.0: "#2ca02c", 0.15: "#ff7f0e", 0.3: "#d62728"}
            series = []
            for em, pts in sorted(ev["curves"].items()):
                series.append(([p[1] for p in pts], cols[em], 2, f"eps_M={em:.2f}", [p[0] for p in pts]))
            allv = [p[1] for pts in ev["curves"].values() for p in pts]
            ymax = max(2.0, float(np.ceil(max(allv + [0]))))
        px = lambda x: L + (W - L - R) * x / xmax
        py = lambda v: H - B - (H - B - T_) * v / ymax
        cv.create_text(W / 2, self.HDR / 2, text=title, font=self.f(9, True))
        for k in range(5):
            v = ymax * k / 4
            cv.create_line(L, py(v), W - R, py(v), fill="#e6e6e6")
            cv.create_text(L - 4, py(v), text=f"{v:.1f}", anchor="e", font=self.f(7))
        cv.create_line(L, H - B, W - R, H - B, fill="#555"); cv.create_line(L, T_, L, H - B, fill="#555")
        cv.create_text(W / 2, H - 8 * self.z, text=xlab, font=self.f(8))
        if ev is None:
            for x in range(0, int(xmax) + 1, max(1, int(xmax) // 8)):
                cv.create_text(px(x), H - B + 9 * self.z, text=str(x), font=self.f(7))
            for ys, col, wd, lab in series:
                pts = []
                for i, v in enumerate(ys):
                    pts += [px(i), py(v)]
                if len(pts) >= 4:
                    cv.create_line(*pts, fill=col, width=self.w_(wd))
        else:
            for x in (0, .1, .2, .3, .4, .5):
                cv.create_text(px(x), H - B + 9 * self.z, text=f"{x:g}", font=self.f(7))
            for k, (ys, col, wd, lab, xs_) in enumerate(series):
                pts = []
                for x, v in zip(xs_, ys):
                    pts += [px(x), py(v)]
                if len(pts) >= 4:
                    cv.create_line(*pts, fill=col, width=self.w_(wd))
                for i in range(0, len(pts), 2):
                    r = 3 * self.z
                    cv.create_oval(pts[i] - r, pts[i + 1] - r, pts[i] + r, pts[i + 1] + r, fill=col, outline="")
                cv.create_line(L + 10 * self.z, T_ + 8 * self.z + 14 * self.z * k, L + 32 * self.z, T_ + 8 * self.z + 14 * self.z * k, fill=col, width=2)
                cv.create_text(L + 38 * self.z, T_ + 8 * self.z + 14 * self.z * k, text=lab, anchor="w", font=self.f(8))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
