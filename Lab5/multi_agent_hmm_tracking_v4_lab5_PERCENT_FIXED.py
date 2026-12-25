#!/usr/bin/env python3
"""
Multi-agent tracking on a variable grid -
HMM filtering, particle filtering, smoothing  and  Kalman filter (2 - 10 agents).
(restyled copy: light "paper" theme by default - change THEME below to "dark" for the old look)

NEW in v4 - tab "Lab 5" (Lab 5 sheet: particle vs Kalman filters, same problem as Lab 4):
    Case 1  grid size  4x16 -> larger grids (~25% obstacles): path accuracy of smoothing vs particle filter
                       (and the exact HMM filter) + computation time -> where is the limit?
    Case 2  particles  1000 -> more particles: does path accuracy keep increasing?
    Case 3  Kalman     does an ordinary (standard) Kalman filter work on the real 4-bit sensor?
    Case 4  agents     maximum grid, 2 -> more agents with the particle filter
  The sweeps run in a background thread and the graphs fill in live in the figure area.
  They use the engine in  lab5_particle_vs_kalman.py  (keep both files in the same folder).

Agents walk from unknown starts to unknown goals along shortest paths (with movement error e_m).
Every time step each agent transmits a packet and the receiver gets the packets in a RANDOM ORDER,
so it does not know which packet belongs to which agent (data association problem):

    2 agents :  w_x : packet 1 <- A, packet 2 <- B        w_y : packet 1 <- B, packet 2 <- A
    K agents :  K! possible assignments (w_x / w_y generalised)

A packet holds
    * a 4-bit wall word (N, E, S, W obstacle bits, every bit flipped with prob e_s)   -> HMM methods
    * a noisy position  z = (row, col) + N(0, sigma_z^2 I)                            -> Kalman filter

Methods (select in the GUI)
  1. HMM filtering (exact)    P(x_T^a, x_T^b, w_T | e_1:T)   forward algorithm on the joint grid (2 agents)
  2. Particle filtering       same quantity with N (default 3000) particles                  (2 agents)
  3. Smoothing (fwd-bwd)      P(x_T^a, x_T^b, w_T | e_1:t)   for T < t, uses the whole record (2 agents)
  4. Kalman filter            one constant-velocity Kalman filter per agent, state [row col v_row v_col],
                              global-nearest-neighbour data association over all K! assignments
                              (for K = 2 this is exactly the w_x / w_y decision).   (2 - 10 agents)

Grid: rows / columns / obstacle count are variable (tab "Map & agents"): random map, click a cell to
toggle an obstacle, resize, clear.  The map is kept connected by the random generator; any
unreachable goal is reported before the run starts.

Run:  python multi_agent_hmm_tracking_v4_lab5.py        (needs numpy, matplotlib, tkinter)
"""
import textwrap
import threading
import traceback
import re
from collections import deque
from itertools import permutations
from math import factorial

import numpy as np

try:                                   # Lab 5 sweeps (engine + the four case definitions)
    import lab5_particle_vs_kalman as L5
    L5_ERR = None
except Exception as _e:                # the Lab 4 part of the program still works without it
    L5, L5_ERR = None, _e


class _Proxy:
    """Stands in for a Lab 5 tab object: the sweeps only need R (results), stop and pub()."""
    def __init__(self):
        self.R, self.stop, self.msg, self.ver = {}, threading.Event(), "", 0
        self.maps, self.mw, self.lines = [], 0, []

    def pub(self, msg=None):
        if msg is not None:
            self.msg = msg
        self.ver += 1

    def say(self, lines):
        self.lines = list(lines)


class _Cap:
    """Captures what a Lab 5 render() would draw so that it can be drawn with matplotlib instead."""
    kind = None

    def line(self, title, series, xlabel, ylabel, xmode="cat", cats=None, ylim=None, logy=False, hl=()):
        self.kind, self.d = "line", dict(title=title, series=series, xlabel=xlabel, ylabel=ylabel,
                                         xmode=xmode, cats=cats, ylim=ylim, logy=logy, hl=hl)

    def bars(self, title, labels, values, colors, ylabel, ylim=None):
        self.kind, self.d = "bars", dict(title=title, labels=labels, values=values, colors=colors,
                                         ylabel=ylabel, ylim=ylim)

# --------------------------------------------------------------------------- look & feel
THEME = "light"          # "light" (default)  or  "dark" (the original look)
THEMES = {
    "light": dict(
        BG="#f3f6fb", PANEL="#ffffff", FIELD="#e8eef7", FG="#1e293b", MUTED="#64748b", ACC="#0f766e",
        ACC_HOVER="#14b8a6", BTN_FG="#ffffff", TAB_SEL_FG="#ffffff",
        WALL="#475569", FREE="#fbfdff", GRID="#d5dde9", MARK_INK="#ffffff", LINE="#334155",
        GOOD="#16a34a", BAD="#dc2626", GOLD="#d97706",
        COL=("#0284c7", "#e11d48", "#7c3aed", "#ea580c", "#65a30d", "#2563eb",
             "#db2777", "#0d9488", "#a16207", "#c026d3")),
    "dark": dict(
        BG="#0b1220", PANEL="#111a2e", FIELD="#1b2740", FG="#e2e8f0", MUTED="#8b9bb8", ACC="#38bdf8",
        ACC_HOVER="#7dd3fc", BTN_FG="#0b1220", TAB_SEL_FG="#0b1220",
        WALL="#3a465e", FREE="#152036", GRID="#223150", MARK_INK="#0b1220", LINE="#ffffff",
        GOOD="#4ade80", BAD="#f87171", GOLD="#facc15",
        COL=("#22d3ee", "#fb7185", "#a78bfa", "#fb923c", "#bef264", "#60a5fa",
             "#f472b6", "#2dd4bf", "#d6a35c", "#e879f9")),
}

# --------------------------------------------------------------------------- default map
MAP = [
    "...#.....#......",
    ".#...#.#...#.##.",
    "...#...#.#....#.",
    "#...#.....#.....",
]  # '#' = obstacle
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # N, E, S, W  -> bits 0..3
NAMES = "ABCDEFGHIJ"
MAXK = 10                 # max agents (particle filter and Kalman filter)
MAX_R, MAX_C = 10, 24     # max grid size in the GUI (the exact HMM works on an n x n joint grid)

# (start A, goal A, start B, goal B) as (row, col) - valid for the default 4 x 16 map
TEST_CASES = {
    "1 - No overlap": ((0, 0), (3, 7), (0, 15), (3, 11)),
    "2 - Overlapping paths": ((0, 0), (3, 15), (3, 1), (0, 14)),
    "3 - Close start & goal": ((0, 0), (3, 14), (1, 0), (3, 15)),
}

CUSTOM = "Custom (set positions)"
METHODS = {
    "HMM filtering (exact)": "filter",
    "Particle filtering": "particle",
    "Smoothing (forward-backward)": "smooth",
    "Kalman filter (position sensor)": "kalman",
}
METHOD_SHORT = {"filter": "HMM filtering", "particle": "Particle filtering",
                "smooth": "Smoothing", "kalman": "Kalman filter"}
P_STAY = 0.1  # tracker motion model of the HMM methods


# --------------------------------------------------------------------------- map helpers
def walls_to_rows(wall2d):
    return ["".join("#" if x else "." for x in row) for row in wall2d]


def free_regions(wall2d):
    """Label the 4-connected free regions. Returns (labels, sizes); labels = -1 on obstacles."""
    R, C = wall2d.shape
    lab = -np.ones((R, C), int)
    sizes = []
    for r0 in range(R):
        for c0 in range(C):
            if wall2d[r0, c0] or lab[r0, c0] >= 0:
                continue
            q, cnt = deque([(r0, c0)]), 0
            lab[r0, c0] = len(sizes)
            while q:
                r, c = q.popleft()
                cnt += 1
                for dr, dc in DIRS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < R and 0 <= nc < C and not wall2d[nr, nc] and lab[nr, nc] < 0:
                        lab[nr, nc] = len(sizes)
                        q.append((nr, nc))
            sizes.append(cnt)
    return lab, sizes


def random_map(R, C, n_obst, rng, tries=300):
    """Random obstacles (exactly n_obst if a connected map is found, otherwise the cells cut off
    from the largest free region are walled in)."""
    n_obst = int(np.clip(n_obst, 0, max(R * C - 4, 0)))
    best = None
    for _ in range(tries):
        wall = np.zeros(R * C, bool)
        wall[rng.choice(R * C, n_obst, replace=False)] = True
        wall = wall.reshape(R, C)
        lab, sizes = free_regions(wall)
        if len(sizes) <= 1:
            return wall
        if best is None or max(sizes) > best[0]:
            best = (max(sizes), wall, lab, sizes)
    _, wall, lab, sizes = best
    return wall | (lab != int(np.argmax(sizes)))


class World:
    """Static environment: obstacles, neighbours, sensor codes, distances (any grid size)."""

    def __init__(self, rows=MAP):
        self.rows_str = list(rows)
        R, C = len(rows), len(rows[0])
        self.R, self.C, self.n = R, C, R * C
        self.wall = np.array([[ch == "#" for ch in row] for row in rows]).ravel()
        self.free_cells = np.flatnonzero(~self.wall)
        rr, cc = np.divmod(np.arange(self.n), C)
        self.rc = np.stack([rr, cc], 1)
        self.D = np.abs(rr[:, None] - rr[None, :]) + np.abs(cc[:, None] - cc[None, :])

        blocked = np.ones((self.n, 4), bool)
        self.nbr_lists = [[] for _ in range(self.n)]
        for i in self.free_cells:
            r, c = self.rc[i]
            for d, (dr, dc) in enumerate(DIRS):
                nr, nc = r + dr, c + dc
                if 0 <= nr < R and 0 <= nc < C and not self.wall[nr * C + nc]:
                    blocked[i, d] = False
                    self.nbr_lists[i].append(nr * C + nc)
        self.code = (blocked * (1 << np.arange(4))).sum(1)  # true 4-bit sensor word
        self.deg = np.array([max(len(l), 1) for l in self.nbr_lists])
        self.nbr = np.zeros((self.n, 4), int)  # padded neighbour table (vectorised moves)
        for i, l in enumerate(self.nbr_lists):
            l = l or [i]
            self.nbr[i, : len(l)] = l
        self._dist = {}
        self._pc = np.array([bin(i).count("1") for i in range(16)])
        self.Tm = self._motion_matrix()
        free = (~self.wall).astype(float)
        self.prior = np.outer(free, free)
        self.prior /= self.prior.sum()

    def _motion_matrix(self):
        Tm = np.zeros((self.n, self.n))
        for i in self.free_cells:
            Tm[i, i] += P_STAY
            for j in self.nbr_lists[i]:
                Tm[i, j] += (1 - P_STAY) / self.deg[i]
        return Tm

    def idx(self, rc):
        return rc[0] * self.C + rc[1]

    def dist_to(self, goal):
        if goal not in self._dist:
            d = np.full(self.n, 10 ** 6)
            d[goal] = 0
            q = deque([goal])
            while q:
                u = q.popleft()
                for v in self.nbr_lists[u]:
                    if d[v] > d[u] + 1:
                        d[v] = d[u] + 1
                        q.append(v)
            self._dist[goal] = d
        return self._dist[goal]

    def expected_next(self, cur, goal):
        if cur == goal:
            return cur
        d = self.dist_to(goal)
        return min(self.nbr_lists[cur], key=lambda v: d[v])

    def shortest_path(self, s, g):
        p = [s]
        while p[-1] != g:
            p.append(self.expected_next(p[-1], g))
        return p

    def likelihood(self, es):
        """L[e, cell] = P(word e | agent in cell) for the 16 possible words."""
        h = self._pc[np.arange(16)[:, None] ^ self.code[None, :]]
        return np.maximum((1 - es) ** (4 - h) * es ** h, 1e-6)  # floor avoids degeneracy


# --------------------------------------------------------------- ground truth (K agents)
def simulate(world, starts, goals, em, es, rng, shuffle=True, sigma=0.8, max_steps=None):
    """
    Ground-truth walk of K agents + packets (wall word and noisy position) in random order.
    Returns dict(path (T,K), obs (T,K) words, meas (T,K,2) positions, perm (T,K), swapped (T,)).
    perm[t, j] = index of the agent that sent packet j at time t.
    """
    K, pos = len(starts), list(starts)
    pw = 1 << np.arange(4)
    if max_steps is None:
        lmax = max(int(world.dist_to(g)[s]) for s, g in zip(starts, goals))
        max_steps = int(min(400, max(150, 3 * lmax)))
    path, obs, meas, perms = [list(pos)], [], [], []

    def record():
        words = [int(world.code[p] ^ int(((rng.random(4) < es) * pw).sum())) for p in pos]
        z = world.rc[pos].astype(float) + rng.normal(0.0, sigma, (K, 2))
        pm = rng.permutation(K) if shuffle else np.arange(K)
        obs.append([words[a] for a in pm])
        meas.append(z[pm])
        perms.append(pm)

    record()
    for _ in range(max_steps):
        if all(pos[k] == goals[k] for k in range(K)):
            break
        for k in range(K):
            cur = pos[k]
            if cur == goals[k]:
                continue
            exp = world.expected_next(cur, goals[k])
            if rng.random() < em:
                others = [v for v in world.nbr_lists[cur] if v != exp]
                if others:
                    exp = others[rng.integers(len(others))]
            pos[k] = exp
        path.append(list(pos))
        record()
    perms = np.array(perms)
    return dict(path=np.array(path), obs=np.array(obs), meas=np.array(meas), perm=perms,
                swapped=perms[:, 0] != 0)


# ----------------------------------------------------------------- HMM inference (2 agents)
def _emission(L, e):
    """Lt[a, b] = P(e_t1, e_t2 | a, b) up to the constant 1/2 (w_x and w_y summed)."""
    lx = np.outer(L[e[0]], L[e[1]])  # w_x : e1 <- A at a, e2 <- B at b
    return lx + lx.T                  # w_y : e2 <- A at a, e1 <- B at b


def hmm_filter(world, obs, es):
    """Exact forward algorithm on the joint (a, b) grid:  P(x_T | e_1:T)."""
    L, Tm = world.likelihood(es), world.Tm
    A = np.empty((len(obs), world.n, world.n))
    a = world.prior
    for t in range(len(obs)):
        if t:
            a = Tm.T @ a @ Tm
        a = a * _emission(L, obs[t])
        a /= a.sum()
        A[t] = a
    return A


def hmm_smooth(world, obs, es):
    """Forward-backward:  P(x_T | e_1:t)  for every T <= t (t = last time step)."""
    L, Tm = world.likelihood(es), world.Tm
    A = hmm_filter(world, obs, es)
    G = np.empty_like(A)
    G[-1] = A[-1]
    beta = np.ones((world.n, world.n))
    for T in range(len(obs) - 2, -1, -1):
        beta = Tm @ (_emission(L, obs[T + 1]) * beta) @ Tm.T
        beta /= beta.max()
        g = A[T] * beta
        G[T] = g / g.sum()
    return G


def particle_filter(world, obs, es, n=3000, rng=None):
    """Joint particle filter (adaptive systematic resampling): approximates P(x_T | e_1:T)."""
    rng = rng or np.random.default_rng()
    T, nc = len(obs), world.n
    L = world.likelihood(es)
    a = rng.choice(world.free_cells, n)
    b = rng.choice(world.free_cells, n)
    H = np.zeros((T, nc, nc), np.float32)
    grid = np.arange(n)
    wt = np.full(n, 1.0 / n)

    def move(p):
        k = (rng.random(n) * world.deg[p]).astype(int)
        return np.where(rng.random(n) < P_STAY, p, world.nbr[p, k])

    for t in range(T):
        if t:
            a, b = move(a), move(b)
        e1, e2 = obs[t]
        wt = wt * (L[e1, a] * L[e2, b] + L[e2, a] * L[e1, b])  # w_x + w_y
        wt /= wt.sum()
        H[t] = np.bincount(a * nc + b, weights=wt, minlength=nc * nc).reshape(nc, nc)
        if 1.0 / np.sum(wt ** 2) < 0.5 * n:  # ESS-triggered resampling
            idx = np.minimum(np.searchsorted(np.cumsum(wt), (rng.random() + grid) / n), n - 1)
            a, b = a[idx], b[idx]
            wt = np.full(n, 1.0 / n)
    return H


# --------------------------------------------------------------------- assignment (Hungarian)
def hungarian(cost):
    """Minimum-cost assignment of a square cost matrix. Returns col[row] (Kuhn-Munkres, O(n^3))."""
    cost = np.asarray(cost, float)
    n = cost.shape[0]
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    p, way = np.zeros(n + 1, int), np.zeros(n + 1, int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(n + 1, np.inf), np.zeros(n + 1, bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], np.inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = np.zeros(n, int)
    for j in range(1, n + 1):
        ans[p[j] - 1] = j - 1
    return ans


# --------------------------------------------------------------------- Kalman filter (K agents)
def kalman_track(sim, em):
    """
    One constant-velocity Kalman filter per agent (state [row, col, v_row, v_col]).
    The K packets of a time step arrive unordered.  Every packet / track pair is scored with the
    innovation likelihood N(z - H x_pred; 0, S) and the packets are assigned to the tracks
    (global nearest neighbour):
        K <= 5 : all K! assignments are enumerated -> exact posterior over the hypotheses
                 (for K = 2 these are exactly w_x and w_y)
        K  > 5 : Hungarian algorithm (optimal one-to-one assignment), confidence approximated
                 by the per-packet normalised likelihood.
    """
    meas, sigma = sim["meas"], max(float(sim["sigma"]), 0.05)
    T, K, _ = meas.shape
    F = np.eye(4)
    F[0, 2] = F[1, 3] = 1.0
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 1] = 1.0
    sa = 0.30 + 1.0 * em                                   # process (acceleration) noise
    Q = sa ** 2 * np.array([[.25, 0, .5, 0], [0, .25, 0, .5], [.5, 0, 1, 0], [0, .5, 0, 1]])
    R = sigma ** 2 * np.eye(2)
    enum = K <= 5
    perms = np.array(list(permutations(range(K)))) if enum else None
    ar = np.arange(K)[None, :]
    xs, Ps = np.zeros((T, K, 4)), np.zeros((T, K, 4, 4))
    post = np.zeros((T, len(perms))) if enum else None
    assign, conf = np.zeros((T, K), int), np.zeros(T)

    x = np.zeros((K, 4))
    x[:, :2] = meas[0]                                     # unknown start: first packets
    P = np.repeat(np.diag([sigma ** 2, sigma ** 2, 1.0, 1.0])[None], K, 0)
    xs[0], Ps[0], assign[0] = x, P, np.arange(K)
    conf[0] = 1.0 / (len(perms) if enum else K)
    if enum:
        post[0] = 1.0 / len(perms)
    for t in range(1, T):
        xp = x @ F.T                                       # predict
        Pp = F @ P @ F.T + Q
        S = H @ Pp @ H.T + R
        Sinv, logdet = np.linalg.inv(S), np.log(np.linalg.det(S))
        zp = xp @ H.T
        nu = meas[t][:, None, :] - zp[None, :, :]          # (packet j, track k, 2)
        md = np.einsum("jki,kil,jkl->jk", nu, Sinv, nu)
        cost = 0.5 * (md + logdet[None, :])                # -log likelihood of packet j on track k
        if enum:
            tot = cost[ar, perms].sum(1)                   # score of every assignment
            w = np.exp(-(tot - tot.min()))
            post[t] = w / w.sum()
            a, conf[t] = perms[int(tot.argmin())], post[t].max()
        else:
            a = hungarian(cost)
            M = np.exp(-(cost - cost.min(1, keepdims=True)))
            conf[t] = (M[np.arange(K), a] / M.sum(1)).mean()
        assign[t] = a
        zj = np.empty((K, 2))
        zj[a] = meas[t]                                    # measurement given to each track
        Kg = Pp @ H.T @ Sinv                               # update
        x = xp + np.einsum("kij,kj->ki", Kg, zj - zp)
        IKH = np.eye(4) - Kg @ H
        P = IKH @ Pp @ np.swapaxes(IKH, 1, 2) + Kg @ R @ np.swapaxes(Kg, 1, 2)
        xs[t], Ps[t] = x, P
    return dict(x=xs, P=Ps, post=post, assign=assign, perms=perms, conf=conf)


# --------------------------------------------------------------------- particle filter (K agents)
def particle_filter_multi(world, obs, es, n=3000, rng=None, meas=None, sigma=0.8):
    """
    3..10 agents: one n-particle filter per agent (a joint cloud would collapse) and the unordered
    packets are assigned to the filters with the Hungarian algorithm using the predictive
    likelihood  A[j, i] = sum_n w_i[n] L(e_j | c_i[n])  (global nearest neighbour, generalises w_x / w_y).
    L is the wall-word likelihood, or - when `meas` is given - the Gaussian likelihood of the
    position packets  exp(-|z_j - cell|^2 / 2 sigma^2)  (the same sensor the Kalman filter uses).
    """
    rng = rng or np.random.default_rng()
    T, K = obs.shape
    nc = world.n
    L = world.likelihood(es)
    c = rng.choice(world.free_cells, (K, n))
    w = np.full((K, n), 1.0 / n)
    est, assign, conf = np.zeros((T, K), int), np.zeros((T, K), int), np.zeros(T)
    heat = np.zeros((T, K, nc), np.float32)
    grid = np.arange(n)
    cen = world.rc.astype(float)
    sig2 = 2.0 * max(float(sigma), 0.05) ** 2
    for t in range(T):
        Lt = (np.exp(-((meas[t][:, None, :] - cen[None]) ** 2).sum(-1) / sig2) + 1e-6
              if meas is not None else L[obs[t]])           # (packet j, cell)
        if t:
            for i in range(K):                              # goal-agnostic motion model
                k = (rng.random(n) * world.deg[c[i]]).astype(int)
                c[i] = np.where(rng.random(n) < P_STAY, c[i], world.nbr[c[i], k])
            hist = np.stack([np.bincount(c[i], weights=w[i], minlength=nc) for i in range(K)])
            A = Lt @ hist.T                                 # (packet j, track i)
            a = hungarian(-np.log(A + 1e-300))
            conf[t] = (A[np.arange(K), a] / A.sum(1)).mean()
        else:
            a, conf[t] = np.arange(K), 1.0 / K
        assign[t] = a
        for j in range(K):                                  # track a[j] receives packet j
            i = a[j]
            w[i] = w[i] * Lt[j, c[i]]
        w /= w.sum(1, keepdims=True)
        for i in range(K):
            h = np.bincount(c[i], weights=w[i], minlength=nc)
            heat[t, i], est[t, i] = h, int(h.argmax())
            if 1.0 / np.sum(w[i] ** 2) < 0.5 * n:           # ESS-triggered resampling
                idx = np.minimum(np.searchsorted(np.cumsum(w[i]), (rng.random() + grid) / n), n - 1)
                c[i], w[i] = c[i][idx], 1.0 / n
    return est, heat, assign, conf


# --------------------------------------------------------------------- decode / metrics
def _link(p, q, D, causal):
    """Give the unordered MAP pair (p_t, q_t) a consistent identity over time."""
    T = len(p)
    ab = lambda t, s: (p[t], q[t]) if s == 0 else (q[t], p[t])
    if causal:  # online: only looks at the previous estimate
        est = [ab(0, 0)]
        for t in range(1, T):
            c0 = D[est[-1][0], ab(t, 0)[0]] + D[est[-1][1], ab(t, 0)[1]]
            c1 = D[est[-1][0], ab(t, 1)[0]] + D[est[-1][1], ab(t, 1)[1]]
            est.append(ab(t, 0 if c0 <= c1 else 1))
        return np.array(est)
    cost, back = np.zeros((T, 2)), np.zeros((T, 2), int)  # offline: 2-state Viterbi
    for t in range(1, T):
        for s in (0, 1):
            At, Bt = ab(t, s)
            c = [cost[t - 1, sp] + D[ab(t - 1, sp)[0], At] + D[ab(t - 1, sp)[1], Bt] for sp in (0, 1)]
            back[t, s], cost[t, s] = int(np.argmin(c)), min(c)
    st = np.zeros(T, int)
    st[-1] = int(np.argmin(cost[-1]))
    for t in range(T - 1, 0, -1):
        st[t - 1] = back[t, st[t]]
    return np.array([ab(t, st[t]) for t in range(T)])


def analyse(world, sim, P, es, causal):
    """Joint beliefs P[t,a,b] -> two labelled paths, per-agent belief maps, P(w_x), metrics."""
    T, nc = len(P), world.n
    D, L = world.D, world.likelihood(es)
    gt, obs, swapped = sim["path"], sim["obs"], sim["swapped"]

    S = P + P.transpose(0, 2, 1)  # beliefs are symmetric in (a, b): work with unordered pairs
    S = np.where(np.triu(np.ones((nc, nc), bool)), S, 0).reshape(T, -1)
    p, q = np.divmod(S.argmax(1), nc)
    est = _link(p, q, D, causal)

    # the tracker cannot know which track is "A": name the tracks to match the ground truth
    if D[est[:, 0], gt[:, 1]].sum() + D[est[:, 1], gt[:, 0]].sum() < \
            D[est[:, 0], gt[:, 0]].sum() + D[est[:, 1], gt[:, 1]].sum():
        est = est[:, ::-1].copy()

    heat = np.zeros((T, 2, nc), np.float32)
    px = np.zeros(T)
    for t in range(T):
        dA, dB, X = D[est[t, 0]], D[est[t, 1]], P[t]
        u = (dA[:, None] + dB[None, :]) <= (dA[None, :] + dB[:, None])
        M = X * u + (X * ~u).T  # belief oriented so that index a <-> A, b <-> B
        M = M / M.sum()
        heat[t, 0], heat[t, 1] = M.sum(1), M.sum(0)
        lx = np.outer(L[obs[t, 0]], L[obs[t, 1]])
        px[t] = (M * lx / (lx + lx.T)).sum()  # P(w_T = w_x | evidence used by the method)

    err = D[est, gt]
    hyp_ok = np.where(np.isclose(px, 0.5), 0.5, (px > 0.5) == ~swapped)
    return dict(K=2, gt=gt, est=est, est_xy=world.rc[est].astype(float), cov=None, heat=heat,
                px=px, conf=px, ok=hyp_ok.astype(float), truth_y=np.where(swapped, -0.08, 1.08),
                err=err, obs=obs, swapped=swapped, acc=(err == 0).mean(0),
                mean_err=err.mean(0), hyp_acc=float(hyp_ok.mean()))


def _package(world, sim, raw, xy, cov, heat, assign, conf, post=None, perms=None):
    """Unlabelled tracks (K agents) -> tracks named to match the ground truth + all metrics."""
    D, gt = world.D, sim["path"]
    T, K = gt.shape
    Cm = np.array([[D[gt[:, k], raw[:, j]].sum() for j in range(K)] for k in range(K)])
    pi = hungarian(Cm)                                           # agent k <-> raw track pi[k]
    est, est_xy, heat = raw[:, pi], xy[:, pi], heat[:, pi]
    cov = cov[:, pi] if cov is not None else None
    frac = (np.argsort(pi)[assign] == sim["perm"]).mean(1)       # packets matched to the right agent
    swapped = sim["swapped"]
    if K == 2 and post is not None:                              # w_x : packet 1 <- A, packet 2 <- B
        px = post[:, int(np.flatnonzero(perms[:, 0] == pi[0])[0])]
        ok = np.where(np.isclose(px, 0.5), 0.5, (px > 0.5) == ~swapped).astype(float)
        conf, truth_y = px, np.where(swapped, -0.08, 1.08)
    else:
        px, ok, truth_y = None, frac, None
    err = D[est, gt]
    return dict(K=K, gt=gt, est=est, est_xy=est_xy, cov=cov, heat=heat, px=px, conf=conf, ok=ok,
                truth_y=truth_y, err=err, obs=sim["obs"], swapped=swapped, acc=(err == 0).mean(0),
                mean_err=err.mean(0), hyp_acc=float(ok.mean()))


def analyse_kf(world, sim, kf):
    """Kalman result -> snapped cells, Gaussian belief maps, association metrics."""
    xy = kf["x"][:, :, :2]                                       # (T, K, 2) continuous (row, col)
    fc = world.free_cells
    cen = world.rc[fc].astype(float)
    raw = fc[((xy[:, :, None, :] - cen[None, None]) ** 2).sum(-1).argmin(-1)]   # nearest free cell
    cov = kf["P"][:, :, :2, :2]
    diff = cen[None, None] - xy[:, :, None, :]                   # Gaussian belief over the cells
    inv = np.linalg.inv(cov + 0.12 * np.eye(2))
    md = np.einsum("tkmi,tkij,tkmj->tkm", diff, inv, diff)
    dens = np.exp(-0.5 * (md - md.min(-1, keepdims=True)))
    dens /= dens.sum(-1, keepdims=True)
    heat = np.zeros(xy.shape[:2] + (world.n,), np.float32)
    heat[:, :, fc] = dens
    return _package(world, sim, raw, xy, cov, heat, kf["assign"], kf["conf"], kf["post"], kf["perms"])


# --------------------------------------------------------------------- experiments
def case_spec(case):
    """A test-case name or an explicit flat tuple ((r,c) start A, goal A, start B, goal B, ...)."""
    if isinstance(case, str):
        return TEST_CASES[case]
    return tuple((int(r), int(c)) for r, c in case)


def validate_positions(world, spec):
    """Error message (or None) for the start / goal cells of the agents."""
    cells, K = [], len(spec) // 2
    names = [f"{kind} {NAMES[k]}" for k in range(K) for kind in ("Start", "Goal")]
    for nm, (r, c) in zip(names, spec):
        if not (0 <= r < world.R and 0 <= c < world.C):
            return f"{nm} ({r}, {c}) is outside the grid (rows 0-{world.R - 1}, cols 0-{world.C - 1})"
        if world.wall[world.idx((r, c))]:
            return f"{nm} ({r}, {c}) is an obstacle"
        cells.append(world.idx((r, c)))
    if len(set(cells[0::2])) < K:
        return "All start cells must be different"
    for k in range(K):
        if world.dist_to(cells[2 * k + 1])[cells[2 * k]] >= 10 ** 6:
            return f"Agent {NAMES[k]}: the goal cannot be reached from the start"
    return None


def make_sim(world, case, es, em, seed, shuffle=True, sigma=0.8):
    rng = np.random.default_rng(seed)
    spec = case_spec(case)
    err = validate_positions(world, spec)
    if err:
        raise ValueError(err)
    cells = [world.idx(x) for x in spec]
    starts, goals = cells[0::2], cells[1::2]
    sim = simulate(world, starts, goals, em, es, rng, shuffle, sigma)
    sim.update(starts=tuple(starts), goals=tuple(goals), sigma=sigma)
    return sim


def infer(world, sim, es, n, seed, method, em=0.1, pf_pos=True):
    K = sim["path"].shape[1]
    if method == "kalman":
        res = analyse_kf(world, sim, kalman_track(sim, em))
    elif method == "particle" and K != 2:
        est, heat, assign, conf = particle_filter_multi(
            world, sim["obs"], es, n, np.random.default_rng(seed + 1),
            sim["meas"] if pf_pos else None, sim["sigma"])
        res = _package(world, sim, est, world.rc[est].astype(float), None, heat, assign, conf)
    else:
        if K != 2:
            raise ValueError("HMM filtering / smoothing track 2 agents - use the particle filter "
                             "or the Kalman filter for more agents")
        if method == "filter":
            res = analyse(world, sim, hmm_filter(world, sim["obs"], es), es, True)
        elif method == "particle":
            P = particle_filter(world, sim["obs"], es, n, np.random.default_rng(seed + 1))
            res = analyse(world, sim, P, es, True)
        else:
            res = analyse(world, sim, hmm_smooth(world, sim["obs"], es), es, False)
    res.update(starts=sim["starts"], goals=sim["goals"], method=method, meas=sim["meas"])
    return res


def run_experiment(world, case, es, em, n, seed, shuffle=True, method="particle", sigma=0.8, pf_pos=True):
    return infer(world, make_sim(world, case, es, em, seed, shuffle, sigma), es, n, seed, method, em, pf_pos)


def compare_methods(world, case, es, em, n, seed, shuffle=True, sigma=0.8, pf_pos=True):
    """Run all methods on the SAME simulated record and show overall percentage accuracy."""
    sim = make_sim(world, case, es, em, seed, shuffle, sigma)
    K = sim["path"].shape[1]

    lines = [
        "method                mean error     path accuracy    assoc",
        "----------------------------------------------------------"
    ]

    for name, key in METHODS.items():
        if K != 2 and key not in ("kalman", "particle"):
            continue

        r = infer(world, sim, es, n, seed, key, em, pf_pos)

        # Overall metrics across all agents and all time steps
        mean_error = float(np.mean(r["err"]))
        accuracy = float((r["err"] == 0).mean()) * 100.0
        association = float(r["hyp_acc"]) * 100.0

        lines.append(
            f"{METHOD_SHORT[key]:20s}  "
            f"{mean_error:6.2f} cells     "
            f"{accuracy:6.1f}%       "
            f"{association:6.1f}%"
        )

    if K != 2:
        lines.append("(only particle filtering and the Kalman filter track more than 2 agents)")
        lines.append("particle filter uses " + ("position packets" if pf_pos else "wall words"))
    else:
        lines.append("(HMM methods use the wall words, Kalman the position packets)")

    return "\n".join(lines)


# ------------------------------------------------------------------------ GUI
def launch_gui():
    import tkinter as tk
    from tkinter import ttk

    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap, LinearSegmentedColormap, to_rgb
    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse

    # ---- theme (edit THEMES / THEME at the top of the file) ----------------------------------
    T = THEMES[THEME]
    BG, PANEL, FIELD = T["BG"], T["PANEL"], T["FIELD"]
    FG, MUTED, ACC = T["FG"], T["MUTED"], T["ACC"]
    WALL, FREE, GRID = T["WALL"], T["FREE"], T["GRID"]
    COL = T["COL"]                                   # agents A..J
    GOOD, BAD, GOLD = T["GOOD"], T["BAD"], T["GOLD"]
    INK, LINE = T["MARK_INK"], T["LINE"]             # letter colour inside markers / helper lines
    SUB = 4  # animation sub-steps between two time steps
    FONT, FONT_B, MONO = ("Helvetica", 10), ("Helvetica", 10, "bold"), ("Courier", 9)

    def heat_cmap(color):
        r, g, b = to_rgb(color)
        c = LinearSegmentedColormap.from_list("h", [(r, g, b, 0.0), (r, g, b, 0.85)])
        c.set_bad((0, 0, 0, 0))
        return c

    class Blit:
        """Redraw only the moving artists between two full redraws."""

        def __init__(self, canvas):
            self.c, self.bg, self.art = canvas, None, []
            canvas.mpl_connect("draw_event", self._on_draw)

        def add(self, a):
            a.set_animated(True)
            self.art.append(a)
            return a

        def clear(self):
            self.art, self.bg = [], None

        def _on_draw(self, _):
            self.bg = self.c.copy_from_bbox(self.c.figure.bbox)
            self._paint()

        def _paint(self):
            for a in self.art:
                self.c.figure.draw_artist(a)

        def update(self):
            if self.bg is None:
                self.c.draw()
                return
            self.c.restore_region(self.bg)
            self._paint()
            self.c.blit(self.c.figure.bbox)

    def ival(var, default=0):
        try:
            return int(var.get())
        except Exception:
            return default

    class App:
        def __init__(self, root):
            self.root, self.world = root, World(MAP)
            self.res, self.k, self.job, self.paused, self.sub = None, 0, None, False, SUB
            self.axs, self._layout_K, self.dyn = None, None, {}
            root.title("Multi-agent tracking lab - HMM / particle / smoothing / Kalman")
            try:
                root.geometry(f"1650x{min(960, root.winfo_screenheight() - 70)}")
            except Exception:
                root.geometry("1650x900")
            root.configure(bg=BG)
            self._style()

            self.case = tk.StringVar(value=list(TEST_CASES)[0])
            self.method = tk.StringVar(value="Smoothing (forward-backward)")
            self.es, self.em = tk.DoubleVar(value=0.05), tk.DoubleVar(value=0.10)
            self.sigma = tk.DoubleVar(value=0.8)
            self.n, self.speed = tk.IntVar(value=3000), tk.IntVar(value=260)
            self.seed = tk.IntVar(value=7)
            self.shuffle, self.motion = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
            self.pf_pos = tk.BooleanVar(value=True)
            self.agents = tk.IntVar(value=2)
            self.rows_v, self.cols_v = tk.IntVar(value=self.world.R), tk.IntVar(value=self.world.C)
            self.nobs_v, self.map_seed = tk.IntVar(value=int(self.world.wall.sum())), tk.IntVar(value=1)
            self.place = tk.StringVar(value="off")
            self.pos = {f"{kind}{k}": (tk.IntVar(value=0), tk.IntVar(value=0))
                        for k in range(MAXK) for kind in ("s", "g")}
            self.spins = []
            self._load_preset(list(TEST_CASES)[0])

            side = tk.Frame(root, bg=PANEL, padx=14, pady=12, highlightthickness=1,
                            highlightbackground=GRID)
            side.pack(side="left", fill="y", padx=(8, 4), pady=8)
            tk.Label(side, text="TRACKING LAB", bg=PANEL, fg=ACC,
                     font=("Helvetica", 15, "bold")).pack(anchor="w")
            tk.Label(side, text="multi-agent  |  unknown start & goal  |  variable grid", bg=PANEL,
                     fg=MUTED, font=FONT).pack(anchor="w", pady=(0, 8))
            nb = ttk.Notebook(side)
            nb.pack(fill="x")
            t_run = tk.Frame(nb, bg=PANEL, padx=6, pady=6)
            t_map = tk.Frame(nb, bg=PANEL, padx=6, pady=6)
            nb.add(t_run, text="  Tracking  ")
            nb.add(t_map, text="  Map & agents  ")
            self._build_run_tab(t_run)
            self._build_map_tab(t_map)
            t_l5 = tk.Frame(nb, bg=PANEL, padx=6, pady=6)
            nb.add(t_l5, text="  Lab 5  ")
            self.nb_side = nb
            self._build_l5_tab(t_l5)
            nb.bind("<<NotebookTabChanged>>", self._tab_changed)

            btn = tk.Frame(side, bg=PANEL)
            btn.pack(anchor="w", pady=(10, 4))
            for i, (text, cmd) in enumerate((("Start", self.start), ("Pause / Resume", self.pause),
                                             ("Reset", self.reset))):
                self._button(btn, text, cmd).grid(row=0, column=i, padx=3)
            btn2 = tk.Frame(side, bg=PANEL)
            btn2.pack(anchor="w", pady=2)
            self._button(btn2, "New seed + Start", self.new_seed).grid(row=0, column=0, padx=3)
            self._button(btn2, "Compare methods", self.compare).grid(row=0, column=1, padx=3)
            self.status = tk.StringVar(value="Choose a method and press Start.")
            tk.Label(side, textvariable=self.status, justify="left", anchor="nw", bg=FIELD,
                     fg=FG, font=MONO, wraplength=330, padx=8, pady=6).pack(anchor="w", pady=10, fill="x")

            self.fig = Figure(figsize=(12.4, 8.0), dpi=100, facecolor=BG)
            self.canvas = FigureCanvasTkAgg(self.fig, master=root)
            self.canvas.get_tk_widget().pack(side="right", fill="both", expand=True)
            self.canvas.get_tk_widget().configure(bg=BG)
            self.canvas.mpl_connect("button_press_event", self._on_click)
            self.blit = Blit(self.canvas)
            self._build_pos_rows()
            self._fix_positions(range(MAXK))
            self._load_preset(list(TEST_CASES)[0])
            self._method_changed()
            self._map_info()
            self.reset()

        # ------------------------------------------------------------- widgets
        def _style(self):
            try:
                st = ttk.Style()
                st.theme_use("clam")
                st.configure("TCombobox", fieldbackground=FIELD, background=FIELD, foreground=FG,
                             arrowcolor=FG, bordercolor=GRID, lightcolor=FIELD, darkcolor=FIELD)
                st.map("TCombobox", fieldbackground=[("readonly", FIELD)],
                       foreground=[("readonly", FG)], selectbackground=[("readonly", FIELD)],
                       selectforeground=[("readonly", FG)])
                st.configure("TSpinbox", fieldbackground=FIELD, background=FIELD, foreground=FG,
                             arrowcolor=FG)
                st.configure("TCheckbutton", background=PANEL, foreground=FG)
                st.map("TCheckbutton", background=[("active", PANEL)])
                st.configure("TRadiobutton", background=PANEL, foreground=FG)
                st.map("TRadiobutton", background=[("active", PANEL)])
                st.configure("TNotebook", background=PANEL, borderwidth=0)
                st.configure("TNotebook.Tab", background=FIELD, foreground=MUTED, padding=(10, 4))
                st.map("TNotebook.Tab", background=[("selected", ACC)],
                       foreground=[("selected", T["TAB_SEL_FG"])])
                self.root.option_add("*TCombobox*Listbox.background", FIELD)
                self.root.option_add("*TCombobox*Listbox.foreground", FG)
            except Exception:
                pass

        def _label(self, parent, text, pack=True, fg=MUTED):
            lb = tk.Label(parent, text=text, bg=PANEL, fg=fg, font=FONT)
            if pack:
                lb.pack(anchor="w")
            return lb

        def _button(self, parent, text, cmd):
            return tk.Button(parent, text=text, command=cmd, bg=ACC, fg=T["BTN_FG"], relief="flat",
                             activebackground=T["ACC_HOVER"], activeforeground=T["BTN_FG"],
                             font=FONT_B, padx=9, pady=4, bd=0, cursor="hand2")

        def _slider(self, parent, text, var, lo, hi, res):
            self._label(parent, text)
            tk.Scale(parent, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal",
                     length=300, bg=PANEL, fg=FG, troughcolor=FIELD, highlightthickness=0,
                     activebackground=ACC, bd=0).pack(anchor="w")

        def _build_run_tab(self, tab):
            self._label(tab, "Method")
            cb = ttk.Combobox(tab, textvariable=self.method, values=list(METHODS),
                              state="readonly", width=34)
            cb.pack(anchor="w", pady=(0, 2))
            cb.bind("<<ComboboxSelected>>", lambda e: self._method_changed())
            self.note = tk.Label(tab, text="", bg=PANEL, fg=GOLD, font=MONO, justify="left",
                                 wraplength=320)
            self.note.pack(anchor="w", pady=(0, 6))
            self._label(tab, "Test case (default 4 x 16 map)")
            cc = ttk.Combobox(tab, textvariable=self.case, values=list(TEST_CASES) + [CUSTOM],
                              state="readonly", width=34)
            cc.pack(anchor="w", pady=(0, 4))
            cc.bind("<<ComboboxSelected>>", lambda e: self._case_changed())
            self._slider(tab, "Sensor error  e_s  (wall word)", self.es, 0, 0.4, 0.01)
            self._slider(tab, "Movement error  e_m", self.em, 0, 0.6, 0.01)
            self._slider(tab, "Position noise  sigma_z  (Kalman packets)", self.sigma, 0.1, 3.0, 0.1)
            self._slider(tab, "Animation delay per step (ms)", self.speed, 60, 900, 10)
            row = tk.Frame(tab, bg=PANEL)
            row.pack(anchor="w", pady=4)
            self._label(row, "Particles", pack=False).grid(row=0, column=0, sticky="w")
            ttk.Spinbox(row, textvariable=self.n, from_=200, to=50000, increment=500,
                        width=8).grid(row=0, column=1, padx=8)
            self._label(row, "Seed", pack=False).grid(row=1, column=0, sticky="w")
            ttk.Spinbox(row, textvariable=self.seed, from_=0, to=10 ** 6, width=8
                        ).grid(row=1, column=1, padx=8, pady=3)
            for text, var in (("Random packet order each step", self.shuffle),
                              ("Particle filter, 3-10 agents: use position packets", self.pf_pos),
                              ("Smooth marker motion", self.motion)):
                ttk.Checkbutton(tab, text=text, variable=var).pack(anchor="w")

        def _build_map_tab(self, tab):
            self._label(tab, "Grid size & obstacles", fg=ACC)
            g = tk.Frame(tab, bg=PANEL)
            g.pack(anchor="w", pady=(2, 4))
            for i, (text, var, lo, hi) in enumerate((("Rows", self.rows_v, 2, MAX_R),
                                                     ("Cols", self.cols_v, 3, MAX_C),
                                                     ("Obstacles", self.nobs_v, 0, MAX_R * MAX_C - 4))):
                self._label(g, text, pack=False).grid(row=0, column=2 * i, padx=(0, 3))
                ttk.Spinbox(g, textvariable=var, from_=lo, to=hi, width=4).grid(row=0, column=2 * i + 1,
                                                                                padx=(0, 8))
            b = tk.Frame(tab, bg=PANEL)
            b.pack(anchor="w", pady=2)
            for i, (text, cmd) in enumerate((("Apply size", self._apply_size),
                                             ("Random map", self._random_map),
                                             ("Clear", self._clear_map),
                                             ("Default", self._default_map))):
                self._button(b, text, cmd).grid(row=0, column=i, padx=2)
            self.map_lbl = tk.Label(tab, text="", bg=PANEL, fg=GOLD, font=MONO, justify="left",
                                    wraplength=320)
            self.map_lbl.pack(anchor="w", pady=(4, 6))
            self._label(tab, "Agents", fg=ACC)
            ar = tk.Frame(tab, bg=PANEL)
            ar.pack(anchor="w")
            self._label(ar, "Number of agents (2-10)", pack=False).grid(row=0, column=0)
            ttk.Spinbox(ar, textvariable=self.agents, from_=2, to=MAXK, width=4,
                        command=self._agents_changed).grid(row=0, column=1, padx=8)
            self.agent_note = tk.Label(tab, text="", bg=PANEL, fg=GOLD, font=MONO, justify="left",
                                       wraplength=320)
            self.agent_note.pack(anchor="w")
            self._label(tab, "Start / goal cell  (or pick a radio, then click the map)")
            self.pos_frame = tk.Frame(tab, bg=PANEL)
            self.pos_frame.pack(anchor="w", pady=4)
            for text, val in (("Edit obstacles: click a cell to toggle", "wall"),
                              ("click-to-place off", "off")):
                ttk.Radiobutton(tab, text=text, value=val, variable=self.place).pack(anchor="w")

        def _build_pos_rows(self):
            for ch in self.pos_frame.winfo_children():
                ch.destroy()
            self.spins = []
            w = self.world
            for k in range(max(2, min(ival(self.agents, 2), MAXK))):
                tk.Label(self.pos_frame, text=NAMES[k], bg=PANEL, fg=COL[k],
                         font=FONT_B).grid(row=k, column=0, padx=(0, 6))
                for j, (kind, label) in enumerate((("s", "Start"), ("g", "Goal"))):
                    key = f"{kind}{k}"
                    base = 1 + 3 * j
                    ttk.Radiobutton(self.pos_frame, text=label, value=key, variable=self.place,
                                    width=6).grid(row=k, column=base, sticky="w")
                    for i, (var, hi) in enumerate(((self.pos[key][0], w.R - 1),
                                                   (self.pos[key][1], w.C - 1))):
                        sp = ttk.Spinbox(self.pos_frame, textvariable=var, from_=0, to=hi, width=3,
                                         command=self._edited)
                        sp.grid(row=k, column=base + 1 + i, padx=2, pady=1)
                        sp.bind("<Return>", lambda e: self._edited())
                        sp.bind("<FocusOut>", lambda e: self._edited())
                        self.spins.append((sp, i))

        def _update_bounds(self):
            for sp, i in self.spins:
                sp.configure(to=(self.world.R if i == 0 else self.world.C) - 1)

        # --------------------------------------------------------- map editing
        def _map_info(self):
            w = self.world
            obst, free = int(w.wall.sum()), int((~w.wall).sum())
            txt = f"{w.R} x {w.C} grid | obstacles {obst} | free cells {free}"
            if w.n * w.n > 25000:
                txt += f"\nexact HMM joint grid: {w.n * w.n:,} states (slower)"
            self.map_lbl.config(text=txt)

        def _set_world(self, world):
            self.world = world
            self.rows_v.set(world.R)
            self.cols_v.set(world.C)
            self.nobs_v.set(int(world.wall.sum()))
            self._update_bounds()
            self._map_info()

        def _after_map_change(self, reposition=False):
            self._fix_positions(range(MAXK) if reposition else range(ival(self.agents, 2)),
                                force=reposition)
            self._mark_custom()
            self._preview()

        def _apply_size(self):
            R = int(np.clip(ival(self.rows_v, 4), 2, MAX_R))
            C = int(np.clip(ival(self.cols_v, 16), 3, MAX_C))
            old = self.world.wall.reshape(self.world.R, self.world.C)
            wall = np.zeros((R, C), bool)
            r0, c0 = min(R, old.shape[0]), min(C, old.shape[1])
            wall[:r0, :c0] = old[:r0, :c0]
            self._set_world(World(walls_to_rows(wall)))
            self._after_map_change()

        def _random_map(self):
            R = int(np.clip(ival(self.rows_v, 4), 2, MAX_R))
            C = int(np.clip(ival(self.cols_v, 16), 3, MAX_C))
            seed = ival(self.map_seed, 1)
            wall = random_map(R, C, ival(self.nobs_v, 0), np.random.default_rng(seed))
            self.map_seed.set(seed + 1)
            self._set_world(World(walls_to_rows(wall)))
            self._after_map_change(reposition=True)

        def _clear_map(self):
            self._set_world(World(walls_to_rows(np.zeros((self.world.R, self.world.C), bool))))
            self._after_map_change()

        def _default_map(self):
            self._set_world(World(MAP))
            name = self.case.get() if self.case.get() in TEST_CASES else list(TEST_CASES)[0]
            self.case.set(name)
            self._load_preset(name)
            self._after_map_change()

        def _toggle_wall(self, r, c):
            w = self.world
            for k in range(MAXK):
                for kind in ("s", "g"):
                    if self._rc(f"{kind}{k}") == (r, c) and k < ival(self.agents, 2):
                        self.status.set(f"({r}, {c}) is a start / goal cell - move it first")
                        return
            wall = w.wall.reshape(w.R, w.C).copy()
            wall[r, c] = not wall[r, c]
            if (~wall).sum() < 4:
                return
            self._set_world(World(walls_to_rows(wall)))
            self._after_map_change()

        # ------------------------------------------------------- positions / agents
        def _rc(self, key):
            try:
                return int(self.pos[key][0].get()), int(self.pos[key][1].get())
            except Exception:  # empty / non-numeric entry
                return (-1, -1)

        def _cell(self, key):
            r, c = self._rc(key)
            w = self.world
            if 0 <= r < w.R and 0 <= c < w.C and not w.wall[w.idx((r, c))]:
                return w.idx((r, c))
            return None

        def _k_eff(self):
            return int(np.clip(ival(self.agents, 2), 2, MAXK)) if METHODS[self.method.get()] in ("kalman", "particle") else 2

        def _spec(self):
            return tuple(self._rc(f"{kind}{k}") for k in range(self._k_eff()) for kind in ("s", "g"))

        def _cells(self):
            K = self._k_eff()
            return [self._cell(f"s{k}") for k in range(K)], [self._cell(f"g{k}") for k in range(K)]

        def _load_preset(self, name):
            for k, (r, c) in enumerate(TEST_CASES[name]):
                key = ("s", "g")[k % 2] + str(k // 2)
                self.pos[key][0].set(r)
                self.pos[key][1].set(c)

        def _agent_ok(self, k, taken):
            s, g = self._cell(f"s{k}"), self._cell(f"g{k}")
            return (s is not None and g is not None and s != g and s not in taken
                    and self.world.dist_to(g)[s] < 10 ** 6)

        def _auto_positions(self, k, taken, rng):
            w = self.world
            free = [c for c in w.free_cells if c not in taken]
            if not free:
                return
            s = int(rng.choice(free))
            d = w.dist_to(s)
            reach = [c for c in w.free_cells if d[c] < 10 ** 6 and c != s]
            if not reach:
                return
            dm = max(d[c] for c in reach)
            far = [c for c in reach if d[c] >= max(1, 0.5 * dm)]
            g = int(rng.choice(far))
            self.pos[f"s{k}"][0].set(int(w.rc[s][0]))
            self.pos[f"s{k}"][1].set(int(w.rc[s][1]))
            self.pos[f"g{k}"][0].set(int(w.rc[g][0]))
            self.pos[f"g{k}"][1].set(int(w.rc[g][1]))

        def _fix_positions(self, which, force=False):
            """Give every agent in `which` a valid start / goal (random where invalid)."""
            rng = np.random.default_rng(ival(self.map_seed, 1) * 7 + 3)
            taken = set()
            for k in range(MAXK):
                if k in which and not force and self._agent_ok(k, taken):
                    taken.add(self._cell(f"s{k}"))
                elif k in which:
                    self._auto_positions(k, taken, rng)
                    if self._cell(f"s{k}") is not None:
                        taken.add(self._cell(f"s{k}"))
                elif self._cell(f"s{k}") is not None:
                    taken.add(self._cell(f"s{k}"))

        def _agents_changed(self):
            self._build_pos_rows()
            self._fix_positions(range(ival(self.agents, 2)))
            self._method_changed()

        def _mark_custom(self):
            cur = self.case.get()
            first2 = tuple(self._rc(f"{kind}{k}") for k in range(2) for kind in ("s", "g"))
            if not (cur in TEST_CASES and self.world.rows_str == MAP and first2 == TEST_CASES[cur]):
                self.case.set(CUSTOM)

        def _case_changed(self):
            name = self.case.get()
            if name in TEST_CASES:
                if self.world.rows_str != MAP:
                    self._set_world(World(MAP))
                self._load_preset(name)
                self._fix_positions(range(2, MAXK))
            self._preview()

        def _edited(self):
            self._mark_custom()
            self._preview()

        def _method_changed(self):
            key = METHODS[self.method.get()]
            self.note.config(text={
                "filter": "P(x_T^a, x_T^b, w_T | e_1:T)   (2 agents)",
                "particle": "2 agents: joint PF, sums w_x + w_y   [N particles]\n3-10 agents: one PF per agent + Hungarian packet assignment",
                "smooth": "P(x_T^a, x_T^b, w_T | e_1:t),  T < t   (2 agents)",
                "kalman": "KF per agent, x=[r c vr vc], packets z=N(x, sigma_z^2)\n"
                          "packet assignment: all K! (K<=5) or Hungarian  (2-10 agents)",
            }[key])
            extra = ival(self.agents, 2) > 2
            self.agent_note.config(
                text=("Agents C.. are used only by the Kalman filter" if extra and key != "kalman"
                      else ""))
            self._build_pos_rows()
            self._preview()

        def _preview(self):
            """Show the chosen start / goal cells (and the shortest paths) before running."""
            if self.job:
                return
            self.res, self.paused = None, False
            self._setup_axes()
            err = validate_positions(self.world, self._spec())
            self.status.set("Position error: " + err if err else "Ready - press Start.")
            self.canvas.draw_idle()

        def _on_click(self, ev):
            key = self.place.get()
            if key == "off" or self.job or ev.inaxes is None or ev.xdata is None:
                return
            if self.gt_ax is None or not any(ev.inaxes is a for a in self.gt_ax + self.cal_ax):
                return
            w = self.world
            c, r = int(round(ev.xdata)), int(round(ev.ydata))
            if not (0 <= r < w.R and 0 <= c < w.C):
                return
            if key == "wall":
                self._toggle_wall(r, c)
                return
            if w.wall[r * w.C + c]:
                return
            self.pos[key][0].set(r)
            self.pos[key][1].set(c)
            order = [f"{kind}{k}" for k in range(ival(self.agents, 2)) for kind in ("s", "g")]
            i = order.index(key) if key in order else len(order) - 1
            self.place.set(order[i + 1] if i + 1 < len(order) else "off")  # next target
            self._edited()

        def _case_tag(self):
            return self.case.get()[0] if self.case.get() in TEST_CASES else "custom"

        # ------------------------------------------------------------- drawing
        def _xy(self, cells):
            rc = self.world.rc[np.atleast_1d(cells)]
            return rc[:, 1].astype(float), rc[:, 0].astype(float)

        def _background(self, ax):
            w = self.world
            ax.set_facecolor(FREE)
            ax.imshow(np.where(w.wall.reshape(w.R, w.C), 0.0, 1.0),
                      cmap=ListedColormap([WALL, FREE]), vmin=0, vmax=1,
                      extent=(-0.5, w.C - 0.5, w.R - 0.5, -0.5), zorder=0)
            ax.set_xticks(np.arange(-0.5, w.C, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, w.R, 1), minor=True)
            ax.grid(which="minor", color=GRID, lw=0.8)
            ax.set_xticks(range(w.C))
            ax.set_yticks(range(w.R))
            ax.tick_params(labelsize=7, length=0, colors=MUTED)
            for sp in ax.spines.values():
                sp.set_color(GRID)
            ax.set_xlim(-0.5, w.C - 0.5)
            ax.set_ylim(w.R - 0.5, -0.5)
            ax.set_aspect("auto")

        def _style_plot(self, ax, title):
            ax.set_facecolor(PANEL)
            ax.set_title(title, fontsize=10, color=FG, loc="left")
            ax.tick_params(labelsize=7, colors=MUTED)
            ax.grid(color=GRID, lw=0.6)
            for sp in ax.spines.values():
                sp.set_color(GRID)

        def _ensure_layout(self, K):
            if self.axs is not None and self._layout_K == K:
                return
            self.fig.clear()
            if K == 2:  # one ground-truth and one calculated map per agent (4 graphs)
                gs = self.fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.82], left=0.035, right=0.99,
                                           top=0.95, bottom=0.07, hspace=0.46, wspace=0.07)
                a = [[self.fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(3)]
                self.gt_ax, self.cal_ax = [a[0][0], a[1][0]], [a[0][1], a[1][1]]
                self.hyp_ax, self.err_ax = a[2][0], a[2][1]
            else:       # all agents share one ground-truth map and one calculated map
                gs = self.fig.add_gridspec(2, 2, height_ratios=[1.45, 1], left=0.035, right=0.99,
                                           top=0.95, bottom=0.07, hspace=0.30, wspace=0.07)
                g, c = self.fig.add_subplot(gs[0, 0]), self.fig.add_subplot(gs[0, 1])
                self.gt_ax, self.cal_ax = [g] * K, [c] * K
                self.hyp_ax, self.err_ax = self.fig.add_subplot(gs[1, 0]), self.fig.add_subplot(gs[1, 1])
            self.axs, self._layout_K = True, K

        def reset(self):
            if self.job:
                self.root.after_cancel(self.job)
            self.job, self.res, self.k, self.paused = None, None, 0, False
            self._setup_axes()
            self.status.set("Choose a method and press Start.")
            self.canvas.draw_idle()

        def _setup_axes(self):
            r, w = self.res, self.world
            K = r["gt"].shape[1] if r is not None else self._k_eff()
            self._ensure_layout(K)
            self.blit.clear()
            self.dyn = {}
            uniq = []
            for ax in self.gt_ax + self.cal_ax:
                if not any(ax is u for u in uniq):
                    uniq.append(ax)
            for ax in uniq:
                ax.clear()
                self._background(ax)
            starts, goals = (r["starts"], r["goals"]) if r is not None else self._cells()
            method = r["method"] if r is not None else METHODS[self.method.get()]
            for k in range(K):
                for ax in (self.gt_ax[k], self.cal_ax[k]):
                    if starts[k] is not None:
                        sx, sy = self._xy(starts[k])
                        ax.plot(sx, sy, "o", ms=15, mfc=COL[k], mec="white", mew=1.4, zorder=2)
                        ax.text(sx[0], sy[0], NAMES[k], ha="center", va="center", fontsize=7,
                                color=INK, weight="bold", zorder=3)
                    if goals[k] is not None:
                        gx, gy = self._xy(goals[k])
                        ax.plot(gx, gy, "*", ms=19, mfc=GOLD, mec=COL[k], mew=1.6, zorder=2)
                if (r is None and starts[k] is not None and goals[k] is not None
                        and w.dist_to(goals[k])[starts[k]] < 10 ** 6):   # preview shortest path
                    px_, py_ = self._xy(w.shortest_path(starts[k], goals[k]))
                    self.gt_ax[k].plot(px_, py_, "--", color=COL[k], lw=2, alpha=0.45, zorder=1)
            if K == 2:
                for k in (0, 1):
                    self.gt_ax[k].set_title(f"Agent {NAMES[k]} - ground truth", fontsize=10.5,
                                            color=COL[k], weight="bold", loc="left")
                    self.cal_ax[k].set_title(f"Agent {NAMES[k]} - calculated", fontsize=10.5,
                                             color=COL[k], weight="bold", loc="left")
            else:
                self.gt_ax[0].set_title(f"Ground truth - {K} agents", fontsize=10.5, color=FG,
                                        weight="bold", loc="left")
                self.cal_ax[0].set_title(f"Calculated - {METHOD_SHORT[method]}", fontsize=10.5,
                                         color=FG, weight="bold", loc="left")
            for k in range(K):
                d = {}
                ax = self.gt_ax[k]  # ground truth panel
                d["gt_tr"] = self.blit.add(ax.add_collection(LineCollection([], lw=4.5, zorder=4,
                                                                            capstyle="round")))
                d["gt_glow"] = self.blit.add(ax.plot([], [], "o", ms=30, mfc=COL[k], mec="none",
                                                     alpha=0.25, zorder=5)[0])
                d["gt_dot"] = self.blit.add(ax.plot([], [], "o", ms=17, mfc=COL[k], mec="white",
                                                    mew=1.8, zorder=6)[0])
                d["gt_txt"] = self.blit.add(ax.text(0, 0, NAMES[k], ha="center", va="center",
                                                    fontsize=8, color=INK, weight="bold", zorder=7,
                                                    visible=False))
                ax = self.cal_ax[k]  # calculated panel
                d["heat"] = ax.imshow(np.ma.masked_all((w.R, w.C)), cmap=heat_cmap(COL[k]),
                                      vmin=0, vmax=1, zorder=1,
                                      extent=(-0.5, w.C - 0.5, w.R - 0.5, -0.5))
                ax.set_aspect("auto")
                d["es_tr"] = self.blit.add(ax.add_collection(LineCollection(
                    [], lw=2.8, zorder=4, linestyles="--", capstyle="round")))
                d["ghost"] = self.blit.add(ax.plot([], [], "o", ms=22, mfc="none", mec=LINE,
                                                   mew=1.2, alpha=0.6, zorder=5)[0])
                d["link"] = self.blit.add(ax.plot([], [], ":", color=LINE, lw=1.2,
                                                  alpha=0.7, zorder=5)[0])
                d["cov"] = self.blit.add(ax.add_patch(Ellipse((0, 0), 0.1, 0.1, fill=False,
                                                              ec=COL[k], lw=1.8, zorder=6,
                                                              visible=False)))
                d["es_glow"] = self.blit.add(ax.plot([], [], "s", ms=26, mfc=COL[k], mec="none",
                                                     alpha=0.25, zorder=6)[0])
                d["es_dot"] = self.blit.add(ax.plot([], [], "s", ms=13, mfc=COL[k], mec="white",
                                                    mew=1.8, zorder=7)[0])
                self.dyn[k] = d

            # bottom row: data association and localisation error
            Tn = len(r["gt"]) if r else 2
            ax = self.hyp_ax
            ax.clear()
            self._style_plot(ax, "P(w_T = w_x)   dot: right / wrong decision   triangle: truth"
                             if K == 2 else "Data association: posterior of the chosen assignment")
            ax.set_xlim(-0.5, Tn - 0.5)
            ax.set_ylim(-0.15, 1.15)
            ax.axhline(0.5 if K == 2 else 1.0 / factorial(K) if K <= 5 else 0.0, color=MUTED, lw=0.8, ls="--")
            ax.set_xlabel("time step T", fontsize=8, color=MUTED)
            self.hyp_line, = ax.plot([], [], "-", color=ACC, lw=1.8)
            self.hyp_pts = ax.scatter([], [], s=34, zorder=3)
            self.hyp_true = ax.scatter([], [], s=28, marker="^", color=GOLD, zorder=3)
            self.hyp_cur = ax.axvline(0, color=LINE, lw=0.9, alpha=0.35)

            ax = self.err_ax
            ax.clear()
            self._style_plot(ax, "Localisation error  (Manhattan distance, cells)")
            ax.set_xlim(-0.5, Tn - 0.5)
            ymax = (r["err"].max() if r else 2) + 0.7
            ax.set_ylim(-0.3, max(ymax, 2.5))
            ax.set_xlabel("time step T", fontsize=8, color=MUTED)
            self.err_line = [ax.plot([], [], "-o", color=COL[k], ms=3, lw=1.6,
                                     label=f"agent {NAMES[k]}")[0] for k in range(K)]
            ax.legend(loc="upper right", fontsize=7, facecolor=PANEL, edgecolor=GRID,
                      labelcolor=MUTED, ncol=1 if K <= 3 else 2 if K <= 6 else 3)
            self.err_cur = ax.axvline(0, color=LINE, lw=0.9, alpha=0.35)

        def _trail(self, lc, pts, color):
            if len(pts) < 2:
                lc.set_segments([])
                return
            pts = np.asarray(pts)
            segs = np.stack([pts[:-1], pts[1:]], 1)
            a = 0.12 + 0.83 * (np.arange(len(segs)) / max(len(segs) - 1, 1)) ** 1.6
            rgba = np.tile(to_rgb(color) + (1.0,), (len(segs), 1))
            rgba[:, 3] = a
            lc.set_segments(segs)
            lc.set_color(rgba)

        def _place(self, k, T, s):
            """Update the moving artists for time T, sub-step s (1..SUB)."""
            r = self.res
            frac = s / self.sub
            e = frac * frac * (3 - 2 * frac)  # smoothstep easing
            prev = max(T - 1, 0)
            d = self.dyn[k]
            gx, gy = self._xy(r["gt"][: T + 1, k])
            ex, ey = r["est_xy"][: T + 1, k, 1], r["est_xy"][: T + 1, k, 0]
            lerp = lambda xs, ys: (xs[prev] + (xs[T] - xs[prev]) * e, ys[prev] + (ys[T] - ys[prev]) * e)
            pg, pe = lerp(gx, gy), lerp(ex, ey)
            tg = list(zip(gx[:T], gy[:T])) + [pg]
            te = list(zip(ex[:T], ey[:T])) + [pe]
            self._trail(d["gt_tr"], tg, COL[k])
            self._trail(d["es_tr"], te, COL[k])
            for key in ("gt_glow", "gt_dot"):
                d[key].set_data([pg[0]], [pg[1]])
            d["gt_txt"].set_position(pg)
            d["gt_txt"].set_visible(True)
            for key in ("es_glow", "es_dot"):
                d[key].set_data([pe[0]], [pe[1]])
            d["ghost"].set_data([pg[0]], [pg[1]])
            d["link"].set_data([pg[0], pe[0]], [pg[1], pe[1]])
            if r["cov"] is not None:  # Kalman: 2-sigma covariance ellipse (x = col, y = row)
                C = r["cov"][T, k] + 0.02 * np.eye(2)
                vals, vecs = np.linalg.eigh(np.array([[C[1, 1], C[0, 1]], [C[0, 1], C[0, 0]]]))
                d["cov"].set_center(pe)
                d["cov"].set_width(4 * np.sqrt(vals[1]))
                d["cov"].set_height(4 * np.sqrt(vals[0]))
                d["cov"].set_angle(float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))))
                d["cov"].set_visible(True)
            else:
                d["cov"].set_visible(False)

        def _discrete(self, T):
            """State that changes once per time step: belief maps, titles, plots, status."""
            r, w = self.res, self.world
            K, Tn, method = r["K"], len(r["gt"]), r["method"]
            cond = {"smooth": f"e_1:t (t={Tn - 1})", "kalman": f"z_1:{T}"}.get(method, f"e_1:{T}")
            for k in range(K):
                h = r["heat"][T, k].reshape(w.R, w.C)
                self.dyn[k]["heat"].set_data(np.ma.masked_where(h < 0.02, h / max(h.max(), 1e-9)))
                if K == 2:
                    self.cal_ax[k].set_title(
                        f"Agent {NAMES[k]} - calculated   P(x_T={T} | {cond})   "
                        f"error = {r['err'][T, k]} cells", fontsize=10.5, color=COL[k],
                        weight="bold", loc="left")
            if K != 2:
                self.cal_ax[0].set_title(
                    f"Calculated - {METHOD_SHORT[method]}   T = {T}   mean error = "
                    f"{r['err'][T].mean():.2f} cells", fontsize=10.5, color=FG, weight="bold", loc="left")
            xs = np.arange(T + 1)
            ok = r["ok"][: T + 1]
            self.hyp_line.set_data(xs, r["conf"][: T + 1])
            self.hyp_pts.set_offsets(np.column_stack([xs, r["conf"][: T + 1]]))
            self.hyp_pts.set_facecolors([GOOD if o == 1 else (BAD if o == 0 else MUTED) for o in ok])
            if r["truth_y"] is not None:
                self.hyp_true.set_offsets(np.column_stack([xs, r["truth_y"][: T + 1]]))
            else:
                self.hyp_true.set_offsets(np.empty((0, 2)))
            self.hyp_cur.set_xdata([T, T])
            self.err_cur.set_xdata([T, T])
            for k in range(K):
                self.err_line[k].set_data(xs, r["err"][: T + 1, k])
            lines = [METHOD_SHORT[method], f"T = {T} / {Tn - 1}"]
            if method == "kalman":
                z = r["meas"][T]
                lines.append("packets z (row, col):")
                lines += [f"  z{j + 1} = ({z[j, 0]:.1f}, {z[j, 1]:.1f})" for j in range(min(K, 3))]
            else:
                o = r["obs"][T]
                lines.append(f"e_T1 = {o[0]:04b}   e_T2 = {o[1]:04b}")
            if K == 2:
                px = r["px"][T]
                lines.append(f"decision: {'w_x' if px >= 0.5 else 'w_y'}  (true: "
                             f"{'w_y' if r['swapped'][T] else 'w_x'})   P(w_x) = {px:.2f}")
            else:
                lines.append(f"assignment: {int(round(r['ok'][T] * K))}/{K} packets matched right "
                             f"(posterior {r['conf'][T]:.2f})")
            lines.append("error  " + "  ".join(f"{NAMES[k]} = {r['err'][T, k]}" for k in range(K)))
            self.status.set("\n".join(lines))

        # ------------------------------------------------------------- Lab 5 experiments
        def _build_l5_tab(self, tab):
            self.l5, self.l5_shown, self.l5_thread, self.l5_seen, self.l5_cls = None, False, None, -1, None
            if L5 is None:
                tk.Label(tab, text="Lab 5 needs  lab5_particle_vs_kalman.py  in the same folder.\n"
                                   f"(import failed: {L5_ERR})", bg=PANEL, fg=BAD, font=FONT,
                         justify="left", wraplength=320).pack(anchor="w")
                return
            self.l5_names = ["1  Grid size: smoothing vs particle filter", "2  Number of particles",
                             "3  Kalman filter: does it work?", "4  Number of agents (particle filter)"]
            self.l5_case, self.l5_vars = tk.StringVar(value=self.l5_names[0]), {}
            self._label(tab, "Lab 5 experiment", fg=ACC)
            cb = ttk.Combobox(tab, textvariable=self.l5_case, values=self.l5_names, state="readonly", width=38)
            cb.pack(anchor="w")
            cb.bind("<<ComboboxSelected>>", lambda e: self._l5_form())
            self.l5_help = tk.Label(tab, text="", bg=PANEL, fg=MUTED, font=("Helvetica", 9), justify="left",
                                    wraplength=320)
            self.l5_help.pack(anchor="w", pady=4)
            self.l5_form_frame = tk.Frame(tab, bg=PANEL)
            self.l5_form_frame.pack(anchor="w")
            bf = tk.Frame(tab, bg=PANEL)
            bf.pack(anchor="w", pady=8)
            self._button(bf, "Run experiment", self._l5_run).grid(row=0, column=0, padx=2)
            self._button(bf, "Stop", self._l5_stop).grid(row=0, column=1, padx=2)
            self._button(bf, "Show on map", self._l5_watch).grid(row=0, column=2, padx=2)
            self._l5_form()

        def _l5_cls(self):
            return [L5.Case1, L5.Case2, L5.Case3, L5.Case4][self.l5_names.index(self.l5_case.get())]

        def _l5_form(self):
            for ch in self.l5_form_frame.winfo_children():
                ch.destroy()
            cls = self._l5_cls()
            self.l5_help.config(text=cls.help)
            vs = self.l5_vars.setdefault(cls.__name__, {})
            for r, (key, label, default, wd) in enumerate(cls.spec):
                vs.setdefault(key, tk.StringVar(value=str(default)))
                tk.Label(self.l5_form_frame, text=label, bg=PANEL, fg=MUTED, font=FONT).grid(
                    row=r, column=0, sticky="w", pady=1)
                tk.Entry(self.l5_form_frame, textvariable=vs[key], width=min(max(wd, 6), 24), bg=FIELD,
                         fg=FG, insertbackground=FG, relief="flat").grid(row=r, column=1, padx=6, pady=1,
                                                                         sticky="w")

        def _l5_cfg(self):
            cls = self._l5_cls()
            return cls, cls.parse(None, {k: v.get() for k, v in self.l5_vars[cls.__name__].items()})

        def _l5_run(self):
            if self.l5_thread and self.l5_thread.is_alive():
                return
            try:
                cls, cfg = self._l5_cfg()
            except Exception as ex:
                self.status.set(f"Lab 5 input error: {ex}")
                return
            if self.job:
                self.root.after_cancel(self.job)
                self.job = None
            self.l5, self.l5_cls, self.l5_seen, self.l5_shown = _Proxy(), cls, -1, True
            self.l5_thread = threading.Thread(target=self._l5_work, args=(cls, self.l5, cfg), daemon=True)
            self.l5_thread.start()
            self.status.set("Lab 5: running ...")
            self._l5_poll()

        @staticmethod
        def _l5_work(cls, px, cfg):
            try:
                cls.work(px, cfg)
                px.pub("stopped (partial results shown)" if px.stop.is_set() else "done")
            except Exception as ex:
                px.R["tb"] = traceback.format_exc()
                px.pub("ERROR: " + repr(ex))

        def _l5_stop(self):
            if self.l5 is not None:
                self.l5.stop.set()

        def _l5_poll(self):
            px = self.l5
            if px is None or not self.l5_shown:
                return
            if px.ver != self.l5_seen:
                self.l5_seen = px.ver
                self._l5_draw()
            if self.l5_thread is not None and self.l5_thread.is_alive():
                self.root.after(500, self._l5_poll)
            elif px.ver != self.l5_seen:
                self.l5_seen = px.ver
                self._l5_draw()

        def _tab_changed(self, _ev=None):
            try:
                i = self.nb_side.index(self.nb_side.select())
            except Exception:
                return
            if i in (0, 1) and getattr(self, "l5_shown", False):
                self.l5_shown = False
                self.reset()                                  # back to the animation layout
            elif i == 2 and L5 is not None and self.l5 is not None and not self.l5_shown:
                self.l5_shown = True
                self._l5_draw()
                if self.l5_thread is not None and self.l5_thread.is_alive():
                    self._l5_poll()

        def _l5_plot(self, ax, cap):
            ax.clear()
            if cap.kind is None:
                self._style_plot(ax, "waiting for results ...")
                return
            d = cap.d
            self._style_plot(ax, d["title"])
            if cap.kind == "bars":
                n = len(d["labels"])
                ax.bar(range(n), [v if v == v else 0 for v in d["values"]], color=d["colors"], width=0.6)
                for i, v in enumerate(d["values"]):
                    if v == v:
                        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=FG, weight="bold")
                ax.set_xticks(range(n))
                ax.set_xticklabels(d["labels"], fontsize=7, color=MUTED)
                ax.set_ylabel(d["ylabel"], fontsize=8, color=MUTED)
                if d["ylim"]:
                    ax.set_ylim(*d["ylim"])
                else:
                    ax.set_ylim(0, max([v for v in d["values"] if v == v] + [1e-9]) * 1.2)
                return
            for s in d["series"]:
                ax.plot(s["x"], [np.nan if y != y else y for y in s["y"]], "-o", color=s["color"], lw=2,
                        ms=5, label=s["label"])
            allx = sorted({x for s in d["series"] for x in s["x"]})
            if d["xmode"] == "cat":
                ax.set_xticks(range(len(d["cats"])))
                ax.set_xticklabels(d["cats"], fontsize=7, color=MUTED)
                ax.set_xlim(-0.4, len(d["cats"]) - 0.6)
            else:
                if d["xmode"] == "log":
                    ax.set_xscale("log")
                    ax.minorticks_off()
                ax.set_xticks(allx)
                ax.set_xticklabels([f"{x:g}" for x in allx], fontsize=7, color=MUTED)
            if d["logy"]:
                ax.set_yscale("log")
            if d["ylim"]:
                ax.set_ylim(*d["ylim"])
            for y, lab, col in d["hl"]:
                ax.axhline(y, color=col, ls="--", lw=2, label=f"{lab} = {y:.2f}")
            ax.set_xlabel(d["xlabel"], fontsize=8, color=MUTED)
            ax.set_ylabel(d["ylabel"], fontsize=8, color=MUTED)
            ax.legend(loc="best", fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=MUTED)

        def _l5_map(self, ax, w, truth, tracks, title):
            ax.set_facecolor(FREE)
            ax.imshow(np.where(w.free, 1.0, 0.0), cmap=ListedColormap([WALL, FREE]), vmin=0, vmax=1,
                      extent=(-0.5, w.C - 0.5, w.R - 0.5, -0.5))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=8.5, color=FG, loc="left")
            for sp in ax.spines.values():
                sp.set_color(GRID)
            for k in range(len(truth)):
                xy = w.xy[truth[k]]
                ax.plot(xy[:, 1], xy[:, 0], "--", color=COL[k % 10], lw=1.8)
                ax.plot(xy[0, 1], xy[0, 0], "o", color=COL[k % 10], ms=6)
                ax.plot(xy[-1, 1], xy[-1, 0], "*", color=GOLD, mec=COL[k % 10], ms=11)
            for k in range(len(tracks)):
                t, xy = tracks[k], w.xy[tracks[k]]
                segs = [[(xy[i, 1], xy[i, 0]), (xy[i + 1, 1], xy[i + 1, 0])] for i in range(len(t) - 1)
                        if np.abs(xy[i] - xy[i + 1]).sum() <= 1]          # no line through walls
                ax.add_collection(LineCollection(segs, colors=COL[(k + 2) % 10], lw=2.2))
                ax.plot(xy[:, 1], xy[:, 0], ".", color=COL[(k + 2) % 10], ms=3)
            ax.set_xlim(-0.5, w.C - 0.5)
            ax.set_ylim(w.R - 0.5, -0.5)
            ax.set_aspect("auto")

        def _l5_draw(self):
            px, cls = self.l5, self.l5_cls
            if px is None or cls is None:
                return
            c1, c2 = _Cap(), _Cap()
            px.c1, px.c2, px.maps, px.mw, px.lines = c1, c2, [], 0, []
            if "tb" in px.R:
                px.lines = [px.msg] + px.R["tb"].strip().splitlines()[-8:]
            else:
                try:
                    cls.render(px)

                    # Case 1: display path accuracy as percentage everywhere.
                    # The Lab-5 engine stores accuracy internally as 0..1; only the
                    # presentation is changed here (e.g. 0.35 -> 35.0%).
                    if cls.__name__ == "Case1":
                        # Left graph is the path-accuracy graph.
                        if c1.kind == "line":
                            for series in c1.d.get("series", []):
                                series["y"] = [
                                    (100.0 * y if y == y else y)
                                    for y in series.get("y", [])
                                ]
                            c1.d["ylabel"] = "path accuracy (%)"
                            c1.d["ylim"] = (0, 100)

                        # Text table: change the first value (acc) in each method
                        # section from a decimal fraction to a percentage.
                        converted = []
                        for line in px.lines:
                            if "|" not in line or "acc" in line.lower():
                                converted.append(line)
                                continue

                            parts = line.split("|")
                            if len(parts) >= 4:
                                new_parts = [parts[0]]
                                changed = False
                                for part in parts[1:]:
                                    m = re.match(r"(\\s*)([-+]?\\d*\\.?\\d+)(\\s+.*)", part)
                                    if m:
                                        try:
                                            val = float(m.group(2))
                                            # Accuracy from Case1 is stored in [0,1].
                                            if 0.0 <= val <= 1.0:
                                                part = (
                                                    m.group(1)
                                                    + f"{100.0 * val:.1f}%"
                                                    + m.group(3)
                                                )
                                                changed = True
                                        except ValueError:
                                            pass
                                    new_parts.append(part)
                                line = "|".join(new_parts) if changed else line
                            converted.append(line)
                        px.lines = converted

                except Exception as ex:
                    px.lines = ["render error: " + repr(ex)]
            case3 = cls.__name__ == "Case3"
            self.fig.clear()
            self.blit.clear()
            self.dyn, self.axs, self._layout_K = {}, None, None
            if case3:
                gs = self.fig.add_gridspec(3, 3, height_ratios=[1.3, 0.95, 0.85], left=0.05, right=0.99,
                                           top=0.94, bottom=0.02, hspace=0.5, wspace=0.28)
                a1, a2 = self.fig.add_subplot(gs[0, :2]), self.fig.add_subplot(gs[0, 2])
                maps = [self.fig.add_subplot(gs[1, j]) for j in range(3)]
                at = self.fig.add_subplot(gs[2, :])
            else:
                gs = self.fig.add_gridspec(2, 2, height_ratios=[2.3, 1], left=0.05, right=0.99, top=0.94,
                                           bottom=0.02, hspace=0.32, wspace=0.18)
                a1, a2 = self.fig.add_subplot(gs[0, 0]), self.fig.add_subplot(gs[0, 1])
                at, maps = self.fig.add_subplot(gs[1, :]), []
            self._l5_plot(a1, c1)
            self._l5_plot(a2, c2)
            if case3:
                demo, w = px.R.get("demo", {}), px.R.get("w")
                for ax, n in zip(maps, ["Kalman (4-bit sensor)", "Kalman (position sensor)", "Particle filter"]):
                    if n in demo and w is not None:
                        self._l5_map(ax, w, demo[n][0], demo[n][1], f"{n}   (dashed = truth, solid = estimate)")
                    else:
                        ax.axis("off")
            at.axis("off")
            at.set_facecolor(BG)
            wrapped = [ln2 for ln in px.lines for ln2 in (textwrap.wrap(ln, 150, subsequent_indent="    ") or [""])]
            at.text(0.0, 1.0, "\n".join(wrapped), va="top", ha="left", family="monospace", fontsize=8,
                    color=FG, transform=at.transAxes)
            self.canvas.draw_idle()
            first = px.lines[0] if px.lines else ""
            self.status.set(f"Lab 5 - {self.l5_case.get()}\n{px.msg}\n{first[:60]}")

        def _l5_watch(self):
            """Show the setting of the selected case in the animated Tracking tab."""
            try:
                cls, cfg = self._l5_cfg()
            except Exception as ex:
                self.status.set(f"Lab 5 input error: {ex}")
                return
            name, K = cls.__name__, 2
            if name == "Case1":
                sz, method = cfg["sizes"][-1], "Particle filtering"
            elif name == "Case2":
                sz, method = cfg["size"], "Particle filtering"
                self.n.set(int(cfg["Ps"][0]))
            elif name == "Case3":
                sz, method = cfg["size"], "Kalman filter (position sensor)"
            else:
                sz, method, K = cfg["size"], "Particle filtering", int(cfg["Ks"][-1])
                self.n.set(int(cfg["Ps"][0]))
            if sz[2]:
                self._default_map()
            else:
                R, C = min(sz[0], MAX_R), min(sz[1], MAX_C)
                self.rows_v.set(R)
                self.cols_v.set(C)
                self.nobs_v.set(int(round(cfg.get("frac", 0.25) * R * C)))
                self._random_map()
            self.agents.set(int(np.clip(K, 2, MAXK)))
            self.method.set(method)
            self._agents_changed()
            self.nb_side.select(0)
            self.l5_shown = False
            self.start()

        # ------------------------------------------------------------- animation
        def start(self):
            if self.job:
                self.root.after_cancel(self.job)
            spec = self._spec()
            err = validate_positions(self.world, spec)
            if err:
                self.job, self.res = None, None
                self.status.set("Position error: " + err)
                return
            self.status.set("Computing ...")
            self.root.update_idletasks()
            self.res = run_experiment(self.world, spec, self.es.get(), self.em.get(),
                                      max(ival(self.n, 3000), 50), ival(self.seed, 0),
                                      self.shuffle.get(), METHODS[self.method.get()],
                                      float(self.sigma.get()), self.pf_pos.get())
            self.sub = SUB if self.motion.get() else 1
            self.k, self.paused = 0, False
            self._setup_axes()
            self._tick()

        def pause(self):
            if self.res is None:
                return
            if self.paused:
                self.paused = False
                self._tick()
            elif self.job:
                self.root.after_cancel(self.job)
                self.job, self.paused = None, True

        def new_seed(self):
            self.seed.set(int(np.random.randint(1, 10 ** 6)))
            self.start()

        def compare(self):
            err = validate_positions(self.world, self._spec())
            if err:
                self.status.set("Position error: " + err)
                return
            self.status.set("Computing the comparison ...")
            self.root.update_idletasks()
            self.status.set(
                f"Comparison on the same record\n(case {self._case_tag()}, e_s={self.es.get():.2f}, "
                f"e_m={self.em.get():.2f}, sigma_z={self.sigma.get():.1f}, seed {ival(self.seed, 0)})\n\n"
                + compare_methods(self.world, self._spec(), self.es.get(), self.em.get(),
                                  max(ival(self.n, 3000), 50), ival(self.seed, 0),
                                  self.shuffle.get(), float(self.sigma.get()), self.pf_pos.get()))

        def _tick(self):
            r, SUBn = self.res, self.sub
            Tn = len(r["gt"])
            k = self.k
            if k == 0:
                T, s = 0, SUBn
            else:
                T, s = (k - 1) // SUBn + 1, (k - 1) % SUBn + 1
            for ag in range(r["K"]):
                self._place(ag, T, s)
            if k == 0 or s == SUBn:
                self._discrete(T)
                self.canvas.draw()  # full redraw; Blit repaints moving artists on top
            else:
                self.blit.update()
            if T >= Tn - 1 and s == SUBn:
                self.job = None
                self._finish()
                return
            self.k += 1
            self.job = self.root.after(max(15, int(self.speed.get() / SUBn)), self._tick)

        def _finish(self):
            r = self.res
            for k in range(r["K"]):  # overlay ground truth on the calculated plot for comparison
                x, y = self._xy(r["gt"][:, k])
                self.cal_ax[k].plot(x, y, ":", color=LINE, lw=1.6, alpha=0.5, zorder=3)
            overall_accuracy = float((r["err"] == 0).mean()) * 100.0
            overall_error = float(np.mean(r["err"]))
            association_accuracy = float(r["hyp_acc"]) * 100.0

            lines = [
                f"DONE - {METHOD_SHORT[r['method']]}",
                f"{len(r['gt'])} time steps",
                f"Overall path accuracy = {overall_accuracy:.1f}%",
                f"Overall mean error = {overall_error:.2f} cells",
                f"Association accuracy = {association_accuracy:.1f}%",
                "dotted line = ground truth"
            ]
            self.status.set("\n".join(lines))
            self.canvas.draw()

    root = tk.Tk()
    launch_gui.app = App(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
