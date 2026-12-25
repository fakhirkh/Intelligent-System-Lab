"""
HMM Localization  -  LIVE GUI  (filtering + Viterbi, like Figure 15.8)
=======================================================================
Run:   python hmm_localization_gui.py          (needs: numpy; tkinter comes with Python)

When the window opens, everything starts by itself:
  * the robot walks on the map (red "R"), cyan line = Viterbi path, red dashed = true path
  * the 400-run experiment starts for 5 epsilon values and the graphs fill up LIVE

GRAPHS (two views, switch with the radio buttons):
  1. "One graph per epsilon"  : for EACH epsilon you get a localization-error graph and
     a Viterbi path-accuracy graph.  Pale lines = the 400 separate runs (each run is its
     own curve, same t points), bold line = their point-by-point average.
  2. "Combined (book Fig 15.8)": all epsilon averages in the same two graphs.
  The dashed magenta line is the single live robot (nearest epsilon graph).

How one run is measured (t = 1..40):
  * filtering f(1:t) -> ONE sample -> Manhattan distance to the true cell = error
  * Viterbi on e1..et -> most likely path -> fraction of correct states = path accuracy

CONTROLS: epsilon slider 0..0.5 (live robot), Step/Auto/Reset/speed,
          epsilon list + runs boxes, Run experiment, Sweep 0..0.5, Stop, Clear.

Model:  sensor   P(e|x) = (1-eps)^(4-d) * eps^d      (e = 4 bits [E N W S], d = wrong bits)
        motion   P(x_t=j | x_t-1=i) = 1/n(i)  (uniform over free neighbours)
        filter   f_t = alpha * O_t * T^T * f_t-1
        viterbi  m_t(j) = max_i [ m_t-1(i) + log T(i,j) ] + log P(e_t | j)
"""
import math
import threading
import tkinter as tk
import numpy as np

# '#' = obstacle, '.' = free     (map of the textbook figure: 4 rows x 16 columns)
MAP = [
    "....#.....#...#.",
    "##..#.##.#.#.###",
    "#...#.##.....##.",
    "..#...#....#....",
]
DIRS = [(0, 1), (-1, 0), (0, -1), (1, 0)]            # E, N, W, S
LETTERS = "ENWS"
PALETTE = ["#d62728", "#ff7f0e", "#b5a100", "#2ca02c", "#17becf", "#1f77b4",
           "#9467bd", "#8c564b", "#7f7f7f", "#000000", "#e377c2"]


def safe_log(a):
    with np.errstate(divide="ignore"):
        return np.log(a)


# ----------------------------------------------------------------------------
class Model:
    def __init__(self, grid):
        self.R, self.C = len(grid), len(grid[0])
        self.blocked = lambda r, c: 1 if (r < 0 or r >= self.R or c < 0 or c >= self.C
                                          or grid[r][c] == "#") else 0
        self.states = [(r, c) for r in range(self.R) for c in range(self.C)
                       if not self.blocked(r, c)]
        self.idx = {s: i for i, s in enumerate(self.states)}
        self.N = len(self.states)
        self.xy = np.array(self.states)
        self.true_obs = np.array([[self.blocked(r + dr, c + dc) for dr, dc in DIRS]
                                  for r, c in self.states])
        self.T = np.zeros((self.N, self.N))          # T[i,j] = P(X_t=j | X_t-1=i)
        for i, (r, c) in enumerate(self.states):
            nb = [(r + dr, c + dc) for dr, dc in DIRS if not self.blocked(r + dr, c + dc)]
            for n in nb:
                self.T[i, self.idx[n]] = 1.0 / len(nb)
            if not nb:                                # walled-in cell (e.g. top-right
                self.T[i, i] = 1.0                    # corner): robot cannot move, stays
        self.logT = safe_log(self.T)
        self.all_obs = np.array([[(k >> 3) & 1, (k >> 2) & 1, (k >> 1) & 1, k & 1]
                                 for k in range(16)])
        self.d = (self.true_obs[:, None, :] != self.all_obs[None, :, :]).sum(2)

    def sensor_table(self, eps):
        """P[i,k] = P(e=k | x=i) for ALL 42 states and 16 observations."""
        return (1 - eps) ** (4 - self.d) * eps ** self.d

    def obs_name(self, k):
        bit = dict(zip(LETTERS, self.all_obs[k]))          # bits are ordered E,N,W,S
        s = "".join(l for l in "NSEW" if bit[l])           # name written like the book: NSW
        return s or "none"


# ----------------------------------------------------------------------------
class LiveRun:
    """One robot run that is advanced step by step (for the map animation)."""
    def __init__(self, m, eps, rng, T_len):
        self.m, self.rng, self.T_len = m, rng, T_len
        self.P = m.sensor_table(eps)
        self.logP = safe_log(self.P)
        self.cur = int(rng.integers(m.N))
        self.f = np.full(m.N, 1.0 / m.N)
        self.t = 0
        self.xs, self.err, self.acc = [], [], []
        self.vm, self.back, self.vpath = None, [None], []
        self.obs = None

    def step(self):
        m, rng = self.m, self.rng
        self.cur = int(rng.choice(m.N, p=m.T[self.cur]))          # robot moves
        e = int(rng.choice(16, p=self.P[self.cur]))               # noisy sensing
        f = self.P[:, e] * (m.T.T @ self.f)                       # filtering
        self.f = f / f.sum()
        s = int(rng.choice(m.N, p=self.f))                        # ONE sample
        self.err.append(float(np.abs(m.xy[s] - m.xy[self.cur]).sum()))
        if self.t == 0:                                           # Viterbi
            self.vm = safe_log(np.full(m.N, 1.0 / m.N) @ m.T) + self.logP[:, e]
        else:
            cand = self.vm[:, None] + m.logT
            b = np.argmax(cand, axis=0)
            self.vm = cand[b, np.arange(m.N)] + self.logP[:, e]
            self.back.append(b)
        j = int(np.argmax(self.vm)); path = [j]
        for k in range(len(self.back) - 1, 0, -1):
            j = int(self.back[k][j]); path.append(j)
        self.vpath = path[::-1]
        self.xs.append(self.cur)
        self.t += 1
        self.acc.append(sum(a == b for a, b in zip(self.vpath, self.xs)) / self.t)
        self.obs = e


# ----------------------------------------------------------------------------
def simulate_run(m, P, logP, T_len, rng):
    """One complete run -> (error[t], accuracy[t]) for t = 1..T_len."""
    N = m.N
    x = np.empty(T_len, dtype=int); e = np.empty(T_len, dtype=int)
    cur = rng.integers(N)
    for t in range(T_len):
        cur = rng.choice(N, p=m.T[cur]); x[t] = cur
        e[t] = rng.choice(16, p=P[cur])
    err = np.empty(T_len); f = np.full(N, 1.0 / N)
    for t in range(T_len):
        f = P[:, e[t]] * (m.T.T @ f); f /= f.sum()
        s = rng.choice(N, p=f)                                   # 1 sample
        err[t] = np.abs(m.xy[s] - m.xy[x[t]]).sum()
    mt = safe_log(np.full(N, 1.0 / N) @ m.T) + logP[:, e[0]]
    back = np.zeros((T_len, N), dtype=int); ar = np.arange(N)
    last = [int(np.argmax(mt))]
    for t in range(1, T_len):
        cand = mt[:, None] + m.logT
        back[t] = np.argmax(cand, axis=0)
        mt = cand[back[t], ar] + logP[:, e[t]]
        last.append(int(np.argmax(mt)))
    acc = np.empty(T_len)
    for t in range(T_len):
        j = last[t]; ok = int(j == x[t])
        for s in range(t, 0, -1):
            j = back[s, j]; ok += int(j == x[s - 1])
        acc[t] = ok / (t + 1)
    return err, acc


# ----------------------------------------------------------------------------
class App:
    CELL = 46
    GW, GH = 980, 316
    FAINT = "#c3cfee"

    def __init__(self, root):
        self.root = root
        root.title("HMM Localization - Filtering & Viterbi (live)")
        self.m = Model(MAP)
        self.rng = np.random.default_rng()
        self.T_len = 40
        self.exp = {}                      # eps -> (E_all[runs,T], A_all[runs,T])
        self.nrun = {}                     # eps -> number of finished runs
        self.colors = {}
        self.maps = {}
        self._sig = None
        self.stop_flag = threading.Event()
        self.worker = None
        self.progress = ""
        self.auto = False

        m, cs = self.m, self.CELL
        tk.Label(root, text=f"HMM localization   {m.R}x{m.C} map, {m.N} free states   "
                 "(dark = obstacle, colour = belief, red R = robot, cyan = Viterbi path)",
                 font=("Arial", 10)).pack(pady=(5, 0))
        self.map_cv = tk.Canvas(root, width=m.C * cs, height=m.R * cs, highlightthickness=0)
        self.map_cv.pack(padx=8, pady=3)
        self.info = tk.Label(root, font=("Consolas", 10)); self.info.pack()

        c1 = tk.Frame(root); c1.pack(pady=2)
        tk.Label(c1, text="live robot epsilon").pack(side="left")
        self.eps_var = tk.DoubleVar(value=0.10)
        tk.Scale(c1, from_=0.0, to=0.5, resolution=0.01, orient="horizontal", length=220,
                 variable=self.eps_var, command=lambda _: self.reset(False)).pack(side="left", padx=6)
        tk.Label(c1, text="speed").pack(side="left")
        self.speed = tk.Scale(c1, from_=50, to=1000, orient="horizontal", length=100,
                              showvalue=False); self.speed.set(300); self.speed.pack(side="left")
        tk.Button(c1, text="Step", width=6, command=self.step).pack(side="left", padx=2)
        self.auto_btn = tk.Button(c1, text="Auto", width=6, command=self.toggle_auto)
        self.auto_btn.pack(side="left", padx=2)
        tk.Button(c1, text="Reset", width=6, command=self.reset).pack(side="left", padx=2)

        c2 = tk.Frame(root); c2.pack(pady=2)
        tk.Label(c2, text="epsilon list").pack(side="left")
        self.eps_entry = tk.Entry(c2, width=22); self.eps_entry.insert(0, "0, 0.02, 0.05, 0.1, 0.2")
        self.eps_entry.pack(side="left", padx=3)
        tk.Label(c2, text="runs").pack(side="left")
        self.runs_entry = tk.Entry(c2, width=5); self.runs_entry.insert(0, "400")
        self.runs_entry.pack(side="left", padx=3)
        tk.Button(c2, text="Run", command=self.run_experiment).pack(side="left", padx=2)
        tk.Button(c2, text="Sweep 0-0.5", command=self.sweep).pack(side="left", padx=2)
        tk.Button(c2, text="Stop", command=self.stop_experiment).pack(side="left", padx=2)
        tk.Button(c2, text="Clear", command=self.clear_curves).pack(side="left", padx=2)
        self.view = tk.StringVar(value="panels")
        for txt, val in (("Graph per eps", "panels"), ("Combined", "combined")):
            tk.Radiobutton(c2, text=txt, variable=self.view, value=val,
                           command=self.refresh).pack(side="left", padx=4)
        self.prog = tk.Label(root, fg="#1f4fbf", font=("Arial", 9)); self.prog.pack()

        self.gcv = tk.Canvas(root, width=self.GW, height=self.GH, bg="white",
                             highlightthickness=1, highlightbackground="#bbb")
        self.gcv.pack(padx=8, pady=(2, 8))

        self.reset()
        self.poll()
        root.after(300, self.start_demo)

    def start_demo(self):
        """Everything starts by itself: experiment + moving robot."""
        self.run_experiment()
        if not self.auto:
            self.toggle_auto()

    # ---- live run ----------------------------------------------------------
    def reset(self, stop_auto=True):
        was_auto = self.auto
        self.run = LiveRun(self.m, float(self.eps_var.get()), self.rng, self.T_len)
        if stop_auto:
            self.auto = False
            self.auto_btn.config(text="Auto")
        self.draw_map(); self.redraw_live()

    def step(self):
        if self.run.t >= self.T_len:
            return False
        self.run.step()
        self.draw_map(); self.redraw_live()
        return True

    def toggle_auto(self):
        self.auto = not self.auto
        self.auto_btn.config(text="Pause" if self.auto else "Auto")
        if self.auto:
            self.loop()

    def loop(self):
        if not self.auto:
            return
        if not self.step():                       # finished 40 observations:
            self.reset(stop_auto=False)           # start a new robot run, keep going
        self.root.after(int(self.speed.get()), self.loop)

    # ---- experiment (400 runs per epsilon) ---------------------------------
    def parse_eps(self):
        vals = []
        for tok in self.eps_entry.get().replace(";", ",").split(","):
            try:
                v = float(tok)
                if 0 <= v <= 0.5:
                    vals.append(round(v, 4))
            except ValueError:
                pass
        return sorted(set(vals))

    def sweep(self):
        self.eps_entry.delete(0, "end")
        self.eps_entry.insert(0, ", ".join(f"{v:.1f}" for v in np.arange(0, 0.51, 0.1)))
        self.run_experiment()

    def run_experiment(self):
        if self.worker and self.worker.is_alive():
            return
        eps_list = self.parse_eps()[:8]
        try:
            runs = max(1, int(self.runs_entry.get()))
        except ValueError:
            runs = 400
        if not eps_list:
            self.prog.config(text="enter epsilon values between 0 and 0.5")
            return
        T = self.T_len
        self.exp = {e: (np.full((runs, T), np.nan), np.full((runs, T), np.nan)) for e in eps_list}
        self.nrun = {e: 0 for e in eps_list}
        self.colors = {e: PALETTE[i % len(PALETTE)] for i, e in enumerate(eps_list)}
        self.stop_flag.clear()
        self.refresh()
        self.worker = threading.Thread(target=self.work, args=(eps_list, runs), daemon=True)
        self.worker.start()

    def work(self, eps_list, runs):
        m, T = self.m, self.T_len
        for eps in eps_list:
            P = m.sensor_table(eps)                     # P(e|x) for every state, every e
            logP = safe_log(P)
            rng = np.random.default_rng(int(eps * 1000) + 7)
            E, A = self.exp[eps]
            for r in range(runs):
                if self.stop_flag.is_set():
                    self.progress = "stopped"; return
                E[r], A[r] = simulate_run(m, P, logP, T, rng)     # one separate curve
                self.nrun[eps] = r + 1
                self.progress = f"epsilon = {eps:.2f}:  run {r + 1}/{runs}"
        self.progress = f"done - {len(eps_list)} epsilon values x {runs} runs"

    def stop_experiment(self):
        self.stop_flag.set()

    def clear_curves(self):
        self.stop_flag.set(); self.exp = {}; self.nrun = {}; self.progress = ""
        self.prog.config(text=""); self.refresh()

    def poll(self):
        sig = (self.view.get(), tuple(sorted(self.nrun.items())))
        if sig != self._sig:
            self._sig = sig
            self.prog.config(text=self.progress)
            self.redraw_static(); self.redraw_live()
        elif self.progress:
            self.prog.config(text=self.progress)
        self.root.after(350, self.poll)

    def refresh(self):
        self._sig = None

    # ---- drawing: map -------------------------------------------------------
    @staticmethod
    def heat(v):
        return f"#{int(40 + 215 * v):02x}{int(40 + 200 * v):02x}{int(140 * (1 - v) + 60):02x}"

    def draw_map(self):
        m, cs, run = self.m, self.CELL, self.run
        cv = self.map_cv; cv.delete("all")
        mx = run.f.max()
        for r in range(m.R):
            for c in range(m.C):
                col = "#2b2b2b" if m.blocked(r, c) else self.heat(run.f[m.idx[(r, c)]] / mx)
                cv.create_rectangle(c * cs, r * cs, (c + 1) * cs, (r + 1) * cs,
                                    fill=col, outline="#999")
        for path, col, dash in ((run.xs, "#ff4040", (4, 3)), (run.vpath, "cyan", ())):
            if len(path) >= 2:
                pts = []
                for k in path:
                    r, c = m.states[k]; pts += [(c + .5) * cs, (r + .5) * cs]
                cv.create_line(*pts, fill=col, width=2, dash=dash)
        r, c = m.states[run.cur]
        cv.create_oval((c + .5) * cs - 13, (r + .5) * cs - 13, (c + .5) * cs + 13,
                       (r + .5) * cs + 13, fill="red", outline="white", width=3)
        cv.create_text((c + .5) * cs, (r + .5) * cs, text="R", fill="white",
                       font=("Arial", 11, "bold"))
        obs = "-" if run.obs is None else m.obs_name(run.obs)
        s = f"t={run.t:2d}/{self.T_len}   eps={self.eps_var.get():.2f}   obs={obs:5s}"
        if run.err:
            s += f"   error={run.err[-1]:.0f}   Viterbi path accuracy={run.acc[-1]:.2f}"
        self.info.config(text=s)

    # ---- drawing: graphs ----------------------------------------------------
    def panel(self, key, x0, y0, w, h, title, ymax, is_acc, series, small, legend=None):
        cv, xmax = self.gcv, self.T_len
        L, B, T_, R = (34, 20, 17, 6) if small else (50, 34, 24, 12)
        px = lambda t: x0 + L + (w - L - R) * t / xmax
        py = lambda v: y0 + h - B - (h - B - T_) * v / ymax
        cv.create_rectangle(x0 + 1, y0 + 1, x0 + w - 1, y0 + h - 1, outline="#d0d0d0", tags="static")
        yt = ([0, .5, 1] if small else [0, .2, .4, .6, .8, 1]) if is_acc else \
             ([0, 5, 10] if small else [0, 2, 4, 6, 8, 10])
        for v in yt:
            cv.create_line(px(0), py(v), px(xmax), py(v), fill="#ececec", tags="static")
            cv.create_text(px(0) - 4, py(v), text=f"{v:g}", anchor="e", font=("Arial", 7), tags="static")
        for t in (range(0, xmax + 1, 20) if small else range(0, xmax + 1, 5)):
            cv.create_text(px(t), y0 + h - B + 9, text=str(t), font=("Arial", 7), tags="static")
        cv.create_line(px(0), py(0), px(xmax), py(0), fill="#555", tags="static")
        cv.create_line(px(0), py(0), px(0), py(ymax), fill="#555", tags="static")
        cv.create_text(x0 + w / 2, y0 + 9, text=title, font=("Arial", 9 if small else 10, "bold"), tags="static")
        if not small:
            cv.create_text(x0 + w / 2, y0 + h - 8, text="Number of observations", font=("Arial", 9), tags="static")
            cv.create_text(x0 + 11, y0 + h / 2, text="Path accuracy" if is_acc else "Localization error",
                           angle=90, font=("Arial", 9), tags="static")
        for ys, col, wd, dash in series:
            pts = []
            for i, v in enumerate(ys):
                pts += [px(i + 1), py(min(v, ymax))]
            if len(pts) >= 4:
                cv.create_line(*pts, fill=col, width=wd, dash=dash, tags="static")
        if legend:
            lx, ly = x0 + w - 118, (y0 + T_ + 8) if not is_acc else (y0 + h - B - 12 - 14 * (len(legend) - 1))
            for i, (lab, col) in enumerate(legend):
                y = ly + 14 * i
                cv.create_line(lx, y, lx + 22, y, fill=col, width=2, tags="static")
                cv.create_text(lx + 27, y, text=lab, anchor="w", font=("Arial", 8), tags="static")
        self.maps[key] = (px, py, ymax)

    def redraw_static(self):
        cv = self.gcv; cv.delete("static"); self.maps = {}
        eps_list = sorted(self.exp)
        if not eps_list:
            cv.create_text(self.GW / 2, self.GH / 2, tags="static", fill="#777", font=("Arial", 12),
                           text="Press 'Run' to simulate the runs")
            return
        W, H = self.GW, self.GH
        if self.view.get() == "panels":
            n = len(eps_list); cols = min(n, 6); blocks = -(-n // cols)
            pw, ph = W / cols, H / (2 * blocks)
            for i, eps in enumerate(eps_list):
                E, A = self.exp[eps]; k = self.nrun.get(eps, 0)
                x0, y0 = (i % cols) * pw, (i // cols) * 2 * ph
                for is_acc, data, row in ((False, E, 0), (True, A, 1)):
                    ser = [(data[r], self.FAINT, 1, ()) for r in range(k)]
                    if k:
                        ser.append((data[:k].mean(0), self.colors[eps], 2, ()))
                    ttl = f"eps={eps:.2f}  error" if not is_acc else f"eps={eps:.2f}  Viterbi acc"
                    self.panel(("acc" if is_acc else "err", eps), x0, y0 + row * ph, pw, ph,
                               ttl + (f"  ({k})" if k else ""), 1.0 if is_acc else 10,
                               is_acc, ser, True)
        else:
            leg = [(f"eps={e:.2f}", self.colors[e]) for e in eps_list]
            for is_acc, x0 in ((False, 0), (True, W / 2)):
                ser = []
                for e in eps_list:
                    k = self.nrun.get(e, 0)
                    if k:
                        ser.append(((self.exp[e][1] if is_acc else self.exp[e][0])[:k].mean(0),
                                    self.colors[e], 2, ()))
                self.panel(("acc" if is_acc else "err", "all"), x0, 0, W / 2, H,
                           "(b) Viterbi path accuracy" if is_acc else "(a) Localization error",
                           1.0 if is_acc else 10, is_acc, ser, False, leg)

    def redraw_live(self):
        cv = self.gcv; cv.delete("live")
        run = self.run
        if not run.err or not self.exp:
            return
        e_live = float(self.eps_var.get())
        tgt = min(self.exp, key=lambda e: abs(e - e_live)) if self.view.get() == "panels" else "all"
        for kind, ys in (("err", run.err), ("acc", run.acc)):
            if (kind, tgt) not in self.maps:
                continue
            px, py, ymax = self.maps[(kind, tgt)]
            pts = []
            for i, v in enumerate(ys):
                pts += [px(i + 1), py(min(v, ymax))]
            if len(pts) >= 4:
                cv.create_line(*pts, fill="#ff00ff", width=2, dash=(4, 2), tags="live")
            cv.create_text(px(2), py(ymax) + 9, anchor="w", fill="#ff00ff",
                           text=f"live robot eps={e_live:.2f}", font=("Arial", 7, "bold"), tags="live")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
