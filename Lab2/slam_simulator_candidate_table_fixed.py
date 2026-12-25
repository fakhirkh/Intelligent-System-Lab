import random
import sys
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import tkinter as tk
from tkinter import ttk
import matplotlib

if "ipykernel" in sys.modules:
    print(
        "WARNING: this is a desktop GUI application; "
        "run it from a terminal on your own machine."
    )
    matplotlib.use("Agg")
else:
    matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle, FancyArrow
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, BoundaryNorm


# ============================================================
# CONFIGURATION
# ============================================================

UNEXPLORED = -1
FREE = 0
OBSTACLE = 1

SIMILARITY_CODE = {
    FREE: -1,
    OBSTACLE: 2,
    UNEXPLORED: 0,
}

MIN_GRID_SIZE = 1
MAX_GRID_SIZE = 1000
DEFAULT_GRID_SIZE = 25

OBSTACLE_COVERAGE_TARGET = 0.25

FOV_SIZE = 5
FOV_RADIUS = FOV_SIZE // 2

HEADINGS = ["N", "E", "S", "W"]

HEADING_DELTA = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}

POS_ERROR_PROB = 0.5
HEADING_ERROR_PROB = 0.5

CANDIDATE_POSITION_OFFSETS = [
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
]

CANDIDATE_HEADING_OFFSETS = [0, -1, 1]

STEP_INTERVAL_MS_DEFAULT = 200


# ============================================================
# ENVIRONMENT
# ============================================================

class Environment:

    def __init__(self, size: int, obstacle_target: float, seed: int = None):

        self.size = max(
            MIN_GRID_SIZE,
            min(MAX_GRID_SIZE, int(size))
        )

        self.obstacle_target = float(obstacle_target)

        self.rng = random.Random(seed)

        self.true_map = np.full(
            (self.size, self.size),
            FREE,
            dtype=np.int8
        )

        self._generate_maze()

    def _generate_maze(self):

        n = self.size
        m = self.true_map

        if n <= 2:

            if n > 0:
                m[0, :] = OBSTACLE
                m[-1, :] = OBSTACLE
                m[:, 0] = OBSTACLE
                m[:, -1] = OBSTACLE

            return

        m[0, :] = OBSTACLE
        m[n - 1, :] = OBSTACLE
        m[:, 0] = OBSTACLE
        m[:, n - 1] = OBSTACLE

        self._recursive_division(
            1,
            n - 2,
            1,
            n - 2,
            depth=0
        )

        free_cells = np.argwhere(m == FREE)

        if len(free_cells) == 0:
            m[n // 2, n // 2] = FREE

        self._seal_unreachable_pockets()

        target_cells = int(
            n * n * self.obstacle_target
        )

        current_cells = int(
            np.count_nonzero(m == OBSTACLE)
        )

        excess = current_cells - target_cells

        if excess > 0:

            interior_obstacles = [
                (r, c)
                for r in range(1, n - 1)
                for c in range(1, n - 1)
                if m[r, c] == OBSTACLE
            ]

            self.rng.shuffle(interior_obstacles)

            for r, c in interior_obstacles[:excess]:
                m[r, c] = FREE

    def _seal_unreachable_pockets(self):

        n = self.size
        m = self.true_map

        free_cells = np.argwhere(m == FREE)

        if len(free_cells) == 0:
            return

        visited = np.zeros(
            (n, n),
            dtype=bool
        )

        best_component = []

        for start_r, start_c in free_cells:

            start = (
                int(start_r),
                int(start_c)
            )

            if visited[start]:
                continue

            component = []

            queue = deque([start])

            visited[start] = True

            while queue:

                r, c = queue.popleft()

                component.append((r, c))

                for dr, dc in [
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1)
                ]:

                    rr = r + dr
                    cc = c + dc

                    if (
                        0 <= rr < n
                        and 0 <= cc < n
                        and not visited[rr, cc]
                        and m[rr, cc] == FREE
                    ):

                        visited[rr, cc] = True
                        queue.append((rr, cc))

            if len(component) > len(best_component):
                best_component = component

        best_set = set(best_component)

        for r, c in free_cells:

            if (int(r), int(c)) not in best_set:
                m[int(r), int(c)] = OBSTACLE

    def _recursive_division(
        self,
        r0,
        r1,
        c0,
        c1,
        depth
    ):

        m = self.true_map

        height = r1 - r0 + 1
        width = c1 - c0 + 1

        min_region = max(
            6,
            self.size // 6
        )

        if height < min_region or width < min_region:
            return

        current_fraction = (
            np.count_nonzero(m == OBSTACLE)
            / float(self.size * self.size)
        )

        if current_fraction >= self.obstacle_target:
            return

        if width > height * 1.25:
            horizontal = False

        elif height > width * 1.25:
            horizontal = True

        else:
            horizontal = bool(
                self.rng.getrandbits(1)
            )

        if horizontal:

            if height < 5:
                return

            wall_row = self.rng.randrange(
                r0 + 1,
                r1
            )

            gap_span = min(
                2,
                c1 - c0 + 1
            )

            gap_col = self.rng.randrange(
                c0,
                c1 + 2 - gap_span
            )

            for c in range(
                c0,
                c1 + 1
            ):

                if (
                    c < gap_col
                    or c >= gap_col + gap_span
                ):
                    m[wall_row, c] = OBSTACLE

            if self.rng.random() < 0.5:

                self._recursive_division(
                    r0,
                    wall_row - 1,
                    c0,
                    c1,
                    depth + 1
                )

                self._recursive_division(
                    wall_row + 1,
                    r1,
                    c0,
                    c1,
                    depth + 1
                )

            else:

                self._recursive_division(
                    wall_row + 1,
                    r1,
                    c0,
                    c1,
                    depth + 1
                )

                self._recursive_division(
                    r0,
                    wall_row - 1,
                    c0,
                    c1,
                    depth + 1
                )

        else:

            if width < 5:
                return

            wall_col = self.rng.randrange(
                c0 + 1,
                c1
            )

            gap_span = min(
                2,
                r1 - r0 + 1
            )

            gap_row = self.rng.randrange(
                r0,
                r1 + 2 - gap_span
            )

            for r in range(
                r0,
                r1 + 1
            ):

                if (
                    r < gap_row
                    or r >= gap_row + gap_span
                ):
                    m[r, wall_col] = OBSTACLE

            if self.rng.random() < 0.5:

                self._recursive_division(
                    r0,
                    r1,
                    c0,
                    wall_col - 1,
                    depth + 1
                )

                self._recursive_division(
                    r0,
                    r1,
                    wall_col + 1,
                    c1,
                    depth + 1
                )

            else:

                self._recursive_division(
                    r0,
                    r1,
                    wall_col + 1,
                    c1,
                    depth + 1
                )

                self._recursive_division(
                    r0,
                    r1,
                    c0,
                    wall_col - 1,
                    depth + 1
                )

    def is_free(self, r, c):

        if not (
            0 <= r < self.size
            and 0 <= c < self.size
        ):
            return False

        return self.true_map[r, c] == FREE

    def random_free_cell(self):

        free_cells = np.argwhere(
            self.true_map == FREE
        )

        if len(free_cells) == 0:
            return (
                self.size // 2,
                self.size // 2
            )

        idx = self.rng.randrange(
            len(free_cells)
        )

        r, c = free_cells[idx]

        return int(r), int(c)

    def obstacle_fraction(self):

        return float(
            np.count_nonzero(
                self.true_map == OBSTACLE
            )
        ) / (
            self.size * self.size
        )


# ============================================================
# ROBOT
# ============================================================

_HEADING_TO_ROT_K = {
    0: 0,
    1: 3,
    2: 2,
    3: 1,
}


def extract_robot_frame_window(
    grid,
    r,
    c,
    heading,
    radius,
    oob_value
):

    size_r, size_c = grid.shape

    window = np.full(
        (
            2 * radius + 1,
            2 * radius + 1
        ),
        oob_value,
        dtype=np.int8
    )

    for dr in range(
        -radius,
        radius + 1
    ):

        for dc in range(
            -radius,
            radius + 1
        ):

            rr = r + dr
            cc = c + dc

            if (
                0 <= rr < size_r
                and 0 <= cc < size_c
            ):

                window[
                    dr + radius,
                    dc + radius
                ] = grid[rr, cc]

    k = _HEADING_TO_ROT_K[
        heading % 4
    ]

    return np.rot90(
        window,
        k
    )


class Robot:

    def __init__(
        self,
        environment,
        start_pos=None,
        start_heading=0,
        rng_seed=None
    ):

        self.env = environment

        self.rng = random.Random(
            rng_seed
        )

        if start_pos is None:
            start_pos = environment.random_free_cell()

        self.true_pos = tuple(start_pos)
        self.true_heading = start_heading

        self.odom_pos = tuple(start_pos)
        self.odom_heading = start_heading

        self.corrected_pos = tuple(start_pos)
        self.corrected_heading = start_heading

    def move_true(
        self,
        new_pos,
        new_heading
    ):

        self.true_pos = tuple(new_pos)
        self.true_heading = new_heading % 4

    def compute_odometry_estimate(self):

        r, c = self.true_pos
        heading = self.true_heading

        if self.rng.random() < POS_ERROR_PROB:

            dr, dc = self.rng.choice(
                [
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1)
                ]
            )

            r_est = max(
                0,
                min(
                    self.env.size - 1,
                    r + dr
                )
            )

            c_est = max(
                0,
                min(
                    self.env.size - 1,
                    c + dc
                )
            )

        else:

            r_est, c_est = r, c

        if self.rng.random() < HEADING_ERROR_PROB:

            heading_est = (
                heading
                + self.rng.choice([-1, 1])
            ) % 4

        else:

            heading_est = heading

        self.odom_pos = (
            r_est,
            c_est
        )

        self.odom_heading = heading_est

        return (
            self.odom_pos,
            self.odom_heading
        )

    def sense(self):

        r, c = self.true_pos

        return extract_robot_frame_window(
            self.env.true_map,
            r,
            c,
            self.true_heading,
            FOV_RADIUS,
            oob_value=OBSTACLE
        )


# ============================================================
# SLAM
# ============================================================

@dataclass
class Candidate:

    pos: Tuple[int, int]
    heading: int
    pos_offset: Tuple[int, int]
    heading_offset: int
    expected: np.ndarray
    similarity: int
    m_matrix: np.ndarray
    p_matrix: np.ndarray
    s_matrix: np.ndarray


def to_similarity_code(
    window: np.ndarray
) -> np.ndarray:

    out = np.zeros_like(
        window,
        dtype=np.int8
    )

    out[window == FREE] = SIMILARITY_CODE[FREE]
    out[window == OBSTACLE] = SIMILARITY_CODE[OBSTACLE]
    out[window == UNEXPLORED] = SIMILARITY_CODE[UNEXPLORED]

    return out


def expected(
    m: np.ndarray,
    pos: Tuple[int, int],
    heading: int
) -> np.ndarray:

    r, c = pos

    return extract_robot_frame_window(
        m,
        r,
        c,
        heading,
        FOV_RADIUS,
        oob_value=UNEXPLORED
    )


def similarity(
    p: np.ndarray,
    e: np.ndarray
):

    p_code = to_similarity_code(p)
    e_code = to_similarity_code(e)

    s_matrix = (
        p_code * e_code
    ).astype(np.int8)

    return (
        int(s_matrix.sum()),
        s_matrix
    )


def generate_candidates(
    odom_pos,
    odom_heading,
    grid_size
):

    r0, c0 = odom_pos

    for dr, dc in CANDIDATE_POSITION_OFFSETS:

        r = max(
            0,
            min(
                grid_size - 1,
                r0 + dr
            )
        )

        c = max(
            0,
            min(
                grid_size - 1,
                c0 + dc
            )
        )

        for dh in CANDIDATE_HEADING_OFFSETS:

            heading = (
                odom_heading + dh
            ) % 4

            yield (
                (r, c),
                heading,
                (dr, dc),
                dh
            )


def update_map(
    m: np.ndarray,
    p: np.ndarray,
    pos: Tuple[int, int],
    heading: int
):

    k = _HEADING_TO_ROT_K[
        heading % 4
    ]

    world_patch = np.rot90(
        p,
        (4 - k) % 4
    )

    radius = FOV_RADIUS

    size_r, size_c = m.shape

    r0, c0 = pos

    for dr in range(
        -radius,
        radius + 1
    ):

        for dc in range(
            -radius,
            radius + 1
        ):

            rr = r0 + dr
            cc = c0 + dc

            if (
                0 <= rr < size_r
                and 0 <= cc < size_c
            ):

                m[rr, cc] = world_patch[
                    dr + radius,
                    dc + radius
                ]


@dataclass
class SlamStepResult:

    odom_pos: Tuple[int, int]
    odom_heading: int

    perception: np.ndarray

    candidates: List[Candidate]

    best: Candidate

    corrected_pos: Tuple[int, int]
    corrected_heading: int


def slam_step(
    m: np.ndarray,
    robot
) -> SlamStepResult:

    odom_pos, odom_heading = (
        robot.compute_odometry_estimate()
    )

    p = robot.sense()

    candidates: List[Candidate] = []

    best: Optional[Candidate] = None
    best_any: Optional[Candidate] = None

    for (
        pos,
        heading,
        pos_offset,
        heading_offset
    ) in generate_candidates(
        odom_pos,
        odom_heading,
        m.shape[0]
    ):

        e = expected(
            m,
            pos,
            heading
        )

        s_total, s_matrix = similarity(
            p,
            e
        )

        cand = Candidate(
            pos=pos,
            heading=heading,
            pos_offset=pos_offset,
            heading_offset=heading_offset,
            expected=e,
            similarity=s_total,
            m_matrix=e,
            p_matrix=p,
            s_matrix=s_matrix
        )

        candidates.append(cand)

        if (
            best_any is None
            or s_total > best_any.similarity
        ):
            best_any = cand

        if m[
            pos[0],
            pos[1]
        ] == OBSTACLE:
            continue

        if (
            best is None
            or s_total > best.similarity
        ):
            best = cand

    if best is None:
        best = best_any

    update_map(
        m,
        p,
        best.pos,
        best.heading
    )

    robot.corrected_pos = best.pos
    robot.corrected_heading = best.heading

    return SlamStepResult(
        odom_pos=odom_pos,
        odom_heading=odom_heading,
        perception=p,
        candidates=candidates,
        best=best,
        corrected_pos=best.pos,
        corrected_heading=best.heading
    )


# ============================================================
# FRONTIER EXPLORATION
# ============================================================

_DIRS_4 = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1)
]

_DELTA_TO_HEADING = {
    v: k
    for k, v in HEADING_DELTA.items()
}


def _bfs_to_nearest_frontier(
    m: np.ndarray,
    start: Tuple[int, int],
    traversable
) -> Optional[List[Tuple[int, int]]]:

    size_r, size_c = m.shape

    visited = {start}

    parent = {
        start: None
    }

    queue = deque([start])

    def is_frontier(cell):

        r, c = cell

        for dr, dc in _DIRS_4:

            rr = r + dr
            cc = c + dc

            if (
                0 <= rr < size_r
                and 0 <= cc < size_c
                and m[rr, cc] == UNEXPLORED
            ):
                return True

        return False

    def unexplored_neighbor(cell):

        r, c = cell

        for dr, dc in _DIRS_4:

            rr = r + dr
            cc = c + dc

            if (
                0 <= rr < size_r
                and 0 <= cc < size_c
                and m[rr, cc] == UNEXPLORED
            ):
                return (rr, cc)

        return None

    start_frontier_nbr = (
        unexplored_neighbor(start)
    )

    if start_frontier_nbr is not None:

        return [
            start,
            start_frontier_nbr
        ]

    while queue:

        cur = queue.popleft()

        r, c = cur

        for dr, dc in _DIRS_4:

            rr = r + dr
            cc = c + dc

            nxt = (
                rr,
                cc
            )

            if not (
                0 <= rr < size_r
                and 0 <= cc < size_c
            ):
                continue

            if nxt in visited:
                continue

            if not traversable(rr, cc):
                continue

            visited.add(nxt)

            parent[nxt] = cur

            if is_frontier(nxt):

                path = [nxt]

                while parent[
                    path[-1]
                ] is not None:

                    path.append(
                        parent[path[-1]]
                    )

                path.reverse()

                return path

            queue.append(nxt)

    return None


def bfs_nearest_frontier(
    m: np.ndarray,
    start: Tuple[int, int]
):

    return _bfs_to_nearest_frontier(
        m,
        start,
        lambda r, c: m[r, c] == FREE
    )


def bfs_nearest_frontier_relaxed(
    m: np.ndarray,
    confirmed_obstacle: np.ndarray,
    start: Tuple[int, int]
):

    def traversable(r, c):

        if m[r, c] == FREE:
            return True

        return (
            m[r, c] == OBSTACLE
            and not confirmed_obstacle[r, c]
        )

    return _bfs_to_nearest_frontier(
        m,
        start,
        traversable
    )


def relocalize_globally(
    m: np.ndarray,
    last_perception: np.ndarray,
    top_k: int = 25
):

    from numpy.lib.stride_tricks import (
        sliding_window_view
    )

    radius = FOV_RADIUS

    pad_val = SIMILARITY_CODE[
        UNEXPLORED
    ]

    sim_code_map = to_similarity_code(m)

    padded = np.pad(
        sim_code_map,
        radius,
        mode="constant",
        constant_values=pad_val
    )

    windows = sliding_window_view(
        padded,
        (
            2 * radius + 1,
            2 * radius + 1
        )
    )[
        :m.shape[0],
        :m.shape[1]
    ]

    p_code = to_similarity_code(
        last_perception
    ).astype(np.int32)

    free_mask = (
        m == FREE
    )

    free_rc = np.argwhere(
        free_mask
    )

    scored = []

    for heading in range(4):

        k = _HEADING_TO_ROT_K[
            heading % 4
        ]

        rotated = np.rot90(
            windows,
            k,
            axes=(2, 3)
        )

        s_all = (
            rotated.astype(np.int32)
            * p_code
        ).sum(
            axis=(2, 3)
        )

        s_free = s_all[
            free_mask
        ]

        for (
            (r, c),
            s
        ) in zip(
            free_rc,
            s_free
        ):

            scored.append(
                (
                    int(s),
                    (
                        int(r),
                        int(c)
                    ),
                    heading
                )
            )

    scored.sort(
        key=lambda x: -x[0]
    )

    return [
        (pos, heading)
        for _, pos, heading
        in scored[:top_k]
    ]


def blind_probe_towards_nearest_unexplored(
    m: np.ndarray,
    corrected_pos: Tuple[int, int]
):

    unexplored_cells = np.argwhere(
        m == UNEXPLORED
    )

    if len(unexplored_cells) == 0:
        return None

    r0, c0 = corrected_pos

    dists = (
        np.abs(
            unexplored_cells[:, 0] - r0
        )
        +
        np.abs(
            unexplored_cells[:, 1] - c0
        )
    )

    tr, tc = unexplored_cells[
        int(np.argmin(dists))
    ]

    dr_sign = (
        1
        if tr > r0
        else (-1 if tr < r0 else 0)
    )

    dc_sign = (
        1
        if tc > c0
        else (-1 if tc < c0 else 0)
    )

    size_r, size_c = m.shape

    candidates = []

    if abs(tr - r0) >= abs(tc - c0):

        if dr_sign != 0:
            candidates.append(
                (dr_sign, 0)
            )

        if dc_sign != 0:
            candidates.append(
                (0, dc_sign)
            )

    else:

        if dc_sign != 0:
            candidates.append(
                (0, dc_sign)
            )

        if dr_sign != 0:
            candidates.append(
                (dr_sign, 0)
            )

    for dr, dc in candidates:

        rr = r0 + dr
        cc = c0 + dc

        if (
            0 <= rr < size_r
            and 0 <= cc < size_c
        ):

            heading = _DELTA_TO_HEADING.get(
                (dr, dc)
            )

            if heading is not None:

                return (
                    (rr, cc),
                    heading
                )

    return None


def next_move_towards(
    path: List[Tuple[int, int]]
):

    if path is None or len(path) < 2:
        return None

    r0, c0 = path[0]
    r1, c1 = path[1]

    heading = _DELTA_TO_HEADING.get(
        (
            r1 - r0,
            c1 - c0
        )
    )

    if heading is None:
        return None

    return (
        (r1, c1),
        heading
    )


# ============================================================
# GUI DESIGN
# ============================================================

PALETTE = {

    # Application
    "bg": "#E9EDF2",
    "panel": "#FFFFFF",
    "border": "#C9D1D9",

    # Text
    "text": "#17212B",
    "muted": "#657383",

    # Main accent
    "accent": "#2457A6",
    "accent_dark": "#183F7A",

    # Status
    "danger": "#C83E4D",
    "success": "#2E7D5B",
    "warning": "#C98218",

    # Map
    "map_unexplored": "#DDE3EA",
    "map_free": "#FAFAF8",
    "map_obstacle": "#343A40",

    # Robot
    "true_wall": "#D32F2F",
    "true_pose": "#1769AA",
    "corrected_pose": "#D97706",
    "odom_path": "#6B4FA1",
}

FONT = "Segoe UI"

HEADING_ARROW = {
    0: (0, -1),
    1: (1, 0),
    2: (0, 1),
    3: (-1, 0),
}

POS_OFFSET_LABELS = {
    (0, 0): "Intended",
    (-1, 0): "Up one",
    (1, 0): "Down one",
    (0, -1): "Left one",
    (0, 1): "Right one",
}

# Correct labels for the actual 4-direction heading system.
HEADING_OFFSET_LABELS = {
    0: "Straight",
    1: "90° CW",
    -1: "90° CCW",
}

HEADING_OFFSET_ORDER = [
    0,
    1,
    -1
]

POS_OFFSET_ORDER = list(
    CANDIDATE_POSITION_OFFSETS
)


# ============================================================
# SCROLLABLE COLUMN
# ============================================================

class ScrollableColumn(tk.Frame):

    def __init__(
        self,
        parent,
        bg,
        width=450,
        **kwargs
    ):

        super().__init__(
            parent,
            bg=bg,
            width=width,
            **kwargs
        )

        self.pack_propagate(False)

        self.canvas = tk.Canvas(
            self,
            bg=bg,
            highlightthickness=0,
            width=width
        )

        self.scrollbar = ttk.Scrollbar(
            self,
            orient="vertical",
            command=self.canvas.yview
        )

        self.body = tk.Frame(
            self.canvas,
            bg=bg
        )

        self.body.bind(
            "<Configure>",
            lambda e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            )
        )

        self._window = self.canvas.create_window(
            (0, 0),
            window=self.body,
            anchor="nw"
        )

        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfig(
                self._window,
                width=e.width
            )
        )

        self.canvas.configure(
            yscrollcommand=self.scrollbar.set
        )

        self.canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.scrollbar.pack(
            side="right",
            fill="y"
        )

        for widget in (
            self.canvas,
            self.body
        ):

            widget.bind(
                "<MouseWheel>",
                self._on_mousewheel
            )

            widget.bind(
                "<Button-4>",
                lambda e:
                self.canvas.yview_scroll(
                    -3,
                    "units"
                )
            )

            widget.bind(
                "<Button-5>",
                lambda e:
                self.canvas.yview_scroll(
                    3,
                    "units"
                )
            )

    def _on_mousewheel(self, event):

        self.canvas.yview_scroll(
            int(-1 * (event.delta / 120)),
            "units"
        )


# ============================================================
# MAIN APPLICATION
# ============================================================

class SlamApp:

    def __init__(self, root):

        self.root = root

        self.P = PALETTE

        self.root.title(
            "SLAM Simulation Environment"
        )

        self.root.configure(
            bg=self.P["bg"]
        )

        self._configure_ttk()

        self.running = False
        self.step_count = 0
        self.collision_count = 0

        self.last_result = None

        self.path_true = []
        self.path_odom = []
        self.path_corrected = []

        self.comparison_shown = False

        self._build_header()
        self._build_main_area()
        self._new_environment()

    # --------------------------------------------------------
    # ttk
    # --------------------------------------------------------

    def _configure_ttk(self):

        style = ttk.Style(self.root)

        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        P = self.P

        style.configure(
            "Horizontal.TProgressbar",
            troughcolor=P["border"],
            background=P["accent"],
            thickness=12
        )

        style.configure(
            "Vertical.TScrollbar",
            background=P["panel"],
            troughcolor=P["bg"],
            bordercolor=P["bg"],
            arrowcolor=P["muted"]
        )

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    def _build_header(self):

        P = self.P

        header = tk.Frame(
            self.root,
            bg=P["panel"],
            highlightbackground=P["border"],
            highlightthickness=1
        )

        header.pack(
            side=tk.TOP,
            fill=tk.X,
            padx=18,
            pady=(18, 10)
        )

        title_area = tk.Frame(
            header,
            bg=P["panel"]
        )

        title_area.pack(
            fill=tk.X,
            padx=20,
            pady=15
        )

        tk.Label(
            title_area,
            text="SLAM Simulation Environment",
            bg=P["panel"],
            fg=P["text"],
            font=(FONT, 18, "bold")
        ).pack(
            anchor="w"
        )

        tk.Label(
            title_area,
            text="Grid-based simultaneous localization and mapping",
            bg=P["panel"],
            fg=P["muted"],
            font=(FONT, 10)
        ).pack(
            anchor="w",
            pady=(3, 0)
        )

        tk.Label(
            title_area,
            text="ALGORITHM 9.2",
            bg=P["panel"],
            fg=P["accent"],
            font=(FONT, 9, "bold")
        ).pack(
            anchor="e"
        )

    # --------------------------------------------------------
    # Main layout
    # --------------------------------------------------------

    def _build_main_area(self,):

        P = self.P

        main = tk.Frame(
            self.root,
            bg=P["bg"]
        )

        main.pack(
            fill=tk.BOTH,
            expand=True,
            padx=18,
            pady=(0, 18)
        )

        # Keep all three panels visible on normal laptop screens.
        # The original minimum widths could push the far-right
        # Candidate Matching panel outside the visible window.
        main.grid_columnconfigure(
            0,
            weight=0,
            minsize=250
        )

        main.grid_columnconfigure(
            1,
            weight=5,
            minsize=430
        )

        main.grid_columnconfigure(
            2,
            weight=5,
            minsize=500
        )

        main.grid_rowconfigure(
            0,
            weight=1
        )

        # Start at a size that fits a typical 1366x768 / 1920x1080
        # desktop while still allowing the layout to expand.
        self.root.geometry(
            "1280x800+20+20"
        )

        self.root.minsize(
            1150,
            720
        )

        self._build_left_sidebar(main)
        self._build_center_map(main)
        self._build_right_results(main)

    # --------------------------------------------------------
    # Left sidebar
    # --------------------------------------------------------

    def _build_left_sidebar(self, parent):

        P = self.P

        left = tk.Frame(
            parent,
            bg=P["panel"],
            width=285,
            highlightbackground=P["border"],
            highlightthickness=1
        )

        left.grid(
            row=0,
            column=0,
            sticky="nsw",
            padx=(0, 12)
        )

        left.pack_propagate(False)

        padx = 18

        def heading(
            text,
            top=16
        ):

            tk.Label(
                left,
                text=text,
                bg=P["panel"],
                fg=P["accent"],
                font=(FONT, 9, "bold")
            ).pack(
                anchor="w",
                padx=padx,
                pady=(top, 7)
            )

        def divider():

            tk.Frame(
                left,
                bg=P["border"],
                height=1
            ).pack(
                fill=tk.X,
                padx=padx,
                pady=14
            )

        # ====================================================
        # Simulation parameters
        # ====================================================

        heading(
            "SIMULATION PARAMETERS"
        )

        tk.Label(
            left,
            text="Grid size",
            bg=P["panel"],
            fg=P["muted"],
            font=(FONT, 9)
        ).pack(
            anchor="w",
            padx=padx
        )

        self.grid_size_var = tk.IntVar(
            value=DEFAULT_GRID_SIZE
        )

        grid_scale = tk.Scale(
            left,
            from_=5,
            to=100,
            orient=tk.HORIZONTAL,
            variable=self.grid_size_var,
            showvalue=True,
            bg=P["panel"],
            fg=P["text"],
            troughcolor=P["border"],
            highlightthickness=0,
            activebackground=P["accent"],
            font=(FONT, 9),
            length=245
        )

        grid_scale.pack(
            padx=padx,
            pady=(0, 8)
        )

        tk.Label(
            left,
            text="Robot field of view",
            bg=P["panel"],
            fg=P["muted"],
            font=(FONT, 9)
        ).pack(
            anchor="w",
            padx=padx,
            pady=(5, 3)
        )

        fov_frame = tk.Frame(
            left,
            bg="#F1F4F7",
            highlightbackground=P["border"],
            highlightthickness=1
        )

        fov_frame.pack(
            fill=tk.X,
            padx=padx
        )

        tk.Label(
            fov_frame,
            text=f"{FOV_SIZE} × {FOV_SIZE}",
            bg="#F1F4F7",
            fg=P["text"],
            font=(FONT, 10, "bold")
        ).pack(
            side=tk.LEFT,
            padx=10,
            pady=7
        )

        tk.Label(
            fov_frame,
            text="FIXED",
            bg="#F1F4F7",
            fg=P["muted"],
            font=(FONT, 8)
        ).pack(
            side=tk.RIGHT,
            padx=10
        )

        tk.Label(
            left,
            text="Animation interval (ms)",
            bg=P["panel"],
            fg=P["muted"],
            font=(FONT, 9)
        ).pack(
            anchor="w",
            padx=padx,
            pady=(14, 3)
        )

        self.speed_var = tk.IntVar(
            value=STEP_INTERVAL_MS_DEFAULT
        )

        speed_scale = tk.Scale(
            left,
            from_=20,
            to=1000,
            orient=tk.HORIZONTAL,
            variable=self.speed_var,
            showvalue=True,
            bg=P["panel"],
            fg=P["text"],
            troughcolor=P["border"],
            highlightthickness=0,
            activebackground=P["accent"],
            font=(FONT, 9),
            length=245
        )

        speed_scale.pack(
            padx=padx,
            pady=(0, 8)
        )

        tk.Label(
            left,
            text="Obstacle coverage (%)",
            bg=P["panel"],
            fg=P["muted"],
            font=(FONT, 9)
        ).pack(
            anchor="w",
            padx=padx
        )

        self.coverage_var = tk.IntVar(
            value=int(
                OBSTACLE_COVERAGE_TARGET * 100
            )
        )

        coverage_scale = tk.Scale(
            left,
            from_=5,
            to=60,
            orient=tk.HORIZONTAL,
            variable=self.coverage_var,
            showvalue=True,
            bg=P["panel"],
            fg=P["text"],
            troughcolor=P["border"],
            highlightthickness=0,
            activebackground=P["accent"],
            font=(FONT, 9),
            length=245
        )

        coverage_scale.pack(
            padx=padx
        )

        tk.Label(
            left,
            text=(
                "Regenerate the environment after "
                "changing coverage."
            ),
            bg=P["panel"],
            fg=P["muted"],
            font=(FONT, 8),
            wraplength=245,
            justify="left"
        ).pack(
            anchor="w",
            padx=padx,
            pady=(2, 4)
        )

        divider()

        # ====================================================
        # Controls
        # ====================================================

        heading(
            "SIMULATION CONTROL",
            top=0
        )

        self._make_button(
            left,
            "Generate New Environment",
            P["accent"],
            "white",
            command=self._new_environment
        ).pack(
            fill=tk.X,
            padx=padx,
            pady=(0, 8)
        )

        self._make_button(
            left,
            "Reset Robot",
            "#EEF1F4",
            P["text"],
            border=P["border"],
            command=self._reset_robot_same_env
        ).pack(
            fill=tk.X,
            padx=padx,
            pady=(0, 8)
        )

        self.start_pause_btn = self._make_button(
            left,
            "Start Simulation",
            P["success"],
            "white",
            command=self._toggle_run
        )

        self.start_pause_btn.pack(
            fill=tk.X,
            padx=padx,
            pady=(0, 8)
        )

        divider()

        # ====================================================
        # Robot status
        # ====================================================

        heading(
            "ROBOT STATUS",
            top=0
        )

        self.stats_rows = {}

        stats = [
            (
                "coverage",
                "Obstacle coverage"
            ),
            (
                "true",
                "True pose"
            ),
            (
                "odom",
                "Odometry estimate"
            ),
            (
                "corrected",
                "Corrected pose"
            )
        ]

        for key, label in stats:

            frame = tk.Frame(
                left,
                bg=P["panel"]
            )

            frame.pack(
                fill=tk.X,
                padx=padx,
                pady=5
            )

            tk.Label(
                frame,
                text=label,
                bg=P["panel"],
                fg=P["muted"],
                font=(FONT, 8)
            ).pack(
                anchor="w"
            )

            value = tk.StringVar(
                value="-"
            )

            tk.Label(
                frame,
                textvariable=value,
                bg=P["panel"],
                fg=P["text"],
                font=(FONT, 9, "bold"),
                anchor="w"
            ).pack(
                anchor="w",
                pady=(1, 0)
            )

            self.stats_rows[key] = value

    # --------------------------------------------------------
    # Button
    # --------------------------------------------------------

    def _make_button(
        self,
        parent,
        text,
        bg,
        fg,
        command,
        border=None
    ):

        btn = tk.Button(
            parent,
            text=text,
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground=fg,
            font=(FONT, 10, "bold"),
            relief="flat",
            bd=0,
            padx=10,
            pady=8,
            command=command,
            cursor="hand2"
        )

        if border:

            btn.configure(
                highlightbackground=border,
                highlightthickness=1
            )

        return btn

    # --------------------------------------------------------
    # Badge
    # --------------------------------------------------------

    def _make_badge(
        self,
        parent,
        text,
        color
    ):

        lbl = tk.Label(
            parent,
            text=text,
            bg=color,
            fg="white",
            font=(FONT, 9, "bold"),
            padx=9,
            pady=4
        )

        lbl.pack(
            side=tk.LEFT,
            padx=(5, 0)
        )

        return lbl

    # --------------------------------------------------------
    # Center map
    # --------------------------------------------------------

    def _build_center_map(self, parent):

        P = self.P

        center = tk.Frame(
            parent,
            bg=P["bg"]
        )

        center.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=6
        )

        header = tk.Frame(
            center,
            bg=P["bg"]
        )

        header.pack(
            side=tk.TOP,
            fill=tk.X,
            pady=(0, 7)
        )

        tk.Label(
            header,
            text="Robot Workspace",
            bg=P["bg"],
            fg=P["text"],
            font=(FONT, 13, "bold")
        ).pack(
            side=tk.LEFT
        )

        badge_row = tk.Frame(
            header,
            bg=P["bg"]
        )

        badge_row.pack(
            side=tk.RIGHT
        )

        self.badge_steps = self._make_badge(
            badge_row,
            "Steps: 0",
            P["accent"]
        )

        self.badge_collisions = self._make_badge(
            badge_row,
            "Collisions: 0",
            P["danger"]
        )

        prog_strip = tk.Frame(
            center,
            bg=P["bg"]
        )

        prog_strip.pack(
            side=tk.TOP,
            fill=tk.X,
            pady=(0, 8)
        )

        self.progress = ttk.Progressbar(
            prog_strip,
            orient="horizontal",
            mode="determinate",
            style="Horizontal.TProgressbar"
        )

        self.progress.pack(
            side=tk.LEFT,
            fill=tk.X,
            expand=True,
            padx=(0, 10)
        )

        self.progress_caption = tk.Label(
            prog_strip,
            text="0.0% explored",
            bg=P["bg"],
            fg=P["muted"],
            font=(FONT, 9),
            width=14,
            anchor="e"
        )

        self.progress_caption.pack(
            side=tk.RIGHT
        )

        self.map_fig, self.map_ax = plt.subplots(
            figsize=(7.5, 7.5)
        )

        self.map_fig.patch.set_facecolor(
            P["panel"]
        )

        self.map_ax.set_facecolor(
            P["panel"]
        )

        self.map_canvas = FigureCanvasTkAgg(
            self.map_fig,
            master=center
        )

        self.map_canvas.get_tk_widget().pack(
            fill=tk.BOTH,
            expand=True
        )

        self._build_legend(center)

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    def _build_legend(self, parent):

        P = self.P

        legend = tk.Frame(
            parent,
            bg=P["bg"]
        )

        legend.pack(
            side=tk.TOP,
            fill=tk.X,
            pady=(10, 0)
        )

        items = [
            (
                "Unexplored",
                P["map_unexplored"]
            ),
            (
                "Free",
                P["map_free"]
            ),
            (
                "Obstacle",
                P["map_obstacle"]
            ),
            (
                "True path",
                P["true_pose"]
            ),
            (
                "Corrected pose",
                P["corrected_pose"]
            )
        ]

        for text, color in items:

            item = tk.Frame(
                legend,
                bg=P["bg"]
            )

            item.pack(
                side=tk.LEFT,
                padx=(0, 15)
            )

            if text in (
                "True path",
                "Corrected pose"
            ):

                marker = tk.Canvas(
                    item,
                    width=22,
                    height=12,
                    bg=P["bg"],
                    highlightthickness=0
                )

                marker.create_line(
                    1,
                    6,
                    21,
                    6,
                    fill=color,
                    width=3
                )

                marker.pack(
                    side=tk.LEFT,
                    padx=(0, 5)
                )

            else:

                marker = tk.Canvas(
                    item,
                    width=14,
                    height=14,
                    bg=P["bg"],
                    highlightthickness=1,
                    highlightbackground=P["border"]
                )

                marker.create_rectangle(
                    1,
                    1,
                    13,
                    13,
                    fill=color,
                    outline=""
                )

                marker.pack(
                    side=tk.LEFT,
                    padx=(0, 5)
                )

            tk.Label(
                item,
                text=text,
                bg=P["bg"],
                fg=P["muted"],
                font=(FONT, 8)
            ).pack(
                side=tk.LEFT
            )

    # --------------------------------------------------------
    # Right result panel
    # --------------------------------------------------------

    def _build_right_results(self, parent):

        P = self.P

        outer = tk.Frame(
            parent,
            bg=P["panel"],
            highlightbackground=P["border"],
            highlightthickness=1
        )

        outer.grid(
            row=0,
            column=2,
            sticky="nsew",
            padx=(8, 0)
        )

        # Give the lower diagnostics section enough vertical space
        # for the complete 5 x 3 candidate table.
        outer.grid_rowconfigure(
            2,
            weight=2
        )

        outer.grid_rowconfigure(
            4,
            weight=1,
            minsize=245
        )

        outer.grid_columnconfigure(
            0,
            weight=1
        )

        tk.Label(
            outer,
            text="Localization & Mapping",
            bg=P["panel"],
            fg=P["text"],
            font=(FONT, 14, "bold")
        ).grid(
            row=0,
            column=0,
            sticky="w",
            padx=18,
            pady=(14, 3)
        )

        tk.Label(
            outer,
            text=(
                "Current belief map and pose-matching diagnostics"
            ),
            bg=P["panel"],
            fg=P["muted"],
            font=(FONT, 9)
        ).grid(
            row=1,
            column=0,
            sticky="w",
            padx=18,
            pady=(0, 7)
        )

        map_frame = tk.Frame(
            outer,
            bg=P["panel"]
        )

        map_frame.grid(
            row=2,
            column=0,
            sticky="nsew",
            padx=12,
            pady=(0, 8)
        )

        map_frame.grid_rowconfigure(
            0,
            weight=1
        )

        map_frame.grid_columnconfigure(
            0,
            weight=1
        )

        self.maps_fig, self.maps_axes = plt.subplots(
            figsize=(6.5, 4.8)
        )

        self.maps_fig.patch.set_facecolor(
            P["panel"]
        )

        self.maps_canvas = FigureCanvasTkAgg(
            self.maps_fig,
            master=map_frame
        )

        self.maps_canvas.get_tk_widget().grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        separator = tk.Frame(
            outer,
            bg=P["border"],
            height=1
        )

        separator.grid(
            row=3,
            column=0,
            sticky="ew",
            padx=16,
            pady=4
        )

        bottom = tk.Frame(
            outer,
            bg=P["panel"]
        )

        bottom.grid(
            row=4,
            column=0,
            sticky="nsew",
            padx=16,
            pady=(4, 14)
        )

        bottom.grid_columnconfigure(
            0,
            weight=1,
            minsize=430
        )

        bottom.grid_columnconfigure(
            1,
            weight=1,
            minsize=430
        )

        bottom.grid_rowconfigure(
            0,
            weight=1
        )

        left_split = tk.Frame(
            bottom,
            bg=P["panel"]
        )

        left_split.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 8)
        )

        right_split = tk.Frame(
            bottom,
            bg=P["panel"]
        )

        right_split.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=(8, 0)
        )

        tk.Label(
            left_split,
            text="Pose Correction",
            bg=P["panel"],
            fg=P["accent"],
            font=(FONT, 11, "bold")
        ).pack(
            anchor="w"
        )

        tk.Label(
            left_split,
            text=(
                "Expected window  ·  Sensor observation  ·  Similarity"
            ),
            bg=P["panel"],
            fg=P["muted"],
            font=(FONT, 9)
        ).pack(
            anchor="w",
            pady=(2, 5)
        )

        self.matrices_fig, self.matrices_axes = plt.subplots(
            1,
            3,
            figsize=(5.2, 1.9)
        )

        self.matrices_fig.patch.set_facecolor(
            P["panel"]
        )

        self.matrices_canvas = FigureCanvasTkAgg(
            self.matrices_fig,
            master=left_split
        )

        self.matrices_canvas.get_tk_widget().pack(
            fill=tk.BOTH,
            expand=True
        )

        tk.Label(
            right_split,
            text="Candidate Matching",
            bg=P["panel"],
            fg=P["accent"],
            font=(FONT, 11, "bold")
        ).pack(
            anchor="w"
        )

        tk.Label(
            right_split,
            text="Position and heading candidates",
            bg=P["panel"],
            fg=P["muted"],
            font=(FONT, 9)
        ).pack(
            anchor="w",
            pady=(2, 5)
        )

        self.table_frame = tk.Frame(
            right_split,
            bg=P["panel"]
        )

        self.table_frame.pack(
            fill=tk.X,
            expand=False,
            anchor="nw"
        )

        self._build_similarity_table_widgets()

    # --------------------------------------------------------
    # Similarity table
    # --------------------------------------------------------

    def _build_similarity_table_widgets(self):

        P = self.P

        self.table_labels = {}

        header_font = (
            FONT,
            8,
            "bold"
        )

        cell_font = (
            FONT,
            8
        )

        # The table is deliberately kept compact so that all
        # 15 candidate cells remain visible on smaller screens.
        first_col_width = 10
        cell_width = 8

        # Give every table column an equal, predictable size.
        self.table_frame.grid_columnconfigure(
            0,
            weight=1
        )

        for col in range(1, 4):
            self.table_frame.grid_columnconfigure(
                col,
                weight=1
            )

        tk.Label(
            self.table_frame,
            text="Pos / Head",
            width=first_col_width,
            bg=P["accent"],
            fg="white",
            font=header_font,
            padx=2,
            pady=3
        ).grid(
            row=0,
            column=0,
            padx=1,
            pady=1,
            sticky="nsew"
        )

        for j, dh in enumerate(
            HEADING_OFFSET_ORDER
        ):

            tk.Label(
                self.table_frame,
                text=HEADING_OFFSET_LABELS[dh],
                width=cell_width,
                bg=P["accent"],
                fg="white",
                font=header_font,
                padx=2,
                pady=3
            ).grid(
                row=0,
                column=j + 1,
                padx=1,
                pady=1,
                sticky="nsew"
            )

        for i, offset in enumerate(
            POS_OFFSET_ORDER
        ):

            row_bg = (
                P["panel"]
                if i % 2 == 0
                else "#F4F6F8"
            )

            tk.Label(
                self.table_frame,
                text=POS_OFFSET_LABELS[offset],
                width=first_col_width,
                bg=row_bg,
                fg=P["muted"],
                font=cell_font,
                anchor="w",
                padx=3,
                pady=3
            ).grid(
                row=i + 1,
                column=0,
                padx=1,
                pady=1,
                sticky="nsew"
            )

            for j, dh in enumerate(
                HEADING_OFFSET_ORDER
            ):

                lbl = tk.Label(
                    self.table_frame,
                    text="-",
                    width=cell_width,
                    bg=row_bg,
                    fg=P["text"],
                    font=cell_font,
                    padx=2,
                    pady=3
                )

                lbl.grid(
                    row=i + 1,
                    column=j + 1,
                    padx=1,
                    pady=1,
                    sticky="nsew"
                )

                self.table_labels[
                    (
                        offset,
                        dh,
                        "base_bg"
                    )
                ] = row_bg

                self.table_labels[
                    (
                        offset,
                        dh
                    )
                ] = lbl

    # ========================================================
    # SIMULATION CONTROL
    # ========================================================

    def _new_environment(self):

        self._pause()

        size = max(
            MIN_GRID_SIZE,
            min(
                MAX_GRID_SIZE,
                int(self.grid_size_var.get())
            )
        )

        target = max(
            0.05,
            min(
                0.60,
                self.coverage_var.get() / 100.0
            )
        )

        self.env = Environment(
            size=size,
            obstacle_target=target
        )

        self._reset_robot_same_env()

    def _reset_robot_same_env(self):

        self._pause()

        self.robot = Robot(
            self.env
        )

        self.m = np.full(
            (
                self.env.size,
                self.env.size
            ),
            UNEXPLORED,
            dtype=np.int8
        )

        self.confirmed_obstacle = np.zeros(
            (
                self.env.size,
                self.env.size
            ),
            dtype=bool
        )

        self.initial_scan_done = False

        self.robot.corrected_pos = (
            self.robot.true_pos
        )

        self.robot.corrected_heading = (
            self.robot.true_heading
        )

        self.step_count = 0
        self.collision_count = 0

        self.last_result = None

        self.comparison_shown = False

        self.path_true = [
            self.robot.true_pos
        ]

        self.path_odom = [
            self.robot.odom_pos
        ]

        self.path_corrected = [
            self.robot.corrected_pos
        ]

        self._redraw_map()
        self._redraw_live_maps()
        self._redraw_matrices()
        self._redraw_table()
        self._update_status()

    def _toggle_run(self):

        if self.running:

            self._pause()

        else:

            self.running = True

            self.start_pause_btn.config(
                text="Pause Simulation",
                bg=self.P["warning"]
            )

            self._loop()

    def _pause(self):

        self.running = False

        if hasattr(
            self,
            "start_pause_btn"
        ):

            self.start_pause_btn.config(
                text="Start Simulation",
                bg=self.P["success"]
            )

    def _loop(self):

        if not self.running:
            return

        self._do_one_exploration_tick()

        if self.running:

            self.root.after(
                int(self.speed_var.get()),
                self._loop
            )

    # ========================================================
    # EXPLORATION
    # ========================================================

    def _do_one_exploration_tick(self):

        if not self.initial_scan_done:

            perception = self.robot.sense()

            update_map(
                self.m,
                perception,
                self.robot.corrected_pos,
                self.robot.corrected_heading
            )

            self.initial_scan_done = True

            self._redraw_map()
            self._redraw_live_maps()
            self._update_status()

            return

        path = bfs_nearest_frontier(
            self.m,
            self.robot.corrected_pos
        )

        if (
            path is None
            or len(path) < 2
        ):

            path = bfs_nearest_frontier_relaxed(
                self.m,
                self.confirmed_obstacle,
                self.robot.corrected_pos
            )

        if (
            path is None
            or len(path) < 2
        ) and self.last_result is not None:

            for (
                new_pos,
                new_heading
            ) in relocalize_globally(
                self.m,
                self.last_result.perception
            ):

                candidate_path = (
                    bfs_nearest_frontier(
                        self.m,
                        new_pos
                    )
                )

                if (
                    candidate_path is None
                    or len(candidate_path) < 2
                ):

                    candidate_path = (
                        bfs_nearest_frontier_relaxed(
                            self.m,
                            self.confirmed_obstacle,
                            new_pos
                        )
                    )

                if (
                    candidate_path is not None
                    and len(candidate_path) >= 2
                ):

                    self.robot.corrected_pos = (
                        new_pos
                    )

                    self.robot.corrected_heading = (
                        new_heading
                    )

                    path = candidate_path

                    break

        nxt = None

        if (
            path is not None
            and len(path) >= 2
        ):

            nxt = next_move_towards(
                path
            )

        if nxt is None:

            nxt = blind_probe_towards_nearest_unexplored(
                self.m,
                self.robot.corrected_pos
            )

        if nxt is None:

            self._pause()

            self._show_final_comparison()

            return

        (
            (nr, nc),
            heading
        ) = nxt

        if not self.env.is_free(
            nr,
            nc
        ):

            self.m[
                nr,
                nc
            ] = OBSTACLE

            self.confirmed_obstacle[
                nr,
                nc
            ] = True

            self.collision_count += 1

            self._redraw_map()
            self._redraw_live_maps()
            self._update_status()

            return

        if self.m[
            nr,
            nc
        ] == OBSTACLE:

            self.m[
                nr,
                nc
            ] = FREE

        self.robot.move_true(
            (
                nr,
                nc
            ),
            heading
        )

        self.last_result = slam_step(
            self.m,
            self.robot
        )

        self.step_count += 1

        self.path_true.append(
            self.robot.true_pos
        )

        self.path_odom.append(
            self.last_result.odom_pos
        )

        self.path_corrected.append(
            self.robot.corrected_pos
        )

        self._redraw_map()
        self._redraw_matrices()
        self._redraw_live_maps()
        self._redraw_table()
        self._update_status()

        total = (
            self.env.size
            * self.env.size
        )

        unexplored = int(
            (
                self.m == UNEXPLORED
            ).sum()
        )

        if (
            unexplored == 0
            and not self.comparison_shown
        ):

            self._pause()

            self._show_final_comparison()

    # ========================================================
    # FINAL COMPARISON
    # ========================================================

    def _show_final_comparison(self):

        if self.comparison_shown:
            return

        truth = self.env.true_map
        slam = self.m

        comparable = (
            (truth != UNEXPLORED)
            &
            (slam != UNEXPLORED)
        )

        sim_map = np.zeros(
            truth.shape,
            dtype=np.int8
        )

        sim_map[
            comparable
            &
            (truth != slam)
        ] = 1

        n_comparable = int(
            comparable.sum()
        )

        n_match = int(
            (
                comparable
                &
                (truth == slam)
            ).sum()
        )

        n_mismatch = (
            n_comparable
            - n_match
        )

        err_pct = (
            100.0
            * n_mismatch
            / max(
                1,
                n_comparable
            )
        )

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(16, 5.8)
        )

        fig.patch.set_facecolor(
            self.P["panel"]
        )

        fig.suptitle(
            (
                f"Final Map Comparison  |  "
                f"Agreement {100.0 - err_pct:.2f}%  |  "
                f"Mismatch {err_pct:.2f}%  |  "
                f"Comparable cells: {n_comparable}"
            ),
            fontsize=13,
            color=self.P["text"]
        )

        state_cmap = ListedColormap(
            [
                self.P["map_unexplored"],
                self.P["map_free"],
                self.P["map_obstacle"]
            ]
        )

        state_norm = BoundaryNorm(
            [
                -1.5,
                -0.5,
                0.5,
                1.5
            ],
            state_cmap.N
        )

        ax = axes[0]

        ax.imshow(
            truth,
            cmap=state_cmap,
            norm=state_norm,
            interpolation="nearest"
        )

        ax.set_title(
            "Original Map",
            fontsize=12,
            color=self.P["text"]
        )

        self._label_cells(
            ax,
            truth,
            color_for_zero="#303030",
            color_for_one="white"
        )

        ax = axes[1]

        ax.imshow(
            slam,
            cmap=state_cmap,
            norm=state_norm,
            interpolation="nearest"
        )

        ax.set_title(
            "SLAM Map",
            fontsize=12,
            color=self.P["text"]
        )

        self._label_cells(
            ax,
            slam,
            color_for_zero="#303030",
            color_for_one="white"
        )

        ax = axes[2]

        sim_cmap = ListedColormap(
            [
                self.P["success"],
                self.P["danger"]
            ]
        )

        sim_norm = BoundaryNorm(
            [
                -0.5,
                0.5,
                1.5
            ],
            sim_cmap.N
        )

        ax.imshow(
            sim_map,
            cmap=sim_cmap,
            norm=sim_norm,
            interpolation="nearest"
        )

        ax.set_title(
            "Similarity Map  "
            "(0 = match, 1 = mismatch)",
            fontsize=12,
            color=self.P["text"]
        )

        self._label_cells(
            ax,
            sim_map,
            color_for_zero="white",
            color_for_one="white"
        )

        for ax in axes:

            ax.set_xticks([])
            ax.set_yticks([])

            ax.set_aspect(
                "equal"
            )

            for spine in ax.spines.values():

                spine.set_color(
                    self.P["border"]
                )

        fig.tight_layout(
            rect=[
                0,
                0,
                1,
                0.95
            ]
        )

        self.comparison_shown = True

        print("=" * 60)
        print("FINAL MAP COMPARISON")
        print(
            f"  Comparable cells : {n_comparable}"
        )
        print(
            f"  Matches          : "
            f"{n_match} "
            f"({100.0 - err_pct:.2f}%)"
        )
        print(
            f"  Mismatches       : "
            f"{n_mismatch} "
            f"({err_pct:.2f}%)"
        )
        print("=" * 60)

        plt.show(
            block=False
        )

        plt.draw()

        self._comparison_fig = fig

    # ========================================================
    # CELL LABELS
    # ========================================================

    def _label_cells(
        self,
        ax,
        grid,
        color_for_zero="black",
        color_for_one="white"
    ):

        n = grid.shape[0]

        for r in range(n):

            for c in range(n):

                v = int(
                    grid[r, c]
                )

                if v == 0:
                    tc = color_for_zero

                else:
                    tc = color_for_one

                ax.text(
                    c,
                    r,
                    str(v),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=tc,
                    zorder=4,
                    fontweight="bold"
                )

    # ========================================================
    # STATUS
    # ========================================================

    def _update_status(self):

        total = (
            self.env.size
            * self.env.size
        )

        unexplored = int(
            (
                self.m == UNEXPLORED
            ).sum()
        )

        explored_pct = (
            100.0
            * (total - unexplored)
            / total
        )

        self.badge_steps.config(
            text=f"Steps: {self.step_count}"
        )

        self.badge_collisions.config(
            text=f"Collisions: {self.collision_count}"
        )

        self.progress["value"] = (
            explored_pct
        )

        self.progress_caption.config(
            text=f"{explored_pct:.1f}% explored"
        )

        odom = (
            self.robot.odom_pos
            if self.last_result is None
            else self.last_result.odom_pos
        )

        target_pct = (
            self.env.obstacle_target
            * 100
        )

        self.stats_rows[
            "coverage"
        ].set(
            f"{self.env.obstacle_fraction()*100:.1f}% "
            f"(target {target_pct:.0f}%)"
        )

        self.stats_rows[
            "true"
        ].set(
            f"{self.robot.true_pos} "
            f"({HEADINGS[self.robot.true_heading]})"
        )

        self.stats_rows[
            "odom"
        ].set(
            f"{odom}"
        )

        self.stats_rows[
            "corrected"
        ].set(
            f"{self.robot.corrected_pos} "
            f"({HEADINGS[self.robot.corrected_heading]})"
        )

    # ========================================================
    # LIVE MAP
    # ========================================================

    def _redraw_map(self):

        P = self.P

        ax = self.map_ax

        ax.clear()

        cmap = ListedColormap(
            [
                P["map_unexplored"],
                P["map_free"],
                P["map_obstacle"]
            ]
        )

        norm = BoundaryNorm(
            [
                -1.5,
                -0.5,
                0.5,
                1.5
            ],
            cmap.N
        )

        ax.imshow(
            self.m,
            cmap=cmap,
            norm=norm,
            interpolation="nearest"
        )

        self._draw_wall_edges(
            ax,
            self.m
        )

        if self.env.size <= 60:

            ax.set_xticks(
                np.arange(
                    -0.5,
                    self.env.size,
                    1
                ),
                minor=True
            )

            ax.set_yticks(
                np.arange(
                    -0.5,
                    self.env.size,
                    1
                ),
                minor=True
            )

            ax.grid(
                which="minor",
                color=P["border"],
                linewidth=0.4,
                alpha=0.30
            )

        if len(
            self.path_true
        ) > 1:

            pts = self._orthogonal_path(
                self.path_true
            )

            r, c = zip(*pts)

            ax.plot(
                c,
                r,
                color=P["true_pose"],
                linewidth=2.0,
                alpha=0.75,
                zorder=7
            )

        self._draw_ground_truth_walls(
            ax
        )

        self._draw_pose(
            ax,
            self.robot.true_pos,
            self.robot.true_heading,
            P["true_pose"]
        )

        self._draw_pose(
            ax,
            self.robot.corrected_pos,
            self.robot.corrected_heading,
            P["corrected_pose"]
        )

        r, c = self.robot.true_pos

        rad = FOV_RADIUS

        ax.add_patch(
            Rectangle(
                (
                    c - rad - 0.5,
                    r - rad - 0.5
                ),
                2 * rad + 1,
                2 * rad + 1,
                fill=False,
                edgecolor=P["true_pose"],
                linewidth=1.5,
                linestyle=":",
                zorder=9
            )
        )

        ax.set_xlim(
            -0.5,
            self.env.size - 0.5
        )

        ax.set_ylim(
            self.env.size - 0.5,
            -0.5
        )

        ax.set_aspect(
            "equal",
            adjustable="box"
        )

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.set_title(
            "Live Map  |  Ground-truth boundaries",
            fontsize=10,
            color=P["muted"]
        )

        self.map_fig.tight_layout(
            pad=1.0
        )

        self.map_canvas.draw_idle()

    # ========================================================
    # WALL EDGES
    # ========================================================

    def _draw_wall_edges(
        self,
        ax,
        m,
        color="#343A40",
        linewidth=2.0
    ):

        n = m.shape[0]

        obst = (
            m == OBSTACLE
        )

        if not obst.any():
            return

        top = (
            obst
            &
            np.vstack(
                [
                    np.ones(
                        (1, n),
                        bool
                    ),
                    ~obst[:-1, :]
                ]
            )
        )

        bottom = (
            obst
            &
            np.vstack(
                [
                    ~obst[1:, :],
                    np.ones(
                        (1, n),
                        bool
                    )
                ]
            )
        )

        left = (
            obst
            &
            np.hstack(
                [
                    np.ones(
                        (n, 1),
                        bool
                    ),
                    ~obst[:, :-1]
                ]
            )
        )

        right = (
            obst
            &
            np.hstack(
                [
                    ~obst[:, 1:],
                    np.ones(
                        (n, 1),
                        bool
                    )
                ]
            )
        )

        segs = []

        for r, c in np.argwhere(top):

            segs.append(
                [
                    (c - 0.5, r - 0.5),
                    (c + 0.5, r - 0.5)
                ]
            )

        for r, c in np.argwhere(bottom):

            segs.append(
                [
                    (c - 0.5, r + 0.5),
                    (c + 0.5, r + 0.5)
                ]
            )

        for r, c in np.argwhere(left):

            segs.append(
                [
                    (c - 0.5, r - 0.5),
                    (c - 0.5, r + 0.5)
                ]
            )

        for r, c in np.argwhere(right):

            segs.append(
                [
                    (c + 0.5, r - 0.5),
                    (c + 0.5, r + 0.5)
                ]
            )

        if segs:

            lc = LineCollection(
                segs,
                colors=color,
                linewidths=linewidth,
                zorder=6,
                capstyle="round"
            )

            ax.add_collection(lc)

    # ========================================================
    # ORTHOGONAL PATH
    # ========================================================

    def _orthogonal_path(self, path):

        if not path:
            return []

        result = [
            path[0]
        ]

        for (
            (r0, c0),
            (r1, c1)
        ) in zip(
            path[:-1],
            path[1:]
        ):

            if (
                r0 != r1
                and c0 != c1
            ):

                intermediate = (
                    r0,
                    c1
                )

                result.append(
                    intermediate
                )

            result.append(
                (r1, c1)
            )

        return result

    # ========================================================
    # POSE
    # ========================================================

    def _draw_pose(
        self,
        ax,
        pos,
        heading,
        color
    ):

        r, c = pos

        dc, dr = HEADING_ARROW[
            heading % 4
        ]

        ax.add_patch(
            FancyArrow(
                c,
                r,
                dc * 0.7,
                dr * 0.7,
                width=0.1,
                head_width=0.45,
                head_length=0.4,
                color=color,
                length_includes_head=True,
                zorder=10
            )
        )

    # ========================================================
    # MATRICES
    # ========================================================

    def _redraw_matrices(self):

        if self.last_result is None:
            return

        best = self.last_result.best

        titles = [
            "Expected Map Window",
            "Sensor Observation",
            "Similarity Matrix"
        ]

        mats = [
            best.m_matrix,
            best.p_matrix,
            best.s_matrix
        ]

        for ax, mat, title in zip(
            self.matrices_axes,
            mats,
            titles
        ):

            ax.clear()

            if title.startswith(
                "Similarity"
            ):

                ax.imshow(
                    mat,
                    cmap="PiYG",
                    vmin=-4,
                    vmax=4,
                    interpolation="nearest"
                )

            else:

                cmap = ListedColormap(
                    [
                        self.P["map_unexplored"],
                        self.P["map_free"],
                        self.P["map_obstacle"]
                    ]
                )

                norm = BoundaryNorm(
                    [
                        -1.5,
                        -0.5,
                        0.5,
                        1.5
                    ],
                    cmap.N
                )

                ax.imshow(
                    mat,
                    cmap=cmap,
                    norm=norm,
                    interpolation="nearest"
                )

            n = mat.shape[0]

            for i in range(
                n + 1
            ):

                ax.plot(
                    [
                        -0.5,
                        n - 0.5
                    ],
                    [
                        i - 0.5,
                        i - 0.5
                    ],
                    color=self.P["border"],
                    linewidth=1.0,
                    zorder=2
                )

                ax.plot(
                    [
                        i - 0.5,
                        i - 0.5
                    ],
                    [
                        -0.5,
                        n - 0.5
                    ],
                    color=self.P["border"],
                    linewidth=1.0,
                    zorder=2
                )

            obst = (
                mat == OBSTACLE
            )

            if obst.any():

                nn = mat.shape[0]

                ob = (
                    mat == OBSTACLE
                )

                t = (
                    ob
                    &
                    np.vstack(
                        [
                            np.ones(
                                (1, nn),
                                bool
                            ),
                            ~ob[:-1, :]
                        ]
                    )
                )

                b = (
                    ob
                    &
                    np.vstack(
                        [
                            ~ob[1:, :],
                            np.ones(
                                (1, nn),
                                bool
                            )
                        ]
                    )
                )

                l = (
                    ob
                    &
                    np.hstack(
                        [
                            np.ones(
                                (nn, 1),
                                bool
                            ),
                            ~ob[:, :-1]
                        ]
                    )
                )

                rr = (
                    ob
                    &
                    np.hstack(
                        [
                            ~ob[:, 1:],
                            np.ones(
                                (nn, 1),
                                bool
                            )
                        ]
                    )
                )

                segs = []

                for r_, c_ in np.argwhere(t):

                    segs.append(
                        [
                            (
                                c_ - 0.5,
                                r_ - 0.5
                            ),
                            (
                                c_ + 0.5,
                                r_ - 0.5
                            )
                        ]
                    )

                for r_, c_ in np.argwhere(b):

                    segs.append(
                        [
                            (
                                c_ - 0.5,
                                r_ + 0.5
                            ),
                            (
                                c_ + 0.5,
                                r_ + 0.5
                            )
                        ]
                    )

                for r_, c_ in np.argwhere(l):

                    segs.append(
                        [
                            (
                                c_ - 0.5,
                                r_ - 0.5
                            ),
                            (
                                c_ - 0.5,
                                r_ + 0.5
                            )
                        ]
                    )

                for r_, c_ in np.argwhere(rr):

                    segs.append(
                        [
                            (
                                c_ + 0.5,
                                r_ - 0.5
                            ),
                            (
                                c_ + 0.5,
                                r_ + 0.5
                            )
                        ]
                    )

                if segs:

                    ax.add_collection(
                        LineCollection(
                            segs,
                            colors="#343A40",
                            linewidths=1.6,
                            zorder=3,
                            capstyle="round"
                        )
                    )

            for i in range(n):

                for j in range(n):

                    v = int(
                        mat[i, j]
                    )

                    if v == 0:

                        tc = "#303030"

                    elif abs(v) >= 2:

                        tc = "white"

                    else:

                        tc = "#101010"

                    ax.text(
                        j,
                        i,
                        str(v),
                        ha="center",
                        va="center",
                        fontsize=10,
                        color=tc,
                        zorder=4,
                        fontweight="bold"
                    )

            if (
                title.startswith(
                    "Expected"
                )
                or
                title.startswith(
                    "Sensor"
                )
            ):

                cx = (
                    n - 1
                ) / 2

                cy = (
                    n - 1
                ) / 2

                dc, dr = HEADING_ARROW[0]

                ax.add_patch(
                    FancyArrow(
                        cx,
                        cy,
                        dc * 0.55,
                        dr * 0.55,
                        width=0.08,
                        head_width=0.38,
                        head_length=0.34,
                        color=self.P["accent"],
                        length_includes_head=True,
                        zorder=5
                    )
                )

                ax.plot(
                    cx,
                    cy,
                    marker="o",
                    markersize=5,
                    markerfacecolor=self.P["accent"],
                    markeredgecolor="white",
                    markeredgewidth=0.8,
                    zorder=6
                )

            ax.set_title(
                title,
                fontsize=9,
                color=self.P["muted"]
            )

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():

                spine.set_visible(False)

        self.matrices_fig.tight_layout(
            pad=0.8
        )

        self.matrices_canvas.draw_idle()

    # ========================================================
    # SLAM MAP
    # ========================================================

    def _redraw_live_maps(self):

        P = self.P

        cmap = ListedColormap(
            [
                P["map_unexplored"],
                P["map_free"],
                P["map_obstacle"]
            ]
        )

        norm = BoundaryNorm(
            [
                -1.5,
                -0.5,
                0.5,
                1.5
            ],
            cmap.N
        )

        ax = self.maps_axes

        ax.clear()

        ax.imshow(
            self.m,
            cmap=cmap,
            norm=norm,
            interpolation="nearest"
        )

        self._draw_wall_edges(
            ax,
            self.m
        )

        if self.env.size <= 60:

            ax.set_xticks(
                np.arange(
                    -0.5,
                    self.env.size,
                    1
                ),
                minor=True
            )

            ax.set_yticks(
                np.arange(
                    -0.5,
                    self.env.size,
                    1
                ),
                minor=True
            )

            ax.grid(
                which="minor",
                color=P["border"],
                linewidth=0.4,
                alpha=0.30
            )

        ax.set_xlim(
            -0.5,
            self.env.size - 0.5
        )

        ax.set_ylim(
            self.env.size - 0.5,
            -0.5
        )

        ax.set_aspect(
            "equal",
            adjustable="box"
        )

        ax.set_title(
            "Current Belief Map",
            fontsize=11,
            color=P["muted"],
            pad=8
        )

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():

            spine.set_visible(False)

        self.maps_fig.tight_layout(
            pad=0.8
        )

        self.maps_canvas.draw_idle()

    # ========================================================
    # GROUND TRUTH WALLS
    # ========================================================

    def _draw_ground_truth_walls(self, ax):

        P = self.P

        m = self.env.true_map

        n = self.env.size

        if not (
            m == OBSTACLE
        ).any():

            return

        obst = (
            m == OBSTACLE
        )

        top = (
            obst
            &
            np.vstack(
                [
                    np.ones(
                        (1, n),
                        bool
                    ),
                    ~obst[:-1, :]
                ]
            )
        )

        bottom = (
            obst
            &
            np.vstack(
                [
                    ~obst[1:, :],
                    np.ones(
                        (1, n),
                        bool
                    )
                ]
            )
        )

        left = (
            obst
            &
            np.hstack(
                [
                    np.ones(
                        (n, 1),
                        bool
                    ),
                    ~obst[:, :-1]
                ]
            )
        )

        right = (
            obst
            &
            np.hstack(
                [
                    ~obst[:, 1:],
                    np.ones(
                        (n, 1),
                        bool
                    )
                ]
            )
        )

        segs = []

        for r, c in np.argwhere(top):

            segs.append(
                [
                    (
                        c - 0.5,
                        r - 0.5
                    ),
                    (
                        c + 0.5,
                        r - 0.5
                    )
                ]
            )

        for r, c in np.argwhere(bottom):

            segs.append(
                [
                    (
                        c - 0.5,
                        r + 0.5
                    ),
                    (
                        c + 0.5,
                        r + 0.5
                    )
                ]
            )

        for r, c in np.argwhere(left):

            segs.append(
                [
                    (
                        c - 0.5,
                        r - 0.5
                    ),
                    (
                        c - 0.5,
                        r + 0.5
                    )
                ]
            )

        for r, c in np.argwhere(right):

            segs.append(
                [
                    (
                        c + 0.5,
                        r - 0.5
                    ),
                    (
                        c + 0.5,
                        r + 0.5
                    )
                ]
            )

        if segs:

            lc = LineCollection(
                segs,
                colors=P["true_wall"],
                linewidths=2.0,
                linestyles=":",
                zorder=8,
                capstyle="round"
            )

            ax.add_collection(
                lc
            )

    # ========================================================
    # SIMILARITY TABLE
    # ========================================================

    def _redraw_table(self):

        if self.last_result is None:
            return

        best = self.last_result.best

        P = self.P

        for (
            key,
            lbl
        ) in [
            (k, v)
            for k, v
            in self.table_labels.items()
            if (
                isinstance(k, tuple)
                and len(k) == 2
            )
        ]:

            offset, dh = key

            base_bg = self.table_labels.get(
                (
                    offset,
                    dh,
                    "base_bg"
                ),
                P["panel"]
            )

            lbl.config(
                bg=base_bg,
                fg=P["text"],
                font=(FONT, 9)
            )

        for cand in self.last_result.candidates:

            lbl = self.table_labels.get(
                (
                    cand.pos_offset,
                    cand.heading_offset
                )
            )

            if lbl is not None:

                lbl.config(
                    text=str(
                        cand.similarity
                    )
                )

        best_lbl = self.table_labels.get(
            (
                best.pos_offset,
                best.heading_offset
            )
        )

        if best_lbl is not None:

            best_lbl.config(
                bg=P["success"],
                fg="white",
                font=(FONT, 9, "bold")
            )


# ============================================================
# MAIN
# ============================================================

def main():

    if "ipykernel" in sys.modules:

        print(
            "This application requires a local desktop display to run."
        )

        return

    root = tk.Tk()

    root.geometry(
        "1750x980+20+20"
    )

    root.minsize(
        1450,
        820
    )

    app = SlamApp(
        root
    )

    root.mainloop()


if __name__ == "__main__":
    main()