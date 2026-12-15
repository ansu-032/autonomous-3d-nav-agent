"""Deterministic multi-strategy 3D route planner using A* and continuous segment checks."""

from __future__ import annotations

import heapq
import math
from typing import Iterable

from nav_agent.geometry import (
    MAX_WAYPOINTS,
    TOLERANCE_M,
    Obstacle,
    SceneConstraints,
    point_distance,
    point_to_box_distance,
    sample_route,
    segment_to_box_distance,
)

Point3 = tuple[float, float, float]


def _build_axis_coords(
    min_val: float,
    max_val: float,
    step: float,
    extra_vals: Iterable[float],
    max_coords: int,
) -> list[float]:
    """Build sorted, deduplicated 1D grid coordinates including key scene landmarks."""
    span = max(0.0, max_val - min_val)
    if span <= 1e-9:
        return [min_val]

    n_uniform = max(2, min(max_coords, int(math.ceil(span / step)) + 1))
    coords = [min_val + (span * i) / (n_uniform - 1) for i in range(n_uniform)]

    for val in extra_vals:
        if min_val - TOLERANCE_M <= val <= max_val + TOLERANCE_M:
            clamped = max(min_val, min(max_val, val))
            coords.append(clamped)

    coords.sort()
    deduped: list[float] = []
    for val in coords:
        if not deduped or abs(val - deduped[-1]) > 0.02:
            deduped.append(val)
    if abs(deduped[-1] - max_val) > 0.02:
        deduped.append(max_val)
    return deduped


def _segment_is_clear(
    a: Point3,
    b: Point3,
    obstacles: list[Obstacle],
    required_clearance: float,
) -> bool:
    """Exact continuous clearance check for segment AB against all obstacle boxes."""
    if not obstacles:
        return True
    seg_min_x = min(a[0], b[0]) - required_clearance - 1e-4
    seg_max_x = max(a[0], b[0]) + required_clearance + 1e-4
    seg_min_y = min(a[1], b[1]) - required_clearance - 1e-4
    seg_max_y = max(a[1], b[1]) + required_clearance + 1e-4
    seg_min_z = min(a[2], b[2]) - required_clearance - 1e-4
    seg_max_z = max(a[2], b[2]) + required_clearance + 1e-4

    for obs in obstacles:
        if (
            obs.max_pt[0] < seg_min_x
            or obs.min_pt[0] > seg_max_x
            or obs.max_pt[1] < seg_min_y
            or obs.min_pt[1] > seg_max_y
            or obs.max_pt[2] < seg_min_z
            or obs.min_pt[2] > seg_max_z
        ):
            continue
        if segment_to_box_distance(a, b, obs.min_pt, obs.max_pt) < required_clearance - TOLERANCE_M:
            return False
    return True


def _shortcut_waypoints(
    waypoints: list[Point3],
    obstacles: list[Obstacle],
    required_clearance: float,
    max_waypoints: int = MAX_WAYPOINTS,
) -> list[Point3]:
    """Greedily collapse collinear/unnecessary intermediate waypoints while keeping segments valid."""
    if len(waypoints) <= 2:
        return list(waypoints)

    simplified = [waypoints[0]]
    idx = 0
    n = len(waypoints)
    while idx < n - 1:
        far = n - 1
        while far > idx + 1:
            if _segment_is_clear(waypoints[idx], waypoints[far], obstacles, required_clearance):
                break
            far -= 1
        simplified.append(waypoints[far])
        idx = far

    # If still above max_waypoints, remove lowest-impact interior points when valid.
    while len(simplified) > max_waypoints:
        best_drop = -1
        best_extra = float("inf")
        for k in range(1, len(simplified) - 1):
            if _segment_is_clear(
                simplified[k - 1], simplified[k + 1], obstacles, required_clearance
            ):
                extra = (
                    point_distance(simplified[k - 1], simplified[k])
                    + point_distance(simplified[k], simplified[k + 1])
                    - point_distance(simplified[k - 1], simplified[k + 1])
                )
                if extra < best_extra:
                    best_extra = extra
                    best_drop = k
        if best_drop == -1:
            break
        simplified.pop(best_drop)

    return simplified


def _min_clearance_at_point(
    pt: Point3,
    obstacles: list[Obstacle],
    bounds_min: Point3,
    bounds_max: Point3,
) -> float:
    """Compute point clearance to obstacles (or to bounds if no obstacles exist)."""
    if not obstacles:
        return min(
            min(pt[axis] - bounds_min[axis], bounds_max[axis] - pt[axis])
            for axis in range(3)
        )
    return min(point_to_box_distance(pt, obs.min_pt, obs.max_pt) for obs in obstacles)


def _astar_search(
    constraints: SceneConstraints,
    grid_step: float,
    max_axis_nodes: int,
    required_clearance: float,
    clearance_weight: float,
    avoid_samples: list[Point3] | None = None,
    avoid_radius: float = 1.85,
    avoid_penalty: float = 12.0,
    hard_avoid: bool = False,
    bias_axis_point: Point3 | None = None,
    bias_weight: float = 0.0,
) -> list[Point3] | None:
    """Run 3D A* on an adaptive landmark-augmented grid and return smoothed waypoints."""
    z_min = constraints.bounds_min[2]
    z_max = min(constraints.bounds_max[2], constraints.max_altitude)
    if z_max + TOLERANCE_M < z_min:
        return None

    extra_axes: list[list[float]] = [[], [], []]
    for axis in range(3):
        extra_axes[axis].extend([constraints.start[axis], constraints.goal[axis]])
        for obs in constraints.obstacles:
            extra_axes[axis].append(obs.min_pt[axis] - required_clearance)
            extra_axes[axis].append(obs.max_pt[axis] + required_clearance)
            extra_axes[axis].append(obs.min_pt[axis] - constraints.clearance)
            extra_axes[axis].append(obs.max_pt[axis] + constraints.clearance)
        # Add gap midpoints between obstacle intervals along each axis.
        for i, obs_a in enumerate(constraints.obstacles):
            for obs_b in constraints.obstacles[i + 1 :]:
                if obs_a.max_pt[axis] <= obs_b.min_pt[axis]:
                    extra_axes[axis].append(0.5 * (obs_a.max_pt[axis] + obs_b.min_pt[axis]))
                elif obs_b.max_pt[axis] <= obs_a.min_pt[axis]:
                    extra_axes[axis].append(0.5 * (obs_b.max_pt[axis] + obs_a.min_pt[axis]))
        if bias_axis_point is not None:
            extra_axes[axis].append(bias_axis_point[axis])

    xs = _build_axis_coords(
        constraints.bounds_min[0], constraints.bounds_max[0], grid_step, extra_axes[0], max_axis_nodes
    )
    ys = _build_axis_coords(
        constraints.bounds_min[1], constraints.bounds_max[1], grid_step, extra_axes[1], max_axis_nodes
    )
    zs = _build_axis_coords(z_min, z_max, grid_step, extra_axes[2], max_axis_nodes)

    nx, ny, nz = len(xs), len(ys), len(zs)
    start_node = (-1, -1, -1)
    goal_node = (-2, -2, -2)

    def node_pos(node: tuple[int, int, int]) -> Point3:
        if node == start_node:
            return constraints.start
        if node == goal_node:
            return constraints.goal
        return (xs[node[0]], ys[node[1]], zs[node[2]])

    # Precompute node validity and point clearances.
    node_clear = [[[0.0] * nz for _ in range(ny)] for _ in range(nx)]
    node_valid = [[[False] * nz for _ in range(ny)] for _ in range(nx)]
    node_penalty = [[[1.0] * nz for _ in range(ny)] for _ in range(nx)]

    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            for iz, z in enumerate(zs):
                pt = (x, y, z)
                clr = _min_clearance_at_point(
                    pt, constraints.obstacles, constraints.bounds_min, constraints.bounds_max
                )
                node_clear[ix][iy][iz] = clr
                if constraints.obstacles and clr < required_clearance - TOLERANCE_M:
                    continue
                if avoid_samples:
                    # Keep immediate neighborhoods of start/goal open so routes can connect.
                    if (
                        point_distance(pt, constraints.start) > 1.25
                        and point_distance(pt, constraints.goal) > 1.25
                    ):
                        min_d = min(point_distance(pt, s) for s in avoid_samples)
                        if min_d < avoid_radius:
                            if hard_avoid:
                                continue
                            node_penalty[ix][iy][iz] = avoid_penalty
                node_valid[ix][iy][iz] = True

    def nearest_grid_indices(pt: Point3) -> list[tuple[int, int, int]]:
        ix0 = min(range(nx), key=lambda i: abs(xs[i] - pt[0]))
        iy0 = min(range(ny), key=lambda i: abs(ys[i] - pt[1]))
        iz0 = min(range(nz), key=lambda i: abs(zs[i] - pt[2]))
        cands: list[tuple[int, int, int]] = []
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dz in (-2, -1, 0, 1, 2):
                    jx, jy, jz = ix0 + dx, iy0 + dy, iz0 + dz
                    if 0 <= jx < nx and 0 <= jy < ny and 0 <= jz < nz:
                        if node_valid[jx][jy][jz]:
                            cands.append((jx, jy, jz))
        return cands

    start_neighbors = nearest_grid_indices(constraints.start)
    goal_neighbors_set = set(nearest_grid_indices(constraints.goal))
    if not start_neighbors or not goal_neighbors_set:
        return None

    neighbors_26 = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    g_score: dict[tuple[int, int, int], float] = {start_node: 0.0}
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    open_heap: list[tuple[float, tuple[int, int, int]]] = [
        (point_distance(constraints.start, constraints.goal), start_node)
    ]
    closed: set[tuple[int, int, int]] = set()

    def edge_cost(u: tuple[int, int, int], v: tuple[int, int, int], pu: Point3, pv: Point3) -> float:
        dist = point_distance(pu, pv)
        cost = dist
        if v != start_node and v != goal_node:
            clr = node_clear[v[0]][v[1]][v[2]]
            if clearance_weight > 0.0:
                cost += dist * (clearance_weight / (max(clr, 0.05) + 0.15))
            cost *= node_penalty[v[0]][v[1]][v[2]]
        if bias_axis_point is not None and bias_weight > 0.0 and v != goal_node:
            cost += bias_weight * point_distance(pv, bias_axis_point) * 0.05
        return cost

    expansions = 0
    max_expansions = 45000

    while open_heap and expansions < max_expansions:
        _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal_node:
            raw_path: list[Point3] = []
            cur = goal_node
            while cur in came_from:
                raw_path.append(node_pos(cur))
                cur = came_from[cur]
            raw_path.append(constraints.start)
            raw_path.reverse()
            return _shortcut_waypoints(
                raw_path, constraints.obstacles, required_clearance, MAX_WAYPOINTS
            )

        closed.add(current)
        expansions += 1
        pu = node_pos(current)

        candidate_neighbors: list[tuple[int, int, int]] = []
        if current == start_node:
            if _segment_is_clear(
                constraints.start, constraints.goal, constraints.obstacles, required_clearance
            ):
                candidate_neighbors.append(goal_node)
            candidate_neighbors.extend(start_neighbors)
        else:
            cx, cy, cz = current
            for dx, dy, dz in neighbors_26:
                nx_i, ny_i, nz_i = cx + dx, cy + dy, cz + dz
                if 0 <= nx_i < nx and 0 <= ny_i < ny and 0 <= nz_i < nz:
                    if node_valid[nx_i][ny_i][nz_i]:
                        candidate_neighbors.append((nx_i, ny_i, nz_i))
            if current in goal_neighbors_set:
                candidate_neighbors.append(goal_node)

        for nxt in candidate_neighbors:
            if nxt in closed:
                continue
            pv = node_pos(nxt)
            if not _segment_is_clear(pu, pv, constraints.obstacles, required_clearance):
                continue
            tentative_g = g_score[current] + edge_cost(current, nxt, pu, pv)
            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                h = point_distance(pv, constraints.goal)
                heapq.heappush(open_heap, (tentative_g + h, nxt))

    return None


def _middle_samples(waypoints: list[Point3]) -> list[Point3]:
    """Return interior samples (excluding start/goal caps) to encourage distinct corridors."""
    pts = sample_route(waypoints, step=0.6)
    if len(pts) <= 4:
        return pts
    trim = max(1, len(pts) // 6)
    return pts[trim:-trim] if len(pts) > 2 * trim else pts


def generate_candidate_routes(
    constraints: SceneConstraints,
    strategy: str = "shortest",
    existing_routes: list[list[Point3]] | None = None,
) -> list[list[list[float]]]:
    """Generate deterministic candidate waypoint lists for the requested strategy.

    Strategies:
      - direct: direct straight-line [start, goal] candidate
      - shortest: Euclidean-optimal A*
      - clearance: high-clearance A* (with clearance inflation sweep)
      - diversify: multi-corridor search avoiding already accepted routes
      - fine_grid: higher-resolution A* (+ diversified high-res variants)
    """
    existing = existing_routes or []
    spans = [
        constraints.bounds_max[0] - constraints.bounds_min[0],
        constraints.bounds_max[1] - constraints.bounds_min[1],
        min(constraints.bounds_max[2], constraints.max_altitude) - constraints.bounds_min[2],
    ]
    max_span = max(max(spans), 1.0)
    coarse_step = max(0.35, max_span / 20.0)
    fine_step = max(0.2, max_span / 32.0)

    candidates: list[list[Point3]] = []

    def add_candidate(wp: list[Point3] | None) -> None:
        if wp is not None and len(wp) >= 2:
            candidates.append(wp)

    strat = strategy.strip().lower()

    if strat == "direct":
        add_candidate([constraints.start, constraints.goal])
        return [[[round(v, 6) for v in p] for p in wp] for wp in candidates]

    if strat == "shortest":
        add_candidate([constraints.start, constraints.goal])
        add_candidate(
            _astar_search(
                constraints,
                grid_step=coarse_step,
                max_axis_nodes=26,
                required_clearance=constraints.clearance,
                clearance_weight=0.0,
            )
        )
    elif strat == "clearance":
        # Sweep inflated clearances to find genuinely spacious routes, plus weighted A*.
        for extra in (2.5, 1.5, 0.8, 0.3, 0.0):
            add_candidate(
                _astar_search(
                    constraints,
                    grid_step=coarse_step,
                    max_axis_nodes=26,
                    required_clearance=constraints.clearance + extra,
                    clearance_weight=3.0,
                )
            )
        # Also explore distinct high-clearance corridors around existing routes.
        if existing:
            avoid_pts = [pt for route in existing for pt in _middle_samples(route)]
            for extra in (1.5, 0.5, 0.0):
                add_candidate(
                    _astar_search(
                        constraints,
                        grid_step=coarse_step,
                        max_axis_nodes=26,
                        required_clearance=constraints.clearance + extra,
                        clearance_weight=3.5,
                        avoid_samples=avoid_pts,
                        avoid_radius=1.85,
                        avoid_penalty=14.0,
                        hard_avoid=False,
                    )
                )
    elif strat == "diversify":
        # Iteratively avoid previously found + newly found routes to branch into distinct corridors.
        accumulated = [list(r) for r in existing]
        for hard_mode in (True, False):
            if len(accumulated) >= 4:
                break
            avoid_pts = [pt for route in accumulated for pt in _middle_samples(route)]
            wp = _astar_search(
                constraints,
                grid_step=coarse_step,
                max_axis_nodes=20,
                required_clearance=constraints.clearance,
                clearance_weight=1.0 if constraints.preference == "clearance" else 0.0,
                avoid_samples=avoid_pts,
                avoid_radius=1.9,
                avoid_penalty=18.0,
                hard_avoid=hard_mode,
            )
            if wp is not None:
                add_candidate(wp)
                accumulated.append(wp)

        # Directional bias probes (+Y, -Y, +Z, -Z, +X, -X) to uncover alternative detours.
        mid = tuple(0.5 * (constraints.start[i] + constraints.goal[i]) for i in range(3))
        z_cap = min(constraints.bounds_max[2], constraints.max_altitude)
        probes: list[Point3] = [
            (mid[0], constraints.bounds_max[1], mid[2]),
            (mid[0], constraints.bounds_min[1], mid[2]),
            (mid[0], mid[1], z_cap),
            (mid[0], mid[1], constraints.bounds_min[2]),
            (constraints.bounds_max[0], mid[1], mid[2]),
            (constraints.bounds_min[0], mid[1], mid[2]),
        ]
        for probe in probes:
            if len(accumulated) >= 5:
                break
            avoid_pts = [pt for route in accumulated for pt in _middle_samples(route)]
            wp = _astar_search(
                constraints,
                grid_step=coarse_step,
                max_axis_nodes=18,
                required_clearance=constraints.clearance,
                clearance_weight=0.5 if constraints.preference == "clearance" else 0.0,
                avoid_samples=avoid_pts,
                avoid_radius=1.8,
                avoid_penalty=15.0,
                hard_avoid=False,
                bias_axis_point=probe,
                bias_weight=1.2,
            )
            if wp is not None:
                add_candidate(wp)
                accumulated.append(wp)
    elif strat == "fine_grid":
        avoid_pts = [pt for route in existing for pt in _middle_samples(route)]
        add_candidate(
            _astar_search(
                constraints,
                grid_step=fine_step,
                max_axis_nodes=38,
                required_clearance=constraints.clearance,
                clearance_weight=2.0 if constraints.preference == "clearance" else 0.0,
                avoid_samples=avoid_pts or None,
                avoid_radius=1.85,
                avoid_penalty=16.0,
                hard_avoid=False,
            )
        )
        if existing:
            add_candidate(
                _astar_search(
                    constraints,
                    grid_step=fine_step,
                    max_axis_nodes=38,
                    required_clearance=constraints.clearance,
                    clearance_weight=2.0 if constraints.preference == "clearance" else 0.0,
                    avoid_samples=avoid_pts,
                    avoid_radius=1.85,
                    avoid_penalty=16.0,
                    hard_avoid=True,
                )
            )
    else:
        raise ValueError(
            f"Unknown planning strategy '{strategy}'. "
            "Valid strategies: direct, shortest, clearance, diversify, fine_grid."
        )

    return [[[round(v, 6) for v in p] for p in wp] for wp in candidates]
