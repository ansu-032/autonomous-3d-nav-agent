"""Deterministic 3D geometry, route validation, distinctness, ranking, and feasibility proof."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from functools import cmp_to_key
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy fallback
    np = None  # type: ignore


TOLERANCE_M = 1e-6
SAMPLE_STEP_M = 0.02
DISTINCT_MIN_DISTANCE_M = 1.5
RANK_TIE_THRESHOLD_M = 0.001
MIN_WAYPOINTS = 2
MAX_WAYPOINTS = 30


@dataclass(frozen=True)
class Obstacle:
    """Axis-aligned 3D bounding box obstacle."""

    id: str
    min_pt: tuple[float, float, float]
    max_pt: tuple[float, float, float]


@dataclass
class SceneConstraints:
    """Active navigation constraints for a scene or session."""

    scene_id: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    start: tuple[float, float, float]
    goal: tuple[float, float, float]
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: list[Obstacle]
    preference: str = "shortest"

    def to_constraints_applied(self) -> dict[str, Any]:
        """Serialize to the schema's constraints_applied format."""
        return {
            "start": [round_coord(v) for v in self.start],
            "goal": [round_coord(v) for v in self.goal],
            "max_altitude": round_coord(self.max_altitude),
            "max_distance": round_coord(self.max_distance),
            "clearance": round_coord(self.clearance),
            "obstacle_ids": [obs.id for obs in self.obstacles],
        }

    def to_session_dict(self) -> dict[str, Any]:
        """Serialize full constraints for session persistence."""
        return {
            "scene_id": self.scene_id,
            "bounds": {
                "min": list(self.bounds_min),
                "max": list(self.bounds_max),
            },
            "start": list(self.start),
            "goal": list(self.goal),
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "obstacles": [
                {"id": obs.id, "min": list(obs.min_pt), "max": list(obs.max_pt)}
                for obs in self.obstacles
            ],
            "preference": self.preference,
        }


@dataclass
class RouteValidationResult:
    """Full deterministic validation output for one candidate route."""

    is_valid: bool
    length_m: float
    min_clearance_m: float
    checks: dict[str, bool]
    failed_checks: list[str]
    structural_errors: list[str] = field(default_factory=list)


def round_coord(value: float) -> int | float:
    """Keep clean integer values as ints when exact, else round float cleanly."""
    if abs(value - round(value)) < 1e-9:
        return int(round(value))
    return round(float(value), 6)


def _validate_point3(raw: Any, name: str) -> tuple[float, float, float]:
    """Validate and convert a 3D coordinate array."""
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"Field '{name}' must be a 3-element coordinate list.")
    coords: list[float] = []
    for idx, val in enumerate(raw):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Coordinate '{name}[{idx}]' must be a finite number.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Coordinate '{name}[{idx}]' must be finite.")
        coords.append(fval)
    return (coords[0], coords[1], coords[2])


def _validate_positive_or_nonneg_number(
    raw: Any, name: str, strictly_positive: bool = False
) -> float:
    """Validate a finite numeric scalar field."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Field '{name}' must be a number.")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Field '{name}' must be finite.")
    if strictly_positive and val <= 0:
        raise ValueError(f"Field '{name}' must be > 0.")
    if not strictly_positive and val < 0:
        raise ValueError(f"Field '{name}' must be >= 0.")
    return val


def parse_and_validate_scene(data: Any) -> SceneConstraints:
    """Parse and strictly validate a scene JSON object."""
    if not isinstance(data, dict):
        raise ValueError("Scene JSON root must be an object.")

    required = [
        "id",
        "bounds",
        "start",
        "goal",
        "max_altitude",
        "max_distance",
        "clearance",
        "obstacles",
    ]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing required scene fields: {', '.join(missing)}.")

    scene_id = data["id"]
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise ValueError("Field 'id' must be a non-empty string.")

    bounds = data["bounds"]
    if not isinstance(bounds, dict) or "min" not in bounds or "max" not in bounds:
        raise ValueError("Field 'bounds' must be an object with 'min' and 'max'.")
    b_min = _validate_point3(bounds["min"], "bounds.min")
    b_max = _validate_point3(bounds["max"], "bounds.max")
    for axis in range(3):
        if b_min[axis] > b_max[axis]:
            raise ValueError(f"bounds.min[{axis}] cannot exceed bounds.max[{axis}].")

    start = _validate_point3(data["start"], "start")
    goal = _validate_point3(data["goal"], "goal")

    max_altitude = data["max_altitude"]
    if isinstance(max_altitude, bool) or not isinstance(max_altitude, (int, float)) or not math.isfinite(float(max_altitude)):
        raise ValueError("Field 'max_altitude' must be a finite number.")
    max_altitude_f = float(max_altitude)

    max_distance_f = _validate_positive_or_nonneg_number(
        data["max_distance"], "max_distance", strictly_positive=True
    )
    clearance_f = _validate_positive_or_nonneg_number(
        data["clearance"], "clearance", strictly_positive=False
    )

    raw_obstacles = data["obstacles"]
    if not isinstance(raw_obstacles, list):
        raise ValueError("Field 'obstacles' must be a list.")
    obstacles: list[Obstacle] = []
    for idx, obs in enumerate(raw_obstacles):
        if not isinstance(obs, dict):
            raise ValueError(f"obstacles[{idx}] must be an object.")
        if "id" not in obs or "min" not in obs or "max" not in obs:
            raise ValueError(f"obstacles[{idx}] must contain 'id', 'min', and 'max'.")
        obs_id = obs["id"]
        if not isinstance(obs_id, str) or not obs_id.strip():
            raise ValueError(f"obstacles[{idx}].id must be a non-empty string.")
        o_min = _validate_point3(obs["min"], f"obstacles[{idx}].min")
        o_max = _validate_point3(obs["max"], f"obstacles[{idx}].max")
        for axis in range(3):
            if o_min[axis] > o_max[axis]:
                raise ValueError(
                    f"obstacles[{idx}].min[{axis}] cannot exceed obstacles[{idx}].max[{axis}]."
                )
        obstacles.append(Obstacle(id=obs_id, min_pt=o_min, max_pt=o_max))

    preference = data.get("preference", "shortest")
    if preference is None:
        preference = "shortest"
    if preference not in ("shortest", "clearance"):
        raise ValueError("Field 'preference' must be 'shortest' or 'clearance'.")

    return SceneConstraints(
        scene_id=scene_id,
        bounds_min=b_min,
        bounds_max=b_max,
        start=start,
        goal=goal,
        max_altitude=max_altitude_f,
        max_distance=max_distance_f,
        clearance=clearance_f,
        obstacles=obstacles,
        preference=preference,
    )


def point_distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """Euclidean distance between two 3D points."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def point_to_box_distance(
    p: tuple[float, float, float],
    b_min: tuple[float, float, float],
    b_max: tuple[float, float, float],
) -> float:
    """Exact Euclidean distance from a 3D point to an axis-aligned box."""
    dx = max(0.0, b_min[0] - p[0], p[0] - b_max[0])
    dy = max(0.0, b_min[1] - p[1], p[1] - b_max[1])
    dz = max(0.0, b_min[2] - p[2], p[2] - b_max[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def segment_to_box_distance(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    b_min: tuple[float, float, float],
    b_max: tuple[float, float, float],
) -> float:
    """Exact minimum Euclidean distance from segment AB to an axis-aligned box.

    Because each coordinate of P(t) = A + t(B - A) is linear in t in [0, 1],
    the squared distance d^2(t) is convex and piecewise-quadratic with breakpoints
    only where P_i(t) crosses b_min[i] or b_max[i].
    """
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    if abs(d[0]) <= 1e-15 and abs(d[1]) <= 1e-15 and abs(d[2]) <= 1e-15:
        return point_to_box_distance(a, b_min, b_max)

    breakpoints = [0.0, 1.0]
    for axis in range(3):
        da = d[axis]
        if abs(da) > 1e-15:
            for bound in (b_min[axis], b_max[axis]):
                t = (bound - a[axis]) / da
                if 0.0 < t < 1.0:
                    breakpoints.append(t)

    breakpoints.sort()
    deduped = [breakpoints[0]]
    for t in breakpoints[1:]:
        if t - deduped[-1] > 1e-12:
            deduped.append(t)

    min_d2 = float("inf")
    for idx in range(len(deduped) - 1):
        t0 = deduped[idx]
        t1 = deduped[idx + 1]
        t_mid = 0.5 * (t0 + t1)

        quad_a = 0.0
        quad_b = 0.0
        quad_c = 0.0
        for axis in range(3):
            p_mid = a[axis] + t_mid * d[axis]
            if p_mid < b_min[axis]:
                c0 = a[axis] - b_min[axis]
                c1 = d[axis]
            elif p_mid > b_max[axis]:
                c0 = a[axis] - b_max[axis]
                c1 = d[axis]
            else:
                continue
            quad_a += c1 * c1
            quad_b += 2.0 * c0 * c1
            quad_c += c0 * c0

        candidates = [t0, t1]
        if quad_a > 1e-18:
            t_opt = -quad_b / (2.0 * quad_a)
            if t0 < t_opt < t1:
                candidates.append(t_opt)

        for t in candidates:
            val = quad_a * t * t + quad_b * t + quad_c
            if val < min_d2:
                min_d2 = val

    return math.sqrt(max(0.0, min_d2))


def compute_route_metrics(
    waypoints: list[tuple[float, float, float]],
    constraints: SceneConstraints,
) -> tuple[float, float]:
    """Independently compute raw (unrounded) total length and minimum obstacle clearance."""
    total_length = 0.0
    for idx in range(len(waypoints) - 1):
        total_length += point_distance(waypoints[idx], waypoints[idx + 1])

    if not constraints.obstacles:
        # Finite non-negative clearance fallback when scene has zero obstacles.
        min_clearance = min(
            min(
                p[axis] - constraints.bounds_min[axis],
                constraints.bounds_max[axis] - p[axis],
            )
            for p in waypoints
            for axis in range(3)
        )
        return total_length, max(0.0, min_clearance)

    min_clearance = float("inf")
    for idx in range(len(waypoints) - 1):
        seg_a = waypoints[idx]
        seg_b = waypoints[idx + 1]
        for obs in constraints.obstacles:
            dist = segment_to_box_distance(seg_a, seg_b, obs.min_pt, obs.max_pt)
            if dist < min_clearance:
                min_clearance = dist
    return total_length, max(0.0, min_clearance)


def validate_route(
    raw_waypoints: list[list[float]] | list[tuple[float, float, float]],
    constraints: SceneConstraints,
    tolerance: float = TOLERANCE_M,
) -> RouteValidationResult:
    """Validate an entire route (all segments, not just waypoints) against all rules."""
    structural_errors: list[str] = []
    if not isinstance(raw_waypoints, list):
        return RouteValidationResult(
            is_valid=False,
            length_m=0.0,
            min_clearance_m=0.0,
            checks={
                "obstacle_clearance": False,
                "bounds": False,
                "altitude": False,
                "distance": False,
            },
            failed_checks=["bounds", "obstacle_clearance", "altitude", "distance"],
            structural_errors=["waypoints_not_a_list"],
        )

    if len(raw_waypoints) < MIN_WAYPOINTS:
        structural_errors.append(
            f"waypoint_count_below_min ({len(raw_waypoints)} < {MIN_WAYPOINTS})"
        )
    if len(raw_waypoints) > MAX_WAYPOINTS:
        structural_errors.append(
            f"waypoint_count_above_max ({len(raw_waypoints)} > {MAX_WAYPOINTS})"
        )

    waypoints: list[tuple[float, float, float]] = []
    for idx, pt in enumerate(raw_waypoints):
        if (
            not isinstance(pt, (list, tuple))
            or len(pt) != 3
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in pt)
        ):
            structural_errors.append(f"invalid_waypoint_at_{idx}")
        else:
            waypoints.append((float(pt[0]), float(pt[1]), float(pt[2])))

    if len(waypoints) < 2:
        return RouteValidationResult(
            is_valid=False,
            length_m=0.0,
            min_clearance_m=0.0,
            checks={
                "obstacle_clearance": False,
                "bounds": False,
                "altitude": False,
                "distance": False,
            },
            failed_checks=["bounds"],
            structural_errors=structural_errors or ["insufficient_valid_waypoints"],
        )

    if point_distance(waypoints[0], constraints.start) > tolerance:
        structural_errors.append("first_waypoint_not_start")
    if point_distance(waypoints[-1], constraints.goal) > tolerance:
        structural_errors.append("last_waypoint_not_goal")

    # Because bounds and z <= max_altitude are convex linear constraints,
    # checking every waypoint checks every point of every straight segment.
    bounds_ok = True
    altitude_ok = True
    for pt in waypoints:
        for axis in range(3):
            if (
                pt[axis] < constraints.bounds_min[axis] - tolerance
                or pt[axis] > constraints.bounds_max[axis] + tolerance
            ):
                bounds_ok = False
        if pt[2] > constraints.max_altitude + tolerance:
            altitude_ok = False

    raw_length, raw_min_clearance = compute_route_metrics(waypoints, constraints)
    clearance_ok = (
        True
        if not constraints.obstacles
        else raw_min_clearance >= constraints.clearance - tolerance
    )
    distance_ok = raw_length <= constraints.max_distance + tolerance

    checks = {
        "obstacle_clearance": clearance_ok,
        "bounds": bounds_ok,
        "altitude": altitude_ok,
        "distance": distance_ok,
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    is_valid = (len(structural_errors) == 0) and (len(failed_checks) == 0)

    return RouteValidationResult(
        is_valid=is_valid,
        length_m=round(raw_length, 3),
        min_clearance_m=round(raw_min_clearance, 3),
        checks=checks,
        failed_checks=failed_checks,
        structural_errors=structural_errors,
    )


def sample_route(
    waypoints: list[tuple[float, float, float]],
    step: float = SAMPLE_STEP_M,
) -> list[tuple[float, float, float]]:
    """Sample a route along every segment at intervals <= step (default 0.02 m)."""
    if not waypoints:
        return []
    samples: list[tuple[float, float, float]] = [waypoints[0]]
    for idx in range(len(waypoints) - 1):
        a = waypoints[idx]
        b = waypoints[idx + 1]
        seg_len = point_distance(a, b)
        if seg_len <= 1e-12:
            continue
        n_steps = max(1, math.ceil(seg_len / step))
        for k in range(1, n_steps + 1):
            t = k / n_steps
            samples.append(
                (
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1]),
                    a[2] + t * (b[2] - a[2]),
                )
            )
    return samples


def routes_distinct(
    waypoints_a: list[tuple[float, float, float]],
    waypoints_b: list[tuple[float, float, float]],
    min_separation_m: float = DISTINCT_MIN_DISTANCE_M,
    step: float = SAMPLE_STEP_M,
) -> bool:
    """Return True iff some sampled point of one route is >= 1.5 m from every point of the other."""
    samples_a = sample_route(waypoints_a, step=step)
    samples_b = sample_route(waypoints_b, step=step)
    if not samples_a or not samples_b:
        return False

    if np is not None:
        arr_a = np.asarray(samples_a, dtype=np.float64)
        arr_b = np.asarray(samples_b, dtype=np.float64)
        # Process in chunks to keep memory tiny even on long routes.
        max_a_to_b = _max_min_dist_np(arr_a, arr_b)
        if max_a_to_b >= min_separation_m - 1e-9:
            return True
        max_b_to_a = _max_min_dist_np(arr_b, arr_a)
        return max_b_to_a >= min_separation_m - 1e-9

    max_a_to_b = max(
        min(point_distance(pa, pb) for pb in samples_b) for pa in samples_a
    )
    if max_a_to_b >= min_separation_m - 1e-9:
        return True
    max_b_to_a = max(
        min(point_distance(pb, pa) for pa in samples_a) for pb in samples_b
    )
    return max_b_to_a >= min_separation_m - 1e-9


def _max_min_dist_np(arr_a: Any, arr_b: Any, chunk_size: int = 512) -> float:
    """Compute max_{p in A} min_{q in B} ||p - q|| using bounded memory."""
    max_min_sq = 0.0
    b_sq = np.sum(arr_b * arr_b, axis=1)[None, :]
    for i in range(0, len(arr_a), chunk_size):
        chunk = arr_a[i : i + chunk_size]
        a_sq = np.sum(chunk * chunk, axis=1)[:, None]
        dist_sq = a_sq + b_sq - 2.0 * (chunk @ arr_b.T)
        dist_sq = np.maximum(dist_sq, 0.0)
        chunk_max = float(np.max(np.min(dist_sq, axis=1)))
        if chunk_max > max_min_sq:
            max_min_sq = chunk_max
    return math.sqrt(max_min_sq)


def rank_routes(
    routes: list[dict[str, Any]],
    preference: str,
) -> list[dict[str, Any]]:
    """Deterministically rank validated routes according to preference and tie-breakers.

    Rules:
    - shortest: ascending length_m
    - clearance: descending min_clearance_m
    - Primary values within 0.001 m are a tie:
      1. other metric (more clearance for shortest, shorter length for clearance)
      2. fewer waypoints
      3. lexicographic waypoint order
    """

    def compare(r1: dict[str, Any], r2: dict[str, Any]) -> int:
        if preference == "clearance":
            if abs(r1["min_clearance_m"] - r2["min_clearance_m"]) > RANK_TIE_THRESHOLD_M:
                return -1 if r1["min_clearance_m"] > r2["min_clearance_m"] else 1
            if abs(r1["length_m"] - r2["length_m"]) > 1e-9:
                return -1 if r1["length_m"] < r2["length_m"] else 1
        else:
            if abs(r1["length_m"] - r2["length_m"]) > RANK_TIE_THRESHOLD_M:
                return -1 if r1["length_m"] < r2["length_m"] else 1
            if abs(r1["min_clearance_m"] - r2["min_clearance_m"]) > 1e-9:
                return -1 if r1["min_clearance_m"] > r2["min_clearance_m"] else 1

        w1 = r1["waypoints"]
        w2 = r2["waypoints"]
        if len(w1) != len(w2):
            return -1 if len(w1) < len(w2) else 1

        t1 = tuple(tuple(float(v) for v in p) for p in w1)
        t2 = tuple(tuple(float(v) for v in p) for p in w2)
        if t1 != t2:
            return -1 if t1 < t2 else 1
        return 0

    ranked = sorted(routes, key=cmp_to_key(compare))
    result: list[dict[str, Any]] = []
    for idx, route in enumerate(ranked, start=1):
        updated = dict(route)
        updated["rank"] = idx
        result.append(updated)
    return result


def point_is_valid(
    pt: tuple[float, float, float],
    constraints: SceneConstraints,
    tolerance: float = TOLERANCE_M,
) -> tuple[bool, str]:
    """Check whether a single 3D point satisfies bounds, altitude, and obstacle clearance."""
    for axis, axis_name in enumerate(("X", "Y", "Z")):
        if (
            pt[axis] < constraints.bounds_min[axis] - tolerance
            or pt[axis] > constraints.bounds_max[axis] + tolerance
        ):
            return (
                False,
                f"Point {list(pt)} is outside bounds on {axis_name} "
                f"[{constraints.bounds_min[axis]}, {constraints.bounds_max[axis]}].",
            )
    if pt[2] > constraints.max_altitude + tolerance:
        return (
            False,
            f"Point {list(pt)} exceeds max_altitude {constraints.max_altitude} m.",
        )
    for obs in constraints.obstacles:
        dist = point_to_box_distance(pt, obs.min_pt, obs.max_pt)
        if dist < constraints.clearance - tolerance:
            return (
                False,
                f"Point {list(pt)} has clearance {dist:.3f} m to obstacle '{obs.id}', "
                f"which is below required {constraints.clearance} m.",
            )
    return True, ""


def prove_infeasibility(
    constraints: SceneConstraints,
    max_cells_per_axis: int = 44,
) -> tuple[bool, str | None, str]:
    """Mathematically sound infeasibility detector (never yields false positives).

    Returns (is_proven_infeasible, shortfall_code, reason).
    """
    start_ok, start_reason = point_is_valid(constraints.start, constraints)
    if not start_ok:
        return True, "START_OR_GOAL_INVALID", f"Start invalid: {start_reason}"

    goal_ok, goal_reason = point_is_valid(constraints.goal, constraints)
    if not goal_ok:
        return True, "START_OR_GOAL_INVALID", f"Goal invalid: {goal_reason}"

    straight_dist = point_distance(constraints.start, constraints.goal)
    if straight_dist > constraints.max_distance + TOLERANCE_M:
        return (
            True,
            "DISTANCE_LIMIT",
            f"Straight-line distance {straight_dist:.3f} m exceeds max_distance {constraints.max_distance} m.",
        )

    z_min = constraints.bounds_min[2]
    z_max = min(constraints.bounds_max[2], constraints.max_altitude)
    if z_max + TOLERANCE_M < z_min:
        return (
            True,
            "START_OR_GOAL_INVALID",
            f"Allowed vertical range [{z_min}, {z_max}] is empty.",
        )

    if not constraints.obstacles:
        return False, None, "No obstacles present; straight-line path is feasible."

    # Conservative voxel analysis:
    # A voxel cell is marked BLOCKED iff EVERY point inside the cell strictly violates
    # clearance to at least one obstacle. Using 26-connectivity on the remaining free cells,
    # any continuous valid curve must stay inside connected free cells.
    allowed_min = (constraints.bounds_min[0], constraints.bounds_min[1], z_min)
    allowed_max = (constraints.bounds_max[0], constraints.bounds_max[1], z_max)

    spans = [max(allowed_max[i] - allowed_min[i], 1e-6) for i in range(3)]
    max_span = max(spans)
    base_step = max(0.2, max_span / max_cells_per_axis)

    dims = [max(1, int(math.ceil(spans[i] / base_step))) for i in range(3)]
    steps = [spans[i] / dims[i] for i in range(3)]

    def point_to_cell(pt: tuple[float, float, float]) -> tuple[int, int, int]:
        coords = []
        for axis in range(3):
            idx = int((pt[axis] - allowed_min[axis]) / steps[axis])
            idx = max(0, min(dims[axis] - 1, idx))
            coords.append(idx)
        return (coords[0], coords[1], coords[2])

    start_cell = point_to_cell(constraints.start)
    goal_cell = point_to_cell(constraints.goal)

    nx, ny, nz = dims
    blocked = [[[False] * nz for _ in range(ny)] for _ in range(nx)]
    blocking_obs_ids: set[str] = set()

    for ix in range(nx):
        cx0 = allowed_min[0] + ix * steps[0]
        cx1 = cx0 + steps[0]
        for iy in range(ny):
            cy0 = allowed_min[1] + iy * steps[1]
            cy1 = cy0 + steps[1]
            for iz in range(nz):
                cz0 = allowed_min[2] + iz * steps[2]
                cz1 = cz0 + steps[2]

                # Maximum distance from any point in cell [c0, c1] to obstacle [b0, b1].
                for obs in constraints.obstacles:
                    dx = max(0.0, obs.min_pt[0] - cx0, cx1 - obs.max_pt[0])
                    dy = max(0.0, obs.min_pt[1] - cy0, cy1 - obs.max_pt[1])
                    dz = max(0.0, obs.min_pt[2] - cz0, cz1 - obs.max_pt[2])
                    max_dist_in_cell = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if max_dist_in_cell < constraints.clearance - TOLERANCE_M:
                        blocked[ix][iy][iz] = True
                        blocking_obs_ids.add(obs.id)
                        break

    # Start and goal cells must remain traversable in our conservative graph
    # since we already verified start and goal points are valid.
    blocked[start_cell[0]][start_cell[1]][start_cell[2]] = False
    blocked[goal_cell[0]][goal_cell[1]][goal_cell[2]] = False

    visited = [[[False] * nz for _ in range(ny)] for _ in range(nx)]
    queue: deque[tuple[int, int, int]] = deque([start_cell])
    visited[start_cell[0]][start_cell[1]][start_cell[2]] = True

    neighbors_26 = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    while queue:
        cx, cy, cz = queue.popleft()
        if (cx, cy, cz) == goal_cell:
            return False, None, "A connected free-space corridor exists between start and goal."
        for dx, dy, dz in neighbors_26:
            nx_i, ny_i, nz_i = cx + dx, cy + dy, cz + dz
            if 0 <= nx_i < nx and 0 <= ny_i < ny and 0 <= nz_i < nz:
                if not blocked[nx_i][ny_i][nz_i] and not visited[nx_i][ny_i][nz_i]:
                    visited[nx_i][ny_i][nz_i] = True
                    queue.append((nx_i, ny_i, nz_i))

    obs_list = ", ".join(sorted(blocking_obs_ids)) or "obstacles"
    return (
        True,
        "WALL_SEPARATES_START_GOAL",
        f"Conservative voxel analysis ({nx}x{ny}x{nz}) proves obstacles ({obs_list}) "
        f"with {constraints.clearance} m clearance completely separate start {list(constraints.start)} "
        f"from goal {list(constraints.goal)} inside bounds and z <= {constraints.max_altitude} m.",
    )
