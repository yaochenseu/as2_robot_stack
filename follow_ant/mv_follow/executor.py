"""SCAN-Planner twin-cylinder local obstacle-avoidance executor.

Models SCAN-Planner (`closed_loop_controller.cpp` + `advanced_param.xml`) for
Unitree As2 in 2D planar motion with:
1. `YawMode.IN_PLACE_YAW`: pure rotation, zero translation.
2. `YawMode.TANGENT`: coarsened 0.20 m grid A* + greedy LOS shortcut smoothing,
   lookahead tangent (`time_forward_s * max_vx`), freeze-and-turn when
   `|wrap_angle(yaw_des - robot.yaw)| > heading_error_threshold_rad` (0.80 rad),
   and body-frame tracking with `vx >= 0` (no blind reverse).
3. `YawMode.HOLONOMIC`: world-frame translation along the collision-free path
   while interpolating yaw toward `cmd.yaw_goal` within `max_vyaw`, `max_vx`,
   and `max_acc`.

Integrates each control step (`cfg.dt`) with 5 substeps for exact swept
twin-cylinder collision and blind-zone motion auditing.
"""

from __future__ import annotations

import heapq
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from .types import (
    GoalPoseCmd,
    HumanGroundTruth,
    MVConfig,
    RobotState,
    YawMode,
    wrap_angle,
)

if TYPE_CHECKING:
    from .local_map import ObstacleGrid


_GRID_RES_M: float = 0.20
_LOS_SAMPLE_STEP_M: float = 0.08
_SUBSTEPS: int = 5
_OWNER_CLEARANCE_M: float = 0.62
_CROWD_CLEARANCE_M: float = 0.58
_STATIC_MARGIN_M: float = 0.08
_BLIND_SPEED_THRESH_MPS: float = 0.08

_NEIGHBORS_8: Tuple[Tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)


def _clip(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _octile_dist(ix0: int, iy0: int, ix1: int, iy1: int) -> float:
    dx = abs(ix1 - ix0)
    dy = abs(iy1 - iy0)
    if dx < dy:
        dx, dy = dy, dx
    return (dx - dy) + math.sqrt(2.0) * dy


class _StaticMapQuery:
    """Duck-typed adapter for ObstacleGrid or mock local maps."""

    def __init__(self, local_map: Any) -> None:
        self.local_map = local_map
        self.has_geom = (
            local_map is not None
            and hasattr(local_map, "rects")
            and hasattr(local_map, "circles")
        )
        if self.has_geom:
            rects = getattr(local_map, "rects", []) or []
            circles = getattr(local_map, "circles", []) or []
            if rects:
                self.r_cx = np.array([r.cx for r in rects], dtype=np.float64)
                self.r_cy = np.array([r.cy for r in rects], dtype=np.float64)
                self.r_hx = np.array([r.hx for r in rects], dtype=np.float64)
                self.r_hy = np.array([r.hy for r in rects], dtype=np.float64)
                yaws = np.array([r.yaw for r in rects], dtype=np.float64)
                self.r_cos = np.cos(yaws)
                self.r_sin = np.sin(yaws)
            else:
                self.r_cx = None

            if circles:
                self.c_cx = np.array([c.cx for c in circles], dtype=np.float64)
                self.c_cy = np.array([c.cy for c in circles], dtype=np.float64)
                self.c_rad = np.array([c.radius for c in circles], dtype=np.float64)
            else:
                self.c_cx = None
        else:
            self.r_cx = None
            self.c_cx = None

    def batch_sdf(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Signed distance (>0 outside, <0 inside) to static obstacles."""
        shape = xs.shape
        x_flat = xs.ravel()
        y_flat = ys.ravel()
        out = np.full(x_flat.shape, 50.0, dtype=np.float64)

        if self.local_map is None:
            return out.reshape(shape)

        if self.has_geom:
            if self.r_cx is not None:
                dx = x_flat[:, None] - self.r_cx[None, :]
                dy = y_flat[:, None] - self.r_cy[None, :]
                lx = self.r_cos[None, :] * dx + self.r_sin[None, :] * dy
                ly = -self.r_sin[None, :] * dx + self.r_cos[None, :] * dy
                qx = np.abs(lx) - self.r_hx[None, :]
                qy = np.abs(ly) - self.r_hy[None, :]
                outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
                inside = np.minimum(np.maximum(qx, qy), 0.0)
                d_rect = np.min(outside + inside, axis=1)
                out = np.minimum(out, d_rect)

            if self.c_cx is not None:
                dx = x_flat[:, None] - self.c_cx[None, :]
                dy = y_flat[:, None] - self.c_cy[None, :]
                d_circ = np.min(np.hypot(dx, dy) - self.c_rad[None, :], axis=1)
                out = np.minimum(out, d_circ)

            return out.reshape(shape)

        if hasattr(self.local_map, "signed_distance"):
            vals = np.array(
                [float(self.local_map.signed_distance(float(x), float(y))) for x, y in zip(x_flat, y_flat)],
                dtype=np.float64,
            )
            return vals.reshape(shape)

        if hasattr(self.local_map, "clearance"):
            vals = np.array(
                [float(self.local_map.clearance(float(x), float(y))) for x, y in zip(x_flat, y_flat)],
                dtype=np.float64,
            )
            return vals.reshape(shape)

        if hasattr(self.local_map, "is_occupied"):
            vals = np.array(
                [-0.5 if self.local_map.is_occupied(float(x), float(y)) else 1.0 for x, y in zip(x_flat, y_flat)],
                dtype=np.float64,
            )
            return vals.reshape(shape)

        return out.reshape(shape)

    def point_sdf(self, x: float, y: float) -> float:
        if self.local_map is None:
            return 50.0
        if self.has_geom:
            d = 50.0
            if self.r_cx is not None:
                dx = x - self.r_cx
                dy = y - self.r_cy
                lx = self.r_cos * dx + self.r_sin * dy
                ly = -self.r_sin * dx + self.r_cos * dy
                qx = np.abs(lx) - self.r_hx
                qy = np.abs(ly) - self.r_hy
                outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
                inside = np.minimum(np.maximum(qx, qy), 0.0)
                d = min(d, float(np.min(outside + inside)))
            if self.c_cx is not None:
                d_c = float(np.min(np.hypot(x - self.c_cx, y - self.c_cy) - self.c_rad))
                d = min(d, d_c)
            return d
        return float(self.batch_sdf(np.array([x]), np.array([y]))[0])


class ScanPlannerExecutor:
    """Closed-loop SCAN-Planner trajectory/yaw executor and safety auditor."""

    def __init__(self, cfg: MVConfig) -> None:
        self.cfg = cfg
        self._robot: Optional[RobotState] = None
        self._cached_map_id: Optional[int] = None
        self._cached_query: Optional[_StaticMapQuery] = None

    def reset(self, init_robot: RobotState) -> None:
        """Reset executor internal state to initial robot pose."""
        self._robot = RobotState(
            x=float(init_robot.x),
            y=float(init_robot.y),
            yaw=wrap_angle(float(init_robot.yaw)),
            vx=float(init_robot.vx),
            vy=float(init_robot.vy),
            omega=float(init_robot.omega),
        )

    def _get_map_query(self, local_map: Any) -> _StaticMapQuery:
        if local_map is None:
            return _StaticMapQuery(None)
        mid = id(local_map)
        if self._cached_map_id != mid or self._cached_query is None:
            self._cached_map_id = mid
            self._cached_query = _StaticMapQuery(local_map)
        return self._cached_query

    def _split_actors(
        self, actors: List[HumanGroundTruth]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        owners = [(a.x, a.y) for a in actors if a.is_owner]
        crowds = [(a.x, a.y) for a in actors if not a.is_owner]
        owner_arr = np.array(owners, dtype=np.float64) if owners else None
        crowd_arr = np.array(crowds, dtype=np.float64) if crowds else None
        return owner_arr, crowd_arr

    def _point_clearances(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        map_q: _StaticMapQuery,
        owner_arr: Optional[np.ndarray],
        crowd_arr: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        static_d = map_q.batch_sdf(xs, ys)
        shape = xs.shape
        x_flat = xs.ravel()
        y_flat = ys.ravel()

        if owner_arr is not None:
            dx = x_flat[:, None] - owner_arr[None, :, 0]
            dy = y_flat[:, None] - owner_arr[None, :, 1]
            owner_d = np.min(np.hypot(dx, dy), axis=1).reshape(shape)
        else:
            owner_d = np.full(shape, 50.0, dtype=np.float64)

        if crowd_arr is not None:
            dx = x_flat[:, None] - crowd_arr[None, :, 0]
            dy = y_flat[:, None] - crowd_arr[None, :, 1]
            crowd_d = np.min(np.hypot(dx, dy), axis=1).reshape(shape)
        else:
            crowd_d = np.full(shape, 50.0, dtype=np.float64)

        return static_d, owner_d, crowd_d

    def _is_point_valid(
        self,
        x: float,
        y: float,
        map_q: _StaticMapQuery,
        owner_arr: Optional[np.ndarray],
        crowd_arr: Optional[np.ndarray],
        static_thresh: float,
    ) -> bool:
        if map_q.point_sdf(x, y) < static_thresh:
            return False
        if owner_arr is not None:
            if float(np.min(np.hypot(x - owner_arr[:, 0], y - owner_arr[:, 1]))) < _OWNER_CLEARANCE_M:
                return False
        if crowd_arr is not None:
            if float(np.min(np.hypot(x - crowd_arr[:, 0], y - crowd_arr[:, 1]))) < _CROWD_CLEARANCE_M:
                return False
        return True

    def _segment_valid(
        self,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        map_q: _StaticMapQuery,
        owner_arr: Optional[np.ndarray],
        crowd_arr: Optional[np.ndarray],
        static_thresh: float,
        allow_start_escape: bool = False,
        start_min_margin: float = 0.0,
    ) -> bool:
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return True
        n_samples = max(2, int(math.ceil(dist / _LOS_SAMPLE_STEP_M)) + 1)
        ts = np.linspace(0.0, 1.0, n_samples)
        xs = p0[0] + ts * dx
        ys = p0[1] + ts * dy
        sd, od, cd = self._point_clearances(xs, ys, map_q, owner_arr, crowd_arr)
        min_margin = np.minimum(
            sd - static_thresh,
            np.minimum(od - _OWNER_CLEARANCE_M, cd - _CROWD_CLEARANCE_M),
        )
        if not allow_start_escape:
            return bool(np.all(min_margin >= 0.0))
        # When escaping a slightly tight start pose, forbid getting closer than start
        # and require the target end of the shortcut to be valid.
        if min_margin[-1] < 0.0:
            return False
        phys_ok = (sd >= self.cfg.twin_cyl_radius) & (od >= 0.50) & (cd >= 0.48)
        return bool(np.all(phys_ok) and np.all(min_margin >= min(0.0, start_min_margin - 0.03)))

    def _plan_local_path(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        map_q: _StaticMapQuery,
        owner_arr: Optional[np.ndarray],
        crowd_arr: Optional[np.ndarray],
    ) -> Tuple[List[Tuple[float, float]], bool]:
        """0.20 m coarsened grid A* + greedy LOS shortcut smoothing."""
        static_thresh = self.cfg.twin_cyl_radius + _STATIC_MARGIN_M

        # Compute local planning window around start & goal
        dist_sg = math.hypot(goal[0] - start[0], goal[1] - start[1])
        pad = 4.2 if dist_sg <= 8.0 else 3.0
        wx_min = min(start[0], goal[0]) - pad
        wx_max = max(start[0], goal[0]) + pad
        wy_min = min(start[1], goal[1]) - pad
        wy_max = max(start[1], goal[1]) + pad

        # Keep grid size bounded for < 2 ms guarantee
        max_span = 16.0
        if wx_max - wx_min > max_span:
            mid_x = 0.5 * (start[0] + goal[0])
            half_x = max(0.5 * abs(goal[0] - start[0]) + 1.5, 0.5 * max_span)
            wx_min, wx_max = mid_x - half_x, mid_x + half_x
        if wy_max - wy_min > max_span:
            mid_y = 0.5 * (start[1] + goal[1])
            half_y = max(0.5 * abs(goal[1] - start[1]) + 1.5, 0.5 * max_span)
            wy_min, wy_max = mid_y - half_y, mid_y + half_y

        res = _GRID_RES_M
        nx = max(3, int(math.ceil((wx_max - wx_min) / res)) + 1)
        ny = max(3, int(math.ceil((wy_max - wy_min) / res)) + 1)

        xs_1d = wx_min + np.arange(nx, dtype=np.float64) * res
        ys_1d = wy_min + np.arange(ny, dtype=np.float64) * res
        gx, gy = np.meshgrid(xs_1d, ys_1d, indexing="ij")

        sd, od, cd = self._point_clearances(gx, gy, map_q, owner_arr, crowd_arr)
        margin_grid = np.minimum(
            sd - static_thresh,
            np.minimum(od - _OWNER_CLEARANCE_M, cd - _CROWD_CLEARANCE_M),
        )
        free_grid = margin_grid >= 0.0

        # Project goal if tight
        goal_projected = False
        eff_goal = goal
        if not self._is_point_valid(goal[0], goal[1], map_q, owner_arr, crowd_arr, static_thresh):
            goal_projected = True
            proj_thresh = self.cfg.twin_cyl_radius + self.cfg.twin_cyl_offset + 0.02
            proj_grid = free_grid & (sd >= proj_thresh)
            free_idx = np.argwhere(proj_grid) if np.any(proj_grid) else np.argwhere(free_grid)
            if len(free_idx) > 0:
                fx = xs_1d[free_idx[:, 0]]
                fy = ys_1d[free_idx[:, 1]]
                d2 = (fx - goal[0]) ** 2 + (fy - goal[1]) ** 2
                # Slight tie-breaker toward start if equidistant
                d2_start = (fx - start[0]) ** 2 + (fy - start[1]) ** 2
                best = int(np.argmin(d2 + 1e-3 * d2_start))
                eff_goal = (float(fx[best]), float(fy[best]))

        # Fast-path direct LOS check
        start_valid = self._is_point_valid(start[0], start[1], map_q, owner_arr, crowd_arr, static_thresh)
        if start_valid and self._segment_valid(start, eff_goal, map_q, owner_arr, crowd_arr, static_thresh):
            return [start, eff_goal], goal_projected

        s_ix = int(_clip(round((start[0] - wx_min) / res), 0, nx - 1))
        s_iy = int(_clip(round((start[1] - wy_min) / res), 0, ny - 1))
        g_ix = int(_clip(round((eff_goal[0] - wx_min) / res), 0, nx - 1))
        g_iy = int(_clip(round((eff_goal[1] - wy_min) / res), 0, ny - 1))

        if (s_ix, s_iy) == (g_ix, g_iy):
            return [start, eff_goal], goal_projected

        # Physical collision threshold used only for escaping tight start states
        phys_grid = (sd >= self.cfg.twin_cyl_radius) & (od >= 0.45) & (cd >= 0.45)

        start_margin = float(margin_grid[s_ix, s_iy])
        start_tight = not bool(free_grid[s_ix, s_iy])

        # 8-connected A*
        open_heap: List[Tuple[float, int, int, int]] = []
        g_score: Dict[Tuple[int, int], float] = {(s_ix, s_iy): 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed = set()
        push_id = 0
        heapq.heappush(open_heap, (_octile_dist(s_ix, s_iy, g_ix, g_iy), push_id, s_ix, s_iy))

        found = False
        expansions = 0
        max_expansions = 4500

        while open_heap and expansions < max_expansions:
            _, _, cx_i, cy_i = heapq.heappop(open_heap)
            cur = (cx_i, cy_i)
            if cur in closed:
                continue
            if cur == (g_ix, g_iy):
                found = True
                break
            closed.add(cur)
            expansions += 1

            cur_g = g_score[cur]
            cur_margin = float(margin_grid[cx_i, cy_i])

            for dx_i, dy_i, step_cost in _NEIGHBORS_8:
                nx_i = cx_i + dx_i
                ny_i = cy_i + dy_i
                if nx_i < 0 or nx_i >= nx or ny_i < 0 or ny_i >= ny:
                    continue
                nb = (nx_i, ny_i)
                if nb in closed:
                    continue

                nb_free = bool(free_grid[nx_i, ny_i])
                nb_margin = float(margin_grid[nx_i, ny_i])

                if not nb_free:
                    # Allow escaping from a tight start pose strictly toward higher clearance
                    if start_tight and bool(phys_grid[nx_i, ny_i]) and (
                        nb_margin > cur_margin + 1e-4 or nb == (g_ix, g_iy)
                    ):
                        soft_pen = 3.0 * max(0.0, -nb_margin)
                    else:
                        continue
                else:
                    # Prevent diagonal corner-cutting through adjacent blocked cardinal cells
                    if dx_i != 0 and dy_i != 0:
                        if (not bool(free_grid[cx_i + dx_i, cy_i])) and (
                            not bool(free_grid[cx_i, cy_i + dy_i])
                        ):
                            continue
                    soft_pen = 0.05 * max(0.0, 0.25 - nb_margin)

                tentative_g = cur_g + step_cost + soft_pen
                if tentative_g < g_score.get(nb, float("inf")):
                    g_score[nb] = tentative_g
                    came_from[nb] = cur
                    push_id += 1
                    f_val = tentative_g + 1.001 * _octile_dist(nx_i, ny_i, g_ix, g_iy)
                    heapq.heappush(open_heap, (f_val, push_id, nx_i, ny_i))

        if not found:
            # Best-effort fallback: head toward best reached free cell if any, else stay/escape
            if came_from:
                best_node = min(
                    came_from.keys(),
                    key=lambda n: _octile_dist(n[0], n[1], g_ix, g_iy),
                )
            else:
                return [start, start], goal_projected
        else:
            best_node = (g_ix, g_iy)

        # Reconstruct grid path
        raw_pts: List[Tuple[float, float]] = []
        node = best_node
        while node in came_from:
            raw_pts.append((float(xs_1d[node[0]]), float(ys_1d[node[1]])))
            node = came_from[node]
        raw_pts.reverse()

        pts: List[Tuple[float, float]] = [start]
        for pt in raw_pts:
            if math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) > 0.05:
                pts.append(pt)
        if found and math.hypot(eff_goal[0] - pts[-1][0], eff_goal[1] - pts[-1][1]) > 0.03:
            pts.append(eff_goal)
        elif found:
            pts[-1] = eff_goal

        if len(pts) <= 2:
            return pts, goal_projected

        # Greedy LOS shortcut smoothing
        smoothed: List[Tuple[float, float]] = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            next_i = i + 1
            for j in range(len(pts) - 1, i + 1, -1):
                if self._segment_valid(
                    pts[i],
                    pts[j],
                    map_q,
                    owner_arr,
                    crowd_arr,
                    static_thresh,
                    allow_start_escape=(i == 0 and start_tight),
                    start_min_margin=start_margin,
                ):
                    next_i = j
                    break
            smoothed.append(pts[next_i])
            i = next_i

        return smoothed, goal_projected

    @staticmethod
    def _path_length(path: List[Tuple[float, float]]) -> float:
        total = 0.0
        for k in range(len(path) - 1):
            total += math.hypot(path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1])
        return total

    @staticmethod
    def _lookahead_point(path: List[Tuple[float, float]], look_dist: float) -> Tuple[float, float]:
        if len(path) <= 1:
            return path[0]
        acc = 0.0
        for k in range(len(path) - 1):
            x0, y0 = path[k]
            x1, y1 = path[k + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg < 1e-8:
                continue
            if acc + seg >= look_dist:
                t = (look_dist - acc) / seg
                return (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            acc += seg
        return path[-1]

    def _check_twin_cyl_collision(
        self,
        x: float,
        y: float,
        yaw: float,
        map_q: _StaticMapQuery,
        actors: List[HumanGroundTruth],
    ) -> Tuple[bool, bool, bool]:
        c = math.cos(yaw)
        s = math.sin(yaw)
        off = self.cfg.twin_cyl_offset
        r_cyl = self.cfg.twin_cyl_radius

        static_col = False
        owner_col = False
        crowd_col = False

        for sign in (-1.0, 1.0):
            cx = x + sign * off * c
            cy = y + sign * off * s
            if map_q.point_sdf(cx, cy) < r_cyl:
                static_col = True
            for a in actors:
                if math.hypot(cx - a.x, cy - a.y) < (r_cyl + a.radius):
                    if a.is_owner:
                        owner_col = True
                    else:
                        crowd_col = True
        return static_col, owner_col, crowd_col

    def step(
        self,
        robot: RobotState,
        cmd: GoalPoseCmd,
        local_map: Any,
        actors: List[HumanGroundTruth],
    ) -> Tuple[RobotState, Dict[str, Any]]:
        """Advance robot by one `cfg.dt` step under SCAN-Planner control."""
        cfg = self.cfg
        dt = cfg.dt
        map_q = self._get_map_query(local_map)
        owner_arr, crowd_arr = self._split_actors(actors)

        x0, y0, yaw0 = float(robot.x), float(robot.y), wrap_angle(float(robot.yaw))
        frozen = False
        goal_projected = False
        planned_path: List[Tuple[float, float]] = [(x0, y0)]

        cmd_vx = 0.0
        cmd_vy = 0.0
        cmd_vyaw = 0.0
        holo_world_vel: Optional[Tuple[float, float]] = None

        if cmd.yaw_mode == YawMode.IN_PLACE_YAW:
            yaw_err = wrap_angle(cmd.yaw_goal - yaw0)
            cmd_vyaw = _clip(cfg.kp_yaw * yaw_err, -cfg.max_vyaw, cfg.max_vyaw)
        else:
            planned_path, goal_projected = self._plan_local_path(
                (x0, y0), (cmd.x_goal, cmd.y_goal), map_q, owner_arr, crowd_arr
            )
            rem_len = self._path_length(planned_path)
            dist_to_goal = math.hypot(planned_path[-1][0] - x0, planned_path[-1][1] - y0)

            if cmd.yaw_mode == YawMode.TANGENT:
                if len(planned_path) < 2 or (rem_len < cfg.finish_dist_m and dist_to_goal < cfg.finish_dist_m):
                    cmd_vx = 0.0
                    cmd_vy = 0.0
                    cmd_vyaw = 0.0
                else:
                    look_dist = cfg.time_forward_s * cfg.max_vx
                    lx, ly = self._lookahead_point(planned_path, look_dist)
                    dx_l = lx - x0
                    dy_l = ly - y0
                    yaw_des = yaw0 if math.hypot(dx_l, dy_l) < 0.03 else math.atan2(dy_l, dx_l)
                    yaw_err = wrap_angle(yaw_des - yaw0)
                    cmd_vyaw = _clip(cfg.kp_yaw * yaw_err, -cfg.max_vyaw, cfg.max_vyaw)

                    if abs(yaw_err) > cfg.heading_error_threshold_rad:
                        frozen = True
                        cmd_vx = 0.0
                        cmd_vy = 0.0
                    else:
                        wp_x, wp_y = planned_path[1]
                        d_wp = math.hypot(wp_x - x0, wp_y - y0)
                        if d_wp > 1e-6:
                            v_des = min(cfg.max_vx, cfg.kp_pos * rem_len)
                            vx_w = v_des * (wp_x - x0) / d_wp
                            vy_w = v_des * (wp_y - y0) / d_wp
                            c_y, s_y = math.cos(yaw0), math.sin(yaw0)
                            vx_raw = c_y * vx_w + s_y * vy_w
                            vy_raw = -s_y * vx_w + c_y * vy_w
                            # Never blind-reverse in TANGENT mode
                            vx_tgt = _clip(vx_raw, 0.0, cfg.max_vx)
                            vy_tgt = _clip(vy_raw, -cfg.max_vy, cfg.max_vy)

                            # Enforce max_acc smoothly
                            dvx = vx_tgt - max(0.0, robot.vx)
                            dvy = vy_tgt - robot.vy
                            dv_norm = math.hypot(dvx, dvy)
                            max_dv = cfg.max_acc * dt
                            if dv_norm > max_dv and dv_norm > 1e-8:
                                scale = max_dv / dv_norm
                                vx_tgt = max(0.0, robot.vx) + dvx * scale
                                vy_tgt = robot.vy + dvy * scale

                            cmd_vx = _clip(vx_tgt, 0.0, cfg.max_vx)
                            cmd_vy = _clip(vy_tgt, -cfg.max_vy, cfg.max_vy)
            else:
                # YawMode.HOLONOMIC: translate along collision-free path while tracking cmd.yaw_goal
                yaw_err = wrap_angle(cmd.yaw_goal - yaw0)
                cmd_vyaw = _clip(cfg.kp_yaw * yaw_err, -cfg.max_vyaw, cfg.max_vyaw)

                if len(planned_path) < 2 or (rem_len < cfg.finish_dist_m and dist_to_goal < cfg.finish_dist_m):
                    vx_w_tgt, vy_w_tgt = 0.0, 0.0
                else:
                    wp_x, wp_y = planned_path[1]
                    d_wp = math.hypot(wp_x - x0, wp_y - y0)
                    if d_wp > 1e-6:
                        v_des = min(cfg.max_vx, cfg.kp_pos * rem_len)
                        vx_w_tgt = v_des * (wp_x - x0) / d_wp
                        vy_w_tgt = v_des * (wp_y - y0) / d_wp
                    else:
                        vx_w_tgt, vy_w_tgt = 0.0, 0.0

                prev_w = robot.world_vel
                dvx_w = vx_w_tgt - float(prev_w[0])
                dvy_w = vy_w_tgt - float(prev_w[1])
                dv_norm = math.hypot(dvx_w, dvy_w)
                max_dv = cfg.max_acc * dt
                if dv_norm > max_dv and dv_norm > 1e-8:
                    scale = max_dv / dv_norm
                    vx_w = float(prev_w[0]) + dvx_w * scale
                    vy_w = float(prev_w[1]) + dvy_w * scale
                else:
                    vx_w, vy_w = vx_w_tgt, vy_w_tgt

                v_norm = math.hypot(vx_w, vy_w)
                if v_norm > cfg.max_vx and v_norm > 1e-8:
                    vx_w *= cfg.max_vx / v_norm
                    vy_w *= cfg.max_vx / v_norm

                holo_world_vel = (vx_w, vy_w)
                c_y, s_y = math.cos(yaw0), math.sin(yaw0)
                cmd_vx = c_y * vx_w + s_y * vy_w
                cmd_vy = -s_y * vx_w + c_y * vy_w

        # Integrate with 5 substeps for exact swept collision auditing
        sub_dt = dt / _SUBSTEPS
        x, y, yaw = x0, y0, yaw0
        static_col = False
        owner_col = False
        crowd_col = False

        # Also check initial pose in case already overlapping
        s0, o0, c0 = self._check_twin_cyl_collision(x, y, yaw, map_q, actors)
        static_col |= s0
        owner_col |= o0
        crowd_col |= c0

        for _ in range(_SUBSTEPS):
            yaw_mid = wrap_angle(yaw + 0.5 * cmd_vyaw * sub_dt)
            if holo_world_vel is not None:
                nx_pos = x + holo_world_vel[0] * sub_dt
                ny_pos = y + holo_world_vel[1] * sub_dt
            else:
                cm, sm = math.cos(yaw_mid), math.sin(yaw_mid)
                nx_pos = x + (cm * cmd_vx - sm * cmd_vy) * sub_dt
                ny_pos = y + (sm * cmd_vx + cm * cmd_vy) * sub_dt
            nyaw = wrap_angle(yaw + cmd_vyaw * sub_dt)

            sc, oc, cc = self._check_twin_cyl_collision(nx_pos, ny_pos, nyaw, map_q, actors)
            static_col |= sc
            owner_col |= oc
            crowd_col |= cc

            if sc and (not s0):
                # Prevent tunneling through static walls while preserving yaw update
                yaw = nyaw
            else:
                x, y, yaw = nx_pos, ny_pos, nyaw

        # Re-express final body-frame velocities at final yaw
        if holo_world_vel is not None:
            cf, sf = math.cos(yaw), math.sin(yaw)
            out_vx = cf * holo_world_vel[0] + sf * holo_world_vel[1]
            out_vy = -sf * holo_world_vel[0] + cf * holo_world_vel[1]
        else:
            out_vx = cmd_vx
            out_vy = cmd_vy

        # Blind-zone motion audit
        dx_step = x - x0
        dy_step = y - y0
        speed_step = math.hypot(dx_step, dy_step) / max(dt, 1e-6)
        mid_yaw = wrap_angle(yaw0 + 0.5 * wrap_angle(yaw - yaw0))
        blind_viol = False
        if speed_step > _BLIND_SPEED_THRESH_MPS:
            move_dir = math.atan2(dy_step, dx_step)
            if abs(wrap_angle(move_dir - mid_yaw)) > math.radians(cfg.lidar_fov_half_deg):
                blind_viol = True

        next_robot = RobotState(
            x=float(x),
            y=float(y),
            yaw=float(yaw),
            vx=float(out_vx),
            vy=float(out_vy),
            omega=float(cmd_vyaw),
        )
        self._robot = next_robot

        audit: Dict[str, Any] = {
            "static_collision": bool(static_col),
            "owner_collision": bool(owner_col),
            "crowd_collision": bool(crowd_col),
            "blind_zone_violation": bool(blind_viol),
            "planned_path": planned_path,
            "cmd_vx": float(cmd_vx),
            "cmd_vy": float(cmd_vy),
            "cmd_vyaw": float(cmd_vyaw),
            "frozen": bool(frozen),
            "goal_projected": bool(goal_projected),
        }
        return next_robot, audit
