"""2D local occupancy/distance map, outdoor benchmark scenarios, and causal SiT loader."""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from .types import (
    HumanGroundTruth,
    ObstacleCircle,
    ObstacleRect,
    RobotState,
    wrap_angle,
)


class ObstacleGrid:
    """2D rasterized static obstacle grid with precomputed Euclidean distance field."""

    def __init__(
        self,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        resolution: float = 0.10,
        rects: Sequence[ObstacleRect] = (),
        circles: Sequence[ObstacleCircle] = (),
    ) -> None:
        if resolution <= 0.0:
            raise ValueError("resolution must be positive")
        if x_max <= x_min or y_max <= y_min:
            raise ValueError("invalid grid bounds")

        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.resolution = float(resolution)
        self.rects: Tuple[ObstacleRect, ...] = tuple(rects)
        self.circles: Tuple[ObstacleCircle, ...] = tuple(circles)

        self.width = max(1, int(math.ceil((self.x_max - self.x_min) / self.resolution)))
        self.height = max(1, int(math.ceil((self.y_max - self.y_min) / self.resolution)))
        self.occ = np.zeros((self.height, self.width), dtype=bool)

        xs = self.x_min + (np.arange(self.width, dtype=np.float64) + 0.5) * self.resolution
        ys = self.y_min + (np.arange(self.height, dtype=np.float64) + 0.5) * self.resolution
        grid_x, grid_y = np.meshgrid(xs, ys)  # shape: (height, width)

        for r in self.rects:
            dx = grid_x - r.cx
            dy = grid_y - r.cy
            c = math.cos(r.yaw)
            s = math.sin(r.yaw)
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            self.occ |= (np.abs(lx) <= r.hx + 1e-9) & (np.abs(ly) <= r.hy + 1e-9)

        for c_obs in self.circles:
            dx = grid_x - c_obs.cx
            dy = grid_y - c_obs.cy
            self.occ |= (dx * dx + dy * dy) <= (c_obs.radius + 1e-9) ** 2

        if np.any(self.occ):
            self.dist_field = distance_transform_edt(~self.occ) * self.resolution
        else:
            max_span = math.hypot(self.x_max - self.x_min, self.y_max - self.y_min)
            self.dist_field = np.full((self.height, self.width), max_span, dtype=np.float64)

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates (x, y) to grid cell indices (ix, iy)."""
        ix = int(math.floor((x - self.x_min) / self.resolution))
        iy = int(math.floor((y - self.y_min) / self.resolution))
        return ix, iy

    def in_bounds(self, x: float, y: float) -> bool:
        """Return True iff world point (x, y) maps inside grid bounds."""
        ix, iy = self.world_to_grid(x, y)
        return 0 <= ix < self.width and 0 <= iy < self.height

    def clearance(self, x: float, y: float) -> float:
        """Euclidean distance (m) to nearest static obstacle; 0.0 if out of bounds."""
        ix, iy = self.world_to_grid(x, y)
        if not (0 <= ix < self.width and 0 <= iy < self.height):
            return 0.0
        return float(self.dist_field[iy, ix])

    def is_occupied(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Return True if (x, y) is out of bounds, occupied, or closer than `margin`."""
        ix, iy = self.world_to_grid(x, y)
        if not (0 <= ix < self.width and 0 <= iy < self.height):
            return True
        if self.occ[iy, ix]:
            return True
        if margin > 0.0:
            return float(self.dist_field[iy, ix]) < margin
        return False

    def line_of_sight(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        pad_m: float = 0.0,
    ) -> bool:
        """Check static line-of-sight between (x0, y0) and (x1, y1) with optional obstacle padding."""
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1e-9:
            return not self.is_occupied(x0, y0, margin=pad_m)
        step = 0.5 * self.resolution
        n_steps = max(2, int(math.ceil(dist / step)) + 1)
        ts = np.linspace(0.0, 1.0, n_steps)
        xs = x0 + ts * (x1 - x0)
        ys = y0 + ts * (y1 - y0)
        for px, py in zip(xs, ys):
            if self.is_occupied(float(px), float(py), margin=pad_m):
                return False
        return True

    def _ray_clearance(self, x: float, y: float, dx: float, dy: float, max_probe: float) -> float:
        """Cast a 2D ray in direction (dx, dy) and return distance to first obstacle."""
        step = 0.5 * self.resolution
        n_steps = int(math.floor(max_probe / step))
        for i in range(0, n_steps + 1):
            d = i * step
            if self.is_occupied(x + d * dx, y + d * dy, margin=0.0):
                return float(d)
        return float(max_probe)

    def corridor_widths(
        self,
        x: float,
        y: float,
        heading: float,
        max_probe: float = 4.0,
    ) -> Tuple[float, float]:
        """Return lateral free distances (W_left, W_right) perpendicular to `heading`."""
        lx, ly = -math.sin(heading), math.cos(heading)
        rx, ry = math.sin(heading), -math.cos(heading)
        w_left = self._ray_clearance(x, y, lx, ly, max_probe)
        w_right = self._ray_clearance(x, y, rx, ry, max_probe)
        return w_left, w_right

    def min_corridor_width_ahead(
        self,
        points: List[Tuple[float, float, float]],
        max_probe: float = 4.0,
    ) -> Tuple[float, float, float]:
        """Return (min_total_W, min_W_left, min_W_right) across (x, y, heading) probe points."""
        if not points:
            return 2.0 * max_probe, max_probe, max_probe
        min_total = float("inf")
        min_left = float("inf")
        min_right = float("inf")
        for px, py, ph in points:
            wl, wr = self.corridor_widths(px, py, ph, max_probe=max_probe)
            min_total = min(min_total, wl + wr)
            min_left = min(min_left, wl)
            min_right = min(min_right, wr)
        return float(min_total), float(min_left), float(min_right)

    def twin_cylinder_collision(
        self,
        x: float,
        y: float,
        yaw: float,
        cyl_radius: float = 0.25,
        cyl_offset: float = 0.18,
    ) -> bool:
        """Check Unitree As2 twin-cylinder footprint collision against static obstacles."""
        c, s = math.cos(yaw), math.sin(yaw)
        fx, fy = x + cyl_offset * c, y + cyl_offset * s
        rx, ry = x - cyl_offset * c, y - cyl_offset * s
        return self.is_occupied(fx, fy, margin=cyl_radius) or self.is_occupied(
            rx, ry, margin=cyl_radius
        )


@dataclass
class OutdoorScenario:
    """Self-contained outdoor test scenario with ground-truth actor frames and map."""

    name: str
    description: str
    grid: ObstacleGrid
    dt: float
    duration_s: float
    init_robot: RobotState
    frames: List[List[HumanGroundTruth]]
    wayfinding_dir_rad: Optional[float] = None
    tags: List[str] = field(default_factory=list)


def _init_robot_beside_owner(owner: HumanGroundTruth, dist: float = 1.50, theta_deg: float = 65.0) -> RobotState:
    """Place robot cleanly at front-left of owner facing owner for frame-0 D435i lock."""
    ang_world = owner.heading + math.radians(theta_deg)
    rx = owner.x + dist * math.cos(ang_world)
    ry = owner.y + dist * math.sin(ang_world)
    yaw = wrap_angle(math.atan2(owner.y - ry, owner.x - rx))
    return RobotState(x=rx, y=ry, yaw=yaw)


def _build_owner_trajectory_from_segments(
    x0: float,
    y0: float,
    h0: float,
    dt: float,
    segments: List[Tuple[str, float, float, float]],
) -> List[HumanGroundTruth]:
    """Generate smooth, causally consistent owner frames from primitive motion segments.

    Each segment is (kind, duration_s, speed_mps, param):
      - "walk": straight at `speed_mps`, `param` unused
      - "turn_walk": walk at `speed_mps` turning by `param` (rad) smoothly over duration
      - "stop_turn": stationary (`speed=0`), torso turns by `param` (rad) smoothly over duration
    """
    frames: List[HumanGroundTruth] = []
    x, y, heading = float(x0), float(y0), float(h0)
    torso = float(h0)

    for kind, dur_s, speed, param in segments:
        n = max(1, int(round(dur_s / dt)))
        if kind == "walk":
            vx = speed * math.cos(heading)
            vy = speed * math.sin(heading)
            for _ in range(n):
                x += vx * dt
                y += vy * dt
                torso = heading
                frames.append(
                    HumanGroundTruth(
                        track_id=0,
                        x=x,
                        y=y,
                        vx=vx,
                        vy=vy,
                        heading=heading,
                        is_owner=True,
                        torso_heading=torso,
                    )
                )
        elif kind == "turn_walk":
            omega = param / max(n * dt, 1e-6)
            for _ in range(n):
                heading = wrap_angle(heading + omega * dt)
                vx = speed * math.cos(heading)
                vy = speed * math.sin(heading)
                x += vx * dt
                y += vy * dt
                torso = heading
                frames.append(
                    HumanGroundTruth(
                        track_id=0,
                        x=x,
                        y=y,
                        vx=vx,
                        vy=vy,
                        heading=heading,
                        is_owner=True,
                        torso_heading=torso,
                    )
                )
        elif kind == "stop_turn":
            # Hold for 0.8s, turn torso smoothly over middle 1.6s, hold remaining
            turn_start = int(0.25 * n)
            turn_end = max(turn_start + 1, int(0.75 * n))
            turn_steps = max(1, turn_end - turn_start)
            d_torso = param / turn_steps
            for k in range(n):
                if turn_start <= k < turn_end:
                    torso = wrap_angle(torso + d_torso)
                frames.append(
                    HumanGroundTruth(
                        track_id=0,
                        x=x,
                        y=y,
                        vx=0.0,
                        vy=0.0,
                        heading=torso,
                        is_owner=True,
                        torso_heading=torso,
                    )
                )
            heading = torso
        else:
            raise ValueError(f"Unknown segment kind: {kind}")
    return frames


def _linear_actor_state(
    track_id: int,
    t: float,
    t_start: float,
    p_start: Tuple[float, float],
    p_end: Tuple[float, float],
    speed: float,
) -> HumanGroundTruth:
    """Smooth constant-velocity pedestrian moving along a linear segment (loops back smoothly if past end)."""
    dx = p_end[0] - p_start[0]
    dy = p_end[1] - p_start[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6 or speed <= 1e-6:
        return HumanGroundTruth(track_id=track_id, x=p_start[0], y=p_start[1], vx=0.0, vy=0.0, heading=0.0)
    ux, uy = dx / dist, dy / dist
    heading = math.atan2(dy, dx)
    travel_t = dist / speed
    tau = max(0.0, t - t_start)
    if t < t_start:
        return HumanGroundTruth(
            track_id=track_id,
            x=p_start[0],
            y=p_start[1],
            vx=0.0,
            vy=0.0,
            heading=heading,
            torso_heading=heading,
        )
    if tau <= travel_t:
        s = speed * tau
        return HumanGroundTruth(
            track_id=track_id,
            x=p_start[0] + s * ux,
            y=p_start[1] + s * uy,
            vx=speed * ux,
            vy=speed * uy,
            heading=heading,
            torso_heading=heading,
        )
    return HumanGroundTruth(
        track_id=track_id,
        x=p_end[0],
        y=p_end[1],
        vx=0.0,
        vy=0.0,
        heading=heading,
        torso_heading=heading,
    )


def build_outdoor_scenarios(dt: float = 0.1) -> Dict[str, OutdoorScenario]:
    """Build 10 calibrated outdoor scenarios covering all challenge regimes."""
    scenarios: Dict[str, OutdoorScenario] = {}

    # 1. open_plaza_turns (~24 s)
    grid1 = ObstacleGrid(
        x_min=-4.0,
        x_max=20.0,
        y_min=-10.0,
        y_max=10.0,
        resolution=0.10,
        circles=[
            ObstacleCircle("tree_nw", 3.5, 4.2, 0.45, height=2.4),
            ObstacleCircle("tree_sw", 3.5, -4.2, 0.45, height=2.4),
            ObstacleCircle("pillar_ne", 9.0, 7.5, 0.40, height=2.2),
            ObstacleCircle("pillar_se", 11.5, -2.5, 0.40, height=2.2),
        ],
    )
    owner1 = _build_owner_trajectory_from_segments(
        0.0,
        0.0,
        0.0,
        dt,
        [
            ("walk", 5.5, 0.85, 0.0),
            ("turn_walk", 3.0, 0.80, math.radians(45.0)),
            ("walk", 3.5, 0.85, 0.0),
            ("turn_walk", 3.0, 0.80, math.radians(-65.0)),
            ("stop_turn", 3.5, 0.0, math.radians(70.0)),
            ("walk", 5.5, 0.85, 0.0),
        ],
    )
    frames1 = [[o] for o in owner1]
    scenarios["open_plaza_turns"] = OutdoorScenario(
        name="open_plaza_turns",
        description="24x20m open outdoor plaza with 4 trees/pillars, smooth turns, and 3.5s stop + 70deg torso turn.",
        grid=grid1,
        dt=dt,
        duration_s=len(frames1) * dt,
        init_robot=_init_robot_beside_owner(owner1[0]),
        frames=frames1,
        tags=["open", "turns", "stop_turn"],
    )

    # 2. narrow_corridor_reentry (~26 s): wide plaza -> 1.45m narrow corridor (7m) -> wide plaza
    grid2 = ObstacleGrid(
        x_min=-3.0,
        x_max=25.0,
        y_min=-8.0,
        y_max=8.0,
        resolution=0.10,
        rects=[
            ObstacleRect("hedge_north", cx=10.5, cy=1.125, hx=3.5, hy=0.40, height=1.4, rgba=(0.24, 0.48, 0.26, 1.0)),
            ObstacleRect("hedge_south", cx=10.5, cy=-1.125, hx=3.5, hy=0.40, height=1.4, rgba=(0.24, 0.48, 0.26, 1.0)),
        ],
        circles=[
            ObstacleCircle("plaza_tree_1", 3.0, 4.5, 0.45, height=2.4),
            ObstacleCircle("plaza_tree_2", 18.5, -4.5, 0.45, height=2.4),
        ],
    )
    owner2 = _build_owner_trajectory_from_segments(
        0.0,
        0.0,
        0.0,
        dt,
        [("walk", 26.0, 0.85, 0.0)],
    )
    frames2 = [[o] for o in owner2]
    scenarios["narrow_corridor_reentry"] = OutdoorScenario(
        name="narrow_corridor_reentry",
        description="Wide plaza into 1.45m narrow 7m hedge passage and reentry to wide plaza.",
        grid=grid2,
        dt=dt,
        duration_s=len(frames2) * dt,
        init_robot=_init_robot_beside_owner(owner2[0]),
        frames=frames2,
        tags=["narrow", "reentry"],
    )

    # 3. corner_occlusion (~24 s): walk along solid wall and turn 90 deg around L-shaped corner
    grid3 = ObstacleGrid(
        x_min=-3.0,
        x_max=18.0,
        y_min=-5.0,
        y_max=17.0,
        resolution=0.10,
        rects=[
            ObstacleRect("building_south_wall", cx=6.0, cy=2.3, hx=4.0, hy=0.8, height=2.8, rgba=(0.56, 0.54, 0.50, 1.0)),
            ObstacleRect("building_east_wall", cx=9.2, cy=6.8, hx=0.8, hy=4.5, height=2.8, rgba=(0.56, 0.54, 0.50, 1.0)),
            ObstacleRect("outer_curb_wall", cx=14.5, cy=5.5, hx=0.5, hy=6.5, height=1.3, rgba=(0.45, 0.48, 0.52, 1.0)),
        ],
    )
    owner3 = _build_owner_trajectory_from_segments(
        1.0,
        0.35,
        0.0,
        dt,
        [
            ("walk", 11.2, 0.85, 0.0),              # reaches x ~ 10.52, y = 0.35 (just past building x=10.0)
            ("turn_walk", 1.8, 0.78, math.pi / 2),  # smooth 90 deg left turn around corner
            ("walk", 11.0, 0.85, 0.0),              # walks +Y along x ~ 11.4 (clear of x=10.0 and x=14.0)
        ],
    )
    frames3 = [[o] for o in owner3]
    scenarios["corner_occlusion"] = OutdoorScenario(
        name="corner_occlusion",
        description="Owner walks along solid building wall and turns 90 deg around L-shaped corner, breaking LOS.",
        grid=grid3,
        dt=dt,
        duration_s=len(frames3) * dt,
        init_robot=_init_robot_beside_owner(owner3[0], dist=1.45, theta_deg=-65.0),
        frames=frames3,
        tags=["corner", "occlusion"],
    )

    # 4. crowd_crossing (~24 s): 5 distractors, one passing within 0.85 m shoulder-to-shoulder
    grid4 = ObstacleGrid(
        x_min=-3.0,
        x_max=25.0,
        y_min=-8.0,
        y_max=8.0,
        resolution=0.10,
        circles=[
            ObstacleCircle("walkway_tree_1", 5.0, 5.2, 0.42, height=2.4),
            ObstacleCircle("walkway_tree_2", 14.0, -5.2, 0.42, height=2.4),
        ],
    )
    owner4 = _build_owner_trajectory_from_segments(
        0.0,
        0.0,
        0.0,
        dt,
        [("walk", 24.0, 0.85, 0.0)],
    )
    # Ped 1 passes shoulder-to-shoulder at y=+0.85 opposite direction around t=8.5s (owner x~7.2)
    frames4: List[List[HumanGroundTruth]] = []
    for i, ow in enumerate(owner4):
        t = i * dt
        peds = [
            ow,
            _linear_actor_state(1, t, 0.0, (14.5, 0.85), (-2.0, 0.85), 0.85),
            _linear_actor_state(2, t, 0.5, (4.2, -4.5), (4.2, 4.5), 0.82),
            _linear_actor_state(3, t, 4.0, (12.8, 4.8), (11.2, -4.8), 0.82),
            _linear_actor_state(4, t, 9.5, (17.5, -4.8), (15.5, 4.8), 0.80),
            _linear_actor_state(5, t, 14.0, (19.5, 4.5), (17.0, -4.5), 0.85),
        ]
        frames4.append(peds)
    scenarios["crowd_crossing"] = OutdoorScenario(
        name="crowd_crossing",
        description="Walkway with 5 crossing pedestrians including a 0.85m shoulder-to-shoulder pass.",
        grid=grid4,
        dt=dt,
        duration_s=len(frames4) * dt,
        init_robot=_init_robot_beside_owner(owner4[0]),
        frames=frames4,
        tags=["crowd", "uwb_disambiguation"],
    )

    # 5. comprehensive_outdoor (~40 s): open -> crowd -> 1.45m narrow -> open reentry -> L-corner -> stop & turn
    grid5 = ObstacleGrid(
        x_min=-3.0,
        x_max=34.0,
        y_min=-8.0,
        y_max=17.0,
        resolution=0.10,
        rects=[
            # Narrow 1.45m hedge corridor at x in [13.5, 19.5], centered at y=0.0
            ObstacleRect("comp_hedge_n", cx=16.5, cy=1.125, hx=3.0, hy=0.40, height=1.4, rgba=(0.24, 0.48, 0.26, 1.0)),
            ObstacleRect("comp_hedge_s", cx=16.5, cy=-1.125, hx=3.0, hy=0.40, height=1.4, rgba=(0.24, 0.48, 0.26, 1.0)),
            # L-shaped building corner at x in [22.5, 26.5], y in [1.8, 10.5]
            ObstacleRect("comp_bldg_s", cx=24.5, cy=2.5, hx=2.0, hy=0.7, height=2.8, rgba=(0.56, 0.54, 0.50, 1.0)),
            ObstacleRect("comp_bldg_e", cx=25.8, cy=6.5, hx=0.7, hy=4.0, height=2.8, rgba=(0.56, 0.54, 0.50, 1.0)),
        ],
        circles=[
            ObstacleCircle("comp_tree_1", 3.5, 4.2, 0.45, height=2.4),
            ObstacleCircle("comp_tree_2", 3.5, -4.2, 0.45, height=2.4),
            ObstacleCircle("comp_tree_3", 21.5, -4.2, 0.45, height=2.4),
        ],
    )
    # Total walk along +X before turn: ~27.3 m at ~0.85 m/s (~32 s), then 90 deg turn +Y, walk, then stop & turn
    owner5 = _build_owner_trajectory_from_segments(
        0.0,
        0.0,
        0.0,
        dt,
        [
            ("walk", 15.0, 0.85, 0.0),              # x: 0 -> 12.75 (open plaza + crowd crossing)
            ("walk", 9.0, 0.85, 0.0),               # x: 12.75 -> 20.4 (through 1.45m narrow corridor [13.5..19.5])
            ("walk", 7.8, 0.85, 0.0),               # x: 20.4 -> 27.03 (open reentry past corner x=26.5)
            ("turn_walk", 1.8, 0.78, math.pi / 2),  # 90 deg left turn around building corner
            ("walk", 3.4, 0.85, 0.0),               # walk +Y behind corner
            ("stop_turn", 3.0, 0.0, math.radians(-70.0)),
        ],
    )
    frames5: List[List[HumanGroundTruth]] = []
    for i, ow in enumerate(owner5):
        t = i * dt
        peds = [
            ow,
            _linear_actor_state(1, t, 4.0, (12.0, 0.90), (2.0, 0.90), 0.85),   # shoulder pass in open/crowd zone
            _linear_actor_state(2, t, 5.0, (11.2, -4.5), (11.2, 4.5), 0.82),   # cross path ahead
            _linear_actor_state(3, t, 22.0, (23.0, -4.2), (21.5, 0.5), 0.80),  # reentry plaza distractor
        ]
        frames5.append(peds)
    scenarios["comprehensive_outdoor"] = OutdoorScenario(
        name="comprehensive_outdoor",
        description="Complete 40s course: open plaza -> crowd crossing -> 1.45m corridor -> reentry -> L-corner -> stop & turn.",
        grid=grid5,
        dt=dt,
        duration_s=len(frames5) * dt,
        init_robot=_init_robot_beside_owner(owner5[0]),
        frames=frames5,
        tags=["comprehensive", "crowd", "narrow", "corner", "stop_turn"],
    )

    # 6. junction_sudden_stop (~28.7 s): 3.5m hedged walkway w/ mid-walk sudden stop -> T-junction expansion -> +90 deg left turn
    grid6 = ObstacleGrid(
        x_min=-3.0,
        x_max=22.0,
        y_min=-7.0,
        y_max=15.0,
        resolution=0.10,
        rects=[
            ObstacleRect("junc_hedge_nw", cx=5.2, cy=2.15, hx=5.8, hy=0.40, height=1.5, rgba=(0.24, 0.48, 0.26, 1.0)),
            ObstacleRect("junc_hedge_sw", cx=5.2, cy=-2.15, hx=5.8, hy=0.40, height=1.5, rgba=(0.24, 0.48, 0.26, 1.0)),
            ObstacleRect("junc_east_wall", cx=18.2, cy=3.5, hx=0.5, hy=8.0, height=2.2, rgba=(0.56, 0.54, 0.50, 1.0)),
            ObstacleRect("junc_north_west_wall", cx=11.9, cy=8.8, hx=0.45, hy=4.6, height=1.6, rgba=(0.24, 0.48, 0.26, 1.0)),
        ],
        circles=[
            ObstacleCircle("junc_tree_s", 14.5, -4.2, 0.45, height=2.4),
        ],
    )
    owner6 = _build_owner_trajectory_from_segments(
        0.0,
        0.0,
        0.0,
        dt,
        [
            ("walk", 6.5, 0.85, 0.0),
            ("stop_turn", 3.0, 0.0, 0.0),
            ("walk", 9.0, 0.85, 0.0),
            ("turn_walk", 2.2, 0.78, math.pi / 2.0),
            ("walk", 5.5, 0.85, 0.0),
            ("stop_turn", 2.5, 0.0, math.radians(-45.0)),
        ],
    )
    frames6: List[List[HumanGroundTruth]] = [[ow] for ow in owner6]
    scenarios["junction_sudden_stop"] = OutdoorScenario(
        name="junction_sudden_stop",
        description="3.5m hedged park walkway with mid-cruise 3.0s sudden stop opening into an asymmetric T-junction (+90 deg left turn).",
        grid=grid6,
        dt=dt,
        duration_s=len(frames6) * dt,
        init_robot=_init_robot_beside_owner(owner6[0], dist=1.35, theta_deg=65.0),
        frames=frames6,
        tags=["junction", "sudden_stop", "tether"],
    )

    # 7. u_turn_reversal (~26.7 s): Park boulevard with smooth 180-deg left U-turn reversal
    grid7 = ObstacleGrid(
        x_min=-4.0,
        x_max=20.0,
        y_min=-7.0,
        y_max=9.0,
        resolution=0.10,
        rects=[
            ObstacleRect("uturn_hedge_n", cx=8.0, cy=4.2, hx=10.5, hy=0.45, height=1.4, rgba=(0.24, 0.48, 0.26, 1.0)),
            ObstacleRect("uturn_hedge_s", cx=8.0, cy=-3.8, hx=10.5, hy=0.45, height=1.4, rgba=(0.24, 0.48, 0.26, 1.0)),
        ],
        circles=[
            ObstacleCircle("uturn_tree_sw", 5.0, -2.5, 0.40, height=2.4),
            ObstacleCircle("uturn_tree_ne", 14.5, 2.8, 0.40, height=2.4),
        ],
    )
    owner7 = _build_owner_trajectory_from_segments(
        0.0,
        0.0,
        0.0,
        dt,
        [
            ("walk", 9.0, 0.85, 0.0),
            ("turn_walk", 3.2, 0.72, math.pi),
            ("walk", 8.5, 0.85, 0.0),
            ("stop_turn", 3.0, 0.0, math.radians(90.0)),
            ("walk", 3.0, 0.80, 0.0),
        ],
    )
    frames7: List[List[HumanGroundTruth]] = [[ow] for ow in owner7]
    scenarios["u_turn_reversal"] = OutdoorScenario(
        name="u_turn_reversal",
        description="Park boulevard with 180-deg U-turn reversal, return leg, and stop-turn branch.",
        grid=grid7,
        dt=dt,
        duration_s=len(frames7) * dt,
        init_robot=_init_robot_beside_owner(owner7[0], dist=1.45, theta_deg=65.0),
        frames=frames7,
        tags=["u_turn", "reversal", "tether"],
    )

    # 8. slalom_park_trees (~28.0 s): Staggered park promenade with S-curve weaving & variable speed (0.60-1.00 m/s)
    grid8 = ObstacleGrid(
        x_min=-3.0,
        x_max=25.0,
        y_min=-8.0,
        y_max=9.0,
        resolution=0.10,
        rects=[
            ObstacleRect("slalom_planter_1", cx=19.0, cy=4.2, hx=1.5, hy=0.45, height=1.1, rgba=(0.24, 0.48, 0.26, 1.0)),
        ],
        circles=[
            ObstacleCircle("slalom_tree_1", 5.5, -2.0, 0.45, height=2.5),
            ObstacleCircle("slalom_tree_2", 5.8, 5.4, 0.45, height=2.5),
            ObstacleCircle("slalom_tree_3", 10.2, 1.2, 0.50, height=2.5),
            ObstacleCircle("slalom_tree_4", 15.0, 5.4, 0.45, height=2.5),
            ObstacleCircle("slalom_tree_5", 16.5, -1.8, 0.50, height=2.5),
        ],
    )
    owner8 = _build_owner_trajectory_from_segments(
        0.0,
        0.0,
        0.0,
        dt,
        [
            ("walk", 4.5, 0.65, 0.0),
            ("turn_walk", 2.5, 0.95, math.radians(42.0)),
            ("walk", 4.5, 1.00, 0.0),
            ("turn_walk", 4.0, 0.95, math.radians(-84.0)),
            ("walk", 5.0, 0.60, 0.0),
            ("turn_walk", 2.5, 0.85, math.radians(42.0)),
            ("walk", 5.0, 0.95, 0.0),
        ],
    )
    frames8: List[List[HumanGroundTruth]] = [[ow] for ow in owner8]
    scenarios["slalom_park_trees"] = OutdoorScenario(
        name="slalom_park_trees",
        description="Staggered park promenade with S-curve tree slalom and variable walking speed (0.60-1.00 m/s).",
        grid=grid8,
        dt=dt,
        duration_s=len(frames8) * dt,
        init_robot=_init_robot_beside_owner(owner8[0], dist=1.45, theta_deg=65.0),
        frames=frames8,
        tags=["slalom", "variable_speed", "conformal_adapt"],
    )

    # 9. crossroad_crowd_plaza (~27.0 s): 4-way campus crossroads with 6 distractors & -90 deg right turn
    grid9 = ObstacleGrid(
        x_min=-3.0,
        x_max=22.0,
        y_min=-14.0,
        y_max=11.0,
        resolution=0.10,
        rects=[
            ObstacleRect("xroad_nw", cx=3.5, cy=3.8, hx=5.0, hy=1.5, height=2.2, rgba=(0.56, 0.54, 0.50, 1.0)),
            ObstacleRect("xroad_sw", cx=3.5, cy=-3.8, hx=5.0, hy=1.5, height=2.2, rgba=(0.56, 0.54, 0.50, 1.0)),
            ObstacleRect("xroad_ne", cx=17.0, cy=3.8, hx=3.5, hy=1.5, height=2.2, rgba=(0.56, 0.54, 0.50, 1.0)),
            ObstacleRect("xroad_se", cx=17.0, cy=-3.8, hx=3.5, hy=1.5, height=2.2, rgba=(0.56, 0.54, 0.50, 1.0)),
            ObstacleRect("xroad_south_w", cx=8.0, cy=-8.5, hx=0.5, hy=3.5, height=1.5, rgba=(0.24, 0.48, 0.26, 1.0)),
            ObstacleRect("xroad_south_e", cx=14.0, cy=-8.5, hx=0.5, hy=3.5, height=1.5, rgba=(0.24, 0.48, 0.26, 1.0)),
        ],
    )
    owner9 = _build_owner_trajectory_from_segments(
        0.0,
        0.0,
        0.0,
        dt,
        [
            ("walk", 12.2, 0.85, 0.0),
            ("turn_walk", 2.0, 0.78, -math.pi / 2.0),
            ("walk", 10.0, 0.85, 0.0),
            ("stop_turn", 2.8, 0.0, math.radians(60.0)),
        ],
    )
    frames9: List[List[HumanGroundTruth]] = []
    for i, ow in enumerate(owner9):
        t = i * dt
        peds = [
            ow,
            _linear_actor_state(1, t, 0.0, (0.5, 0.95), (19.5, 0.95), 0.83),
            _linear_actor_state(2, t, 0.0, (17.5, -0.95), (0.5, -0.95), 0.85),
            _linear_actor_state(3, t, 2.0, (9.8, 8.5), (9.8, -10.5), 0.85),
            _linear_actor_state(4, t, 6.0, (12.6, -10.0), (12.6, 8.5), 0.85),
            _linear_actor_state(5, t, 7.0, (19.0, 1.15), (1.0, 1.15), 0.80),
            _linear_actor_state(6, t, 15.5, (9.5, -6.8), (12.7, -4.2), 0.78),
        ]
        frames9.append(peds)
    scenarios["crossroad_crowd_plaza"] = OutdoorScenario(
        name="crossroad_crowd_plaza",
        description="4-way campus crossroads with 6 multi-directional pedestrians and -90 deg south branch turn.",
        grid=grid9,
        dt=dt,
        duration_s=len(frames9) * dt,
        init_robot=_init_robot_beside_owner(owner9[0], dist=1.30, theta_deg=-65.0),
        frames=frames9,
        tags=["crossroad", "crowd", "uwb_disambiguation", "junction"],
    )

    # 10. curbside_bottleneck_zigzag (~30.0 s): Curbside rail + two narrow pinches (1.45 m, 1.48 m) + 2 pedestrians
    grid10 = ObstacleGrid(
        x_min=-3.0,
        x_max=29.0,
        y_min=-7.0,
        y_max=5.0,
        resolution=0.10,
        rects=[
            ObstacleRect("curb_north_rail", cx=13.0, cy=1.30, hx=15.5, hy=0.25, height=1.2, rgba=(0.45, 0.48, 0.52, 1.0)),
            ObstacleRect("bus_stop_1", cx=9.0, cy=-1.00, hx=2.5, hy=0.60, height=2.2, rgba=(0.56, 0.54, 0.50, 1.0)),
            ObstacleRect("barrier_2", cx=19.75, cy=-0.95, hx=2.25, hy=0.52, height=1.3, rgba=(0.75, 0.42, 0.18, 1.0)),
        ],
        circles=[
            ObstacleCircle("curb_tree_1", 3.2, -4.5, 0.45, height=2.4),
            ObstacleCircle("curb_tree_2", 14.5, -4.8, 0.45, height=2.4),
            ObstacleCircle("curb_tree_3", 25.5, -4.2, 0.45, height=2.4),
        ],
    )
    owner10 = _build_owner_trajectory_from_segments(
        0.0,
        0.30,
        0.0,
        dt,
        [
            ("walk", 30.0, 0.85, 0.0),
        ],
    )
    frames10: List[List[HumanGroundTruth]] = []
    for i, ow in enumerate(owner10):
        t = i * dt
        peds = [
            ow,
            _linear_actor_state(1, t, 9.0, (15.5, -3.5), (13.0, -0.8), 0.78),
            _linear_actor_state(2, t, 20.0, (27.5, -0.85), (22.8, -0.85), 0.80),
        ]
        frames10.append(peds)
    scenarios["curbside_bottleneck_zigzag"] = OutdoorScenario(
        name="curbside_bottleneck_zigzag",
        description="Continuous north curbside rail with two asymmetric bottlenecks (1.45 m, 1.48 m) separated by an open pocket.",
        grid=grid10,
        dt=dt,
        duration_s=len(frames10) * dt,
        init_robot=_init_robot_beside_owner(owner10[0], dist=1.40, theta_deg=-65.0),
        frames=frames10,
        tags=["curbside", "double_narrow", "reentry"],
    )

    return scenarios


def _causal_headings_and_velocities(track: np.ndarray, dt: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal headings and velocities (never consulting future frames)."""
    n = len(track)
    headings = np.full(n, np.nan, dtype=np.float64)
    vels = np.zeros((n, 2), dtype=np.float64)
    heading = np.nan
    seg_start = 0

    for i in range(n):
        if i == 0 or track[i, 0] != track[i - 1, 0] + 1:
            heading = np.nan
            seg_start = i
            vels[i] = 0.0
        else:
            dt_step = (track[i, 0] - track[i - 1, 0]) * dt
            vels[i] = (track[i, 1:3] - track[i - 1, 1:3]) / max(dt_step, 1e-6)
            for first in (i - 1, max(seg_start, i - 5)):
                if first == i:
                    continue
                v = (track[i, 1:3] - track[first, 1:3]) / ((track[i, 0] - track[first, 0]) * dt)
                if np.linalg.norm(v) > 0.05:
                    heading = float(math.atan2(v[1], v[0]))
                    break
        headings[i] = heading
    return headings, vels


def load_sit_outdoor_scenarios(
    sit_root: str = "/media/yzc/F/DOGcode/my/follow/SiT-Dataset",
    split_json: str = "/media/yzc/F/DOGcode/my/follow/sit_follow/ppo_sit_split.json",
    max_tracks: int = 8,
) -> List[OutdoorScenario]:
    """Load real SiT outdoor crowd scenes using strictly causal velocity headings."""
    outdoor_cats = ("Courtyard", "Outdoor_Alley", "Three_way_Intersection", "Cafe_street")
    sit_path = pathlib.Path(sit_root)
    if not sit_path.exists():
        return []

    traj_files: List[pathlib.Path] = []
    split_path = pathlib.Path(split_json)
    if split_path.exists():
        try:
            split_data = json.loads(split_path.read_text(encoding="utf-8"))
            follow_root = sit_path.parent
            for key in ("test", "validation", "train"):
                for rel in split_data.get(key, []):
                    if any(cat in rel for cat in outdoor_cats):
                        p = follow_root / rel
                        if p.exists() and p not in traj_files:
                            traj_files.append(p)
        except (OSError, json.JSONDecodeError):
            traj_files = []

    if not traj_files:
        for cat in outdoor_cats:
            for p in sorted(sit_path.rglob(f"{cat}/**/trajectory.txt")):
                if p not in traj_files:
                    traj_files.append(p)

    # Prefer sit_follow/data.py reader if importable; otherwise local causal parser
    read_scene_fn = None
    try:
        import importlib.util

        data_py = sit_path.parent / "sit_follow" / "data.py"
        if data_py.exists():
            spec = importlib.util.spec_from_file_location("sit_follow_data", str(data_py))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                read_scene_fn = mod.read_scene
    except Exception:
        read_scene_fn = None

    def _read_txt(path: pathlib.Path) -> Dict[Tuple[str, int], np.ndarray]:
        if read_scene_fn is not None:
            return read_scene_fn(path)
        tracks: Dict[Tuple[str, int], List[List[float]]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            f_str, kind, id_str, x_s, y_s, yaw_s = line.split()
            key = (kind, int(id_str))
            tracks.setdefault(key, []).append([int(f_str), float(x_s), float(y_s), float(yaw_s)])
        return {k: np.asarray(sorted(v), dtype=float) for k, v in tracks.items()}

    dt = 0.1
    out: List[OutdoorScenario] = []

    for tf in traj_files:
        if len(out) >= max_tracks:
            break
        try:
            tracks = _read_txt(tf)
        except Exception:
            continue

        ped_tracks = {
            k: arr for k, arr in tracks.items() if k[0] == "Pedestrian" and len(arr) >= 60
        }
        if not ped_tracks:
            continue

        # Pick longest consecutive pedestrian segment as owner
        best_key = None
        best_slice = (0, 0)
        best_len = 0
        for k, arr in ped_tracks.items():
            # Find longest contiguous frame run
            start = 0
            for i in range(1, len(arr) + 1):
                if i == len(arr) or arr[i, 0] != arr[i - 1, 0] + 1:
                    if i - start > best_len:
                        best_len = i - start
                        best_key = k
                        best_slice = (start, i)
                    start = i

        if best_key is None or best_len < 60:
            continue

        owner_arr = ped_tracks[best_key][best_slice[0] : best_slice[1]]
        owner_headings, owner_vels = _causal_headings_and_velocities(owner_arr, dt=dt)

        # Find first frame where causal heading is defined (so no future frame is ever consulted)
        valid_idx = np.where(~np.isnan(owner_headings))[0]
        if len(valid_idx) < 40:
            continue
        i0 = int(valid_idx[0])
        owner_arr = owner_arr[i0:]
        owner_headings = owner_headings[i0:]
        owner_vels = owner_vels[i0:]

        # Precompute causal kinematics for all tracks keyed by integer frame
        frame_lookup: Dict[int, List[HumanGroundTruth]] = {}
        for k, arr in tracks.items():
            if k == best_key or k[0] != "Pedestrian":
                continue
            hs, vs = _causal_headings_and_velocities(arr, dt=dt)
            for idx in range(len(arr)):
                f_id = int(arr[idx, 0])
                h_val = float(hs[idx]) if not math.isnan(hs[idx]) else 0.0
                frame_lookup.setdefault(f_id, []).append(
                    HumanGroundTruth(
                        track_id=int(k[1]),
                        x=float(arr[idx, 1]),
                        y=float(arr[idx, 2]),
                        vx=float(vs[idx, 0]),
                        vy=float(vs[idx, 1]),
                        heading=h_val,
                        is_owner=False,
                        torso_heading=h_val,
                    )
                )

        frames: List[List[HumanGroundTruth]] = []
        xs_all: List[float] = []
        ys_all: List[float] = []
        for idx in range(len(owner_arr)):
            f_id = int(owner_arr[idx, 0])
            ox, oy = float(owner_arr[idx, 1]), float(owner_arr[idx, 2])
            oh = float(owner_headings[idx])
            ow = HumanGroundTruth(
                track_id=int(best_key[1]),
                x=ox,
                y=oy,
                vx=float(owner_vels[idx, 0]),
                vy=float(owner_vels[idx, 1]),
                heading=oh,
                is_owner=True,
                torso_heading=oh,
            )
            xs_all.append(ox)
            ys_all.append(oy)
            others = frame_lookup.get(f_id, [])
            for p in others:
                xs_all.append(p.x)
                ys_all.append(p.y)
            frames.append([ow] + others)

        pad = 6.0
        grid = ObstacleGrid(
            x_min=min(xs_all) - pad,
            x_max=max(xs_all) + pad,
            y_min=min(ys_all) - pad,
            y_max=max(ys_all) + pad,
            resolution=0.10,
        )
        scene_name = f"sit_{tf.parent.name}_id{best_key[1]}"
        out.append(
            OutdoorScenario(
                name=scene_name,
                description=f"SiT outdoor crowd sequence {tf.parent.name} (owner ID {best_key[1]}).",
                grid=grid,
                dt=dt,
                duration_s=len(frames) * dt,
                init_robot=_init_robot_beside_owner(frames[0][0]),
                frames=frames,
                tags=["sit_real_crowd", tf.parent.parent.name],
            )
        )

    return out
