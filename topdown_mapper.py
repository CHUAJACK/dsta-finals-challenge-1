"""
topdown_mapper.py — ground-station 2D top-down map builder.

Self-contained, headless-safe (matplotlib Agg) accumulator that turns the
aligned depth stream + drone NED pose into a top-down obstacle map, and overlays
the detected landing-pad positions and the drone's current location. Used by
gs_perception_depth.py.

It reuses the exact math from detection/top_down.py (depth_to_xy_map back-
projection + height filtering) and detection/GlobalMapper.py (local→NED-global
transform), reimplemented here so the ground station does not have to import the
drone-only modules (depth_receiver / drone_control / get_position_with_task)
those files pull in at import time.

Frames / conventions
--------------------
    Camera optical frame : X=right, Y=down, Z=forward (level-mounted camera)
    World frame          : NED  — North (x) / East (y), yaw clockwise from North
    Map axes             : x-axis = East, y-axis = North (standard map view)

Obstacles are accumulated into a fixed-resolution occupancy grid (a set of
integer cells) so memory stays bounded over a whole flight regardless of how
many depth frames are folded in.
"""

import math
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")          # headless: render straight to PNG, no GUI needed
import matplotlib.pyplot as plt


def extract_obstacles_local(depth_m, K, cam_height=1.0,
                            obs_h_min=0.05, obs_h_max=1.5,
                            z_min=0.2, z_max=15.0):
    """Local (X_right, Z_forward) obstacle points from a metric depth image.

    Reimplementation of detection/top_down.py:depth_to_xy_map. Back-projects
    every valid depth pixel onto the camera optical frame, then keeps only
    points whose height sits in the obstacle band (drops ground & ceiling).

    Returns an (M, 2) float32 array of (x_right, z_forward) metres.
    """
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h), indexing="xy")

    z = depth_m.astype(np.float32)
    valid_depth = (z > z_min) & (z < z_max)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    zc = z[valid_depth]
    x_cam = (u[valid_depth] - cx) * zc / fx
    y_cam = (v[valid_depth] - cy) * zc / fy     # +down in optical frame

    # Height band: ground is at y = cam_height (Y points down).
    y_min_cam = cam_height - obs_h_max
    y_max_cam = cam_height - obs_h_min
    valid_h = (y_cam >= y_min_cam) & (y_cam <= y_max_cam)

    return np.stack((x_cam[valid_h], zc[valid_h]), axis=-1).astype(np.float32)


def local_to_ned_global(local_xy, north, east, yaw_rad):
    """detection/GlobalMapper.py:_local_to_ned_global (vectorised).

    local_xy : (M, 2) of (x_right, z_forward); yaw clockwise from North.
    Returns (M, 2) of (north, east).
    """
    x_right = local_xy[:, 0]
    z_fwd = local_xy[:, 1]
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    north_g = north + z_fwd * c - x_right * s
    east_g = east + z_fwd * s + x_right * c
    return np.column_stack([north_g, east_g])


class TopDownMapper:
    """Accumulates obstacles (NED grid) + landing pads + drone pose, renders PNG."""

    def __init__(self, K, cam_height=1.0, obs_h_min=0.05, obs_h_max=1.5,
                 z_min=0.2, z_max=15.0, grid_res=0.10):
        self.K = K
        self.cam_height = cam_height
        self.obs_h_min = obs_h_min
        self.obs_h_max = obs_h_max
        self.z_min = z_min
        self.z_max = z_max
        self.grid_res = grid_res

        # Occupancy as a set of integer (north_cell, east_cell) — bounds memory.
        self._cells = set()
        # Landing pads: list of (north, east, label)
        self._pads = []
        # Latest drone position
        self._drone = None

    # ── ingest ───────────────────────────────────────────────────
    def add_obstacles(self, depth_m, north, east, yaw_rad):
        """Fold one depth frame's obstacles into the global occupancy grid."""
        local = extract_obstacles_local(
            depth_m, self.K, self.cam_height,
            self.obs_h_min, self.obs_h_max, self.z_min, self.z_max)
        if local.shape[0] == 0:
            return 0
        g = local_to_ned_global(local, north, east, yaw_rad)
        cells = np.round(g / self.grid_res).astype(np.int32)
        before = len(self._cells)
        self._cells.update(map(tuple, cells))
        return len(self._cells) - before

    def add_pad(self, north, east, label=""):
        """Record a detected landing-pad world position (deduped by grid cell)."""
        cell = (round(north / self.grid_res), round(east / self.grid_res))
        for n, e, _ in self._pads:
            if (round(n / self.grid_res), round(e / self.grid_res)) == cell:
                return
        self._pads.append((float(north), float(east), label))

    def set_drone(self, north, east):
        self._drone = (float(north), float(east))

    # ── output ───────────────────────────────────────────────────
    def render(self, path):
        """Render the top-down map (East→x, North→y) and save to `path`."""
        fig, ax = plt.subplots(figsize=(9, 9))

        if self._cells:
            cells = np.array(sorted(self._cells), dtype=np.float32) * self.grid_res
            north_m, east_m = cells[:, 0], cells[:, 1]
            ax.scatter(east_m, north_m, s=6, c="#333333", marker="s",
                       label=f"obstacles ({len(self._cells)} cells)")

        for i, (n, e, label) in enumerate(self._pads):
            ax.scatter(e, n, s=260, marker="*", c="#e6194B",
                       edgecolors="black", linewidth=0.6, zorder=5,
                       label="landing pad" if i == 0 else None)
            ax.annotate(label or "pad", (e, n), textcoords="offset points",
                        xytext=(8, 6), fontsize=8, color="#e6194B")

        if self._drone is not None:
            dn, de = self._drone
            ax.scatter(de, dn, s=180, marker="^", c="#1f77b4",
                       edgecolors="black", linewidth=0.6, zorder=6, label="drone")

        ax.set_xlabel("East [m]")
        ax.set_ylabel("North [m]")
        ax.set_title("Top-down map — obstacles, landing pads, drone (NED)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.axvline(0, color="gray", linewidth=0.5)
        if self._cells or self._pads or self._drone is not None:
            ax.legend(loc="upper right", fontsize=9)

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path

    def save_points(self, path):
        """Dump the raw occupancy cells (N,2 metres) as .npy for path planning."""
        if not self._cells:
            return None
        pts = np.array(sorted(self._cells), dtype=np.float32) * self.grid_res
        np.save(path, pts)
        return path

    @property
    def n_cells(self):
        return len(self._cells)

    @property
    def n_pads(self):
        return len(self._pads)
