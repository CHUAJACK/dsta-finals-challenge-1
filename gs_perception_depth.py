"""
gs_perception_depth.py — ground-station perception node WITH the depth pipeline.

Depth-based variant of gs_perception.py. Subscribes to the compressed color +
depth streams published by camera_pub.py on the drone and runs:

    color frame ──► ArUco detector (annotate/label) ──► YOLO ──(pad found?)──► world coordinate + screenshot

Every frame goes through ArUco and then YOLO. Whenever YOLO reports a landing
pad, the pad's metric offset is read from the aligned depth map at the bbox
centre, rotated into the world frame via tf, added to the drone's UWB
position, and published as a world (North/East) coordinate. The annotated
frame is also saved (subject to the save cooldown).

Landing-pad localisation (depth — accuracy)
-------------------------------------------
This node's job is accurate distance of the landing pad (and obstacles) from
the drone (the reference point) using the depth map. It follows the method in
Supplmentary_LearningMaterial1.pdf — detection/top_down.py back-projection plus
detection/GlobalMapper.py's local→NED-global transform:

    1. Back-project every VALID depth pixel inside the YOLO bbox onto the camera
       optical frame (X=right, Z=forward), exactly as detection/top_down.py:
           X_cam = (u - cx) * z / fx,   Z_cam = z
       then take the median over the bbox to reject depth holes / noise — far
       more accurate than sampling one centre pixel. The pad's range from the
       drone is distance = hypot(X_cam, Z_cam).
    2. Transform that local (X=right, Z=forward) offset into the global NED frame
       using detection/GlobalMapper.py's _local_to_ned_global, added to the
       drone's position from uwb_tag.

Heading: uwb_tag carries position only, so yaw is assumed 0 (drone faces North).
The drone must hold a known North-aligned heading for the world coordinate to be
correct; if you later add an attitude source, feed its yaw into _local_to_ned_global.

Camera is assumed forward-facing / level-mounted (X=right, Z=forward), matching
the GlobalMapper convention. The computed coordinate is published as
geometry_msgs/PoseStamped (position.x=North, position.y=East) on --pad-topic so
the navigation stack can fly to / land on it.

Topics consumed
---------------
    camera/color/compressed    sensor_msgs/CompressedImage  (jpeg)
    camera/depth/compressed    sensor_msgs/CompressedImage  (16UC1 png, mm)
    camera/color/camera_info   sensor_msgs/CameraInfo       (K for offsets)
    uwb_tag                    geometry_msgs/PoseStamped    (drone position; x=North, y=East)

Topics published
----------------
    landpad/position           geometry_msgs/PoseStamped    (pad N/E coordinate)

Usage
-----
    python3 gs_perception_depth.py
    python3 gs_perception_depth.py --conf 0.5 --save-dir ./screenshots
    python3 gs_perception_depth.py --save-cooldown 0     # save on every pad frame
    python3 gs_perception_depth.py --no-display

Keys while running
------------------
    q / ESC  — quit
    s        — save current annotated frame
"""

import argparse
import math
import os
import time
from datetime import datetime

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage
from geometry_msgs.msg import PoseStamped

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

from detection.aruco_detector import detect_and_annotate, estimate_marker_ned_offset
from detection.landpad_detecter import draw_landpads, load_landpad_model, run_landpad_inference
from topdown_mapper import TopDownMapper


def parse_args():
    ap = argparse.ArgumentParser(description="Ground-station ArUco + YOLO perception (depth) over ROS2")
    ap.add_argument("--model", default=os.path.join(SCRIPT_DIR, "detection", "my_model.pt"),
                    help="YOLO model path (default: detection/my_model.pt)")
    ap.add_argument("--conf", type=float, default=0.5,
                    help="YOLO confidence threshold (default: 0.5)")
    ap.add_argument("--save-dir", default="./screenshots",
                    help="Folder for auto-saved landpad screenshots (default: ./screenshots)")
    ap.add_argument("--save-cooldown", type=float, default=1.0,
                    help="Minimum seconds between auto-saves, 0 = save every pad frame (default: 1.0)")
    ap.add_argument("--cam-height", type=float, default=3.0,
                    help="Camera height for ArUco offset estimation (default: 2.0)")
    ap.add_argument("--depth-max-age", type=float, default=0.5,
                    help="Max age in seconds for cached depth to be used for offsets (default: 0.5)")
    ap.add_argument("--z-min", type=float, default=0.2,
                    help="Min valid depth in metres for the pad back-projection (default: 0.2)")
    ap.add_argument("--z-max", type=float, default=15.0,
                    help="Max valid depth in metres for the pad back-projection (default: 15.0)")
    ap.add_argument("--map-dir", default="./maps",
                    help="Folder for the saved 2D top-down map (default: ./maps)")
    ap.add_argument("--map-interval", type=float, default=3.0,
                    help="Seconds between top-down map PNG saves, 0 = only on quit (default: 3.0)")
    ap.add_argument("--obs-h-min", type=float, default=0.05,
                    help="Min obstacle height above ground in metres (drops the ground) (default: 0.05)")
    ap.add_argument("--obs-h-max", type=float, default=1.5,
                    help="Max obstacle height above ground in metres (drops the ceiling) (default: 1.5)")
    ap.add_argument("--map-grid-res", type=float, default=0.10,
                    help="Top-down occupancy grid cell size in metres (default: 0.10)")
    ap.add_argument("--pad-topic", default="landpad/position",
                    help="Topic to publish the pad world coordinate on (default: landpad/position)")
    ap.add_argument("--world-frame", default="map",
                    help="frame_id stamped on the published pad coordinate (NED N/E) (default: map)")
    ap.add_argument("--no-display", action="store_true",
                    help="Run headless (no cv2.imshow windows)")
    args, _ = ap.parse_known_args()
    return args


def load_yolo_safe(model_path: str, conf: float):
    """Load YOLO, gracefully fall back to ArUco-only if the file is missing."""
    if not os.path.exists(model_path):
        print(f"[WARN] Model file not found: {model_path} — running ArUco only")
        return None
    try:
        model = load_landpad_model(model_path, device="cpu")
        print(f"[INFO] YOLO model loaded: {model_path}")
        return model
    except Exception as e:
        print(f"[WARN] Failed to load YOLO model ({e}) — running ArUco only")
        return None


def landpad_camera_offset(bbox, depth_m, K, z_min=0.2, z_max=15.0):
    """Robust camera-frame offset of a landing pad, from the depth map.

    Mirrors the back-projection in detection/top_down.py: for every VALID depth
    pixel inside the YOLO bbox, back-project with the intrinsics onto the camera
    optical frame (X=right, Z=forward), then take the median to reject depth
    holes / sensor noise. A single centre-pixel sample (the previous approach)
    frequently lands on a depth hole on a flat pad and is far noisier — the
    median over the bbox region is the accuracy improvement asked for.

    Returns {'x_right', 'z_forward', 'distance'} in metres (distance = range from
    the camera/drone), or None if no valid depth falls inside the bbox.
    """
    h, w = depth_m.shape
    x1 = max(0, int(round(bbox[0])))
    y1 = max(0, int(round(bbox[1])))
    x2 = min(w, int(round(bbox[2])))
    y2 = min(h, int(round(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return None

    roi = depth_m[y1:y2, x1:x2]
    valid = (roi > z_min) & (roi < z_max)
    if not np.any(valid):
        return None

    fx, ppx = K[0, 0], K[0, 2]
    uu, _ = np.meshgrid(np.arange(x1, x2), np.arange(y1, y2))

    z = roi[valid]                              # forward distance, metres
    x_right = (uu[valid] - ppx) * z / fx        # lateral, +right

    x_med = float(np.median(x_right))
    z_med = float(np.median(z))
    return {
        "x_right": x_med,
        "z_forward": z_med,
        "distance": float(math.hypot(x_med, z_med)),
    }


class GroundStation(Node):
    def __init__(self, args, model):
        super().__init__("gs_perception_depth")
        self.args = args
        self.model = model
        self.display = not args.no_display

        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        info_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(CompressedImage, "camera/color/compressed", self.on_color, sensor_qos)
        self.create_subscription(CompressedImage, "camera/depth/compressed", self.on_depth, sensor_qos)
        self.create_subscription(CameraInfo, "camera/color/camera_info", self.on_info, info_qos)

        # Drone position published directly by the drone on uwb_tag
        # (geometry_msgs/PoseStamped: pose.position.x=North, pose.position.y=East)
        self.uwb_n = None
        self.uwb_e = None
        self.create_subscription(PoseStamped, "uwb_tag", self.on_uwb, 10)

        # Pad coordinate is published as geometry_msgs/PoseStamped
        # (pose.position.x=North, pose.position.y=East), same convention as uwb_tag.
        self.pad_pub = self.create_publisher(PoseStamped, args.pad_topic, 10)

        self.K = None
        self.depth_m = None
        self._depth_rx_time = 0.0
        self._last_save_time = 0.0

        # 2D top-down map (built lazily once camera intrinsics arrive)
        self.mapper = None
        self._last_map_save = 0.0
        os.makedirs(args.map_dir, exist_ok=True)

        os.makedirs(args.save_dir, exist_ok=True)

        self.frame_idx = 0
        self.n_aruco = 0
        self.n_yolo = 0
        self.n_saved = 0
        self.n_pub = 0
        self.t_start = time.time()

        # Heartbeat: report whether messages are actually arriving
        self._rx_color = 0
        self._rx_depth = 0
        self._rx_info = 0
        self._hb_timer = self.create_timer(2.0, self._heartbeat)

        self.get_logger().info("Ground station (depth) ready — waiting for camera stream...")

    def _heartbeat(self):
        if self._rx_color > 0:
            self.get_logger().info(f"stream OK — {self._rx_color} color frames received")
            self._hb_timer.cancel()
            return
        self.get_logger().warn(
            f"NO color frames received yet (depth={self._rx_depth}, camera_info={self._rx_info}). "
            "Verify in THIS terminal: 'ros2 topic hz /camera/color/compressed' — if that shows "
            "traffic here, fine; if not, ROS_DOMAIN_ID is not exported in this shell.")

    # ── Subscribers ──────────────────────────────────────────────

    def on_info(self, msg):
        self._rx_info += 1
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            self.get_logger().info(f"Camera intrinsics received: fx={self.K[0,0]:.1f} fy={self.K[1,1]:.1f}")
            self.mapper = TopDownMapper(
                self.K, cam_height=self.args.cam_height,
                obs_h_min=self.args.obs_h_min, obs_h_max=self.args.obs_h_max,
                z_min=self.args.z_min, z_max=self.args.z_max,
                grid_res=self.args.map_grid_res)
            self.get_logger().info("2D top-down mapper ready (obstacles + landing pads).")

    def on_uwb(self, msg):
        first = self.uwb_n is None
        self.uwb_n = msg.pose.position.x   # North
        self.uwb_e = msg.pose.position.y   # East
        if first:
            self.get_logger().info(f"uwb_tag position received: N={self.uwb_n:.2f} E={self.uwb_e:.2f}")

    def _uwb_label(self):
        if self.uwb_n is None:
            return ""
        return f"  drone=(N{self.uwb_n:+.2f}, E{self.uwb_e:+.2f})"

    def on_depth(self, msg):
        # Depth is used for metric offsets only — not displayed.
        self._rx_depth += 1
        depth_mm = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_UNCHANGED)
        if depth_mm is None:
            return
        self.depth_m = depth_mm.astype(np.float32) * 0.001
        self._depth_rx_time = time.time()

    def _depth_fresh(self):
        return (self.depth_m is not None
                and time.time() - self._depth_rx_time < self.args.depth_max_age)

    # ── Landing-pad localisation ─────────────────────────────────

    # uwb_tag has no heading, so yaw is fixed at 0 (drone assumed facing North).
    # Replace this with a live yaw if an attitude source is added later.
    YAW_NORTH = 0.0

    @staticmethod
    def _local_to_ned_global(x_right, z_forward, north, east, yaw_rad):
        """detection/GlobalMapper.py _local_to_ned_global, for a single point.

        Local camera offset (X=right, Z=forward) + drone NED pose → global
        (north, east). yaw is radians, clockwise from North.
        """
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        north_g = north + z_forward * c - x_right * s
        east_g = east + z_forward * s + x_right * c
        return north_g, east_g

    def _pad_world_position(self, bbox):
        """Accurate depth-based world (N, E) + range of a YOLO landing-pad bbox.

        Back-projects the bbox via the depth map (detection/top_down.py method,
        robust median) to a camera-frame offset, then maps it to the global NED
        frame with the drone's uwb_tag position (yaw assumed North).
        Returns (north, east, distance) — distance is the pad's range from the
        drone — or None if the drone position / depth are unavailable.
        """
        if self.uwb_n is None or self.K is None or not self._depth_fresh():
            return None

        off = landpad_camera_offset(bbox, self.depth_m, self.K,
                                    self.args.z_min, self.args.z_max)
        if off is None:
            return None

        north, east = self._local_to_ned_global(
            off["x_right"], off["z_forward"], self.uwb_n, self.uwb_e, self.YAW_NORTH)
        return north, east, off["distance"]

    def _publish_pad(self, north, east):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.args.world_frame
        msg.pose.position.x = float(north)   # North
        msg.pose.position.y = float(east)    # East
        self.pad_pub.publish(msg)
        self.n_pub += 1

    # ── 2D top-down map ──────────────────────────────────────────

    def _update_map(self, pad_pos, pad_label):
        """Fold the current frame's obstacles + pad into the top-down map."""
        if self.mapper is None or self.uwb_n is None or not self._depth_fresh():
            return
        self.mapper.add_obstacles(self.depth_m, self.uwb_n, self.uwb_e, self.YAW_NORTH)
        self.mapper.set_drone(self.uwb_n, self.uwb_e)
        if pad_pos is not None:
            self.mapper.add_pad(pad_pos[0], pad_pos[1], pad_label)

    def save_map(self, final=False):
        """Render the top-down map PNG (and raw cells on final save)."""
        if self.mapper is None or self.mapper.n_cells == 0:
            return
        name = "map_final.png" if final else "map_latest.png"
        path = os.path.join(self.args.map_dir, name)
        self.mapper.render(path)
        if final:
            self.mapper.save_points(os.path.join(self.args.map_dir, "map_points.npy"))
        print(f"  [MAP]   {path}  cells={self.mapper.n_cells}  pads={self.mapper.n_pads}")

    def on_color(self, msg):
        self._rx_color += 1
        color = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if color is None:
            self.get_logger().warn(
                f"Failed to decode color message (format='{msg.format}', {len(msg.data)} bytes) — "
                "is the publisher sending jpeg CompressedImage?", throttle_duration_sec=5.0)
            return
        self.frame_idx += 1

        if self.frame_idx == 1:
            self.get_logger().info(f"first color frame decoded: {color.shape[1]}x{color.shape[0]}")
            if float(color.mean()) < 2.0:
                self.get_logger().warn(
                    "Color frames arrive BLACK — transport is fine, the problem is robot-side. "
                    "Check camera_pub.py startup log: USB link type and 'color brightness after warm-up'.")

        # ── Stage 1: ArUco on every frame ────────────────────────
        annotated, raw_markers = detect_and_annotate(color)

        depth_ok = self._depth_fresh() and self.K is not None
        for m in raw_markers:
            self.n_aruco += 1
            status = "VALID" if m["valid"] else "INVALID"
            offset_label = ""
            if depth_ok:
                off = estimate_marker_ned_offset(m["corners"], self.depth_m, self.K,
                                                 cam_height=self.args.cam_height)
                if off:
                    offset_label = (f"  fwd={off['north_offset']:.2f}m"
                                    f"  right={off['east_offset']:.2f}m"
                                    f"  dist={off['distance']:.2f}m")
            print(f"  [ARUCO] frame={self.frame_idx:05d}  ID:{m['id']:>4}  {status}"
                  f"  center={m['center_px']}{offset_label}{self._uwb_label()}")

        # ── Stage 2: YOLO on every frame ─────────────────────────
        detections = []
        if self.model is not None:
            detections = run_landpad_inference(self.model, color, self.args.conf)
            draw_landpads(annotated, detections)
            for d in detections:
                self.n_yolo += 1
                print(f"  [YOLO]  frame={self.frame_idx:05d}  {d['class_name']}"
                      f"  conf={d['confidence']:.2f}  bbox={[round(v) for v in d['bbox']]}")

        # ── Stage 3: localise + publish the best landing pad ─────
        pad_pos = None
        if detections:
            best = max(detections, key=lambda d: d["confidence"])
            pad_pos = self._pad_world_position(best["bbox"])
            if pad_pos is not None:
                self._publish_pad(pad_pos[0], pad_pos[1])
                print(f"  [PAD]   frame={self.frame_idx:05d}  {best['class_name']}"
                      f"  dist={pad_pos[2]:.2f}m"
                      f"  world=(N{pad_pos[0]:+.2f}, E{pad_pos[1]:+.2f}){self._uwb_label()}")

        # ── Stage 3b: fold obstacles + pad into the 2D top-down map ──
        self._update_map(pad_pos, best["class_name"] if detections else "")
        if (self.args.map_interval > 0
                and time.time() - self._last_map_save >= self.args.map_interval):
            self._last_map_save = time.time()
            self.save_map(final=False)

        # ── Stage 4: screenshot whenever YOLO sees a landing pad ──
        if detections and time.time() - self._last_save_time >= self.args.save_cooldown:
            self._last_save_time = time.time()
            self.n_saved += 1
            ts = datetime.now().strftime("%H%M%S_%f")[:10]
            pos_tag = (f"_N{pad_pos[0]:+.1f}_E{pad_pos[1]:+.1f}"
                       if pad_pos is not None else "")
            fname = f"landpad_{best['class_name']}_{ts}{pos_tag}.jpg"
            cv2.imwrite(os.path.join(self.args.save_dir, fname), annotated)
            print(f"  [SAVE]  {fname}{self._uwb_label()}")

        # ── HUD ──────────────────────────────────────────────────
        elapsed = time.time() - self.t_start
        fps_actual = self.frame_idx / max(elapsed, 1e-6)
        depth_label = "depth:ok" if depth_ok else "depth:--"
        uwb_label = (f"uwb:({self.uwb_n:+.1f},{self.uwb_e:+.1f})"
                     if self.uwb_n is not None else "uwb:--")
        pad_label = (f"pad:(N{pad_pos[0]:+.1f},E{pad_pos[1]:+.1f},{pad_pos[2]:.1f}m)"
                     if pad_pos is not None else "pad:--")
        cv2.putText(annotated,
                    f"frame {self.frame_idx}  aruco:{len(raw_markers)}  yolo:{len(detections)}  "
                    f"saved:{self.n_saved}  {depth_label}  {uwb_label}  {pad_label}  {fps_actual:.1f}fps",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # ── Display ──────────────────────────────────────────────
        if self.display:
            try:
                cv2.imshow("GS perception (depth) — press q to quit", annotated)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error as e:
                self.display = False
                self.get_logger().error(
                    f"cv2.imshow failed — OpenCV has no GUI backend (opencv-python-headless "
                    f"installed?). Continuing headless; detections and saves still work. ({e})")
                return
            if key in (ord("q"), 27):
                print("[INFO] User quit.")
                raise SystemExit
            elif key == ord("s"):
                save_path = f"saved_frame_{self.frame_idx:05d}.jpg"
                cv2.imwrite(save_path, annotated)
                print(f"[INFO] Saved → {save_path}")
            elif key == ord("m"):
                self.save_map(final=False)
        elif self.frame_idx % 100 == 0:
            print(f"  [progress] {self.frame_idx} frames  {fps_actual:.1f} fps")


def main():
    args = parse_args()

    model = load_yolo_safe(args.model, args.conf)

    rclpy.init()
    node = GroundStation(args, model)
    print(f"[INFO] YOLO   : {'enabled' if model else 'disabled'}  conf={args.conf}")
    print(f"[INFO] Saves  : {args.save_dir}  (cooldown {args.save_cooldown}s)")
    print(f"[INFO] Pad pub: {args.pad_topic}  (world frame {args.world_frame})")
    print(f"[INFO] 2D map : {args.map_dir}  (interval {args.map_interval}s)")
    print(f"[INFO] Press q/ESC to quit, m to save the map now\n")

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        try:
            node.save_map(final=True)
        except Exception as e:
            print(f"[WARN] Final map save failed: {e}")
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
