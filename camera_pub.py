"""
camera_pub.py — robot-side RealSense camera publisher (runs on the OrangePi).

Publishes the RealSense color + aligned depth streams over ROS 2 so the
ground station (gs_perception.py) can run ArUco/YOLO detection off-board.
Replaces cloud_pub.py / combined.py on the drone — only one process can own
the RealSense at a time.

Topics
------
    camera/color/compressed    sensor_msgs/CompressedImage  (jpeg)      30 Hz
    camera/depth/compressed    sensor_msgs/CompressedImage  (16UC1 png) 10 Hz
    camera/color/camera_info   sensor_msgs/CameraInfo                    1 Hz

Depth is encoded as lossless PNG of uint16 millimetres. Headless: no cv2 GUI.

Usage
-----
    python3 camera_pub.py
    python3 camera_pub.py --fps 30 --jpeg-quality 85 --depth-every 3
"""

import argparse
import time

import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage


def parse_args():
    ap = argparse.ArgumentParser(description="RealSense color+depth ROS2 publisher")
    ap.add_argument("--width", type=int, default=640, help="Stream width (default: 640)")
    ap.add_argument("--height", type=int, default=480, help="Stream height (default: 480)")
    ap.add_argument("--fps", type=int, default=30, help="Camera FPS / color publish rate (default: 30)")
    ap.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality for color (default: 85)")
    ap.add_argument("--png-level", type=int, default=1, help="PNG compression level for depth, 0-9 (default: 1)")
    ap.add_argument("--depth-every", type=int, default=3, help="Publish depth every N ticks (default: 3 -> 10 Hz)")
    ap.add_argument("--frame-id", default="camera_link", help="Frame id for headers (default: camera_link)")
    args, _ = ap.parse_known_args()
    return args





class CameraPublisher(Node):

    def __init__(self, args):
        super().__init__("camera_publisher")
        self.args = args

        # USB 2.x cannot carry color+depth at 640x480@30 — color frames arrive
        # black while depth keeps working. Clamp to 15 fps before starting.
        try:
            devices = rs.context().query_devices()
            usb_type = devices[0].get_info(rs.camera_info.usb_type_descriptor) if len(devices) else "?"
        except Exception:
            usb_type = "?"
        self.get_logger().info(f"RealSense USB link: {usb_type}")
        if usb_type.startswith("2") and args.fps > 15:
            self.get_logger().warn(
                f"USB {usb_type} link — clamping fps {args.fps} -> 15 "
                "(USB2 bandwidth makes color frames black at 30 fps)")
            args.fps = 15

        # RealSense init — depth stream first, align after start, warm-up drain
        # (same sequence as detection/realsense_manager.py)
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
        cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)

        self.profile = self.pipeline.start(cfg)
        self.align = rs.align(rs.stream.color)

        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        self._scale_is_mm = abs(self.depth_scale - 0.001) < 1e-9

        # Make sure auto-exposure is on, then give it ~1 s of frames to settle
        # (5 warm-up frames is not enough indoors — frames come out black)
        for sensor in self.profile.get_device().query_sensors():
            if sensor.supports(rs.option.enable_auto_exposure):
                sensor.set_option(rs.option.enable_auto_exposure, 1)
        for _ in range(args.fps):
            self.pipeline.wait_for_frames()

        # Self-check: report color brightness so a black stream is obvious at startup
        probe = self.pipeline.wait_for_frames().get_color_frame()
        if probe:
            mean = float(np.asanyarray(probe.get_data()).mean())
            self.get_logger().info(f"color brightness after warm-up: mean={mean:.1f}")
            if mean < 2.0:
                self.get_logger().warn(
                    "color frames are BLACK — likely USB bandwidth (try --fps 15 or a better "
                    "cable/port) or a covered lens; depth alone working is the USB2 signature")

        self.camera_info = self._build_camera_info()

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

        self.color_pub = self.create_publisher(CompressedImage, "camera/color/compressed", sensor_qos)
        self.depth_pub = self.create_publisher(CompressedImage, "camera/depth/compressed", sensor_qos)
        self.info_pub = self.create_publisher(CameraInfo, "camera/color/camera_info", info_qos)

        self._tick_count = 0
        self.timer = self.create_timer(1.0 / args.fps, self.tick)
        self.info_timer = self.create_timer(1.0, self.publish_info)

        self.get_logger().info(
            f"RealSense camera publisher started: {args.width}x{args.height}@{args.fps}fps, "
            f"depth_scale={self.depth_scale}, depth every {args.depth_every} ticks"
        )

    def _build_camera_info(self):
        intr = (self.profile
                    .get_stream(rs.stream.color)
                    .as_video_stream_profile()
                    .get_intrinsics())
        info = CameraInfo()
        info.header.frame_id = self.args.frame_id
        info.width = intr.width
        info.height = intr.height
        info.distortion_model = "plumb_bob"
        info.d = [float(c) for c in intr.coeffs]
        info.k = [intr.fx, 0.0, intr.ppx,
                  0.0, intr.fy, intr.ppy,
                  0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0,
                  0.0, 1.0, 0.0,
                  0.0, 0.0, 1.0]
        info.p = [intr.fx, 0.0, intr.ppx, 0.0,
                  0.0, intr.fy, intr.ppy, 0.0,
                  0.0, 0.0, 1.0, 0.0]
        return info

    def publish_info(self):
        self.camera_info.header.stamp = self.get_clock().now().to_msg()
        self.info_pub.publish(self.camera_info)

    def tick(self):
        frameset = self.pipeline.wait_for_frames()
        aligned = self.align.process(frameset)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return

        self._tick_count += 1
        stamp = self.get_clock().now().to_msg()

        # Color: JPEG every tick
        color = np.asanyarray(color_frame.get_data())
        t0 = time.monotonic()
        ok, buf = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, self.args.jpeg_quality])
        jpeg_ms = (time.monotonic() - t0) * 1000.0
        if ok:
            msg = CompressedImage()
            msg.header.stamp = stamp
            msg.header.frame_id = self.args.frame_id
            msg.format = "jpeg"
            msg.data = buf.tobytes()
            self.color_pub.publish(msg)

        # Depth: lossless PNG of uint16 millimetres, every Nth tick
        png_ms = None
        if self._tick_count % self.args.depth_every == 0:
            raw = np.asanyarray(depth_frame.get_data())
            if self._scale_is_mm:
                depth_mm = raw
            else:
                depth_mm = (raw.astype(np.float32) * self.depth_scale * 1000.0).astype(np.uint16)
            t0 = time.monotonic()
            ok, buf = cv2.imencode(".png", depth_mm, [cv2.IMWRITE_PNG_COMPRESSION, self.args.png_level])
            png_ms = (time.monotonic() - t0) * 1000.0
            if ok:
                msg = CompressedImage()
                msg.header.stamp = stamp
                msg.header.frame_id = self.args.frame_id
                msg.format = "16UC1; png"
                msg.data = buf.tobytes()
                self.depth_pub.publish(msg)

        # Encode-cost visibility for the first few ticks
        if self._tick_count <= 10:
            png_label = f"  png={png_ms:.1f}ms" if png_ms is not None else ""
            self.get_logger().info(f"encode: jpeg={jpeg_ms:.1f}ms{png_label}")

    def destroy_node(self):
        self.pipeline.stop()
        self.get_logger().info("Pipeline stopped.")
        super().destroy_node()


def main():
    args = parse_args()
    rclpy.init()
    node = CameraPublisher(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
