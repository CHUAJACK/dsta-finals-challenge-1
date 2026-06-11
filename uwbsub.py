#!/usr/bin/env python3
"""
visual_odometry_tf.py

Subscribes to:
  - /fmu/in/vehicle_visual_odometry  → yaw, pitch, D (Down), and quaternion
  - uwb_tag (geometry_msgs/PoseStamped) → North and East position

Broadcasts the TF transform from camera_link to base_link whenever a UWB
message is received (position source of truth for N/E).

Easy-access state attributes (updated on every message):
    self.N        [m]   North position  ← from UWB
    self.E        [m]   East position   ← from UWB
    self.D        [m]   Down position   ← from vehicle odometry
    self.yaw_deg  [deg] Yaw in degrees (NED convention, CW-positive)  ← from vehicle odometry
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation as R

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

import tf2_ros
from geometry_msgs.msg import TransformStamped, PoseStamped

from px4_msgs.msg import VehicleOdometry


class VisualOdometryTF(Node):
    """
    Fuses PX4 VehicleOdometry (attitude + Down) with UWB (North + East)
    and broadcasts the TF transform: camera_link → base_link (ENU/FLU).

    Frame convention
    ----------------
    PX4 publishes position in NED and attitude as a Hamiltonian quaternion
    (w, x, y, z) representing the FRD body frame relative to the NED world.

    This node converts to REP-103 ENU / FLU before broadcasting:
      - Translation : x=East, y=North, z=Up  (NED_Y, NED_X, -NED_Z)
      - Rotation    : ned_to_enu * R_ned_body * frd_to_flu
    """

    def __init__(self):
        super().__init__("visual_odometry_tf")

        # ------------------------------------------------------------------
        # Fixed frame-conversion rotations
        # ------------------------------------------------------------------
        # World frame: NED → ENU
        self._ned_to_enu = R.from_matrix([
            [0,  1,  0],
            [1,  0,  0],
            [0,  0, -1],
        ])
        # Body frame: FRD → FLU
        self._frd_to_flu = R.from_matrix([
            [1,  0,  0],
            [0, -1,  0],
            [0,  0, -1],
        ])

        # ------------------------------------------------------------------
        # Easy-retrieval state
        # N, E  ← UWB tag
        # D     ← vehicle odometry
        # yaw   ← vehicle odometry
        # ------------------------------------------------------------------
        self.N: float = 0.0          # [m] North        (UWB)
        self.E: float = 0.0          # [m] East         (UWB)
        self.D: float = 0.0          # [m] Down         (odometry)
        self.yaw_deg: float = 0.0    # [deg] NED yaw, CW-positive from North

        # Raw NED quaternion (w, x, y, z) – Hamiltonian, body→world
        self._q_w: float = 1.0
        self._q_x: float = 0.0
        self._q_y: float = 0.0
        self._q_z: float = 0.0

        # Guard: only broadcast once both sources have reported at least once
        self._odom_ready: bool = False
        self.ready: bool = False      # True once first UWB message arrives

        # ------------------------------------------------------------------
        # TF broadcaster
        # ------------------------------------------------------------------
        self._tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # ------------------------------------------------------------------
        # QoS – matches PX4's BEST_EFFORT publisher
        # ------------------------------------------------------------------
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ------------------------------------------------------------------
        # Subscribers
        # ------------------------------------------------------------------
        self._sub_odom = self.create_subscription(
            VehicleOdometry,
            "/fmu/in/vehicle_visual_odometry",
            self._odom_callback,
            px4_qos,
        )

        self._sub_uwb = self.create_subscription(
            PoseStamped,
            "uwb_tag",
            self._uwb_callback,
            10,
        )

        self.get_logger().info(
            "VisualOdometryTF started – N/E from uwb_tag, D/yaw from vehicle_visual_odometry"
        )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------
    def get_current_position(self) -> tuple[float, float, float]:
        """Return (north, east, down)."""
        return (self.N, self.E, self.D)

    def get_current_yaw(self) -> float:
        """Return current yaw in degrees (NED, CW-positive from North)."""
        return self.yaw_deg

    def return_position(self) -> tuple[float, float, bool]:
        """Return (north, east, ready) – ready is True once UWB has reported."""
        return (self.N, self.E, self.ready)

    # ------------------------------------------------------------------
    # Vehicle odometry callback – updates D, yaw, and quaternion only
    # ------------------------------------------------------------------
    def _odom_callback(self, msg: VehicleOdometry) -> None:
        """Read attitude and Down from PX4 odometry. Does NOT trigger TF broadcast."""

        # -- Validate position; only D is used here -----------------------
        pos = msg.position                      # float32[3]: [N, E, D]
        if any(math.isnan(v) for v in pos):
            self.get_logger().warn(
                "Received NaN position in odom – skipping",
                throttle_duration_sec=1.0,
            )
            return

        # Only take Down from odometry; N and E come from UWB
        self.D = float(pos[2])

        # -- Validate quaternion ------------------------------------------
        q = msg.q                               # float32[4]: [w, x, y, z]
        if math.isnan(q[0]):
            self.get_logger().warn(
                "Received NaN quaternion – skipping",
                throttle_duration_sec=1.0,
            )
            return

        self._q_w, self._q_x, self._q_y, self._q_z = (
            float(q[0]), float(q[1]), float(q[2]), float(q[3])
        )

        # -- Derive yaw ---------------------------------------------------
        self.yaw_deg = math.degrees(
            self._quat_to_yaw_ned(self._q_w, self._q_x, self._q_y, self._q_z)
        )

        self._odom_ready = True

    # ------------------------------------------------------------------
    # UWB callback – updates N/E and triggers TF broadcast
    # ------------------------------------------------------------------
    def _uwb_callback(self, msg: PoseStamped) -> None:
        """
        Read North and East from the UWB tag PoseStamped message.
        Assumes msg.pose.position.x = North, msg.pose.position.y = East.
        Triggers the TF broadcast so the transform rate tracks the UWB rate.
        """
        self.N = float(msg.pose.position.x)   # North
        self.E = float(msg.pose.position.y)   # East
        self.ready = True

        if not self._odom_ready:
            self.get_logger().warn(
                "UWB received but odometry not yet ready – skipping TF broadcast",
                throttle_duration_sec=2.0,
            )
            return

        self._broadcast_tf(msg.header.stamp)

    # ------------------------------------------------------------------
    # TF broadcast
    # ------------------------------------------------------------------
    def _broadcast_tf(self, stamp) -> None:
        t = TransformStamped()

        t.header.stamp    = stamp
        t.header.frame_id = "camera_link"   # parent – ENU world origin
        t.child_frame_id  = "base_link"     # vehicle body – FLU

        # -- Translation: NED → ENU ----------------------------------------
        t.transform.translation.x =  self.E    # East  → ENU X
        t.transform.translation.y =  self.N    # North → ENU Y
        t.transform.translation.z = -self.D    # Down  → ENU Z (sign flip)

        # -- Rotation: NED/FRD → ENU/FLU -----------------------------------
        # PX4 quaternion is Hamiltonian (w, x, y, z); scipy expects (x, y, z, w)
        rot_ned = R.from_quat([self._q_x, self._q_y, self._q_z, self._q_w])

        # R_enu = ned_to_enu * R_ned * frd_to_flu
        rot_enu = self._ned_to_enu * rot_ned * self._frd_to_flu
        q_enu = rot_enu.as_quat()   # scipy returns (x, y, z, w)

        t.transform.rotation.x = float(q_enu[0])
        t.transform.rotation.y = float(q_enu[1])
        t.transform.rotation.z = float(q_enu[2])
        t.transform.rotation.w = float(q_enu[3])

        self._tf_broadcaster.sendTransform(t)

    # ------------------------------------------------------------------
    # Math helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _quat_to_yaw_ned(w: float, x: float, y: float, z: float) -> float:
        """
        Extract yaw from a Hamiltonian quaternion (body→NED world).
        Returns yaw in radians, CW-positive from North.
        """
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)


def main(args=None):
    rclpy.init(args=args)
    node = VisualOdometryTF()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()