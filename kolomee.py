#!/usr/bin/env python3
import asyncio
import math
import threading
import numpy as np
from collections import namedtuple
from scipy.spatial.transform import Rotation as R

from mavsdk import System
from mavsdk.offboard import VelocityNedYaw, VelocityBodyYawspeed, OffboardError, PositionNedYaw

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import TransformStamped
#from depth_image_publisher import CameraPublisher


import tf2_ros
import sys

from uwbsub import VisualOdometryTF


# ==============================================================================
# Constants
# ==============================================================================
TAKEOFF_HEIGHT = 2

KP_XY = 1.0
KP_Z = 0.1

MAX_VEL_XY = 0.3
MAX_VEL_Z = 0.3

MAX_HOVER_XY = 0.15
MAX_HOVER_Z = 0.10

WAYPOINT_THRESHOLD = 0.20
N_THRESHOLD = 0.1
E_THRESHOLD = 0.1
D_THRESHOLD = 0.1
KP_SCALE = 0.2

KP_rot = 0.8
KI_rot = 0.0
KD_rot = 0.0
MAX_YAW_RATE_rot = 15.0
SETTLED_THRESHOLD_rot = 0.8
SETTLED_DURATION_rot = 0.5
DT_rot = 0.1

HOVER_DEADBAND = 0.03

# ==============================================================================
# Map / Odom transform setup
# ==============================================================================
theta = 0  # positive = map rotated CCW relative to odom
D = np.asarray([1.5, 1], dtype=float)

cx, sx = np.cos(theta), np.sin(theta)

odom_to_map = np.array([
    [ cx,  sx, 0, D[0]],
    [-sx,  cx, 0, D[1]],
    [  0,   0, 1, 0   ],
    [  0,   0, 0, 1   ],
])

map_to_odom = np.array([
    [ cx, -sx, 0, -(D[0]*cx - D[1]*sx)],
    [ sx,  cx, 0, -(D[0]*sx + D[1]*cx)],
    [  0,   0, 1, 0                    ],
    [  0,   0, 0, 1                    ],
])

print(odom_to_map, '\n', map_to_odom)



def transform_point(T: np.ndarray, point) -> np.ndarray:
    """Apply a 4×4 homogeneous transform T to a 3-D point."""
    p = np.asarray(point, dtype=float)
    if p.shape != (3,):
        raise ValueError(f"point must be length-3, got {p.shape}.")
    p_h = np.append(p, 1.0)
    result = (T @ p_h)[:3]
    result[np.abs(result) < 0.001] = 0
    return result




# ==============================================================================
# Global node handle (set by start_ros2_thread)
# ==============================================================================

def start_ros2_thread() -> VisualOdometryTF:
    """
    Initialise ROS2, create the combined DroneRosNode, and spin it in a
    daemon background thread so it never blocks the asyncio event loop.
    """
    if not rclpy.ok():
        rclpy.init(args=None)

    drone_ros_node = VisualOdometryTF()
    #camera_node = CameraPublisher()

    ros_thread = threading.Thread(
        target=rclpy.spin, args=(drone_ros_node,), daemon=True
    )
 #   ros_thread2 = threading.Thread(
 #       target=rclpy.spin, args=(camera_node,), daemon=True
 #   )
    ros_thread.start()
    print("ROS2 node started (UWB subscriber + TF broadcaster).")
    return drone_ros_node#, camera_node

def get_current_height(droneobject : VisualOdometryTF):
    return droneobject.D
    
def get_current_yaw_deg(droneobject : VisualOdometryTF):
    return droneobject.yaw_deg

# ==============================================================================
# MAVSDK async telemetry tasks
# ==============================================================================
current_yaw = 0.0
current_d = 0.0
takeoff_yaw = math.pi / 2
battery_remain = 0.0





async def battery_task(drone):
    global battery_remain
    async for battery in drone.telemetry.battery():
        battery_remain = battery.remaining_percent


# ==============================================================================
# Main flight logic
# ==============================================================================
async def run():
    global takeoff_yaw

    # ── Start ROS2 node (UWB + TF) ────────────────────────────────────────────
    droneOBJECT = start_ros2_thread()
    
    await asyncio.sleep(1.0)

    n, e, state = droneOBJECT.return_position()
    while not state:
        print("Waiting for UWB data...")
        await asyncio.sleep(0.5)
        n, e, state = droneOBJECT.return_position()
    print(f"Initial UWB position -> x: {n:.2f}, y: {e:.2f}, ready: {state}")

    # ── Connect to drone ──────────────────────────────────────────────────────
    drone = System()
    print("Connecting...")
    await drone.connect(system_address="serial:///dev/ttyS6:921600")

    print("Waiting for yaw / height estimate...")
    asyncio.create_task(battery_task(drone))

    async for health in drone.telemetry.health():
        if health.is_local_position_ok:
            print("Local position estimate OK")
            break

    # ── Helpers ───────────────────────────────────────────────────────────────
    async def send_velocity(vn, ve, vd, yaw):
        await drone.offboard.set_velocity_ned(VelocityNedYaw(vn, ve, vd, yaw))

    async def fly_to_position_velocity(
        target_n, target_e, target_d,
        yaw_deg=0, ignore_height=True,
        n_threshold=N_THRESHOLD, e_threshold=E_THRESHOLD, d_threshold=D_THRESHOLD,
        scale=KP_SCALE, test=False,
        droneObject: VisualOdometryTF=None
    ):
        print(f"Target N={target_n:.2f} E={target_e:.2f} D={target_d:.2f}")
        counter = 0
        while True:
            current_n, current_e, uwb_state = droneObject.return_position()
            current_d_val = get_current_height(droneObject)

            if not uwb_state:
                print("UWB data not ready, cannot navigate.")
                if not test:
                    await send_velocity(0.0, 0.0, 0.0, yaw_deg)
                await asyncio.sleep(0.5)
                continue


            err_n = target_n - current_n
            err_e = target_e - current_e
            err_d = target_d - current_d_val
            dist = math.sqrt(err_n**2 + err_e**2 + err_d**2)

            vn = ve = vd = 0.0

            if ignore_height:
                if abs(err_n) < n_threshold and abs(err_e) < e_threshold:
                    await send_velocity(0.0, 0.0, 0.0, yaw_deg)
                    print("Waypoint reached")
                    return
            else:
                if abs(err_n) < n_threshold and abs(err_e) < e_threshold and abs(err_d) < d_threshold:
                    await send_velocity(0.0, 0.0, 0.0, yaw_deg)
                    print("Waypoint reached")
                    return

            if abs(err_n) >= n_threshold:
                vn = KP_XY * err_n
            if abs(err_e) >= e_threshold:
                ve = KP_XY * err_e
            if abs(err_d) >= d_threshold:
                vd = KP_Z * err_d

            horizontal_speed = math.sqrt(vn**2 + ve**2)
            if horizontal_speed > MAX_VEL_XY:
                s = MAX_VEL_XY / horizontal_speed
                vn *= s
                ve *= s

            if abs(vd) >= MAX_VEL_Z:
                vd = math.copysign(MAX_VEL_Z, vd)

            if ignore_height:
                vd = 0.0

            if counter % 10 == 0:
                print(
                    f"N={current_n:.2f}/err={err_n:.2f}/vn={vn:.2f}  "
                    f"E={current_e:.2f}/err={err_e:.2f}/ve={ve:.2f}  "
                    f"D={current_d_val:.2f}/err={err_d:.2f}/vd={vd:.2f}  dist={dist:.2f}"
                )
            counter += 1
            if not test:
                await send_velocity(vn, ve, vd, yaw_deg)
            await asyncio.sleep(0.1)

    async def rotate_to_yaw(target_yaw: float, droneObject: VisualOdometryTF):
        integral = 0.0
        prev_error = None
        settled_time = 0.0

        def _angle_diff(a, b):
            return (a - b + 180.0) % 360.0 - 180.0

        def _clamp(value, limit):
            return max(-limit, min(limit, value))

        try:
            counter = 0
            while True:
                counter += 1
                cur_yaw = get_current_yaw_deg(droneObject)
                error = _angle_diff(target_yaw, cur_yaw)

                integral += error * DT_rot
                integral = _clamp(integral, MAX_YAW_RATE_rot / KI_rot if KI_rot > 0 else 0)

                derivative = 0.0 if prev_error is None else (error - prev_error) / DT_rot
                prev_error = error

                yaw_rate = _clamp(
                    KP_rot * error + KI_rot * integral + KD_rot * derivative,
                    MAX_YAW_RATE_rot,
                )
                await drone.offboard.set_velocity_body(
                    VelocityBodyYawspeed(0.0, 0.0, 0.0, yaw_rate)
                )

                if counter % 10 == 0:
                    print(f"Rotation error: {error:.2f}°")

                if abs(error) < SETTLED_THRESHOLD_rot:
                    settled_time += DT_rot
                    if settled_time >= SETTLED_DURATION_rot:
                        print(f"[rotate_to_yaw] Settled at {cur_yaw:.1f}° (target={target_yaw:.1f}°)")
                        break
                else:
                    settled_time = 0.0

                await asyncio.sleep(DT_rot)

        except OffboardError as e:
            print(f"[rotate_to_yaw] Offboard error: {e}")
            raise
        finally:
            await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))


    # ── Pre-flight checks ─────────────────────────────────────────────────────
    try:
        home_n, home_e, state = droneOBJECT.return_position()
        while not state:
            print("Waiting for UWB data...")
            await asyncio.sleep(0.5)
            home_n, home_e, state = droneOBJECT.return_position()

        current_d_val = get_current_height(droneOBJECT)
        takeoff_yaw = get_current_yaw_deg(droneobject=droneOBJECT)
        print(f"Takeoff yaw locked at {takeoff_yaw:.1f}°")

        await drone.action.set_takeoff_altitude(TAKEOFF_HEIGHT)
        await asyncio.sleep(1.0)

        loop = asyncio.get_running_loop()
        print(f"Position -> N: {home_n} E: {home_e}")
        print(f"Remaining Battery Level -> {battery_remain}")
        user_input = await loop.run_in_executor(None, input, "Do you want to proceed? (y/n): ")
        choice = user_input.strip().lower()

        if choice in ['y', 'yes']:
            print("Proceeding...")
        elif choice in ['n', 'no']:
            print("Quitting program.")
            sys.exit(0)
        else:
            print("Invalid input. Please enter 'y' or 'n'.")

        # ── Takeoff ───────────────────────────────────────────────────────────
        print("Arming...")
        await drone.action.arm()
        await drone.action.takeoff()
        await asyncio.sleep(10)
        print("Takeoff")
        print(f"HOME position N={home_n:.2f} E={home_e:.2f}")

        print("Sending initial velocity setpoints...")
        for _ in range(20):
            await send_velocity(0.0, 0.0, 0.0, takeoff_yaw)
            await asyncio.sleep(0.1)

        print("Starting Offboard...")
        await drone.offboard.start()

        # ── Waypoints ─────────────────────────────────────────────────────────
        waypoint_list_S = [ #outdated, relative to map
            {"initial_yaw": 0,   "target_n": 1.5, "target_e": 1.375, "target_d": 3},
            {"initial_yaw": 0,   "target_n": 8.5, "target_e": 1.375, "target_d": 3},
            {"initial_yaw": 0,  "target_n": 8.5, "target_e": 2.75,  "target_d": 3},
            {"initial_yaw": 0,   "target_n": 1.5, "target_e": 2.75,  "target_d": 3},
            {"initial_yaw": 0,  "target_n": 1.5, "target_e": 4.125, "target_d": 3},
            {"initial_yaw": 0,   "target_n": 8.5, "target_e": 4.125, "target_d": 3},
        ]
        waypoint_list_phi = [ 
            {"initial_yaw": 0,   "target_n": 0, "target_e": 0, "target_d": 2.0,"vn":0.1,"ve":0.1},
            {"initial_yaw": 0,   "target_n": 8, "target_e": 0, "target_d": 2.0,"vn":0.3,"ve":0.0},
            {"initial_yaw": 0,   "target_n": 8, "target_e": 1.375, "target_d": 2.0,"vn":0.0,"ve":0.1},
            {"initial_yaw": 0,  "target_n": 0, "target_e": 1.375,  "target_d": 2.0,"vn":-0.3,"ve":0.0},
            {"initial_yaw": 0,   "target_n": 0, "target_e": -1.375,  "target_d": 2.0,"vn":0.0,"ve":-0.3},
            {"initial_yaw": 0,  "target_n": 8, "target_e": -1.375, "target_d": 2.0,"vn":0.3,"ve":0.0},
        ]

        for waypoint in waypoint_list_phi:
            print(f'Waypoint: n={waypoint["target_n"]} e={waypoint["target_e"]} d={waypoint["target_d"]}')
            print(f'Rotating to yaw {waypoint["initial_yaw"]}°')
           # await rotate_to_yaw(waypoint["initial_yaw"], droneOBJECT)
            cur_n, cur_e, _ = droneOBJECT.return_position()
            asyncio.sleep(3)
            print(f"CURRENT position N={cur_n:.2f} E={cur_e:.2f} D={get_current_height(droneOBJECT):.2f}")
            await drone.offboard.set_position_velocity_ned(
                PositionNedYaw(waypoint["target_n"],waypoint["target_e"],-waypoint["target_d"],waypoint["initial_yaw"])
                VelocityNedYaw(waypoint["vn"],waypoint["ve"],0,0)
            )
            await asyncio.sleep(2)

        # ── Land ──────────────────────────────────────────────────────────────
        print("Stopping Offboard...")
        try:
            await drone.offboard.stop()
        except Exception as e:
            print(f"Offboard stop error: {e}")

        print("Landing...")
        await drone.action.land()

        async for in_air in drone.telemetry.in_air():
            if not in_air:
                break
            await asyncio.sleep(0.5)

        print("Landed")
        try:
            await drone.action.disarm()
        except Exception:
            pass
        print("Mission complete")

    except Exception as e:
        print(f"Exception: {e}")

        try:
            await send_velocity(0.0, 0.0, 0.0, takeoff_yaw),
        except Exception:
            pass
        try:
            await drone.offboard.stop(),
        except Exception:
            pass
        try:
            await drone.action.land(),
        except Exception:
            pass

    finally:
        try:
            if droneOBJECT is not None:
                droneOBJECT.destroy_node()
        except Exception as e:
            print(f"ROS2 shutdown error: {e}")
        # try:
        #     if cameranode is not None:
        #         cameranode.destroy_node()
        # except Exception as e:
        #     print(f"ROS2 shutdown error: {e}")
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    asyncio.run(run())