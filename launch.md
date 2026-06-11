cd ~/Desktop/calibruh_challenge1 && colcon build --packages-select uwb_msgs && source install/setup.bash

# Drone
python3 camera_pub.py
./start_uwb.sh                    # publishes drone position on uwb_tag (geometry_msgs/PoseStamped)
python3 kolomee.py

# Ground station / VM
python3 gs_perception_depth.py

# Notes
# - gs_perception_depth.py reads drone position straight from uwb_tag (x=North, y=East).
# - No uwbsub.py / tf: yaw is assumed North. Keep the drone North-aligned for correct
#   pad coordinates and top-down map; otherwise they rotate with the drone's heading.
# - All terminals: same ROS_DOMAIN_ID, and source install/setup.bash (for uwb_msgs).
