#!/bin/sh
# One robot's HTWK player in NUSim, from the environment ./b match gives every team's player:
#   NUSIM_TEAM, NUSIM_PLAYER   GameController team and player number
#   NUSIM_ROBOT_ID             the sim's robot id (the detector's ground truth is this robot's)
#   NUSIM_CAMERA               the robot's camera segment (nusim/camera)
# NUSIM_START_POSE isn't needed: HTWK finds itself on the touchline.
set -e
# Its player index counts from 0
exec /opt/htwk/bin/fw_salvador --team "$NUSIM_TEAM" --player $((NUSIM_PLAYER - 1)) --real_gamecontroller 1
