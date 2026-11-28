# HTWK in NUSim

This fork builds HTWK's K1 code (the Booster camera configuration) for x86_64, to play in the
[NUSim](https://github.com/NUbots/NUSim) simulator against other teams' code. NUSim builds and runs it:

    ./b team install htwk                          # the image, nusim-htwk, from nusim/Dockerfile
    ./b match --game 1 --away-codebase HTWK        # NUbots v HTWK

The build is `cmake -DNUSIM=ON` (`nusim/toolchain.cmake`), with HTWK's libraries in `/opt/htwk-deps` as the NUSim
image builds them: Booster's SDK 1.7.0, Boost 1.89, loguru, rerun 0.23.3, TensorFlow Lite 2.10, ONNX Runtime 1.20. Every change to
HTWK's code is behind `#ifdef NUSIM` (or `if(NUSIM)` in CMake), or changes nothing without it (the x86 path
in `camera/pub_sub/image.h`, `getSoccerFieldNUSim`, a forward declaration, an empty `ROBOT_SUBMODEL`), against HTWK's
[Firmware-Salvador](https://github.com/NaoHTWK/Firmware-Salvador) at commit 708dee9.

`nusim/Dockerfile` builds the image (with this fork as the context) and `nusim/run.sh` is its entrypoint: it starts
the player with the team and player numbers NUSim gives every team's robot (`NUSIM_TEAM`, `NUSIM_PLAYER`). The camera
segment (`NUSIM_CAMERA`) and robot id (`NUSIM_ROBOT_ID`, for the ground truth) are read where they're used.

## What the simulator build changes

The strategy, localisation, agents, tracking, team communication and motion connector are HTWK's, unchanged.

- **Detector**: the simulator's ground truth stands in for the TensorRT YOLOv8 detector, which needs the Orin
  (`nusim/detector`). It reads NUSim's ground truth topic (`rt/nusim/gt/world_v1`) and projects the ball,
  the other robots, the penalty marks and the line crossings into the head camera, as boxes a perfect detector would
  draw, within the distances the real one sees them at. Everything after the detector is HTWK's: the line and field
  border detection still run on the camera image. `nusim/ground_truth/convert.sh` makes the ground truth types from
  NUSim's generated code, for the SDK's own FastDDS.
- **Camera**: NUSim renders the head camera into shared memory, rgb8 with a 16-bit depth image beside it
  (`nusim/camera`, `NUSIM_CAMERA` names the robot's segment). Nothing is recorded: no image or depth logs.
- **GameController**: NUSim's speaks the 2026 protocol, version 20 (`game_controller/humanoid_v20`, the
  GameController's own header, from its commit 21c7c6a). Its packets are read into HTWK's `GCState` as the version 12 ones were; a brief stop
  is `Standby`, and a set play is its ready phase.
- **Network**: team messages go to the match network's broadcast and are taken from any sender on it, not just the
  team's 192.168 subnet. The SDK joins DDS on every interface, not only `127.0.0.1`.
- **Field**: NUSim's, the HSL middle size field (`getSoccerFieldNUSim`, 14 x 9 m).
- **x86_64**: NEON through SIMDe in the vision code, and the YUV conversion without NEON.
- **Not needed to play**: no speech.
- **Bug fix**: the odometry between two times returns nothing for a backwards range. Localisation starts its last
  image time at construction, and in the simulator the first camera frame can be older than that: the loop then ran
  off the end of the odometry history and that robot's vision never ran again (intermittent, at start-up).
- **Bug fix**: no GameController state-change callback for the first packet. The state before it has no players, and
  the near obstacle tracker's callback indexes them (`std::out_of_range`).

- **Motion**: on the K1, HTWK walks with Booster's firmware (walking mode, `Move`, `RotateHead`, `GetUp`), which the
  simulator doesn't have: NUSim simulates the motors and sensors only. `nusim/firmware` stands in for it in the motion
  connector, with B1LocoClient's calls: Booster's own K1 walk policy (booster_deploy's `k1_walk`, Apache-2.0, exported
  to `nusim/firmware/models/k1_walk.onnx`) in walking mode, and NUbots' K1 get-up policy (`k1_getup.onnx`) for
  `GetUp`, at 50 Hz on ONNX Runtime, sending joint targets with the simulator in custom mode. The robot starts in
  walking mode, as it's handed over at a game; a robot that falls while walking goes limp.

## Licences

HTWK's code is theirs, BSD 2-Clause with the RoboCup terms (`LICENSE.md`). What this build adds and brings in:
`nusim/` and the `NUSIM` changes, including the ONNX wrapper in `nusim/firmware` (from NUSim): MIT, Copyright
NUbots (`nusim/LICENCE`). The
firmware's policies: `nusim/firmware/models/README.md` (Booster's walk is Apache-2.0). The GameController header:
`game_controller/humanoid_v20/` (MIT). The ground truth types in `nusim/ground_truth/` are fastddsgen's output for
NUSim's message, Apache-2.0 as eProsima's generator's.
