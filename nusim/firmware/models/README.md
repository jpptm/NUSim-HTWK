# The firmware's policies

- `k1_walk.onnx`: Booster Robotics' K1 walk, from [booster_deploy](https://github.com/BoosterRobotics/booster_deploy)
  (commit 7bb1462) `tasks/locomotion/robots/k1/models/k1_walk.pt`: its `actor` module, exported to ONNX (input
  [1, 690]: 10 frames of 69 observations; output 20 joint actions) with torch.onnx, opset 17, matching the TorchScript
  to 2e-6. Its settings in `../firmware.cpp` (`walk::`) are booster_deploy's `K1WalkControllerCfg` and
  `K1LocomotionPolicyCfg`. Copyright Booster Robotics, Apache License 2.0 (`LICENSE.booster_deploy`).
- `k1_getup.onnx`: NUbots' K1 get-up policy, trained in NUSim's K1 model, from NUbots_K1
  `module/skill/SimK1GetUp/data/getup.onnx` (commit 934e9964e), with its settings (`get_up::`). Copyright NUbots, MIT
  License (`LICENCE.NUbots`).
