#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <booster/robot/common/robot_shared.hpp>

namespace nusim {

class OnnxPolicy;

// The Booster firmware's motion, for the NUSim build: NUSim simulates the K1's motors and sensors, not its firmware.
// It stands in for B1LocoClient in the motion connector with the same calls (ChangeMode, Move, RotateHead, GetUp) and
// runs them here: Booster's own K1 walk policy (booster_deploy's k1_walk, models/k1_walk.onnx) for walking mode, and
// a get-up policy (NUbots' K1 get-up, models/k1_getup.onnx) for GetUp, at 50 Hz on the robot's LowState, sending
// joint targets (rt/joint_ctrl) with the simulator in custom mode. The robot starts in walking mode, as it is handed
// over at a game.
class Firmware {
public:
    Firmware();
    ~Firmware();

    void Init();
    int32_t ChangeMode(booster::robot::RobotMode mode);
    int32_t Move(float vx, float vy, float vyaw);
    int32_t RotateHead(float pitch, float yaw);
    int32_t GetUp();

    static constexpr std::size_t JOINTS = 22;  // JointIndex order

private:
    enum class Mode { Damping, Prepare, Walking, GettingUp };

    void run();
    void step();
    void start_walking();

    std::unique_ptr<OnnxPolicy> walk, get_up;
    std::thread thread;
    std::atomic<bool> running{false};

    // Requests from the motion connector
    std::mutex mutex;
    Mode requested = Mode::Walking;
    bool mode_changed = true;
    bool get_up_requested = false;
    std::array<float, 3> command{};
    float head_pitch = 0.f, head_yaw = 0.f;

    // The firmware's own state (its thread only)
    Mode mode = Mode::Damping;
    std::array<float, JOINTS> target{};
    std::array<float, JOINTS> last_action{};
    std::vector<float> history;  // the walk's last observations, oldest first
    std::array<float, JOINTS> prepare_from{};
    int64_t mode_since_us = 0, upright_since_us = -1;
};

}  // namespace nusim
