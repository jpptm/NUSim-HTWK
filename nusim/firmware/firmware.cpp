#include "firmware.h"

#include <booster/idl/b1/LowCmd.h>
#include <booster/idl/b1/MotorCmd.h>
#include <booster/robot/b1/b1_loco_client.hpp>
#include <booster/robot/channel/channel_publisher.hpp>
#include <loguru.hpp>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "robot_time.h"
#include "sensor_pub_sub.h"

namespace nusim {

// A one-input, one-output ONNX network run on the CPU: observation in, action out. From NUSim's
// module/Locomotion/src/OnnxPolicy (MIT, Copyright NUbots).
class OnnxPolicy {
public:
    explicit OnnxPolicy(const std::string& path) {
        if (!std::filesystem::exists(path)) {
            throw std::runtime_error("policy model not found: " + path);
        }
        Ort::SessionOptions options;
        // One thread: the firmware's thread runs it
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = Ort::Session(env, path.c_str(), options);
        Ort::AllocatorWithDefaultOptions allocator;
        input_name = session.GetInputNameAllocated(0, allocator).get();
        output_name = session.GetOutputNameAllocated(0, allocator).get();
        const auto shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.empty() || shape.back() <= 0) {
            throw std::runtime_error("policy model has no fixed observation size: " + path);
        }
        input_size = static_cast<std::size_t>(shape.back());
    }

    std::vector<float> infer(const std::vector<float>& obs) {
        if (obs.size() != input_size) {
            throw std::runtime_error("policy observation has " + std::to_string(obs.size()) +
                                     " values, the model takes " + std::to_string(input_size));
        }
        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(obs.size())};
        Ort::Value input = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(obs.data()), obs.size(),
                                                           shape.data(), shape.size());
        const char* input_names[] = {input_name.c_str()};
        const char* output_names[] = {output_name.c_str()};
        auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
        const float* data = outputs[0].GetTensorData<float>();
        const auto count = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        return {data, data + count};
    }

private:
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "nusim_firmware"};
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeCPU);
    std::string input_name, output_name;
    std::size_t input_size = 0;
};

namespace {

using Joints = std::array<float, Firmware::JOINTS>;
constexpr int64_t TICK_US = 20'000;  // 50 Hz, both policies' control period

// Booster's K1 walk (booster_deploy tasks/locomotion/robots/k1: K1WalkControllerCfg, K1LocomotionPolicyCfg)
namespace walk {
// Its 20 joints, in its order, as JointIndex indices: no head
constexpr std::array<int, 20> POLICY_JOINTS{2, 6, 10, 16, 3, 7, 11, 17, 4, 8, 12, 18, 5, 9, 13, 19, 14, 20, 15, 21};
constexpr Joints KP{4, 4, 20, 20, 20, 20, 20, 20, 20, 20, 100, 100, 100, 100, 65, 65, 100, 100, 100, 100, 65, 65};
constexpr Joints KD{1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 1, 1};
constexpr Joints DEFAULT{0,    0, 0.2f, -1.25f, 0, -0.5f, 0.2f, 1.25f, 0, 0.5f, -0.15f,
                         0,    0, 0.3f, -0.15f, 0, -0.15f, 0,    0,     0.3f, -0.15f, 0};
constexpr int HISTORY = 10;
constexpr float DOF_VEL_SCALE = 0.1f, ACTION_SCALE = 0.25f, ACTION_FILTER = 0.8f;
constexpr int ARM_FIX_JOINT = 8;  // right elbow pitch
constexpr float ARM_FIX_OFFSET = 0.2f;
constexpr float VX_BACK = 0.3f, VX_FORWARD = 1.6f, VY = 0.3f, VYAW = 1.8f;
}  // namespace walk

// NUbots' K1 get-up (NUbots_K1 SimK1GetUp): actions are offsets on the current pose
namespace get_up {
constexpr Joints KP{3.948f,  3.948f,  3.948f,  3.948f,  3.948f,  3.948f,  3.948f,  3.948f,
                    3.948f,  3.948f,  30.201f, 21.448f, 17.846f, 60.402f, 35.692f, 35.692f,
                    30.201f, 21.448f, 17.846f, 60.402f, 35.692f, 35.692f};
constexpr Joints KD{0.251f, 0.251f, 0.251f, 0.251f, 0.251f, 0.251f, 0.251f, 0.251f, 0.251f, 0.251f, 3.605f,
                    2.56f,  2.13f,  4.807f, 4.26f,  4.26f,  3.605f, 2.56f,  2.13f,  4.807f, 4.26f,  4.26f};
constexpr Joints ACTION_SCALE{0.3799f, 0.3799f, 0.8865f, 0.8865f, 0.8865f, 0.8865f, 0.8865f, 0.8865f,
                              0.8865f, 0.8865f, 0.5629f, 0.8859f, 0.5365f, 0.4636f, 0.2683f, 0.2683f,
                              0.5629f, 0.8859f, 0.5365f, 0.4636f, 0.2683f, 0.2683f};
constexpr float ACTION_SCALE_FACTOR = 3.0f;
constexpr Joints DEFAULT{0, 0, 0, -1.3f, 0, 0, 0, 1.3f, 0, 0, -0.2f, 0, 0, 0.4f, -0.2f, 0, -0.2f, 0, 0, 0.4f, -0.2f, 0};
// Up: tilt, both knees and the gyro under these, for UPRIGHT_US; given up after TIMEOUT_US
constexpr float UPRIGHT_TILT = 0.35f, KNEE_EXTENDED = 0.9f, SETTLED_GYRO = 0.5f;
constexpr int64_t UPRIGHT_US = 2'000'000, TIMEOUT_US = 15'000'000;
}  // namespace get_up

// Booster's prepare mode (booster_deploy robots/k1.py prepare_state): stand, blended to over BLEND_US
namespace prepare {
constexpr Joints KP{40, 40, 40, 50, 20, 20, 40, 50, 20, 20, 350, 350, 180, 350, 250, 250, 350, 350, 180, 350, 250, 250};
constexpr Joints KD{1.5f, 1.5f, 0.5f, 1.5f, 0.2f, 0.2f, 0.5f, 1.5f, 0.2f, 0.2f, 7.5f,
                    7.5f, 3.f,  5.5f, 5.f,  5.f,  7.5f, 7.5f, 3.f,  5.5f, 5.f,  5.f};
constexpr Joints POSE{0, 0, 0, -1.3f, 0, 0, 0, 1.3f, 0, 0, 0, 0, 0, 0.105f, -0.1f, 0, 0, 0, 0, 0.105f, -0.1f, 0};
constexpr int64_t BLEND_US = 1'000'000;
}  // namespace prepare

constexpr float HEAD_KP = 10.f, HEAD_KD = 0.5f;  // the head follows RotateHead
constexpr float DAMPING_KD = 1.f;
constexpr float FALLEN_TILT = 1.0f;  // a robot this far over has fallen

std::string model(const char* name) {
    const char* dir = std::getenv("NUSIM_FIRMWARE_MODELS");
    return std::string(dir ? dir : "/opt/htwk/share/nusim") + "/" + name;
}

// World down in the body frame, from the IMU's roll and pitch
std::array<float, 3> gravity(const IMU_new& imu) {
    const float r = imu.rpy[0], p = imu.rpy[1];
    return {std::sin(p), -std::sin(r) * std::cos(p), -std::cos(r) * std::cos(p)};
}

float tilt(const IMU_new& imu) {
    return std::acos(std::clamp(-gravity(imu)[2], -1.f, 1.f));
}

booster::robot::b1::B1LocoClient& loco() {
    static booster::robot::b1::B1LocoClient client;
    return client;
}

booster::robot::ChannelPublisherPtr<booster_interface::msg::LowCmd>& joint_ctrl() {
    static booster::robot::ChannelPublisherPtr<booster_interface::msg::LowCmd> publisher;
    return publisher;
}

}  // namespace

Firmware::Firmware() = default;

Firmware::~Firmware() {
    running = false;
    if (thread.joinable()) {
        thread.join();
    }
}

void Firmware::Init() {
    walk = std::make_unique<OnnxPolicy>(model("k1_walk.onnx"));
    get_up = std::make_unique<OnnxPolicy>(model("k1_getup.onnx"));
    // The simulator tracks joint targets in custom mode
    loco().Init();
    joint_ctrl().reset(new booster::robot::ChannelPublisher<booster_interface::msg::LowCmd>(
            booster::robot::b1::kTopicJointCtrl));
    joint_ctrl()->InitChannel();
    loco().ChangeMode(booster::robot::RobotMode::kCustom);
    LOG_F(INFO, "NUSim firmware: Booster's walk and a get-up policy, in walking mode");
    running = true;
    thread = std::thread(&Firmware::run, this);
}

int32_t Firmware::ChangeMode(booster::robot::RobotMode m) {
    std::lock_guard<std::mutex> lock(mutex);
    switch (m) {
        case booster::robot::RobotMode::kDamping: requested = Mode::Damping; break;
        case booster::robot::RobotMode::kPrepare: requested = Mode::Prepare; break;
        case booster::robot::RobotMode::kWalking:
        case booster::robot::RobotMode::kSoccer: requested = Mode::Walking; break;
        default: return 0;  // custom: joint commands of its own, which HTWK's K1 code doesn't use
    }
    mode_changed = true;
    return 0;
}

int32_t Firmware::Move(float vx, float vy, float vyaw) {
    std::lock_guard<std::mutex> lock(mutex);
    command = {std::clamp(vx, -walk::VX_BACK, walk::VX_FORWARD), std::clamp(vy, -walk::VY, walk::VY),
               std::clamp(vyaw, -walk::VYAW, walk::VYAW)};
    return 0;
}

int32_t Firmware::RotateHead(float pitch, float yaw) {
    std::lock_guard<std::mutex> lock(mutex);
    head_pitch = std::clamp(pitch, -0.3f, 1.0f);
    head_yaw = std::clamp(yaw, -0.785f, 0.785f);
    return 0;
}

int32_t Firmware::GetUp() {
    std::lock_guard<std::mutex> lock(mutex);
    get_up_requested = true;
    return 0;
}

void Firmware::run() {
    auto next = std::chrono::steady_clock::now();
    while (running) {
        step();
        next += std::chrono::microseconds(TICK_US);
        std::this_thread::sleep_until(next);
    }
}

void Firmware::start_walking() {
    mode = Mode::Walking;
    target = walk::DEFAULT;  // its filter starts from the default pose
    last_action.fill(0.f);
    history.clear();
}

void Firmware::step() {
    static auto states = htwk::imu_joint_states_channel.create_subscriber();
    const std::shared_ptr<IMUJointState> state = states.latest();
    if (!state) {
        return;
    }
    const int64_t now = time_us();
    Joints q{}, dq{};
    for (std::size_t j = 0; j < JOINTS; ++j) {
        q[j] = state->serial[j].q;
        dq[j] = state->serial[j].dq;
    }

    // Requests, as the firmware takes them: a get-up finishes first (damping still stops it), GetUp needs a robot on
    // the floor, and leaving walking mode stops the walk
    Mode want;
    bool changed, get_up_now;
    std::array<float, 3> cmd;
    float pitch, yaw;
    {
        std::lock_guard<std::mutex> lock(mutex);
        want = requested;
        changed = mode_changed;
        mode_changed = false;
        get_up_now = get_up_requested;
        get_up_requested = false;
        if (want != Mode::Walking) {
            command = {};
        }
        cmd = command;
        pitch = head_pitch;
        yaw = head_yaw;
    }
    if (changed && (mode != Mode::GettingUp || want == Mode::Damping) && want != mode) {
        mode_since_us = now;
        if (want == Mode::Walking) {
            start_walking();
        } else {
            mode = want;
            prepare_from = q;
        }
    }
    if (get_up_now && mode != Mode::GettingUp && tilt(state->imu) > FALLEN_TILT) {
        mode = Mode::GettingUp;
        mode_since_us = now;
        upright_since_us = -1;
        last_action.fill(0.f);
    }
    // Its fall protection: a robot that falls while walking goes limp
    if (mode == Mode::Walking && tilt(state->imu) > FALLEN_TILT) {
        mode = Mode::Damping;
    }

    Joints kp{}, kd{};
    const auto gyro = state->imu.gyro;
    const auto down = gravity(state->imu);
    switch (mode) {
        case Mode::Damping: {
            target = q;
            kd.fill(DAMPING_KD);
            break;
        }
        case Mode::Prepare: {
            const float s = std::clamp(float(now - mode_since_us) / prepare::BLEND_US, 0.f, 1.f);
            const float blend = s * s * (3 - 2 * s);
            for (std::size_t j = 0; j < JOINTS; ++j) {
                target[j] = prepare_from[j] + (prepare::POSE[j] - prepare_from[j]) * blend;
            }
            kp = prepare::KP;
            kd = prepare::KD;
            break;
        }
        case Mode::Walking: {
            // gyro, gravity, command, q - default, dq * DOF_VEL_SCALE, last action (its joints), 10 frames
            std::vector<float> frame;
            frame.insert(frame.end(), gyro, gyro + 3);
            frame.insert(frame.end(), down.begin(), down.end());
            frame.insert(frame.end(), cmd.begin(), cmd.end());
            for (int j : walk::POLICY_JOINTS) {
                frame.push_back(q[j] - walk::DEFAULT[j]);
            }
            for (int j : walk::POLICY_JOINTS) {
                frame.push_back(dq[j] * walk::DOF_VEL_SCALE);
            }
            frame.insert(frame.end(), last_action.begin(), last_action.begin() + walk::POLICY_JOINTS.size());
            for (float& v : frame) {
                v = std::clamp(v, -100.f, 100.f);
            }
            if (history.empty()) {
                for (int i = 0; i < walk::HISTORY; ++i) {
                    history.insert(history.end(), frame.begin(), frame.end());
                }
            } else {
                history.erase(history.begin(), history.begin() + frame.size());
                history.insert(history.end(), frame.begin(), frame.end());
            }
            const auto action = walk->infer(history);
            for (std::size_t i = 0; i < walk::POLICY_JOINTS.size() && i < action.size(); ++i) {
                last_action[i] = std::clamp(action[i], -100.f, 100.f);
                const int j = walk::POLICY_JOINTS[i];
                const float a = last_action[i] - (j == walk::ARM_FIX_JOINT ? walk::ARM_FIX_OFFSET : 0.f);
                target[j] += walk::ACTION_FILTER * (walk::DEFAULT[j] + a * walk::ACTION_SCALE - target[j]);
            }
            kp = walk::KP;
            kd = walk::KD;
            break;
        }
        case Mode::GettingUp: {
            // gyro, gravity, q - default, dq, last action
            std::vector<float> obs;
            obs.insert(obs.end(), gyro, gyro + 3);
            obs.insert(obs.end(), down.begin(), down.end());
            for (std::size_t j = 0; j < JOINTS; ++j) {
                obs.push_back(q[j] - get_up::DEFAULT[j]);
            }
            obs.insert(obs.end(), dq.begin(), dq.end());
            obs.insert(obs.end(), last_action.begin(), last_action.end());
            const auto action = get_up->infer(obs);
            for (std::size_t j = 0; j < JOINTS && j < action.size(); ++j) {
                last_action[j] = action[j];
                target[j] = q[j] + get_up::ACTION_SCALE_FACTOR * get_up::ACTION_SCALE[j] * action[j];
            }
            kp = get_up::KP;
            kd = get_up::KD;

            // Up, then walking (Booster's GetUp ends in soccer mode); or given up, limp
            const bool upright = tilt(state->imu) < get_up::UPRIGHT_TILT && q[13] < get_up::KNEE_EXTENDED &&
                                 q[19] < get_up::KNEE_EXTENDED &&
                                 std::hypot(gyro[0], gyro[1], gyro[2]) < get_up::SETTLED_GYRO;
            upright_since_us = upright ? (upright_since_us < 0 ? now : upright_since_us) : -1;
            if (upright_since_us >= 0 && now - upright_since_us >= get_up::UPRIGHT_US) {
                start_walking();
                std::lock_guard<std::mutex> lock(mutex);
                requested = Mode::Walking;
            } else if (now - mode_since_us > get_up::TIMEOUT_US) {
                LOG_F(INFO, "NUSim firmware: get-up timed out");
                mode = Mode::Damping;
            }
            break;
        }
    }
    if (mode == Mode::Walking || mode == Mode::Prepare) {
        target[0] = yaw;
        target[1] = pitch;
        kp[0] = kp[1] = HEAD_KP;
        kd[0] = kd[1] = HEAD_KD;
    }

    booster_interface::msg::LowCmd low;
    low.cmd_type(booster_interface::msg::CmdType::SERIAL);
    for (std::size_t j = 0; j < JOINTS; ++j) {
        booster_interface::msg::MotorCmd motor;
        motor.mode(1);
        motor.q(target[j]);
        motor.dq(0.f);
        motor.tau(0.f);
        motor.kp(kp[j]);
        motor.kd(kd[j]);
        motor.weight(0.f);
        low.motor_cmd().push_back(motor);
    }
    joint_ctrl()->Write(&low);
}

}  // namespace nusim
