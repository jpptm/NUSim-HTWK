// From NUSim (github.com/NUbots/NUSim, module/Locomotion/src/OnnxPolicy), MIT License, Copyright NUbots.
#include "onnx_policy.h"

#include <array>
#include <filesystem>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>

namespace nusim {

    struct OnnxPolicy::Session {
        Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "k1sim_policy"};
        Ort::Session session{nullptr};
        Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeCPU);
        std::string input_name;
        std::string output_name;
    };

    OnnxPolicy::OnnxPolicy(const std::string& path) : session_(std::make_unique<Session>()) {
        if (!std::filesystem::exists(path)) {
            throw std::runtime_error("policy model not found: " + path);
        }
        Ort::SessionOptions options;
        // One thread: each robot's physics thread runs its own policy
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_->session = Ort::Session(session_->env, path.c_str(), options);

        Ort::AllocatorWithDefaultOptions allocator;
        session_->input_name  = session_->session.GetInputNameAllocated(0, allocator).get();
        session_->output_name = session_->session.GetOutputNameAllocated(0, allocator).get();
        const auto shape      = session_->session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.empty() || shape.back() <= 0) {
            throw std::runtime_error("policy model has no fixed observation size: " + path);
        }
        input_size_ = static_cast<std::size_t>(shape.back());
    }

    OnnxPolicy::~OnnxPolicy() = default;

    std::vector<float> OnnxPolicy::infer(const std::vector<float>& obs) {
        if (obs.size() != input_size_) {
            throw std::runtime_error("policy observation has " + std::to_string(obs.size()) + " values, the model takes "
                                     + std::to_string(input_size_));
        }
        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(obs.size())};
        Ort::Value input = Ort::Value::CreateTensor<float>(session_->memory,
                                                           const_cast<float*>(obs.data()),
                                                           obs.size(),
                                                           shape.data(),
                                                           shape.size());
        const char* input_names[]  = {session_->input_name.c_str()};
        const char* output_names[] = {session_->output_name.c_str()};
        auto outputs = session_->session.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
        const float* data = outputs[0].GetTensorData<float>();
        const auto count  = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        return {data, data + count};
    }

}  // namespace nusim
