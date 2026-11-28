// From NUSim (github.com/NUbots/NUSim, module/Locomotion/src/OnnxPolicy), MIT License, Copyright NUbots.
#ifndef NUSIM_FIRMWARE_ONNX_POLICY_H
#define NUSIM_FIRMWARE_ONNX_POLICY_H

#include <memory>
#include <string>
#include <vector>

namespace nusim {

    // A one-input, one-output ONNX network run on the CPU: observation in, action out.
    class OnnxPolicy {
    public:
        // Throws if the model is missing or doesn't load.
        explicit OnnxPolicy(const std::string& path);
        ~OnnxPolicy();
        OnnxPolicy(const OnnxPolicy&)            = delete;
        OnnxPolicy& operator=(const OnnxPolicy&) = delete;

        std::vector<float> infer(const std::vector<float>& obs);

        std::size_t input_size() const {
            return input_size_;
        }

    private:
        struct Session;
        std::unique_ptr<Session> session_;
        std::size_t input_size_ = 0;
    };

}  // namespace nusim

#endif  // NUSIM_FIRMWARE_ONNX_POLICY_H
