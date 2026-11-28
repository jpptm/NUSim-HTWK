#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include "../detector.h"

namespace nusim {
struct GroundTruth;
}

// NUSim's stand-in for Booster's YOLOv8 detector: the simulator's ground truth (its rt/nusim/gt/world_v1 topic)
// projected into the head camera's image, as boxes a perfect detector would draw. The ball, the other robots, the
// penalty marks and the line crossings, within the distances the real detector sees them at; nothing is occluded.
class YoloV8DetectorNUSim : public booster_vision::YoloV8Detector {
public:
    explicit YoloV8DetectorNUSim(float conf);
    ~YoloV8DetectorNUSim() override;

    std::vector<booster_vision::DetectionRes> Inference(const cv::Mat& img) override;
    booster_vision::Detections proceed(uint8_t* img_raw) override;

private:
    std::unique_ptr<nusim::GroundTruth> truth_;
};
