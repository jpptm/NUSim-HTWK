#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "camera_connector.h"

// The head camera in NUSim: the simulator renders each robot's camera into a shared-memory segment of its own (NUSim
// module::MatchCameras), rgb8, and its depth into a second one, 16-bit millimetres. NUSIM_CAMERA names the robot's
// colour segment; the depth one is that name with "_depth".
class NUSimCamera : public htwk::CameraConnector {
public:
    NUSimCamera();
    ~NUSimCamera() override;

    void start() override;
    void stop() override;

protected:
    std::shared_ptr<Image> get_image() override;

private:
    struct Segment;
    std::unique_ptr<Segment> rgb, depth;
    uint64_t last_frame = 0;
    uint64_t frame_counter = 0;
    bool running = false;
};
