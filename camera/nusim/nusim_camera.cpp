#include "nusim_camera.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <thread>
#include <vector>

#include "image.h"
#include "logging.h"
#include "robot_time.h"

namespace {

// NUSim's segment header (NUSim mujoco/module/Camera/src/SharedImageWriter.hpp), then the pixels. A seqlock: odd
// while a frame is being written, frame n published at 2n.
struct SharedImageHeader {
    static constexpr uint32_t MAGIC = 0x4E42494D;  // "NBIM"
    static constexpr uint32_t VERSION = 2;
    uint32_t magic;
    uint32_t version;
    std::atomic<uint64_t> seqlock;
    uint32_t data_size;
    uint32_t width;
    uint32_t height;
    char encoding[32];
    float focal_length;  // over the image width
    float fov;
    float centre_x;
    float centre_y;
    float k1;
    float k2;
};

}  // namespace

struct NUSimCamera::Segment {
    explicit Segment(const std::string& name) {
        fd = shm_open(("/" + name).c_str(), O_RDONLY, 0);
        if (fd < 0) {
            throw std::runtime_error("no segment " + name);
        }
        struct stat st {};
        fstat(fd, &st);
        size = st.st_size;
        ptr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED || size < sizeof(SharedImageHeader) ||
            header()->magic != SharedImageHeader::MAGIC || header()->version != SharedImageHeader::VERSION) {
            throw std::runtime_error("segment " + name + " isn't a NUSim camera segment");
        }
    }
    ~Segment() {
        if (ptr != MAP_FAILED) {
            munmap(ptr, size);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
    const SharedImageHeader* header() const {
        return static_cast<const SharedImageHeader*>(ptr);
    }
    // Copies the latest whole frame; its number, or 0 if it was being written
    uint64_t read(std::vector<uint8_t>& out, SharedImageHeader& copy) const {
        const uint64_t before = header()->seqlock.load(std::memory_order_acquire);
        if (before == 0 || before % 2 != 0) {
            return 0;
        }
        out.resize(header()->data_size);
        std::memcpy(out.data(), header() + 1, out.size());
        std::memcpy(static_cast<void*>(&copy), header(), sizeof(copy));
        std::atomic_thread_fence(std::memory_order_acquire);
        return header()->seqlock.load(std::memory_order_relaxed) == before ? before / 2 : 0;
    }

    int fd = -1;
    void* ptr = MAP_FAILED;
    size_t size = 0;
};

NUSimCamera::NUSimCamera() = default;
NUSimCamera::~NUSimCamera() {
    stop();
}

void NUSimCamera::start() {
    const char* name = std::getenv("NUSIM_CAMERA");
    if (name == nullptr) {
        LOG_F(FATAL, "NUSIM_CAMERA isn't set");
    }
    // The simulator makes the segments when it starts
    for (int attempt = 0; !rgb || !depth; ++attempt) {
        try {
            rgb = std::make_unique<Segment>(name);
            depth = std::make_unique<Segment>(std::string(name) + "_depth");
        } catch (const std::runtime_error& e) {
            rgb.reset();
            if (attempt % 10 == 0) {
                LOG_F(INFO, "Waiting for the camera: %s", e.what());
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    }
    LOG_F(INFO, "NUSim camera %s started", name);
    running = true;
}

void NUSimCamera::stop() {
    running = false;
}

std::shared_ptr<Image> NUSimCamera::get_image() {
    std::vector<uint8_t> rgb_data, depth_data;
    SharedImageHeader header{}, depth_header{};
    uint64_t frame = 0;
    while (running) {
        frame = rgb->read(rgb_data, header);
        if (frame != 0 && frame != last_frame && depth->read(depth_data, depth_header) != 0) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!running) {
        return nullptr;
    }
    last_frame = frame;
    if (static_cast<int>(header.width) != Image::WIDTH || static_cast<int>(header.height) != Image::HEIGHT ||
        static_cast<int>(depth_header.width) != Image::DEPTH_WIDTH ||
        static_cast<int>(depth_header.height) != Image::DEPTH_HEIGHT) {
        LOG_F(ERROR, "NUSim camera is %ux%u, expected %dx%d", header.width, header.height, Image::WIDTH,
              Image::HEIGHT);
        return nullptr;
    }

    auto image = std::make_shared<Image>();
    image->timestamp_us = time_us();
    image->timestamp_camera = 0;
    image->last_image_time = image->timestamp_us;
    image->frame_id = frame_counter++;
    // A pinhole: no distortion, centred
    image->fx = image->fy = header.focal_length * header.width;
    image->cx = header.width / 2.f;
    image->cy = header.height / 2.f;

    cv::Mat rgb_image(Image::HEIGHT, Image::WIDTH, CV_8UC3, rgb_data.data());
    cv::Mat bgra(Image::HEIGHT, Image::WIDTH, CV_8UC4, image->data_bgra.data());
    cv::cvtColor(rgb_image, bgra, cv::COLOR_RGB2BGRA);

    image->depth_width = Image::DEPTH_WIDTH;
    image->depth_height = Image::DEPTH_HEIGHT;
    image->depth_data.resize(Image::DEPTH_SIZE);
    std::memcpy(image->depth_data.data(), depth_data.data(), Image::DEPTH_SIZE * sizeof(uint16_t));
    for (int i = 0; i < Image::DEPTH_SIZE; i++) {
        image->data_depth_scaled[i] = image->depth_data[i];
        image->data_depth_m[i] = image->depth_data[i] * Image::DEPTH_SCALE;
    }
    image->log_image_ = false;
    image->log_depth_image_ = false;
    return image;
}
