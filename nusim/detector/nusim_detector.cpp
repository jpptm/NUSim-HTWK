#include "nusim_detector.h"

#include <booster_fastdds/fastdds/dds/domain/DomainParticipant.hpp>
#include <booster_fastdds/fastdds/dds/domain/DomainParticipantFactory.hpp>
#include <booster_fastdds/fastdds/dds/subscriber/DataReader.hpp>
#include <booster_fastdds/fastdds/dds/subscriber/DataReaderListener.hpp>
#include <booster_fastdds/fastdds/dds/subscriber/SampleInfo.hpp>
#include <booster_fastdds/fastdds/dds/subscriber/Subscriber.hpp>
#include <booster_fastdds/fastdds/dds/subscriber/qos/DataReaderQos.hpp>
#include <booster_fastdds/fastdds/dds/topic/Topic.hpp>
#include <booster_fastdds/fastdds/dds/topic/TypeSupport.hpp>
#include <loguru.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <string>

#include "WorldSnapshot.h"
#include "WorldSnapshotPubSubTypes.h"
#include "soccerfield.h"

namespace nusim {

namespace dds = booster_eprosima::fastdds::dds;
using nusim_msgs::msg::dds_::WorldSnapshot_;

// The simulator's ground truth for this robot's match: the latest snapshot, from a participant of its own on the
// robot's DDS domain (the Booster SDK's port profile places it there, as for the SDK's own participant)
struct GroundTruth : public dds::DataReaderListener {
    GroundTruth() {
        // The default profile (FASTRTPS_DEFAULT_PROFILES_FILE) has the robot's port base
        dds::DomainParticipantFactory::get_instance()->load_profiles();
        participant = dds::DomainParticipantFactory::get_instance()->create_participant(0, dds::PARTICIPANT_QOS_DEFAULT);
        if (participant == nullptr) {
            throw std::runtime_error("NUSim ground truth: no DDS participant");
        }
        type.register_type(participant);
        topic = participant->create_topic("rt/nusim/gt/world_v1", type.get_type_name(), dds::TOPIC_QOS_DEFAULT);
        subscriber = participant->create_subscriber(dds::SUBSCRIBER_QOS_DEFAULT);
        dds::DataReaderQos qos = dds::DATAREADER_QOS_DEFAULT;
        qos.reliability().kind = dds::BEST_EFFORT_RELIABILITY_QOS;
        qos.history().kind = dds::KEEP_LAST_HISTORY_QOS;
        qos.history().depth = 1;
        reader = subscriber->create_datareader(topic, qos, this);
        if (reader == nullptr) {
            throw std::runtime_error("NUSim ground truth: no DDS reader");
        }
    }

    ~GroundTruth() override {
        participant->delete_contained_entities();
        dds::DomainParticipantFactory::get_instance()->delete_participant(participant);
    }

    void on_data_available(dds::DataReader* r) override {
        WorldSnapshot_ sample;
        dds::SampleInfo info;
        while (r->take_next_sample(&sample, &info) ==
               booster_eprosima::fastrtps::types::ReturnCode_t::RETCODE_OK) {
            if (info.valid_data) {
                std::lock_guard<std::mutex> lock(mutex);
                latest = sample;
            }
        }
    }

    std::optional<WorldSnapshot_> snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return latest;
    }

    dds::TypeSupport type{new nusim_msgs::msg::dds_::WorldSnapshot_PubSubType()};
    dds::DomainParticipant* participant = nullptr;
    dds::Topic* topic = nullptr;
    dds::Subscriber* subscriber = nullptr;
    dds::DataReader* reader = nullptr;
    std::mutex mutex;
    std::optional<WorldSnapshot_> latest;
};

}  // namespace nusim

namespace {

using Vec3 = std::array<double, 3>;

// Rotates v by the unit quaternion q (w, x, y, z), or by its inverse
Vec3 rotate(const double* q, const Vec3& v, bool inverse = false) {
    const double w = q[0], x = inverse ? -q[1] : q[1], y = inverse ? -q[2] : q[2], z = inverse ? -q[3] : q[3];
    // v + 2 * u x (u x v + w v), u = (x, y, z)
    const Vec3 t{y * v[2] - z * v[1] + w * v[0], z * v[0] - x * v[2] + w * v[1], x * v[1] - y * v[0] + w * v[2]};
    return {v[0] + 2 * (y * t[2] - z * t[1]), v[1] + 2 * (z * t[0] - x * t[2]), v[2] + 2 * (x * t[1] - y * t[0])};
}

// NUSim's K1 head camera (NUSim mujoco/models/k1/K1_22dof.xml): in the head frame its ground truth reports (0.08 m
// above the Head_pitch joint), looking along the head's x, with a 95.7 degree vertical field of view
constexpr Vec3 CAMERA_IN_HEAD{0.075, 0.0, 0.009};
constexpr double FOVY_DEG = 95.7;
constexpr double BALL_RADIUS = 0.0785;
constexpr double ROBOT_HEIGHT = 0.9;
constexpr double ROBOT_WIDTH = 0.35;
constexpr double FEATURE_SIZE = 0.3;  // how big a line crossing's box is, in metres
// How far away the real detector finds each kind of object
constexpr double BALL_RANGE = 7.0;
constexpr double ROBOT_RANGE = 9.0;
constexpr double FEATURE_RANGE = 6.0;

struct Camera {
    Vec3 position;          // world
    std::array<double, 4> footprint_yaw_quat;
    const double* head_q;  // head to footprint
    Vec3 footprint_xy;
    double f = 0, cx = 0, cy = 0;

    // World point to camera optical frame (x right, y down, z ahead)
    Vec3 optical(const Vec3& world) const {
        const Vec3 in_footprint = rotate(footprint_yaw_quat.data(),
                                         {world[0] - footprint_xy[0], world[1] - footprint_xy[1], world[2]}, true);
        const Vec3 head_rel{in_footprint[0] - head_position[0], in_footprint[1] - head_position[1],
                            in_footprint[2] - head_position[2]};
        const Vec3 in_head = rotate(head_q, head_rel, true);
        const Vec3 c{in_head[0] - CAMERA_IN_HEAD[0], in_head[1] - CAMERA_IN_HEAD[1], in_head[2] - CAMERA_IN_HEAD[2]};
        return {-c[1], -c[2], c[0]};
    }

    // A box around a world point: size_m across, or from the point up height_m
    std::optional<cv::Rect> box(const Vec3& world, double size_m, double range, double height_m = 0) const {
        const Vec3 o = optical(world);
        if (o[2] < 0.1 || std::hypot(o[0], o[1], o[2]) > range) {
            return std::nullopt;
        }
        const double u = cx + f * o[0] / o[2];
        const double v = cy + f * o[1] / o[2];
        const double half = 0.5 * f * size_m / o[2];
        double top = v - half, bottom = v + half;
        if (height_m > 0) {
            const Vec3 t = optical({world[0], world[1], world[2] + height_m});
            if (t[2] < 0.1) {
                return std::nullopt;
            }
            top = cy + f * t[1] / t[2];
            bottom = v;
        }
        const cv::Rect2d whole(u - half, top, 2 * half, bottom - top);
        const cv::Rect2d image(0, 0, CAMERA_WIDTH, CAMERA_HEIGHT);
        // The anchor (centre, or foot point for a robot) must be in view
        if (u < 0 || u >= CAMERA_WIDTH || v < 0 || v >= CAMERA_HEIGHT || whole.width < 3) {
            return std::nullopt;
        }
        const cv::Rect2d seen = whole & image;
        return cv::Rect(cvRound(seen.x), cvRound(seen.y), cvRound(seen.width), cvRound(seen.height));
    }

    Vec3 head_position;
};

int own_robot_id() {
    const char* id = std::getenv("NUSIM_ROBOT_ID");
    return id ? std::atoi(id) : 0;
}

booster_vision::DetectionRes detection(const cv::Rect& box, int class_id, float confidence) {
    return {box, class_id, booster_vision::YoloV8Detector::kClassLabels[class_id], confidence};
}

}  // namespace

YoloV8DetectorNUSim::YoloV8DetectorNUSim(float conf)
    : booster_vision::YoloV8Detector("nusim ground truth", conf), truth_(std::make_unique<nusim::GroundTruth>()) {
    if (own_robot_id() <= 0) {
        throw std::runtime_error("NUSim ground truth: NUSIM_ROBOT_ID isn't set");
    }
    LOG_F(INFO, "Detector: NUSim ground truth for robot %d", own_robot_id());
}

YoloV8DetectorNUSim::~YoloV8DetectorNUSim() = default;

std::vector<booster_vision::DetectionRes> YoloV8DetectorNUSim::Inference(const cv::Mat&) {
    return {};
}

booster_vision::Detections YoloV8DetectorNUSim::proceed(uint8_t*) {
    booster_vision::Detections out;
    const auto snapshot = truth_->snapshot();
    if (!snapshot) {
        return out;
    }
    const int self_id = own_robot_id();
    const nusim_msgs::msg::dds_::RobotTruth_* self = nullptr;
    for (const auto& robot : snapshot->robots()) {
        if (robot.identity().robot_id() == self_id) {
            self = &robot;
        }
    }
    if (self == nullptr || !self->head().valid()) {
        return out;
    }

    Camera camera;
    const auto& torso = self->torso();
    const double* q = torso.orientation_body_to_s().data();
    const double yaw = std::atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]));
    camera.footprint_yaw_quat = {std::cos(yaw / 2), 0, 0, std::sin(yaw / 2)};
    camera.footprint_xy = {torso.position_s()[0], torso.position_s()[1], 0};
    camera.head_q = self->head().orientation_head_to_footprint().data();
    camera.head_position = {self->head().position_footprint()[0], self->head().position_footprint()[1],
                            self->head().position_footprint()[2]};
    camera.cx = CAMERA_WIDTH / 2.0;
    camera.cy = CAMERA_HEIGHT / 2.0;
    camera.f = camera.cy / std::tan(FOVY_DEG * M_PI / 360.0);

    // Class ids are kClassLabels': Ball 0, LCross 3, TCross 4, XCross 5, PenaltyPoint 6, Opponent 7
    const float conf = 0.9f;
    if (snapshot->ball().valid()) {
        const auto& b = snapshot->ball().centre_s();
        if (auto box = camera.box({b[0], b[1], b[2]}, 2 * BALL_RADIUS, BALL_RANGE)) {
            out.ball.push_back(detection(*box, 0, conf));
        }
    }
    for (const auto& robot : snapshot->robots()) {
        if (&robot == self) {
            continue;
        }
        const auto& p = robot.torso().position_s();
        if (auto box = camera.box({p[0], p[1], 0}, ROBOT_WIDTH, ROBOT_RANGE, ROBOT_HEIGHT)) {
            out.opponent.push_back(detection(*box, 7, conf));
        }
    }
    const auto features = [&](const std::vector<point_2d>& points, int class_id,
                              std::vector<booster_vision::DetectionRes>& into) {
        for (const auto& p : points) {
            if (auto box = camera.box({p.x, p.y, 0}, FEATURE_SIZE, FEATURE_RANGE)) {
                into.push_back(detection(*box, class_id, conf));
            }
        }
    };
    features(SoccerField::get_L(), 3, out.lcross);
    features(SoccerField::get_T(), 4, out.tcross);
    features(SoccerField::get_X(), 5, out.xcross);
    features(SoccerField::penaltySpots(), 6, out.penaltypoint);
    return out;
}
