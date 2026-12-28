#pragma once

#include "common/Ballistic/SequencePredictor.h"
#include "common/Ballistic/FixedYaw.h"
#include "common/RobotConfig.h"

#include <cmath>
#include <algorithm>
#include <vector>

namespace pitch_only {

// 单 yaw 控制器的序列接口仍要求提供 yaw 参考。只传实测朝向，不使用 MPC 跟踪误差。
struct Command {
    bool enabled = false;
    bool horizontal_ok = false;
    bool front = false;
    double threshold = 0.0;
    std::vector<double> yaw;
    std::vector<double> pitch;
    std::vector<bool> fire;
};

inline Command makeCommand(const SequencePredictor::Result& seq,
                           const RobotConfig::PredictSequenceParams& params,
                           bool pose_valid, double measured_yaw, double measured_pitch,
                           bool permit) {
    Command cmd;
    const int skip = params.pitchSeqLead;
    cmd.yaw = {std::isfinite(measured_yaw) ? measured_yaw : 0.0};
    if (pose_valid && std::isfinite(measured_yaw) && std::isfinite(measured_pitch)
        && seq.valid && skip >= 0 && static_cast<size_t>(skip) < seq.items.size()) {
        for (size_t i = static_cast<size_t>(skip); i < seq.items.size(); ++i) {
            const auto& item = seq.items[i];
            if (!item.success || !std::isfinite(item.pitch)) break;
            cmd.pitch.push_back(item.pitch);
        }
    }
    cmd.enabled = !cmd.pitch.empty();
    if (!cmd.enabled) cmd.pitch = {std::isfinite(measured_pitch) ? measured_pitch : 0.0};
    if (cmd.enabled) {
        for (size_t j = 0; j < cmd.pitch.size(); ++j) {
            const size_t k = j + params.fireSeqLead;
            if (k >= seq.items.size()) break;
            const auto& item = seq.items[k];
            const auto d = item.predicted_point - seq.yaw_world_origin;
            const double distance = std::hypot(d[0], d[1]);
            const double threshold = std::isfinite(distance) && distance > 1e-6
                ? std::max(params.fireAngleLowerLimit, params.fireAngleLength / distance) : 0.0;
            // item.yaw 已含底盘修正及 yaw_bias，与 IMU 处于同一坐标系。
            const bool horizontal = std::abs(fixed_yaw::error(item.yaw, measured_yaw)) < threshold;
            const bool front = item.success && item.fixed_yaw_front && item.target_index >= 0
                && item.target_index == seq.items[j + skip].target_index;
            if (j == 0) {
                cmd.horizontal_ok = horizontal;
                cmd.front = front;
                cmd.threshold = threshold;
            }
            cmd.fire.push_back(permit && front && horizontal);
        }
    }
    // 控制器耗尽队列后保持末值，必须显式撤销发射许可。
    cmd.fire.push_back(false);
    return cmd;
}

} // namespace pitch_only
