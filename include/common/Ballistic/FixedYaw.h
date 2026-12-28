#pragma once

#include "common/Ballistic/PredictedBallisticSolver.h"

#include <cmath>
#include <limits>

namespace fixed_yaw {

inline double error(double required, double measured) {
    return std::remainder(required - measured, 2.0 * M_PI);
}

// 候选和实测角均为相对底盘的 yaw。每块板使用自身命中时刻的弹道解。
// 有正面装甲板时优先选正面；只剩背面时允许跟随 pitch，同时禁止发射。
inline int closest(const std::vector<PredictedBallisticSolver::Result>& candidates,
                   const std::vector<double>* angles, double measured, double bias) {
    int best = -1;
    bool best_front = false;
    double best_error = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& c = candidates[i];
        if (!c.success || c.masked || c.target_index < 0) continue;
        const bool front = !angles || std::abs(angles->at(i)) <= M_PI / 2;
        const double e = std::abs(error(c.gimbal.yaw + bias, measured));
        if (!std::isfinite(e) || (best_front && !front)) continue;
        if ((front && !best_front) || e < best_error) {
            best = static_cast<int>(i);
            best_error = e;
            best_front = front;
        }
    }
    return best;
}

} // namespace fixed_yaw
