// RobotStateForRollGimbal.cpp — ROLL_GIMBAL 适配器实现
#include "common/RollGimbal/RobotStateForRollGimbal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>

#include "common/RollGimbal/RollGimbalKinematics.h"
#include "device_ipc/chassis_pose.hpp"
#include "device_ipc/field_calibration.hpp"

namespace rgr {

namespace {

// 3x3 旋转矩阵按项目约定（x 右、y 前、z 上；ZXY：R = Rz(yaw)·Rx(pitch)·Ry(roll)）
struct Mat3 {
    double m[3][3]{};
};

Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) r.m[i][j] += a.m[i][k] * b.m[k][j];
    return r;
}

Mat3 rotZ(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return Mat3{{{c, -s, 0.0}, {s, c, 0.0}, {0.0, 0.0, 1.0}}};
}

Mat3 rotY(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return Mat3{{{c, 0.0, s}, {0.0, 1.0, 0.0}, {-s, 0.0, c}}};
}

// R → ZXY 欧拉角（与 CoordinateTransform::rotationMatrixToEuler 同一分解）
void zxyFromRotation(const Mat3& R, double& yaw, double& pitch, double& roll) {
    pitch = std::asin(std::clamp(R.m[2][1], -1.0, 1.0));
    if (std::fabs(std::cos(pitch)) > 1e-6) {
        yaw = std::atan2(-R.m[0][1], R.m[1][1]);
        roll = std::atan2(-R.m[2][0], R.m[2][2]);
    } else {
        roll = 0.0;
        yaw = std::atan2(R.m[1][0], R.m[0][0]);
    }
}

const char* mpcStateName(tcrg::control::MpcState s) {
    using tcrg::control::MpcState;
    switch (s) {
        case MpcState::Idle: return "Idle";
        case MpcState::Starting: return "Starting";
        case MpcState::Active: return "Active";
        case MpcState::Releasing: return "Releasing";
        case MpcState::ReadOnly: return "ReadOnly";
        case MpcState::Stopped: return "Stopped";
        case MpcState::Failed: return "Failed";
    }
    return "Unknown";
}

const char* handoverName(tcrg::control::Handover h) {
    using tcrg::control::Handover;
    switch (h) {
        case Handover::NotAcquired: return "NotAcquired";
        case Handover::InControl: return "InControl";
        case Handover::Confirmed: return "Confirmed";
        case Handover::Unconfirmed: return "Unconfirmed";
    }
    return "Unknown";
}

}  // namespace

RobotState toRobotState(const tcrg::control::RobotController::State& st,
                        double roll_fallback) {
    RobotState s;
    s.raw = st;
    s.valid = st.mcu.valid;
    s.ready = st.mcu.valid && st.imu.valid;
    s.simulated = st.mpc.simulated;
    // 返回的底盘、关节与修正旋转在子模组运动学锁定 roll 角下解算；TF 使用同一锁定角。
    // 原始 MCU roll 反馈保留在 raw.mcu.angle[1]，不进入 TF 运动学链。
    s.roll_joint = roll_fallback;

    // ── 1. 标定后的头部 IMU 欧拉角（仅用于显示/记录，不参与底盘位姿解算）──
    tcrg::device::ImuMeasurement imu{st.imu.euler_yaw, st.imu.euler_pitch, st.imu.euler_roll,
                                     st.imu.gx, st.imu.gy, st.imu.gz};
    tcrg::device::JointMeasurement calibrated;
    if (s.ready) {
        for (int i = 0; i < 4; ++i) {
            calibrated.angle[i] = st.mcu.angle[i];
            calibrated.velocity[i] = st.mcu.velocity[i];
        }
        tcrg::device::calibrate_measurement(imu, calibrated);
        s.imu_euler_yaw = imu.euler_yaw;
        s.imu_euler_pitch = imu.euler_pitch;
        s.imu_euler_roll = imu.euler_roll;
    }

    // ── 2. 报告关节角：优先取 PoseTracker 吸收关节角（返回底盘姿态 + 吸收关节 + 锁定 roll
    //       严格复现标定 IMU 姿态），并记录其相对控制器 raw 关节角的偏差供输出目标换算；
    //       无吸收数据时退回 solution->angle。无解算时退回标定后的原始关节。 ──
    const bool have_solution = st.mpc.solution.has_value();
    if (have_solution) {
        const auto& sol = *st.mpc.solution;
        const auto& a = st.chassis.absorbed_angle;
        const bool use_absorbed = st.chassis.valid && std::isfinite(a[0]) &&
                                  std::isfinite(a[1]) && std::isfinite(a[2]) &&
                                  std::isfinite(a[3]);
        if (use_absorbed) {
            s.absorb_delta_big = std::remainder(a[0] - sol.angle[0], 2.0 * M_PI);
            s.absorb_delta_small = a[2] - sol.angle[1];
            s.absorb_delta_pitch = a[3] - sol.angle[2];
            s.yaw_big_joint = sol.angle[0] + s.absorb_delta_big;   // 连续多圈
            s.yaw_small_joint = a[2];
            s.pitch_joint = a[3];
            s.roll_joint = a[1];
        } else {
            s.yaw_big_joint = sol.angle[0];
            s.yaw_small_joint = sol.angle[1];
            s.pitch_joint = sol.angle[2];
        }
        s.yaw_big_velocity = sol.velocity[0];
        s.yaw_small_velocity = sol.velocity[1];
        s.pitch_velocity = sol.velocity[2];
    } else if (s.ready) {
        s.yaw_big_joint = calibrated.angle[0];
        s.yaw_small_joint = calibrated.angle[2];
        s.pitch_joint = calibrated.angle[3];
        s.yaw_big_velocity = calibrated.velocity[0];
        s.yaw_small_velocity = calibrated.velocity[2];
        s.pitch_velocity = calibrated.velocity[3];
    }

    // ── 3. 底盘姿态：直接取返回的 State::chassis（PoseTracker 滤波并修正后的结果）──
    //   子模组把底盘旋转写成 R0 = R_G(λ, γ)·Rz(ψ)；TF 的 chassis 节点取 R_G（坡面倾斜，
    //   ZXY 欧拉角分解），ψ 体现在大 yaw 世界角 ψ_big = base_yaw + θ_big（吸收角）中。
    s.controller_base_yaw = st.chassis.base_yaw;
    {
        const double slope = st.chassis.slope_angle;
        const double direction = st.chassis.slope_direction;
        const Mat3 R_G = mul(rotZ(direction),
                             mul(rotY(slope), rotZ(-direction)));
        zxyFromRotation(R_G, s.info_chassis_yaw, s.info_chassis_pitch, s.info_chassis_roll);
    }

    // ── 4. 子模组定义的世界方位角（绕坡面法向）──
    s.yaw_big_azimuth = s.controller_base_yaw + s.yaw_big_joint;
    s.yaw_small_azimuth = s.yaw_big_azimuth + s.yaw_small_joint;

    // ── 5. MCU 状态位与 MPC 序列 ──
    s.tracking_switch = st.mcu.tracking_switch;
    s.color = st.mcu.color;
    if (have_solution) {
        const auto& sol = *st.mpc.solution;
        constexpr int kN = (int)tcrg::control::Trajectory{}.size();
        constexpr double kPredDt = 0.01;   // 返回序列行 i 对应 (i+1)·10 ms
        const double base_yaw = st.chassis.base_yaw;
        const double base_rate = st.chassis.base_yaw_rate;
        const double base_acc = st.chassis.base_yaw_acceleration;
        s.pred_big_azimuth_seq.resize(kN);
        s.pred_small_azimuth_seq.resize(kN);
        s.ref_small_azimuth_seq.resize(kN);
        for (int i = 0; i < kN; ++i) {
            const double t = (double)(i + 1) * kPredDt;
            const double base = base_yaw + base_rate * t + 0.5 * base_acc * t * t;
            // 预测/目标关节角为控制器 raw 大/小 yaw 与吸收 pitch；加吸收偏差得到物理世界 yaw
            const double ab = s.absorb_delta_big;
            const double as = s.absorb_delta_small;
            s.pred_big_azimuth_seq[(size_t)i] =
                base + sol.predicted_angle[(size_t)i][0] + ab;
            s.pred_small_azimuth_seq[(size_t)i] =
                base + sol.predicted_angle[(size_t)i][0] + sol.predicted_angle[(size_t)i][1] + ab + as;
            s.ref_small_azimuth_seq[(size_t)i] =
                base + sol.target_window[(size_t)i][0] + sol.target_window[(size_t)i][1] + ab + as;
        }
    }
    return s;
}

ExtraInputInfo toExtraInputInfo(const RobotState& st) {
    ExtraInputInfo info;
    info.chassis_x = st.chassis_x;
    info.chassis_y = st.chassis_y;
    info.chassis_z = st.chassis_z;
    info.chassis_yaw = st.info_chassis_yaw;
    info.chassis_pitch = st.info_chassis_pitch;
    info.chassis_roll = st.info_chassis_roll;
    // 复用 big_small 包（single 包保持 NaN）。ROLL_GIMBAL 的 yaw_big_pos 是子模组定义的
    // 世界大 yaw 方位角 ψ_big（base_yaw + θ_big，TF yaw_big 节点角，世界系）。
    info.big_small.yaw_big_pos = wrapToPi(st.yaw_big_azimuth);
    info.big_small.yaw_small_pos = st.yaw_small_joint;
    info.big_small.pitch_angle = st.pitch_joint;
    info.big_small.imu_euler_yaw = st.imu_euler_yaw;
    info.big_small.imu_euler_pitch = st.imu_euler_pitch;
    info.big_small.imu_euler_roll = st.imu_euler_roll;
    info.big_small.roll_angle = st.roll_joint;   // 控制器运动学锁定 roll 角（与返回底盘/关节同一模型）
    return info;
}

// ============================================================================
// RobotControllerAdapter
// ============================================================================
RobotControllerAdapter::RobotControllerAdapter(bool simulate) : simulate_(simulate) {
    const RobotConfig& cfg = RobotConfig::instance();
    if (cfg.common.bigSmallYaw.mode != YawMode::ROLL_GIMBAL) {
        throw std::runtime_error(
            "rgr::RobotControllerAdapter: 只在 common.big_small_yaw.mode = roll_gimbal 时可用");
    }
    params_ = cfg.common.bigSmallYaw.rollGimbal;
    dt_control_ = params_.robotController.dtControl;
    // 子模组现场/仿真路径均固定使用 kCalibratedRoll 作为锁定 roll 角并据此标定 IMU
    if (std::fabs((double)params_.tf.rollLockedAngle - tcrg::device::kCalibratedRoll) > 1e-9) {
        throw std::runtime_error(
            "rgr::RobotControllerAdapter: roll_gimbal.tf.roll_locked_angle 必须等于子模组 "
            "kCalibratedRoll (0.0092934)；该值由子模组内部标定固定，不能另行配置");
    }
    rc_ = std::make_unique<tcrg::control::RobotController>();
    if (simulate_) {
        rc_->start_simulation({0.0, 0.0, 0.0});
    } else {
        rc_->start(params_.robotController.deviceName);
    }
}

RobotControllerAdapter::~RobotControllerAdapter() {
    if (!stopped_) stop();
}

RobotState RobotControllerAdapter::state() {
    RobotState s = toRobotState(rc_->getState(), params_.tf.rollLockedAngle);
    std::lock_guard<std::mutex> lock(takeover_mtx_);
    if (!has_takeover_ && s.raw.mpc.solution.has_value()) {
        takeover_big_ = s.yaw_big_joint;
        takeover_small_ = s.yaw_small_joint;
        takeover_pitch_ = s.pitch_joint;
        has_takeover_ = true;
    }
    return s;
}

ExtraInputInfo RobotControllerAdapter::sampleExtraInfo() {
    return toExtraInputInfo(state());
}

void RobotControllerAdapter::stop() {
    if (stopped_) return;
    stopped_ = true;
    if (!rc_) return;

    if (simulate_) {
        const auto final = rc_->stop();
        std::cout << "[RollGimbal] simulation stop: state=" << mpcStateName(final.state)
                  << " handover=" << handoverName(final.handover) << std::endl;
        return;
    }

    using Clock = std::chrono::steady_clock;
    const double roll = params_.tf.rollLockedAngle;
    const auto& lim = params_.robotController.targetLimits;
    const auto st0 = rc_->getState();
    const RobotState current = toRobotState(st0, roll);
    const bool can_control = current.raw.mpc.solution.has_value() || current.ready;

    if (can_control) {
        double tb = current.yaw_big_joint;
        double ts = current.yaw_small_joint;
        double tp = current.pitch_joint;
        {
            std::lock_guard<std::mutex> lock(takeover_mtx_);
            if (has_takeover_) {
                tb = takeover_big_;
                ts = takeover_small_;
                tp = takeover_pitch_;
            }
        }
        // 回程目标：大 yaw 取与当前吸收姿态最近的等效关节角，小 yaw / pitch 夹取到目标限位内。
        // 子模组控制器的大/小 yaw 为 raw 关节系、pitch 为吸收 pitch；回程物理关节角减去
        // absorb_delta_* 后换算为控制器目标：大 yaw 世界目标 = base_yaw + 物理关节角 − Δ_big。
        const double cb = current.yaw_big_joint;
        const double target_big = cb + std::remainder(tb - cb, 2.0 * M_PI);
        ts = std::clamp(ts, lim.smallYawMin, lim.smallYawMax);
        tp = std::clamp(tp, lim.pitchMin, lim.pitchMax);
        const double cs = current.yaw_small_joint;
        const double cp = current.pitch_joint;
        constexpr int kPoints = 150;   // 1.5 s 回程（10 ms 点间隔）
        std::vector<double> big((size_t)kPoints), small((size_t)kPoints), pitch((size_t)kPoints);
        for (int i = 0; i < kPoints; ++i) {
            const double u = (double)(i + 1) / (double)kPoints;
            const double w = u * u * (3.0 - 2.0 * u);   // smoothstep：起止速度为零
            const double joint_world = cb + (target_big - cb) * w;
            big[(size_t)i] = current.controller_base_yaw + joint_world - current.absorb_delta_big;
            small[(size_t)i] = std::clamp(cs + (ts - cs) * w - current.absorb_delta_small,
                                          lim.smallYawMin, lim.smallYawMax);
            pitch[(size_t)i] = std::clamp(cp + (tp - cp) * w - current.absorb_delta_pitch,
                                          lim.pitchMin, lim.pitchMax);
        }
        rc_->set_capture_control(false, false);
        rc_->set_targets(big, small, pitch);

        // 闭环等待静止：位置/速度容差（取子模组联动示例的停稳判据）连续保持 250 ms
        constexpr double kPosTolBig = 0.022, kPosTolSmall = 0.024, kPosTolPitch = 0.015;
        constexpr double kVelTolBig = 0.14, kVelTolSmall = 0.25, kVelTolPitch = 0.25;
        const auto begin = Clock::now();
        bool settled = false;
        bool settle_started = false;
        Clock::time_point settle_begin;
        while (Clock::now() - begin < std::chrono::seconds(6)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            const auto snap = rc_->getState();
            if (snap.mpc.state != tcrg::control::MpcState::Active) break;
            const RobotState s = toRobotState(snap, roll);
            const double eb = std::fabs(std::remainder(s.yaw_big_joint - target_big, 2.0 * M_PI));
            const double es = std::fabs(s.yaw_small_joint - ts);
            const double ep = std::fabs(s.pitch_joint - tp);
            const bool ok = eb <= kPosTolBig && es <= kPosTolSmall && ep <= kPosTolPitch &&
                            std::fabs(s.yaw_big_velocity) <= kVelTolBig &&
                            std::fabs(s.yaw_small_velocity) <= kVelTolSmall &&
                            std::fabs(s.pitch_velocity) <= kVelTolPitch;
            if (ok) {
                if (!settle_started) {
                    settle_started = true;
                    settle_begin = Clock::now();
                }
                if (Clock::now() - settle_begin >= std::chrono::milliseconds(250)) {
                    settled = true;
                    break;
                }
            } else {
                settle_started = false;
            }
        }
        if (settled) {
            std::cout << "[RollGimbal] 已回到接管姿态并确认静止，开始交还设备。" << std::endl;
        } else {
            std::cout << "[RollGimbal] 警告：回程未在时限内确认静止，仍请求交还；"
                         "请立即核实电控状态。" << std::endl;
        }
    } else {
        std::cout << "[RollGimbal] 控制器未见有效反馈，直接请求停止/交还。" << std::endl;
    }

    rc_->set_capture_control(false, false);
    const auto final = rc_->stop();
    std::cout << "[RollGimbal] stop: state=" << mpcStateName(final.state)
              << " handover=" << handoverName(final.handover)
              << (final.message.empty() ? std::string() : (" message=" + final.message))
              << std::endl;
}

}  // namespace rgr
