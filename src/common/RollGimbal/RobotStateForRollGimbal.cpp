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

Mat3 transpose(const Mat3& a) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[j][i];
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

Mat3 rotX(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return Mat3{{{1.0, 0.0, 0.0}, {0.0, c, -s}, {0.0, s, c}}};
}

// 标定后的 IMU 欧拉角 → 旋转矩阵（ZXY）
Mat3 imuRotation(double yaw, double pitch, double roll) {
    return mul(rotZ(yaw), mul(rotX(pitch), rotY(roll)));
}

// 关节链 B(q) = Rz(θ_big)·Ry(r)·Rz(θ_small)·Rx(q_pitch)
Mat3 jointChainRotation(double big, double roll_locked, double small, double pitch) {
    return mul(rotZ(big), mul(rotY(roll_locked), mul(rotZ(small), rotX(pitch))));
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
    // roll 使用控制器反馈的真实关节角（MCU 原始 roll 位置）；无反馈（仿真）时用配置回退值
    s.roll_joint = st.mcu.valid ? st.mcu.angle[1] : roll_fallback;

    // ── 1. 原始 MCU 关节/IMU → 标定后关节与标定后 IMU 欧拉角（与子模组 field_calibration 一致）──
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

    // ── 2. 报告关节角：有解算取 solution->angle（大 yaw 连续多圈 / 小 yaw / 标定 pitch），
    //       否则取标定后的原始关节。子模组 RobotController 为强制控制：反馈缺失/异常时仍以
    //       最近有效状态继续解算并保持 Active，因此此时也以解算值为准；仅仿真无反馈时同理。 ──
    const bool have_solution = st.mpc.solution.has_value();
    const bool use_solution =
        have_solution && (s.ready || s.simulated ||
                          st.mpc.state == tcrg::control::MpcState::Active);
    if (use_solution) {
        const auto& sol = *st.mpc.solution;
        s.yaw_big_joint = sol.angle[0];
        s.yaw_small_joint = sol.angle[1];
        s.pitch_joint = sol.angle[2];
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

    // ── 3. 底盘姿态：R0 = R_imu · B(q)^T（构造上树头部姿态 == 标定 IMU 姿态）──
    if (s.ready) {
        const Mat3 R_imu = imuRotation(s.imu_euler_yaw, s.imu_euler_pitch, s.imu_euler_roll);
        const Mat3 B = jointChainRotation(s.yaw_big_joint, s.roll_joint,
                                          s.yaw_small_joint, s.pitch_joint);
        const Mat3 R0 = mul(R_imu, transpose(B));
        zxyFromRotation(R0, s.info_chassis_yaw, s.info_chassis_pitch, s.info_chassis_roll);
    } else if (have_solution) {
        // 反馈缺失（强制控制继续解算）：IMU 不可用，无法反解底盘；沿用子模组底盘反解 yaw，
        // 使世界方位角与大 yaw 目标换算基准保持一致。
        s.info_chassis_yaw = st.mpc.solution->base_yaw;
    }

    // ── 3b. 子模组底盘反解 yaw（大 yaw 世界系目标的换算基准；无解算时与 chassis_yaw 一致）──
    s.controller_base_yaw = have_solution ? st.mpc.solution->base_yaw : s.info_chassis_yaw;

    // ── 4. 虚拟世界方位角（本工程 TF 底盘系）──
    s.yaw_big_azimuth = s.info_chassis_yaw + s.yaw_big_joint;
    s.yaw_small_azimuth = s.yaw_big_azimuth + s.yaw_small_joint;

    // ── 5. MCU 状态位与 MPC 序列 ──
    s.tracking_switch = st.mcu.tracking_switch;
    s.color = st.mcu.color;
    if (have_solution) {
        const auto& sol = *st.mpc.solution;
        constexpr int kN = (int)tcrg::control::Trajectory{}.size();
        s.pred_big_joint_seq.resize(kN);
        s.pred_small_azimuth_seq.resize(kN);
        s.ref_small_azimuth_seq.resize(kN);
        for (int i = 0; i < kN; ++i) {
            s.pred_big_joint_seq[(size_t)i] = sol.predicted_angle[(size_t)i][0];
            s.pred_small_azimuth_seq[(size_t)i] =
                s.info_chassis_yaw + sol.predicted_angle[(size_t)i][0] +
                sol.predicted_angle[(size_t)i][1];
            s.ref_small_azimuth_seq[(size_t)i] =
                s.info_chassis_yaw + sol.target_window[(size_t)i][0] +
                sol.target_window[(size_t)i][1];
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
    // 复用 big_small 包（single 包保持 NaN）
    info.big_small.yaw_big_pos = wrapToPi(st.yaw_big_joint);
    info.big_small.yaw_small_pos = st.yaw_small_joint;
    info.big_small.pitch_angle = st.pitch_joint;
    info.big_small.imu_euler_yaw = st.imu_euler_yaw;
    info.big_small.imu_euler_pitch = st.imu_euler_pitch;
    info.big_small.imu_euler_roll = st.imu_euler_roll;
    info.big_small.roll_angle = st.roll_joint;   // 控制器反馈的真实 roll 关节角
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
    if (!has_takeover_ && (s.ready || (simulate_ && s.raw.mpc.solution.has_value()))) {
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
    const bool can_control = current.ready;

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
        // 回程目标：大 yaw 取与当前姿态最近的等效关节角，小 yaw / pitch 夹取到目标限位内。
        // 子模组大 yaw 目标为世界系方位角（psi_b = base_yaw + 关节角），这里用当前控制器
        // 底盘反解 yaw 把目标关节角换算为世界系方位角后下发；小 yaw / pitch 仍为关节角。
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
            big[(size_t)i] = current.controller_base_yaw + joint_world;
            small[(size_t)i] = std::clamp(cs + (ts - cs) * w, lim.smallYawMin, lim.smallYawMax);
            pitch[(size_t)i] = std::clamp(cp + (tp - cp) * w, lim.pitchMin, lim.pitchMax);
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
