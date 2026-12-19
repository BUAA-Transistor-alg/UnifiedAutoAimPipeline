// roll_gimbal_state_test.cpp — ROLL_GIMBAL 配置解析与状态反解自测（无需硬件/相机）
//
// 覆盖：
//   1) config/robots/Sentry2.yaml 解析为 mode = ROLL_GIMBAL，roll_gimbal 分支字段正确；
//   2) toRobotState：由 MCU 原始关节 + 原始头部 IMU（经子模组 field_calibration 标定）与
//      报告关节反解底盘姿态，底盘 ZXY 欧拉角与构造值一致（误差 < 1e-9 rad）；
//   3) 报告关节优先取 mpc.solution->angle；无解算时退回标定后的原始关节；
//   4) pred/ref 序列到世界虚拟方位角的换算（行 i 对应 (i+1)*10 ms）；
//   5) toExtraInputInfo 只填 big_small 包（single 包保持 NaN），底盘位姿与关节角一致。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "common/RobotConfig.h"
#include "common/RollGimbal/RobotStateForRollGimbal.h"
#include "common/RollGimbal/RollGimbalKinematics.h"
#include "device_ipc/field_calibration.hpp"

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what, double tol = 0.0, double got = 0.0,
           double expect = 0.0) {
    std::cout << (ok ? "  [ok]   " : "  [FAIL] ") << what;
    if (tol > 0.0) {
        std::printf(" (got %.9f expect %.9f tol %.3g)", got, expect, tol);
    }
    std::cout << std::endl;
    if (!ok) ++g_fail;
}
bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

struct Mat3 { double m[3][3]{}; };
Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) r.m[i][j] += a.m[i][k] * b.m[k][j];
    return r;
}
Mat3 rotZ(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return Mat3{{{c, -s, 0}, {s, c, 0}, {0, 0, 1}}};
}
Mat3 rotY(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return Mat3{{{c, 0, s}, {0, 1, 0}, {-s, 0, c}}};
}
Mat3 rotX(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return Mat3{{{1, 0, 0}, {0, c, -s}, {0, s, c}}};
}
Mat3 zxy(double yaw, double pitch, double roll) {
    return mul(rotZ(yaw), mul(rotX(pitch), rotY(roll)));
}
void toZxy(const Mat3& R, double& yaw, double& pitch, double& roll) {
    pitch = std::asin(std::max(-1.0, std::min(1.0, R.m[2][1])));
    yaw = std::atan2(-R.m[0][1], R.m[1][1]);
    roll = std::atan2(-R.m[2][0], R.m[2][2]);
}

struct Setup {
    double raw_big, raw_roll, raw_small, raw_pitch;
    double raw_vbig, raw_vroll, raw_vsmall, raw_vpitch;
    double cal_pitch;
    tcrg::device::ImuMeasurement raw_imu;
    tcrg::device::JointMeasurement raw_joints;
    // 期望的“标定后 IMU 欧拉角”
    double imu_yaw, imu_pitch, imu_roll;
};

// 构造原始 MCU/IMU：给定报告关节（big, small, pitch）与期望底盘 ZXY 欧拉角，
// 反推原始 IMU 欧拉角，使 calibrate_measurement 后 R_imu == R_chassis · B(q_report)。
Setup makeRaw(double yaw_big, double yaw_small, double pitch_joint,
              double chassis_yaw, double chassis_pitch, double chassis_roll,
              double raw_small, double raw_pitch, double raw_vsmall, double raw_vpitch) {
    Setup s{};
    s.raw_big = 0.0;       // 大 yaw 原始角只用于标定（标定不改它）；这里等于报告值另行设置
    s.raw_roll = 0.024;    // 原始 roll 约 +0.024 rad
    s.raw_small = raw_small;
    s.raw_pitch = raw_pitch;
    s.raw_vbig = 0.0;
    s.raw_vroll = 0.0;
    s.raw_vsmall = raw_vsmall;
    s.raw_vpitch = raw_vpitch;
    const auto p = tcrg::device::calibrated_pitch(raw_small, raw_pitch, raw_vsmall, raw_vpitch);
    s.cal_pitch = p.angle;
    // R_imu = R_chassis · B(q_report)，其中 roll 用控制器反馈的真实 roll 关节角（raw_roll），
    // 不使用标定固定角 kCalibratedRoll
    const Mat3 B = mul(rotZ(yaw_big), mul(rotY(s.raw_roll),
                                         mul(rotZ(yaw_small), rotX(pitch_joint))));
    const Mat3 H = mul(zxy(chassis_yaw, chassis_pitch, chassis_roll), B);
    double hy = 0, hp = 0, hr = 0;
    toZxy(H, hy, hp, hr);
    s.imu_yaw = hy;
    s.imu_pitch = hp;
    s.imu_roll = hr;
    // 反推原始 IMU roll：calibrate_measurement 的修正量只依赖标定后 pitch 与 raw small yaw
    const double c = std::cos(hp);
    const double delta = (std::sin(tcrg::device::kCalibratedRoll) * std::cos(raw_small) -
                          std::sin(p.roll_projection)) / c;
    const double raw_roll_euler = std::asin(std::max(-1.0, std::min(1.0, std::sin(hr) - delta)));
    s.raw_imu = {hy, hp, raw_roll_euler, 0.0, 0.0, 0.0};
    s.raw_joints = {};
    const double raw_angle[4] = {0.0, s.raw_roll, raw_small, raw_pitch};
    const double raw_vel[4] = {0.0, 0.0, raw_vsmall, raw_vpitch};
    for (int i = 0; i < 4; ++i) {
        s.raw_joints.angle[i] = raw_angle[i];
        s.raw_joints.velocity[i] = raw_vel[i];
    }
    return s;
}

tcrg::control::RobotController::State makeReportedState(const Setup& s, double raw_big,
                                                        double yaw_small, double pitch_joint,
                                                        bool with_solution) {
    tcrg::control::RobotController::State st;
    st.mcu.valid = true;
    st.mcu.angle = {raw_big, s.raw_roll, s.raw_small, s.raw_pitch};
    st.mcu.velocity = {s.raw_vbig, s.raw_vroll, s.raw_vsmall, s.raw_vpitch};
    st.mcu.temperature = {40, 40, 40, 40};
    st.mcu.color = 1;
    st.mcu.tracking_switch = 1;
    st.mcu.focus_distance = 3.5;
    st.imu.valid = true;
    st.imu.euler_yaw = s.raw_imu.euler_yaw;
    st.imu.euler_pitch = s.raw_imu.euler_pitch;
    st.imu.euler_roll = s.raw_imu.euler_roll;
    st.mpc.state = tcrg::control::MpcState::Active;
    st.mpc.simulated = false;
    st.mpc.frequency_hz = 199.5;
    if (with_solution) {
        tcrg::control::MpcSolution sol;
        sol.frame_id = 7;
        sol.sequence_id = 3;
        sol.offset_ticks = 11;
        sol.angle = {raw_big, yaw_small, pitch_joint};
        sol.velocity = {0.11, -0.22, 0.33};
        sol.torque = {0.1, 0.2, 0.3};
        sol.limit_flags = 0;
        sol.base_yaw = 0.47;   // 子模组底盘反解 yaw（大 yaw 世界系目标换算基准）
        sol.world_big_yaw = 0.47 + raw_big;
        for (int i = 0; i < 20; ++i) {
            sol.target_window[(size_t)i] = {10.0 + i, 0.01 * i, -0.1 + 0.001 * i};
            sol.predicted_angle[(size_t)i] = {20.0 + i, 0.02 * i, -0.2 + 0.002 * i};
        }
        st.mpc.solution = sol;
    }
    return st;
}
} // namespace

int main() {
    // ── 1. 配置解析 ──
    const RobotConfig cfg = RobotConfig::load("config/robots/Sentry2.yaml");
    check(cfg.common.bigSmallYaw.mode == YawMode::ROLL_GIMBAL, "Sentry2.yaml mode = roll_gimbal");
    check(cfg.common.bigSmallYaw.rollGimbalPresent && !cfg.common.bigSmallYaw.singlePresent &&
              !cfg.common.bigSmallYaw.bigSmallPresent,
          "Sentry2.yaml 仅提供 roll_gimbal 分支");
    const auto& rg = cfg.common.bigSmallYaw.rollGimbal;
    check(near(cfg.common.dtControl(), 0.01, 1e-12), "dt_control = 0.01", 1e-12,
          cfg.common.dtControl(), 0.01);
    check(near(rg.tf.rollLockedAngle, tcrg::device::kCalibratedRoll, 1e-12),
          "roll_locked_angle = 子模组 kCalibratedRoll", 1e-12, rg.tf.rollLockedAngle,
          tcrg::device::kCalibratedRoll);
    check(near(rg.robotController.targetLimits.smallYawMin, -0.9822, 1e-12) &&
              near(rg.robotController.targetLimits.smallYawMax, 0.9346, 1e-12) &&
              near(rg.robotController.targetLimits.pitchMin, -0.4256, 1e-12) &&
              near(rg.robotController.targetLimits.pitchMax, 0.1530, 1e-12),
          "target_limits 与子模组 field_limits 一致");
    check(near(rg.tf.bigYawOffsetZ, 0.115, 1e-6) && near(rg.tf.rollOffsetY, 0.09, 1e-6) &&
              near(rg.tf.rollOffsetZ, 0.039, 1e-6) && near(rg.tf.smallYawOffsetZ, 0.0521, 1e-6) &&
              near(rg.tf.pitchOffsetZ, 0.1579, 1e-6),
          "tf 关节偏移 = 子模组 joints 几何");
    check(cfg.common.sentryController.enabled &&
              cfg.common.sentryController.pitchScanMin >= rg.robotController.targetLimits.pitchMin &&
              cfg.common.sentryController.pitchScanMax <= rg.robotController.targetLimits.pitchMax,
          "Sentry2 哨兵扫描 pitch 范围落在 roll_gimbal pitch 行程内");

    // ── 2. 有解算：报告关节取 solution->angle，底盘反解等于构造值 ──
    const double big = 0.3, small = 0.2;
    const double raw_small = 0.21, raw_pitch = -0.22;
    const double v_small = 0.03, v_pitch = -0.05;
    Setup s = makeRaw(big, small, 0.123, 0.5, 0.08, -0.03, raw_small, raw_pitch, v_small, v_pitch);
    const auto st_sol = makeReportedState(s, 0.3, small, 0.123, /*with_solution=*/true);
    const rgr::RobotState rs = rgr::toRobotState(st_sol, tcrg::device::kCalibratedRoll);
    check(rs.valid && rs.ready && !rs.simulated, "状态 valid/ready 来自 MCU+IMU");
    check(near(rs.info_chassis_yaw, 0.5, 1e-9) && near(rs.info_chassis_pitch, 0.08, 1e-9) &&
              near(rs.info_chassis_roll, -0.03, 1e-9),
          "底盘 ZXY 欧拉角反解 = 构造值", 1e-9, rs.info_chassis_yaw, 0.5);
    check(near(rs.yaw_big_joint, big, 1e-12) && near(rs.yaw_small_joint, small, 1e-12) &&
              near(rs.pitch_joint, 0.123, 1e-12),
          "报告关节取 solution->angle");
    check(near(rs.roll_joint, 0.024, 1e-12), "roll_joint = 控制器反馈的真实 roll 关节角（mcu.angle[1]）",
          1e-12, rs.roll_joint, 0.024);
    check(near(rs.yaw_big_velocity, 0.11, 1e-12) && near(rs.yaw_small_velocity, -0.22, 1e-12) &&
              near(rs.pitch_velocity, 0.33, 1e-12),
          "关节速度取 solution->velocity");
    check(near(rs.imu_euler_roll, s.imu_roll, 1e-9), "标定后 IMU roll 与构造一致", 1e-9,
          rs.imu_euler_roll, s.imu_roll);
    check(near(rs.controller_base_yaw, 0.47, 1e-12),
          "controller_base_yaw 取子模组 solution->base_yaw（世界系大 yaw 换算基准）", 1e-12,
          rs.controller_base_yaw, 0.47);
    check(near(rs.yaw_big_azimuth, 0.5 + big, 1e-12) &&
              near(rs.yaw_small_azimuth, 0.5 + big + small, 1e-12),
          "虚拟世界方位角 = chassis_yaw + θ_big (+θ_small)");
    check(rs.pred_big_joint_seq.size() == 20 && near(rs.pred_big_joint_seq[0], 20.0, 1e-12) &&
              near(rs.pred_big_joint_seq[19], 39.0, 1e-12),
          "pred_big_joint_seq 取 predicted_angle 行 0 的大 yaw");
    check(near(rs.pred_small_azimuth_seq[0], 0.5 + 20.0 + 0.0, 1e-12) &&
              near(rs.pred_small_azimuth_seq[19], 0.5 + 39.0 + 0.38, 1e-12),
          "pred_small_azimuth_seq = chassis_yaw + pred big + pred small");
    check(near(rs.ref_small_azimuth_seq[0], 0.5 + 10.0 + 0.0, 1e-12) &&
              near(rs.ref_small_azimuth_seq[19], 0.5 + 29.0 + 0.19, 1e-12),
          "ref_small_azimuth_seq = chassis_yaw + target big + target small");
    check(rs.tracking_switch == 1 && rs.color == 1, "MCU 状态位透传");

    // ExtraInputInfo：只填 big_small 包
    const ExtraInputInfo info = rgr::toExtraInputInfo(rs);
    check(!info.single.valid() && info.currentPackValid(YawMode::ROLL_GIMBAL),
          "ExtraInputInfo 只填 big_small 包（single 保持 NaN）");
    check(near(info.big_small.yaw_big_pos, rgr::wrapToPi(big), 1e-12) &&
              near(info.big_small.yaw_small_pos, small, 1e-12) &&
              near(info.big_small.pitch_angle, 0.123, 1e-12) &&
              near(info.big_small.roll_angle, 0.024, 1e-12),
          "big_small 包装填报告关节与真实 roll 角", 1e-12, info.big_small.roll_angle, 0.024);
    check(near(info.chassis_yaw, 0.5, 1e-9) && near(info.chassis_pitch, 0.08, 1e-9) &&
              near(info.chassis_roll, -0.03, 1e-9),
          "ExtraInputInfo 底盘位姿");

    // ── 3. 无解算：报告关节退回标定后的原始关节，底盘仍与构造一致 ──
    //    标定后：big = raw_big, small = raw_small, pitch = calibrated_pitch(raw_small, raw_pitch)
    const auto raw_state = makeReportedState(s, 0.31, 0.0, 0.0, /*with_solution=*/false);
    const double calibrated_pitch_value =
        tcrg::device::calibrated_pitch(raw_small, raw_pitch, v_small, v_pitch).angle;
    // 用标定后关节构造 IMU：makeRaw 以 q_report = {0.31, raw_small, calibrated_pitch} 生成
    Setup s2 = makeRaw(0.31, raw_small, calibrated_pitch_value, -0.4, 0.02, 0.05,
                       raw_small, raw_pitch, v_small, v_pitch);
    const auto st_raw = makeReportedState(s2, 0.31, 0.0, 0.0, /*with_solution=*/false);
    const rgr::RobotState rs2 = rgr::toRobotState(st_raw, tcrg::device::kCalibratedRoll);
    check(near(rs2.yaw_big_joint, 0.31, 1e-12) && near(rs2.yaw_small_joint, raw_small, 1e-12) &&
              near(rs2.pitch_joint, calibrated_pitch_value, 1e-12),
          "无解算时报告关节 = 标定后的原始关节", 1e-12, rs2.pitch_joint, calibrated_pitch_value);
    check(near(rs2.info_chassis_yaw, -0.4, 1e-9) && near(rs2.info_chassis_pitch, 0.02, 1e-9) &&
              near(rs2.info_chassis_roll, 0.05, 1e-9),
          "无解算时底盘反解 = 构造值", 1e-9, rs2.info_chassis_yaw, -0.4);
    check(rs2.pred_big_joint_seq.empty() && rs2.ref_small_azimuth_seq.empty(),
          "无解算时预测/参考序列为空");
    check(near(rs2.controller_base_yaw, rs2.info_chassis_yaw, 1e-12),
          "无解算时 controller_base_yaw 回退 info_chassis_yaw", 1e-12,
          rs2.controller_base_yaw, rs2.info_chassis_yaw);

    // ── 3b. 强制控制：反馈缺失但子模组仍 Active 并发布解算时，报告关节与底盘 yaw
    //        取解算值，roll 回退配置值 ──
    {
        tcrg::control::RobotController::State st_force;
        st_force.mcu.valid = false;
        st_force.imu.valid = false;
        st_force.mpc.state = tcrg::control::MpcState::Active;
        st_force.mpc.simulated = false;
        st_force.mpc.frequency_hz = 199.0;
        tcrg::control::MpcSolution sol;
        sol.frame_id = 5;
        sol.sequence_id = 2;
        sol.angle = {0.25, -0.15, 0.06};
        sol.velocity = {0.01, 0.02, 0.03};
        sol.torque = {0.0, 0.0, 0.0};
        sol.base_yaw = 0.3;
        sol.world_big_yaw = 0.3 + 0.25;
        st_force.mpc.solution = sol;
        const rgr::RobotState rs3 = rgr::toRobotState(st_force, 0.005);
        check(!rs3.valid && !rs3.ready && !rs3.simulated,
              "强制控制无反馈：valid/ready/simulated 为 false");
        check(near(rs3.yaw_big_joint, 0.25, 1e-12) && near(rs3.yaw_small_joint, -0.15, 1e-12) &&
                  near(rs3.pitch_joint, 0.06, 1e-12),
              "强制控制无反馈：报告关节取 Active 解算的 solution->angle");
        check(near(rs3.roll_joint, 0.005, 1e-12),
              "强制控制无反馈：roll 回退 roll_fallback", 1e-12, rs3.roll_joint, 0.005);
        check(near(rs3.controller_base_yaw, 0.3, 1e-12) &&
                  near(rs3.info_chassis_yaw, 0.3, 1e-12),
              "强制控制无反馈：底盘 yaw 沿用 solution->base_yaw", 1e-12,
              rs3.info_chassis_yaw, 0.3);
    }

    // ── 4. 虚拟→实际关节换算与往返（与 adapter 使用同一头文件）──
    {
        const double r = tcrg::device::kCalibratedRoll;
        const double psi_v = 1.1, p_v = 0.08, big_j = 0.7;
        const rgr::JointAim j = rgr::virtualAimToJoints(psi_v, p_v, big_j, r);
        // 实际链方向 = Rz(θ_big)·Ry(r)·Rz(θ_s)·Rx(q_p)·e_y 应与虚拟方向 Rz(ψ_v)·Rx(p_v)·e_y 一致
        const double sp = std::sin(p_v), cp = std::cos(p_v);
        const double d_v[3] = {-std::sin(psi_v) * cp, std::cos(psi_v) * cp, sp};
        const double sq = std::sin(j.small_yaw), cq = std::cos(j.small_yaw);
        const double spp = std::sin(j.pitch), cpp = std::cos(j.pitch);
        const double v0[3] = {-sq * cpp, cq * cpp, spp};
        const double cr = std::cos(r), sr = std::sin(r);
        const double v1[3] = {cr * v0[0] + sr * v0[2], v0[1], -sr * v0[0] + cr * v0[2]};
        const double cb = std::cos(j.big_yaw), sb = std::sin(j.big_yaw);
        const double d_a[3] = {cb * v1[0] - sb * v1[1], sb * v1[0] + cb * v1[1], v1[2]};
        const double err = std::sqrt((d_v[0] - d_a[0]) * (d_v[0] - d_a[0]) +
                                     (d_v[1] - d_a[1]) * (d_v[1] - d_a[1]) +
                                     (d_v[2] - d_a[2]) * (d_v[2] - d_a[2]));
        check(err < 1e-12, "virtualAimToJoints 精确匹配虚拟指向", 1e-12, err, 0.0);
        const rgr::VirtualAim back = rgr::jointsToVirtualAim(j.big_yaw, j.small_yaw, j.pitch, r);
        check(near(back.total_yaw_joint, psi_v, 1e-9) && near(back.pitch, p_v, 1e-9),
              "jointsToVirtualAim 往返一致", 1e-9, back.total_yaw_joint, psi_v);
    }

    std::cout << (g_fail == 0 ? "\nALL PASS" : "\nFAILED: " + std::to_string(g_fail))
              << std::endl;
    return g_fail == 0 ? 0 : 1;
}
