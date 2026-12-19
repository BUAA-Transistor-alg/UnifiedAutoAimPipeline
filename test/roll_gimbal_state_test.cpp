// roll_gimbal_state_test.cpp — ROLL_GIMBAL 配置解析与状态转换自测（无需硬件/相机）
//
// 覆盖：
//   1) config/robots/Sentry2.yaml 解析为 mode = ROLL_GIMBAL，roll_gimbal 分支字段正确；
//   2) toRobotState：底盘姿态直接取子模组返回的 State::chassis（base_yaw、slope_angle、
//      slope_direction），按 R0 = R_G(λ, γ)·Rz(ψ) 分解为 TF 的 ZXY 欧拉角，误差 < 1e-9 rad；
//      报告关节与速度取 mpc.solution->angle / velocity；roll 取运动学锁定 roll 角；
//   3) 无解算时退回标定后的原始关节，底盘位姿不使用原始 IMU 自行反解；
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
    double raw_roll = 0.024;     // 原始 MCU roll 反馈（与控制器运动学锁定 roll 不同）
    double raw_small = 0.21;
    double raw_pitch = -0.22;
    double raw_vsmall = 0.03;
    double raw_vpitch = -0.05;
    tcrg::device::ImuMeasurement raw_imu{0.70, 0.05, -0.02, 0.0, 0.0, 0.0};
    tcrg::device::JointMeasurement raw_joints;
    // 返回的底盘滤波数据（State::chassis / solution->chassis）
    tcrg::control::MpcChassisFilter chassis;
};

Setup makeSetup() {
    Setup s{};
    s.chassis.valid = true;
    s.chassis.base_yaw = 0.47;
    s.chassis.slope_angle = 0.12;
    s.chassis.slope_direction = 0.35;
    s.chassis.base_yaw_rate = 0.21;
    s.chassis.base_yaw_acceleration = -0.15;
    s.chassis.raw_base_yaw_rate = 0.23;
    const double raw_angle[4] = {0.0, s.raw_roll, s.raw_small, s.raw_pitch};
    const double raw_vel[4] = {0.0, 0.0, s.raw_vsmall, s.raw_vpitch};
    for (int i = 0; i < 4; ++i) {
        s.raw_joints.angle[i] = raw_angle[i];
        s.raw_joints.velocity[i] = raw_vel[i];
    }
    return s;
}

// 返回底盘数据 → TF chassis 节点的 ZXY 欧拉角：chassis = R_G(λ, γ) = Rz(γ)·Ry(λ)·Rz(−γ)；
// base_yaw 由 yaw_big 节点 ψ_big = base_yaw + θ_big 体现。
void returnedChassisZxy(const tcrg::control::MpcChassisFilter& chassis,
                        double& yaw, double& pitch, double& roll) {
    const double slope = chassis.slope_angle;
    const double direction = chassis.slope_direction;
    const Mat3 R_G = mul(rotZ(direction), mul(rotY(slope), rotZ(-direction)));
    toZxy(R_G, yaw, pitch, roll);
}

void calibratedImuEuler(const Setup& s, double& yaw, double& pitch, double& roll) {
    tcrg::device::ImuMeasurement imu = s.raw_imu;
    tcrg::device::JointMeasurement joints = s.raw_joints;
    tcrg::device::calibrate_measurement(imu, joints);
    yaw = imu.euler_yaw;
    pitch = imu.euler_pitch;
    roll = imu.euler_roll;
}

tcrg::control::RobotController::State makeReportedState(const Setup& s, double raw_big,
                                                        double yaw_small, double pitch_joint,
                                                        bool with_solution) {
    tcrg::control::RobotController::State st;
    st.mcu.valid = true;
    st.mcu.angle = {raw_big, s.raw_roll, s.raw_small, s.raw_pitch};
    st.mcu.velocity = {0.0, 0.0, s.raw_vsmall, s.raw_vpitch};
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
        sol.base_yaw = s.chassis.base_yaw;
        sol.base_yaw_rate = s.chassis.base_yaw_rate;
        sol.slope_angle = s.chassis.slope_angle;
        sol.slope_direction = s.chassis.slope_direction;
        sol.world_big_yaw = s.chassis.base_yaw + raw_big;
        sol.chassis = s.chassis;
        st.chassis = s.chassis;
        // PoseTracker 吸收关节角（顺序大 yaw、roll、小 yaw、pitch）；与控制器 raw 关节角
        // 故意取不同值，验证本项目使用吸收角并通过 absorb_delta_* 换算回控制器 raw 目标。
        st.chassis.absorbed_angle = {raw_big + 0.03, tcrg::device::kCalibratedRoll,
                                     yaw_small - 0.02, pitch_joint};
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

    // ── 2. 有解算：底盘取返回 State::chassis，关节取 solution->angle / velocity ──
    const double big = 0.3, small = 0.2;
    Setup s = makeSetup();
    const auto st_sol = makeReportedState(s, big, small, 0.123, /*with_solution=*/true);
    const rgr::RobotState rs = rgr::toRobotState(st_sol, tcrg::device::kCalibratedRoll);
    double exp_yaw = 0.0, exp_pitch = 0.0, exp_roll = 0.0;
    returnedChassisZxy(s.chassis, exp_yaw, exp_pitch, exp_roll);
    check(rs.valid && rs.ready && !rs.simulated, "状态 valid/ready 来自 MCU+IMU");
    check(std::fabs(exp_pitch) > 1e-3 && std::fabs(exp_roll) > 1e-3,
          "返回底盘含非零坡度（测试覆盖斜坡姿态）");
    check(near(rs.info_chassis_yaw, exp_yaw, 1e-9) && near(rs.info_chassis_pitch, exp_pitch, 1e-9) &&
              near(rs.info_chassis_roll, exp_roll, 1e-9),
          "chassis 节点取返回 R_G(λ, γ) 的 ZXY 分解（坡面倾斜）", 1e-9,
          rs.info_chassis_pitch, exp_pitch);
    check(near(rs.yaw_big_joint, big + 0.03, 1e-12) &&
              near(rs.yaw_small_joint, small - 0.02, 1e-12) &&
              near(rs.pitch_joint, 0.123, 1e-12),
          "报告关节取 PoseTracker 吸收关节角（大/小 yaw、pitch）");
    check(near(rs.absorb_delta_big, 0.03, 1e-12) &&
              near(rs.absorb_delta_small, -0.02, 1e-12) &&
              near(rs.absorb_delta_pitch, 0.0, 1e-12),
          "absorb_delta_* = 吸收关节角 − 控制器 raw 关节角", 1e-12,
          rs.absorb_delta_big, 0.03);
    check(near(rs.roll_joint, tcrg::device::kCalibratedRoll, 1e-12) &&
              near(rs.raw.mcu.angle[1], 0.024, 1e-12),
          "roll_joint = 控制器运动学锁定 roll（原始 MCU roll 保留在 raw 中）", 1e-12,
          rs.roll_joint, tcrg::device::kCalibratedRoll);
    check(near(rs.yaw_big_velocity, 0.11, 1e-12) && near(rs.yaw_small_velocity, -0.22, 1e-12) &&
              near(rs.pitch_velocity, 0.33, 1e-12),
          "关节速度取 solution->velocity");
    double imu_yaw = 0.0, imu_pitch = 0.0, imu_roll = 0.0;
    calibratedImuEuler(s, imu_yaw, imu_pitch, imu_roll);
    check(near(rs.imu_euler_yaw, imu_yaw, 1e-12) && near(rs.imu_euler_pitch, imu_pitch, 1e-12) &&
              near(rs.imu_euler_roll, imu_roll, 1e-12),
          "标定后 IMU 欧拉角与 field_calibration 一致（仅用于显示/记录）", 1e-12,
          rs.imu_euler_roll, imu_roll);
    check(near(rs.controller_base_yaw, s.chassis.base_yaw, 1e-12),
          "controller_base_yaw 取返回 State::chassis.base_yaw（大 yaw 世界系换算基准）", 1e-12,
          rs.controller_base_yaw, s.chassis.base_yaw);
    check(near(rs.yaw_big_azimuth, s.chassis.base_yaw + big + 0.03, 1e-12) &&
              near(rs.yaw_small_azimuth, s.chassis.base_yaw + big + small + 0.01, 1e-12),
          "世界大/小 yaw = base_yaw + 吸收 θ_big (+吸收 θ_small)");
    const double base0 = s.chassis.base_yaw + s.chassis.base_yaw_rate * 0.01 +
                         0.5 * s.chassis.base_yaw_acceleration * 0.01 * 0.01;
    const double base19 = s.chassis.base_yaw + s.chassis.base_yaw_rate * 0.20 +
                          0.5 * s.chassis.base_yaw_acceleration * 0.20 * 0.20;
    const double ab = rs.absorb_delta_big, as = rs.absorb_delta_small;
    check(rs.pred_big_azimuth_seq.size() == 20 &&
              near(rs.pred_big_azimuth_seq[0], base0 + 20.0 + ab, 1e-12) &&
              near(rs.pred_big_azimuth_seq[19], base19 + 39.0 + ab, 1e-12),
          "pred_big_azimuth_seq = base_yaw 外推 + predicted 大 yaw + 吸收偏差");
    check(near(rs.pred_small_azimuth_seq[0], base0 + 20.0 + 0.0 + ab + as, 1e-12) &&
              near(rs.pred_small_azimuth_seq[19], base19 + 39.0 + 0.38 + ab + as, 1e-12),
          "pred_small_azimuth_seq = base_yaw 外推 + pred big/small + 吸收偏差");
    check(near(rs.ref_small_azimuth_seq[0], base0 + 10.0 + 0.0 + ab + as, 1e-12) &&
              near(rs.ref_small_azimuth_seq[19], base19 + 29.0 + 0.19 + ab + as, 1e-12),
          "ref_small_azimuth_seq = base_yaw 外推 + target big/small + 吸收偏差");
    check(rs.tracking_switch == 1 && rs.color == 1, "MCU 状态位透传");

    // ExtraInputInfo：只填 big_small 包
    const ExtraInputInfo info = rgr::toExtraInputInfo(rs);
    check(!info.single.valid() && info.currentPackValid(YawMode::ROLL_GIMBAL),
          "ExtraInputInfo 只填 big_small 包（single 保持 NaN）");
    check(near(info.big_small.yaw_big_pos, rgr::wrapToPi(s.chassis.base_yaw + big + 0.03), 1e-12) &&
              near(info.big_small.yaw_small_pos, small - 0.02, 1e-12) &&
              near(info.big_small.pitch_angle, 0.123, 1e-12) &&
              near(info.big_small.roll_angle, tcrg::device::kCalibratedRoll, 1e-12),
          "big_small 包装填吸收世界大 yaw、小 yaw 关节与锁定 roll", 1e-12,
          info.big_small.roll_angle, tcrg::device::kCalibratedRoll);
    check(near(info.chassis_yaw, exp_yaw, 1e-9) && near(info.chassis_pitch, exp_pitch, 1e-9) &&
              near(info.chassis_roll, exp_roll, 1e-9),
          "ExtraInputInfo 底盘位姿取返回数值");

    // ── 2b. 返回数据与 TF 链一致性：返回底盘位姿 + 返回关节 + 运动学锁定 roll
    //        组合出的 head 姿态等于标定 IMU 姿态（控制器运动学模型与 TF 完全同链）──
    {
        const double lock = tcrg::device::kCalibratedRoll;
        const double c_big = 0.4, c_small = 0.2, raw_pitch = -0.22;
        const auto cal_pitch = tcrg::device::calibrated_pitch(c_small, raw_pitch, 0.0, 0.0);
        tcrg::control::MpcChassisFilter chassis;
        chassis.valid = true;
        chassis.base_yaw = 0.47;
        chassis.slope_angle = 0.12;
        chassis.slope_direction = 0.35;
        const Mat3 R0 = mul(rotZ(chassis.slope_direction),
                            mul(rotY(chassis.slope_angle),
                                rotZ(chassis.base_yaw - chassis.slope_direction)));
        const Mat3 B = mul(rotZ(c_big), mul(rotY(lock),
                            mul(rotZ(c_small), rotX(cal_pitch.angle))));
        double imu_yaw = 0.0, imu_pitch = 0.0, imu_roll = 0.0;
        toZxy(mul(R0, B), imu_yaw, imu_pitch, imu_roll);
        // 反推原始 IMU roll，使 field_calibration 后得到上面的标定 IMU 姿态
        const double cos_pitch = std::cos(imu_pitch);
        const double delta = (std::sin(lock) * std::cos(c_small) -
                              std::sin(cal_pitch.roll_projection)) / cos_pitch;
        const double raw_roll_euler =
            std::asin(std::max(-1.0, std::min(1.0, std::sin(imu_roll) - delta)));
        // 控制器 raw 大 yaw 与吸收大 yaw 不同；IMU 姿态按吸收关节角构造
        const double raw_big = c_big - 0.025;
        chassis.absorbed_angle = {c_big, lock, c_small, cal_pitch.angle};
        tcrg::control::RobotController::State st;
        st.mcu.valid = true;
        st.mcu.angle = {raw_big, 0.024, c_small, raw_pitch};
        st.imu.valid = true;
        st.imu.euler_yaw = imu_yaw;
        st.imu.euler_pitch = imu_pitch;
        st.imu.euler_roll = raw_roll_euler;
        st.mpc.state = tcrg::control::MpcState::Active;
        st.chassis = chassis;
        tcrg::control::MpcSolution sol;
        sol.angle = {raw_big, c_small, cal_pitch.angle};
        sol.base_yaw = chassis.base_yaw;
        sol.slope_angle = chassis.slope_angle;
        sol.slope_direction = chassis.slope_direction;
        sol.chassis = chassis;
        st.mpc.solution = sol;
        const rgr::RobotState rc = rgr::toRobotState(st, lock);
        check(near(rc.imu_euler_yaw, imu_yaw, 1e-9) && near(rc.imu_euler_pitch, imu_pitch, 1e-9) &&
                  near(rc.imu_euler_roll, imu_roll, 1e-9),
              "返回数据一致性前置：标定 IMU 与构造一致", 1e-9, rc.imu_euler_roll, imu_roll);
        check(near(rc.yaw_big_joint, c_big, 1e-12) && near(rc.absorb_delta_big, 0.025, 1e-12) &&
                  near(rc.raw.mpc.solution->angle[0], raw_big, 1e-12),
              "本项目关节取吸收大 yaw，absorb_delta 为吸收与 raw 之差", 1e-12,
              rc.yaw_big_joint, c_big);
        const Mat3 R_tf = mul(zxy(rc.info_chassis_yaw, rc.info_chassis_pitch, rc.info_chassis_roll),
                              mul(rotZ(rc.yaw_big_azimuth),
                                  mul(rotY(rc.roll_joint),
                                      mul(rotZ(rc.yaw_small_joint), rotX(rc.pitch_joint)))));
        const Mat3 R_imu = zxy(rc.imu_euler_yaw, rc.imu_euler_pitch, rc.imu_euler_roll);
        double max_diff = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                max_diff = std::max(max_diff, std::fabs(R_tf.m[i][j] - R_imu.m[i][j]));
        check(max_diff < 1e-9,
              "TF head = R_G · Rz(ψ_big) · Ry(roll) · Rz(θ_small) · Rx(pitch) = 标定 IMU 姿态",
              1e-9, max_diff, 0.0);
        const Mat3 R_bad = mul(zxy(rc.info_chassis_yaw, rc.info_chassis_pitch, rc.info_chassis_roll),
                               mul(rotZ(rc.yaw_big_azimuth),
                                   mul(rotY(0.024),
                                       mul(rotZ(rc.yaw_small_joint), rotX(rc.pitch_joint)))));
        double bad_diff = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                bad_diff = std::max(bad_diff, std::fabs(R_bad.m[i][j] - R_imu.m[i][j]));
        check(bad_diff > 1e-3, "TF roll 使用运动学锁定角（原始 MCU roll 会偏离标定 IMU）", 1e-3,
              bad_diff, 0.0);
    }

    // ── 3. 无解算：关节退回标定后的原始关节；无返回底盘数据时不自行反解 ──
    const double calibrated_pitch_value =
        tcrg::device::calibrated_pitch(s.raw_small, s.raw_pitch, s.raw_vsmall, s.raw_vpitch).angle;
    const auto st_raw = makeReportedState(s, 0.31, 0.0, 0.0, /*with_solution=*/false);
    const rgr::RobotState rs2 = rgr::toRobotState(st_raw, tcrg::device::kCalibratedRoll);
    check(!st_raw.chassis.valid && near(st_raw.chassis.base_yaw, 0.0, 1e-12),
          "无解算的返回状态不含底盘滤波数据");
    check(near(rs2.yaw_big_joint, 0.31, 1e-12) && near(rs2.yaw_small_joint, s.raw_small, 1e-12) &&
              near(rs2.pitch_joint, calibrated_pitch_value, 1e-12),
          "无解算时报告关节 = 标定后的原始关节", 1e-12, rs2.pitch_joint, calibrated_pitch_value);
    check(near(rs2.info_chassis_yaw, 0.0, 1e-12) && near(rs2.info_chassis_pitch, 0.0, 1e-12) &&
              near(rs2.info_chassis_roll, 0.0, 1e-12) &&
              near(rs2.controller_base_yaw, 0.0, 1e-12),
          "无解算时底盘位姿取返回默认值（不由原始 IMU 自行反解）", 1e-12,
          rs2.info_chassis_yaw, 0.0);
    check(rs2.pred_big_azimuth_seq.empty() && rs2.ref_small_azimuth_seq.empty(),
          "无解算时预测/参考序列为空");

    // ── 3b. 强制控制：反馈缺失但子模组仍 Active 并发布解算时，关节与底盘位姿
    //        取返回数据，roll 取传入的运动学锁定角 ──
    {
        Setup s3 = makeSetup();
        s3.chassis.base_yaw = 0.31;
        s3.chassis.slope_angle = -0.08;
        s3.chassis.slope_direction = -0.22;
        s3.chassis.absorbed_angle = {0.25, 0.005, -0.15, 0.06};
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
        sol.base_yaw = s3.chassis.base_yaw;
        sol.slope_angle = s3.chassis.slope_angle;
        sol.slope_direction = s3.chassis.slope_direction;
        sol.world_big_yaw = s3.chassis.base_yaw + 0.25;
        sol.chassis = s3.chassis;
        st_force.chassis = s3.chassis;
        st_force.mpc.solution = sol;
        const rgr::RobotState rs3 = rgr::toRobotState(st_force, 0.005);
        double e3_yaw = 0.0, e3_pitch = 0.0, e3_roll = 0.0;
        returnedChassisZxy(s3.chassis, e3_yaw, e3_pitch, e3_roll);
        check(!rs3.valid && !rs3.ready && !rs3.simulated,
              "强制控制无反馈：valid/ready/simulated 为 false");
        check(near(rs3.yaw_big_joint, 0.25, 1e-12) && near(rs3.yaw_small_joint, -0.15, 1e-12) &&
                  near(rs3.pitch_joint, 0.06, 1e-12),
              "强制控制无反馈：报告关节取 Active 解算的吸收关节角");
        check(near(rs3.roll_joint, 0.005, 1e-12),
              "强制控制无反馈：roll = 吸收 roll（运动学锁定角）", 1e-12, rs3.roll_joint, 0.005);
        check(near(rs3.info_chassis_yaw, e3_yaw, 1e-9) &&
                  near(rs3.info_chassis_pitch, e3_pitch, 1e-9) &&
                  near(rs3.info_chassis_roll, e3_roll, 1e-9) &&
                  near(rs3.controller_base_yaw, s3.chassis.base_yaw, 1e-12),
              "强制控制无反馈：底盘位姿取返回 chassis（含坡度）", 1e-9,
              rs3.info_chassis_yaw, e3_yaw);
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