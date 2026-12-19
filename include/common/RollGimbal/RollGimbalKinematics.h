// RollGimbalKinematics.h — ROLL_GIMBAL 构型（大 yaw + roll + 小 yaw + pitch）的
// 关节换算与虚拟指向定义（供云台输出、可视化与测试共用，唯一实现）。
//
// 约定（与子模组 TorqueControllerForRollGimbal 的动力学链一致）：
//   实际云台链（chassis 系 = 子模组 R_G(λ,γ)）：yaw_big(绕 z) -> roll(绕 y，运动学锁定 roll 角 r)
//     -> yaw_small(绕 z) -> pitch(绕 x) -> head
//   实际指向：d = Rz(ψ_big) · Ry(r) · Rz(θ_small) · Rx(q_pitch) · e_y（R_G 系）
//   其中 ψ_big = base_yaw + θ_big 是子模组世界大 yaw（TF yaw_big 节点角），θ_small 为小 yaw
//   关节角；r 由调用方传入控制器运动学锁定 roll 角（roll_locked_angle，= kCalibratedRoll）。
//   虚拟机体系：本工程解算器（GimbalSolver/SequencePredictor）给出的 yaw/pitch 是“虚拟”量：
//     d = Rz(ψ_small) · Rx(p_v) · e_y（R_G 系）
//   其中 ψ_small = ψ_big + θ_small 为小 yaw 输出世界方位角（item.yaw），p_v = 虚拟 pitch。
//
// 两个函数互为逆运算（cos(pitch)>0 范围内）：virtualAimToJoints 把解算结果换算为实际
// 关节目标（给定世界大 yaw ψ_big、小 yaw 世界角 ψ_small 与锁定 roll 角），jointsToVirtualAim
// 把实际关节角换算回虚拟指向（可视化复现需要的云台位姿用）。
#ifndef RGR_ROLL_GIMBAL_KINEMATICS_H
#define RGR_ROLL_GIMBAL_KINEMATICS_H

#include <algorithm>
#include <cmath>

namespace rgr {

struct VirtualAim {
    double total_yaw_joint = 0.0;   // ψ_small：世界小 yaw 方位角（R_G 系 / 子模组世界 yaw，rad）
    double pitch = 0.0;             // p_v：虚拟 pitch（rad）
};

struct JointAim {
    double big_yaw = 0.0;           // ψ_big：世界大 yaw（base_yaw + θ_big，rad）
    double small_yaw = 0.0;         // θ_small：相对 roll（rad）
    double pitch = 0.0;             // q_pitch：pitch 关节角（rad）
};

// 把 wrap 到 (-π, π]
inline double wrapToPi(double angle) {
    return std::remainder(angle, 2.0 * M_PI);
}

// 虚拟指向 → 实际关节角（给定世界大 yaw ψ_big 与运动学锁定 roll 角 roll_joint；total_yaw 为世界小 yaw）
inline JointAim virtualAimToJoints(double total_yaw_joint, double pitch,
                                   double big_yaw_joint, double roll_joint) {
    const double sp = std::sin(pitch);
    const double cp = std::cos(pitch);
    const double dyaw = total_yaw_joint - big_yaw_joint;
    // Rz(-θ_big) · d = Rz(ψ_v − θ_big) · Rx(p_v) · e_y
    const double rx = -std::sin(dyaw) * cp;
    const double ry = std::cos(dyaw) * cp;
    const double rz = sp;
    // w = Ry(-r) · Rz(-θ_big) · d：需要 Ry(r) · w = Rz(-θ_big)·d ⇒ w = Ry(-r)·...
    const double cr = std::cos(roll_joint);
    const double sr = std::sin(roll_joint);
    const double wx = cr * rx - sr * rz;
    const double wy = ry;
    const double wz = sr * rx + cr * rz;
    JointAim out;
    out.big_yaw = big_yaw_joint;
    out.small_yaw = std::atan2(-wx, wy);
    out.pitch = std::asin(std::clamp(wz, -1.0, 1.0));
    return out;
}

// 实际关节角 → 虚拟指向
inline VirtualAim jointsToVirtualAim(double big_yaw_joint, double small_yaw_joint,
                                     double pitch_joint, double roll_joint) {
    const double sp = std::sin(pitch_joint);
    const double cp = std::cos(pitch_joint);
    // Rz(θ_s) · Rx(q_p) · e_y
    const double x0 = -std::sin(small_yaw_joint) * cp;
    const double y0 = std::cos(small_yaw_joint) * cp;
    const double z0 = sp;
    // Ry(r) · v
    const double cr = std::cos(roll_joint);
    const double sr = std::sin(roll_joint);
    const double x1 = cr * x0 + sr * z0;
    const double y1 = y0;
    const double z1 = -sr * x0 + cr * z0;
    // Rz(θ_big) · v
    const double cb = std::cos(big_yaw_joint);
    const double sb = std::sin(big_yaw_joint);
    const double dx = cb * x1 - sb * y1;
    const double dy = sb * x1 + cb * y1;
    const double dz = z1;
    VirtualAim out;
    out.total_yaw_joint = std::atan2(-dx, dy);
    out.pitch = std::asin(std::clamp(dz, -1.0, 1.0));
    return out;
}

} // namespace rgr

#endif // RGR_ROLL_GIMBAL_KINEMATICS_H
