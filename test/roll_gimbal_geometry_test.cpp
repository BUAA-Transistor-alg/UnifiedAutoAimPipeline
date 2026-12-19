// roll_gimbal_geometry_test.cpp — ROLL_GIMBAL 几何层离线自测（无硬件、无需相机/推理进程）
//
// 用法：需要 config/selector.yaml 的 active_config 指向 mode = roll_gimbal 的机器配置
// （当前为 Sentry2）：
//   ./roll_gimbal_geometry_test
//
// 检查项：
//   1) 变换树：ROLL_GIMBAL 链 root -> world -> chassis -> yaw_big -> roll -> yaw_small
//      -> pitch -> head -> (imu/camera/muzzle) 含 ROLL 节点，roll 角初始 0、由 setRoll
//      写入控制器运动学锁定 roll 角，各节点位置 / 整链变换与配置 tf 几何一致；
//      effectiveSmallYawAxisOffset() = roll 偏移 + Ry(当前 roll 角)·small yaw 偏移；
//      setYawBig / setYawSmall / setRoll / setYaw 越界抛出 std::logic_error；saveState/restoreState；
//   2) TfTreeSync：ROLL_GIMBAL 复用 big_small 包（single 包保持 NaN）写入树；
//   3) GimbalSolver：ROLL_GIMBAL 走双 yaw 分支（isDualYaw/isRollGimbal），
//      effectiveYawPos = p_big + Rz(θ_big)·effectiveSmallYawAxisOffset()；
//      computeYawToAimTarget / solveAim 解出的虚拟 yaw/pitch 经 RollGimbalKinematics
//      换算为实际关节角后，树（实际链）的 muzzle +y 方向与虚拟指向一致、指向目标；
//   4) SequencePredictor::predict(rgr::RobotState)：序列长度 / 有效标志 / item.yaw 底盘修正，
//      各精确点的 muzzle 指向几何，以及 pred_big_azimuth_seq 的行时间轴
//      （行 i 对应 (i+1)·dt_control：改第 0 行只改变返回点 0，改第 8 行只改变返回点 8
//      及其后的暖启动，前 4 个返回点保持不变）。
#include <Eigen/Core>
#include <Eigen/Geometry>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "common/Ballistic/GimbalSolver.h"
#include "common/Ballistic/PredictedBallisticSolver.h"
#include "common/Ballistic/SequencePredictor.h"
#include "common/Input/IInputMode.h"
#include "common/RobotConfig.h"
#include "common/RollGimbal/RobotStateForRollGimbal.h"
#include "common/RollGimbal/RollGimbalKinematics.h"
#include "common/SelfMotionState.h"
#include "common/TransformTree/RobotTfTree.h"
#include "common/TransformTree/TfTreeSync.h"

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        std::cout << "  [FAIL] " << what << std::endl;
        ++g_fail;
    }
}

void checkNear(double got, double want, double tol, const std::string& what) {
    ++g_checks;
    if (!(std::fabs(got - want) <= tol)) {
        std::printf("  [FAIL] %s: got %.9g want %.9g (|diff|=%.3g > %.3g)\n",
                    what.c_str(), got, want, std::fabs(got - want), tol);
        ++g_fail;
    }
}

double angleDiff(double a, double b) { return std::remainder(a - b, 2.0 * M_PI); }

void checkAngle(double got, double want, double tol, const std::string& what) {
    ++g_checks;
    const double d = angleDiff(got, want);
    if (!(std::fabs(d) <= tol)) {
        std::printf("  [FAIL] %s: got %.9g want %.9g (wrapped diff=%.3g > %.3g)\n",
                    what.c_str(), got, want, d, tol);
        ++g_fail;
    }
}

Eigen::Vector3d toE(const cv::Vec3f& v) {
    return Eigen::Vector3d((double)v[0], (double)v[1], (double)v[2]);
}
cv::Vec3f toCv(const Eigen::Vector3d& v) {
    return cv::Vec3f((float)v.x(), (float)v.y(), (float)v.z());
}
void checkNearVec(const Eigen::Vector3d& got, const Eigen::Vector3d& want, double tol,
                  const std::string& what) {
    ++g_checks;
    const double d = (got - want).norm();
    if (!(d <= tol)) {
        std::printf("  [FAIL] %s: got (%.6f, %.6f, %.6f) want (%.6f, %.6f, %.6f) "
                    "(|diff|=%.3g > %.3g)\n",
                    what.c_str(), got.x(), got.y(), got.z(), want.x(), want.y(), want.z(),
                    d, tol);
        ++g_fail;
    }
}

// 项目欧拉角约定（ZXY）：yaw 绕 z、pitch 绕 x、roll 绕 y，R = Rz(yaw)·Rx(pitch)·Ry(roll)
Eigen::Matrix3d Rz(double a) {
    const double c = std::cos(a), s = std::sin(a);
    Eigen::Matrix3d m;
    m << c, -s, 0.0,
         s,  c, 0.0,
         0.0, 0.0, 1.0;
    return m;
}
Eigen::Matrix3d Rx(double a) {
    const double c = std::cos(a), s = std::sin(a);
    Eigen::Matrix3d m;
    m << 1.0, 0.0, 0.0,
         0.0,  c, -s,
         0.0,  s,  c;
    return m;
}
Eigen::Matrix3d Ry(double a) {
    const double c = std::cos(a), s = std::sin(a);
    Eigen::Matrix3d m;
    m <<  c, 0.0, s,
         0.0, 1.0, 0.0,
         -s, 0.0, c;
    return m;
}
Eigen::Matrix3d eulerZXY(double yaw, double pitch, double roll) {
    return Rz(yaw) * Rx(pitch) * Ry(roll);
}

// 配置中的 ROLL_GIMBAL 关节几何（独立于 RobotTfTree 读取）
struct RollGeom {
    Eigen::Vector3d big, roll, small, pitch, imu, camera, muzzle;
    double r = 0.0;
    Eigen::Vector3d eff;   // roll + Ry(r)·small（大 yaw 系下的小 yaw 轴有效偏移）
};

RollGeom loadGeom(const RobotConfig& cfg) {
    const auto& t = cfg.common.bigSmallYaw.rollGimbal.tf;
    RollGeom g;
    g.big = Eigen::Vector3d(t.bigYawOffsetX, t.bigYawOffsetY, t.bigYawOffsetZ);
    g.roll = Eigen::Vector3d(t.rollOffsetX, t.rollOffsetY, t.rollOffsetZ);
    g.small = Eigen::Vector3d(t.smallYawOffsetX, t.smallYawOffsetY, t.smallYawOffsetZ);
    g.pitch = Eigen::Vector3d(t.pitchOffsetX, t.pitchOffsetY, t.pitchOffsetZ);
    g.imu = Eigen::Vector3d(t.imuOffsetX, t.imuOffsetY, t.imuOffsetZ);
    g.camera = Eigen::Vector3d(t.cameraOffsetX, t.cameraOffsetY, t.cameraOffsetZ);
    g.muzzle = Eigen::Vector3d(t.muzzleOffsetX, t.muzzleOffsetY, t.muzzleOffsetZ);
    g.r = t.rollLockedAngle;
    g.eff = g.roll + Ry(g.r) * g.small;
    return g;
}

template <typename Fn>
void expectLogicError(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, what);
}

bool nearParent(const RobotTfTree& tree, const char* child, const char* parent) {
    auto n = tree.manager().getNode(child);
    return n && n->getParent() && n->getParent()->getName() == parent;
}

// ── 1) 变换树：节点结构 / 配置几何 / 整链变换 ──
void testTfTree(const RobotConfig& cfg, const RollGeom& g) {
    RobotTfTree tree;
    check(tree.isRollGimbal(), "tree.isRollGimbal() == true");
    check(tree.isDualYaw(), "tree.isDualYaw() == true");
    check(!tree.isBigSmallYaw(), "tree.isBigSmallYaw() == false（严格 BIG_SMALL 判断）");

    check(!tree.manager().getNode(RobotTfTree::YAW), "无单 yaw 节点 yaw");
    check(nearParent(tree, RobotTfTree::YAW_BIG, RobotTfTree::CHASSIS),
          "yaw_big 的父节点为 chassis");
    check(nearParent(tree, RobotTfTree::ROLL, RobotTfTree::YAW_BIG),
          "roll 的父节点为 yaw_big");
    check(nearParent(tree, RobotTfTree::YAW_SMALL, RobotTfTree::ROLL),
          "yaw_small 的父节点为 roll");
    check(nearParent(tree, RobotTfTree::PITCH, RobotTfTree::YAW_SMALL),
          "pitch 的父节点为 yaw_small");
    check(nearParent(tree, RobotTfTree::HEAD, RobotTfTree::PITCH),
          "head 的父节点为 pitch");
    check(nearParent(tree, RobotTfTree::IMU, RobotTfTree::HEAD), "imu 的父节点为 head");
    check(nearParent(tree, RobotTfTree::CAMERA, RobotTfTree::HEAD), "camera 的父节点为 head");
    check(nearParent(tree, RobotTfTree::MUZZLE, RobotTfTree::HEAD), "muzzle 的父节点为 head");

    checkNearVec(toE(tree.manager().getNode(RobotTfTree::YAW_BIG)->getPosition()), g.big,
                 1e-6, "yaw_big 节点位置 = 配置 big yaw 偏移");
    checkNearVec(toE(tree.manager().getNode(RobotTfTree::ROLL)->getPosition()), g.roll,
                 1e-6, "roll 节点位置 = 配置 roll 偏移");
    checkNearVec(toE(tree.manager().getNode(RobotTfTree::YAW_SMALL)->getPosition()),
                 g.small, 1e-6, "yaw_small 节点位置 = 配置 small yaw 偏移");
    checkNearVec(toE(tree.manager().getNode(RobotTfTree::PITCH)->getPosition()), g.pitch,
                 1e-6, "pitch 节点位置 = 配置 pitch 3D 偏移");
    checkNearVec(toE(tree.manager().getNode(RobotTfTree::IMU)->getPosition()), g.imu,
                 1e-6, "imu 节点位置 = 配置 imu 偏移");
    checkNearVec(toE(tree.manager().getNode(RobotTfTree::CAMERA)->getPosition()), g.camera,
                 1e-6, "camera 节点位置 = 配置 camera 偏移");
    checkNearVec(toE(tree.manager().getNode(RobotTfTree::MUZZLE)->getPosition()), g.muzzle,
                 1e-6, "muzzle 节点位置 = 配置 muzzle 偏移");

    const cv::Vec3f rollEuler0 = tree.manager().getNode(RobotTfTree::ROLL)->getEuler();
    checkNear((double)rollEuler0[0], 0.0, 1e-7, "roll 节点欧拉角 yaw = 0");
    checkNear((double)rollEuler0[1], 0.0, 1e-7, "roll 节点欧拉角 pitch = 0");
    checkNear((double)rollEuler0[2], 0.0, 1e-7,
              "roll 节点初始 roll 角 = 0（不使用配置固定锁定角，等待每帧反馈写入）");
    // 写入 roll 角后，节点与有效小 yaw 轴偏移随之更新
    tree.setRoll((float)g.r);
    const cv::Vec3f rollEuler = tree.manager().getNode(RobotTfTree::ROLL)->getEuler();
    checkNear((double)rollEuler[2], g.r, 1e-7, "setRoll 写入 roll 节点欧拉角 roll");
    checkNear((double)tree.rollAngle(), g.r, 1e-7, "rollAngle() = setRoll 写入值");
    checkNearVec(toE(tree.smallYawAxisOffset()), g.small, 1e-6,
                 "smallYawAxisOffset() = 配置 small yaw 偏移");
    checkNearVec(toE(tree.effectiveSmallYawAxisOffset()), g.eff, 1e-6,
                 "effectiveSmallYawAxisOffset() = roll 偏移 + Ry(r)·small yaw 偏移");

    // 整链变换：chassis 非零位姿 + 三级关节，独立按配置几何计算期望值
    const Eigen::Vector3d cp(0.3, -0.2, 0.05);
    const double cyaw = 0.25, cpitch = 0.06, croll = -0.03;
    const double yb = 0.42, ys = -0.31, qp = 0.17;
    tree.unlock();
    tree.setChassisPosition((float)cp.x(), (float)cp.y(), (float)cp.z());
    tree.setChassisEuler((float)cyaw, (float)cpitch, (float)croll);
    tree.setYawBig((float)yb);
    tree.setYawSmall((float)ys);
    tree.setPitch((float)qp);
    tree.lockAndComputeCache();

    const Eigen::Matrix3d Rc = eulerZXY(cyaw, cpitch, croll);
    const Eigen::Vector3d e_y(0.0, 1.0, 0.0);
    auto expectedPoint = [&](const Eigen::Vector3d& headChildOffset) -> Eigen::Vector3d {
        // 链：chassis -> yaw_big -> roll -> yaw_small -> pitch -> head -> (imu/camera/muzzle)
        const Eigen::Vector3d inPitch = g.pitch + Rx(qp) * headChildOffset;
        const Eigen::Vector3d inYawSmall = g.small + Rz(ys) * inPitch;
        const Eigen::Vector3d inRoll = g.roll + Ry(g.r) * inYawSmall;
        const Eigen::Vector3d inBig = g.big + Rz(yb) * inRoll;
        return cp + Rc * inBig;
    };
    checkNearVec(toE(tree.transformPoint(RobotTfTree::MUZZLE, RobotTfTree::WORLD,
                                         cv::Vec3f(0.0f, 0.0f, 0.0f))),
                 expectedPoint(g.muzzle), 1e-5, "muzzle 原点 world 坐标与配置几何链一致");
    checkNearVec(toE(tree.transformPoint(RobotTfTree::IMU, RobotTfTree::WORLD,
                                         cv::Vec3f(0.0f, 0.0f, 0.0f))),
                 expectedPoint(g.imu), 1e-5, "imu 原点 world 坐标与配置几何链一致");
    checkNearVec(toE(tree.transformPoint(RobotTfTree::CAMERA, RobotTfTree::WORLD,
                                         cv::Vec3f(0.0f, 0.0f, 0.0f))),
                 expectedPoint(g.camera), 1e-5, "camera 原点 world 坐标与配置几何链一致");

    const Eigen::Vector3d expectedDir =
        Rc * Rz(yb) * Ry(g.r) * Rz(ys) * Rx(qp) * e_y;
    checkNearVec(toE(tree.transformVector(RobotTfTree::MUZZLE, RobotTfTree::WORLD,
                                          cv::Vec3f(0.0f, 1.0f, 0.0f))),
                 expectedDir, 1e-5, "muzzle +y 方向与配置几何链 Rc·Rz(yb)·Ry(r)·Rz(ys)·Rx(qp)·e_y 一致");

    checkNear((double)tree.yawBig(), yb, 1e-6, "yawBig() 读回大 yaw 关节角");
    checkNear((double)tree.yawSmall(), ys, 1e-6, "yawSmall() 读回小 yaw 关节角");
}

// ── 1b) 越界调用 / 状态保存恢复 ──
void testTfTreeMisuse() {
    RobotTfTree tree;
    expectLogicError([&] { tree.setYaw(0.1f); },
                     "ROLL_GIMBAL 下调用 setYaw 抛出 std::logic_error");
    expectLogicError([&] { (void)tree.yawSingle(); },
                     "ROLL_GIMBAL 下调用 yawSingle 抛出 std::logic_error");
    expectLogicError([&] { tree.setYawBig(std::numeric_limits<float>::quiet_NaN()); },
                     "setYawBig(NaN) 抛出 std::logic_error");
    expectLogicError([&] { tree.setYawSmall(std::numeric_limits<float>::infinity()); },
                     "setYawSmall(Inf) 抛出 std::logic_error");
    expectLogicError([&] { tree.setPitch(std::numeric_limits<float>::quiet_NaN()); },
                     "setPitch(NaN) 抛出 std::logic_error");
    expectLogicError([&] { tree.setRoll(std::numeric_limits<float>::quiet_NaN()); },
                     "setRoll(NaN) 抛出 std::logic_error");

    // 合法调用不抛异常且生效
    tree.setYawBig(0.40f);
    tree.setYawSmall(-0.20f);
    tree.setRoll(0.03f);
    tree.setPitch(0.08f);
    tree.setChassisPosition(0.1f, 0.2f, 0.3f);
    tree.setChassisEuler(0.05f, -0.02f, 0.01f);
    tree.lockAndComputeCache();
    const RobotTfTree::State saved = tree.saveState();
    check(saved.mode == YawMode::ROLL_GIMBAL, "saveState().mode = ROLL_GIMBAL");
    check(std::isnan(saved.yaw), "saveState() 不填单 yaw 字段（保持 NaN）");
    checkNear((double)saved.yawBig, 0.40, 1e-6, "saveState().yawBig");
    checkNear((double)saved.yawSmall, -0.20, 1e-6, "saveState().yawSmall");
    checkNear((double)saved.roll, 0.03, 1e-6, "saveState().roll");
    checkNear((double)saved.pitch, 0.08, 1e-6, "saveState().pitch");
    check(saved.locked, "saveState().locked 记录上锁状态");

    RobotTfTree::State bad = saved;
    bad.mode = YawMode::SINGLE;
    expectLogicError([&] { tree.restoreState(bad); },
                     "跨构型 restoreState 抛出 std::logic_error");

    tree.unlock();
    tree.setYawBig(1.0f);
    tree.setYawSmall(0.5f);
    tree.setRoll(0.20f);
    tree.setPitch(-0.1f);
    tree.lockAndComputeCache();
    tree.restoreState(saved);
    check(tree.isLocked(), "restoreState 恢复上锁状态");
    checkNear((double)tree.yawBig(), 0.40, 1e-6, "restoreState 恢复 yawBig");
    checkNear((double)tree.yawSmall(), -0.20, 1e-6, "restoreState 恢复 yawSmall");
    checkNear((double)tree.rollAngle(), 0.03, 1e-6, "restoreState 恢复 roll 角");
    checkNear((double)tree.manager().getNode(RobotTfTree::PITCH)->getEuler()[1], 0.08,
              1e-6, "restoreState 恢复 pitch");
    checkNear((double)tree.manager().getNode(RobotTfTree::CHASSIS)->getPosition()[0], 0.1,
              1e-6, "restoreState 恢复 chassis 位置");
}

// ── 2) TfTreeSync：ROLL_GIMBAL 复用 big_small 包 ──
void testTfTreeSync(const RollGeom& g) {
    RobotTfTree tree;
    ExtraInputInfo info;
    info.chassis_x = 0.11;
    info.chassis_y = -0.22;
    info.chassis_z = 0.03;
    info.chassis_yaw = 0.21;
    info.chassis_pitch = 0.04;
    info.chassis_roll = -0.02;
    info.big_small.yaw_big_pos = 0.33;
    info.big_small.yaw_small_pos = -0.19;
    info.big_small.pitch_angle = 0.07;
    info.big_small.imu_euler_yaw = 0.0;
    info.big_small.imu_euler_pitch = 0.0;
    info.big_small.imu_euler_roll = 0.0;
    info.big_small.roll_angle = 0.0432;   // 控制器运动学锁定 roll 角
    check(!info.single.valid(), "ExtraInputInfo.single 包保持 NaN");
    check(info.big_small.valid(), "ExtraInputInfo.big_small 包有效");
    check(info.currentPackValid(YawMode::ROLL_GIMBAL), "ROLL_GIMBAL 当前包有效（含 roll_angle）");

    syncTreeFromExtraInfo(tree, info);
    check(tree.isLocked(), "syncTreeFromExtraInfo 写入并上锁");
    checkNear((double)tree.yawBig(), 0.33, 1e-5, "TfTreeSync 写入 yaw_big 节点角（世界大 yaw）");
    checkNear((double)tree.yawSmall(), -0.19, 1e-5, "TfTreeSync 写入小 yaw 关节角");
    checkNear((double)tree.rollAngle(), 0.0432, 1e-5,
              "TfTreeSync 写入控制器 roll 角");
    checkNear((double)tree.manager().getNode(RobotTfTree::PITCH)->getEuler()[1], 0.07,
              1e-5, "TfTreeSync 写入 pitch 关节角");
    const cv::Vec3f chassis = tree.manager().getNode(RobotTfTree::CHASSIS)->getPosition();
    checkNear((double)chassis[0], 0.11, 1e-5, "TfTreeSync 写入 chassis x");
    checkNear((double)chassis[1], -0.22, 1e-5, "TfTreeSync 写入 chassis y");

    // 第二帧换一个 roll 角：树与有效小 yaw 轴偏移必须跟着变化
    info.big_small.roll_angle = 0.0876;
    syncTreeFromExtraInfo(tree, info);
    checkNear((double)tree.rollAngle(), 0.0876, 1e-5, "TfTreeSync 每帧更新 roll 角");
    {
        const Eigen::Vector3d expectedEff =
            g.roll + Ry(0.0876) * g.small;
        checkNearVec(toE(tree.effectiveSmallYawAxisOffset()), expectedEff, 1e-5,
                     "effectiveSmallYawAxisOffset 随 roll 角更新");
    }

    // big_small 包未填充（NaN）时必须抛出 std::runtime_error
    ExtraInputInfo bad;
    bad.chassis_yaw = 0.0;
    bool threw = false;
    try {
        syncTreeFromExtraInfo(tree, bad);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "ROLL_GIMBAL 下 big_small 包为 NaN 时 TfTreeSync 抛出 std::runtime_error");

    // roll_angle 未填充（NaN，如 v3 录制回放）时必须抛出 std::runtime_error
    ExtraInputInfo noRoll;
    noRoll.big_small.yaw_big_pos = 0.33;
    noRoll.big_small.yaw_small_pos = -0.19;
    noRoll.big_small.pitch_angle = 0.07;
    noRoll.big_small.imu_euler_yaw = 0.0;
    noRoll.big_small.imu_euler_pitch = 0.0;
    noRoll.big_small.imu_euler_roll = 0.0;
    bool threwRoll = false;
    try {
        syncTreeFromExtraInfo(tree, noRoll);
    } catch (const std::runtime_error&) {
        threwRoll = true;
    }
    check(threwRoll, "ROLL_GIMBAL 下 roll_angle 为 NaN 时 TfTreeSync 抛出 std::runtime_error");
    check(!noRoll.currentPackValid(YawMode::ROLL_GIMBAL),
          "roll_angle 缺失时 currentPackValid(ROLL_GIMBAL) 为 false");
}

// ── 3) GimbalSolver：虚拟纯 yaw 链与精确关节换算后的 muzzle 指向 ──
void testGimbalSolver(const RobotConfig& cfg, const RollGeom& g) {
    auto self = std::make_shared<SelfMotionState>();
    GimbalSolver solver(self);
    check(solver.isRollGimbal(), "solver.isRollGimbal() == true");
    check(solver.isDualYaw(), "solver.isDualYaw() == true");
    check(!solver.isBigSmallYaw(), "solver.isBigSmallYaw() == false");

    const Eigen::Vector3d cp(0.3, -0.2, 0.05);
    const double cyaw = 0.25, cpitch = 0.06, croll = -0.03;
    const float yb = 0.42f;
    solver.tree().unlock();
    solver.setChassisPosition((float)cp.x(), (float)cp.y(), (float)cp.z());
    solver.setChassisEuler((float)cyaw, (float)cpitch, (float)croll);
    solver.setYawBig(yb);
    solver.setYawSmall(-0.25f);
    solver.setPitch(0.05f);
    // 模拟 TfTreeSync 写入控制器 roll 角
    solver.tree().setRoll((float)g.r);
    checkNear((double)solver.tree().rollAngle(), g.r, 1e-7,
              "GimbalSolver 内部树 rollAngle（真实反馈）");
    checkNearVec(toE(solver.tree().effectiveSmallYawAxisOffset()), g.eff, 1e-6,
                 "GimbalSolver 内部树 effectiveSmallYawAxisOffset");

    // 有效 yaw 旋转中心 K(θ_big) = p_big + Rz(θ_big)·effectiveSmallYawAxisOffset
    const Eigen::Vector3d K = g.big + Rz(yb) * g.eff;
    checkNearVec(toE(solver.effectiveYawPos(yb)), K, 1e-5, "effectiveYawPos(yawBig)");
    checkNearVec(toE(solver.effectiveYawPos()), K, 1e-5,
                 "effectiveYawPos() 用当前树大 yaw 关节角");

    // 发射几何快照：yaw_position = K；pitch_position = PITCH 节点位置（3D）；muzzle_offset = head+muzzle
    const GimbalSolver::LaunchGeometry geo = solver.captureLaunchGeometry(yb);
    checkNearVec(Eigen::Vector3d(geo.yaw_position), K, 1e-5,
                 "LaunchGeometry.yaw_position = p_big + Rz(θ_big)·p_small_eff");
    checkNearVec(Eigen::Vector3d(geo.pitch_position), g.pitch, 1e-6,
                 "LaunchGeometry.pitch_position = PITCH 节点位置（3D）");
    checkNearVec(Eigen::Vector3d(geo.muzzle_offset), g.muzzle, 1e-6,
                 "LaunchGeometry.muzzle_offset = head(0) + muzzle 偏移");

    const Eigen::Vector3d targetW(0.5, 5.0, 0.7);
    const cv::Vec3f targetCv = toCv(targetW);
    const Eigen::Matrix3d Rc = eulerZXY(cyaw, cpitch, croll);
    const Eigen::Vector3d e_y(0.0, 1.0, 0.0);
    // 虚拟纯 yaw 链 muzzle 原点 / 指向（GimbalSolver 解算模型）
    auto virtualMuzzle = [&](double yawV, double pitchV) -> Eigen::Vector3d {
        return cp + Rc * (K + Rz(yawV) * (g.pitch + Rx(pitchV) * g.muzzle));
    };
    auto virtualDir = [&](double yawV, double pitchV) -> Eigen::Vector3d {
        return Rc * Rz(yawV) * Rx(pitchV) * e_y;
    };
    // 点到 xy 射线（muzzle_xy, dir_xy）的垂直距离
    auto xyMissDistance = [](const Eigen::Vector3d& muzzle, const Eigen::Vector3d& dir,
                             const Eigen::Vector3d& target) {
        const Eigen::Vector2d d(dir.x(), dir.y());
        const Eigen::Vector2d r(target.x() - muzzle.x(), target.y() - muzzle.y());
        return std::fabs(d.x() * r.y() - d.y() * r.x()) / d.norm();
    };

    // computeYawToAimTarget(..., pitch, yawBig)：在给定 pitch 下 xy 射线经过目标 xy
    const float pitchTest = 0.05f;
    float yawOut = 0.0f;
    const bool yawOk = solver.computeYawToAimTarget(targetCv, pitchTest, yb, yawOut);
    check(yawOk, "computeYawToAimTarget(target, pitch, yawBig) 解算成功");
    const Eigen::Vector3d vm = virtualMuzzle(yawOut, pitchTest);
    const Eigen::Vector3d vd = virtualDir(yawOut, pitchTest);
    check(xyMissDistance(vm, vd, targetW) < 1e-4,
          "computeYawToAimTarget：虚拟 muzzle xy 射线经过目标 xy（偏差 < 1e-4 m）");
    check(vd.x() * (targetW.x() - vm.x()) + vd.y() * (targetW.y() - vm.y()) > 0.0,
          "computeYawToAimTarget：目标在虚拟 muzzle 前方");

    // 虚拟解经 RollGimbalKinematics 换算为实际关节角 → 实际链（变换树）
    const rgr::JointAim joints = rgr::virtualAimToJoints(yawOut, pitchTest, yb, g.r);
    solver.tree().unlock();
    solver.setYawBig(yb);
    solver.setYawSmall((float)joints.small_yaw);
    solver.setPitch((float)joints.pitch);
    solver.tree().lockAndComputeCache();
    const Eigen::Vector3d actualDir = toE(solver.tree().transformVector(
        RobotTfTree::MUZZLE, RobotTfTree::WORLD, cv::Vec3f(0.0f, 1.0f, 0.0f)));
    const Eigen::Vector3d actualMuzzle = toE(solver.tree().transformPoint(
        RobotTfTree::MUZZLE, RobotTfTree::WORLD, cv::Vec3f(0.0f, 0.0f, 0.0f)));
    checkNearVec(actualDir, vd, 1e-5,
                 "实际链（树）muzzle +y 方向 = 虚拟解 Rc·Rz(yaw)·Rx(pitch)·e_y");
    check((actualMuzzle - vm).norm() < 0.01,
          "实际链 muzzle 原点与虚拟纯 yaw 链 muzzle 原点相差 < 1 cm（锁定 roll 倾斜的小量）");
    check(xyMissDistance(actualMuzzle, actualDir, targetW) < 0.01,
          "实际链 muzzle xy 射线指向目标 xy（偏差 < 1 cm）");

    // 无 yawBig 重载用当前树大 yaw（= yb），结果一致
    float yawOut2 = 0.0f;
    const bool yawOk2 = solver.computeYawToAimTarget(targetCv, pitchTest, yawOut2);
    check(yawOk2, "computeYawToAimTarget(target, pitch, yaw) 无 yawBig 重载解算成功");
    checkAngle((double)yawOut2, (double)yawOut, 1e-5, "无 yawBig 重载与带 yawBig 重载结果一致");

    // 打包解算 solveAim(target, v, yawBig)：
    // solveAim 首轮以 pitch=0 解 yaw（仅当最近距离 > distance_iterate_threshold 时才用
    // 新 pitch 重解 yaw），底盘俯仰/横滚非零时 pitch=0 的 yaw 解在非零 pitch 下不再精确
    // 经过目标 xy（既有算法行为，与 yaw 构型无关）。这里用水平底盘（仅 yaw 非零）检验
    // ROLL_GIMBAL 的虚拟纯 yaw 链 / 实际链 muzzle 指向几何。
    const double levelYaw = 0.25;
    solver.tree().unlock();
    solver.setChassisEuler((float)levelYaw, 0.0f, 0.0f);
    solver.tree().lockAndComputeCache();
    const Eigen::Matrix3d RcLevel = eulerZXY(levelYaw, 0.0, 0.0);
    auto virtualMuzzleLevel = [&](double yawV, double pitchV) -> Eigen::Vector3d {
        return cp + RcLevel * (K + Rz(yawV) * (g.pitch + Rx(pitchV) * g.muzzle));
    };
    auto virtualDirLevel = [&](double yawV, double pitchV) -> Eigen::Vector3d {
        return RcLevel * Rz(yawV) * Rx(pitchV) * e_y;
    };
    const double bulletV = 30.0;
    const GimbalSolver::AimResult aim = solver.solveAim(targetCv, bulletV, yb);
    check(aim.success, "solveAim(target, v, yawBig) 解算成功");
    check(aim.distance <= solver.distanceThreshold(),
          "solveAim 最近距离不超过 distance_threshold");
    check(std::isfinite((double)aim.pitch) && std::isfinite((double)aim.yaw),
          "solveAim.yaw / pitch 有限");
    check((double)aim.pitch >= cfg.common.gimbal.pitchMin - 1e-3 &&
          (double)aim.pitch <= cfg.common.gimbal.pitchMax + 1e-3,
          "solveAim.pitch 落在 common.gimbal 搜索范围内");
    const Eigen::Vector3d aimVirtDir = virtualDirLevel(aim.yaw, aim.pitch);
    const Eigen::Vector3d aimVirtMuzzle = virtualMuzzleLevel(aim.yaw, aim.pitch);
    const rgr::JointAim aimJoints = rgr::virtualAimToJoints(aim.yaw, aim.pitch, yb, g.r);
    solver.tree().unlock();
    solver.setYawBig(yb);
    solver.setYawSmall((float)aimJoints.small_yaw);
    solver.setPitch((float)aimJoints.pitch);
    solver.tree().lockAndComputeCache();
    const Eigen::Vector3d aimActualDir = toE(solver.tree().transformVector(
        RobotTfTree::MUZZLE, RobotTfTree::WORLD, cv::Vec3f(0.0f, 1.0f, 0.0f)));
    const Eigen::Vector3d aimActualMuzzle = toE(solver.tree().transformPoint(
        RobotTfTree::MUZZLE, RobotTfTree::WORLD, cv::Vec3f(0.0f, 0.0f, 0.0f)));
    checkNearVec(aimActualDir, aimVirtDir, 1e-5,
                 "solveAim：实际链 muzzle +y 方向 = 虚拟解 Rc·Rz(yaw)·Rx(pitch)·e_y");
    check((aimActualMuzzle - aimVirtMuzzle).norm() < 0.01,
          "solveAim：实际链 muzzle 原点与虚拟纯 yaw 链相差 < 1 cm");
    check(xyMissDistance(aimVirtMuzzle, aimVirtDir, targetW) < 1e-3,
          "solveAim：虚拟 muzzle xy 射线经过目标 xy（偏差 < 1e-3 m）");
    check(xyMissDistance(aimActualMuzzle, aimActualDir, targetW) < 0.01,
          "solveAim：实际链 muzzle xy 射线指向目标 xy（偏差 < 1 cm）");

    // 无 yawBig 重载使用当前树大 yaw（= yb）
    const GimbalSolver::AimResult aim2 = solver.solveAim(targetCv, bulletV);
    check(aim2.success, "solveAim(target, v) 无 yawBig 重载解算成功");
    checkAngle((double)aim2.yaw, (double)aim.yaw, 1e-5, "solveAim 无 yawBig 重载 yaw 与带 yawBig 一致");
    checkNear((double)aim2.pitch, (double)aim.pitch, 1e-4, "solveAim 无 yawBig 重载 pitch 与带 yawBig 一致");

    // computePitchToAimTarget(..., yawBig, ...) 重载可用
    float pitchOut = 0.0f;
    double minDist = 0.0, minDistPlane = 0.0, flightTime = 0.0;
    const bool pitchOk = solver.computePitchToAimTarget(
        targetCv, aim.yaw, bulletV, yb, pitchOut, minDist, minDistPlane, flightTime);
    check(pitchOk, "computePitchToAimTarget(..., yawBig, ...) 重载解算成功");
    checkNear((double)pitchOut, (double)aim.pitch, 1e-3,
              "computePitchToAimTarget(..., yawBig) 的 pitch 与 solveAim 一致");
}

// ── 4) SequencePredictor：rgr::RobotState 输入、行时间轴与 muzzle 指向几何 ──
void testSequencePredictor(const RobotConfig& cfg, const RollGeom& g) {
    const auto& ps = cfg.common.predictSequence;
    const int M = ps.predictionPoints;
    const int K = ps.interpolationRefine;
    const int n = ps.exactLeadPoints;
    const int total = (M - 1) * K + 1 + n;
    const double dt = cfg.common.dtControl();
    checkNear(dt, 0.01, 1e-12, "common.dtControl()（roll_gimbal）= 0.01 s");

    auto self = std::make_shared<SelfMotionState>();
    SequencePredictor predictor(self);

    const Eigen::Vector3d targetW(0.5, 5.0, 0.7);
    const cv::Point3f targetP((float)targetW.x(), (float)targetW.y(), (float)targetW.z());
    const double bulletV = 30.0;
    auto makePredictor = [&](std::chrono::steady_clock::time_point ts) {
        SequencePredictor::Predictor p;
        p.function = [targetP](double) -> PredictedBallisticSolver::PredictorResult {
            PredictedBallisticSolver::PredictorResult r;
            r.first = targetP;
            r.second.push_back(targetP);
            return r;
        };
        p.source = SequencePredictor::PredictorSource::armor(0);
        p.timestamp = ts;
        return p;
    };

    const double chassisYaw = 0.25, chassisPitch = 0.02, chassisRoll = -0.01;
    auto makeState = [&](const std::vector<double>& bigSeq, uint8_t tracking) {
        rgr::RobotState st;
        st.valid = true;
        st.ready = true;
        st.info_chassis_yaw = chassisYaw;
        st.info_chassis_pitch = chassisPitch;
        st.info_chassis_roll = chassisRoll;
        st.chassis_x = st.chassis_y = st.chassis_z = 0.0;
        st.controller_base_yaw = 0.0;
        st.yaw_big_joint = 0.42;
        st.yaw_small_joint = -0.25;
        st.pitch_joint = 0.05;
        st.roll_joint = g.r;
        st.yaw_big_azimuth = 0.42;   // 世界大 yaw = base_yaw + 关节角（base_yaw = 0）
        st.yaw_small_azimuth = 0.42 - 0.25;
        st.imu_euler_yaw = 0.30;
        st.imu_euler_pitch = 0.01;
        st.imu_euler_roll = 0.009;
        st.tracking_switch = tracking;
        st.pred_big_azimuth_seq = bigSeq;
        st.pred_small_azimuth_seq.clear();
        st.ref_small_azimuth_seq.clear();
        return st;
    };

    const std::vector<int> exactIdx = [&] {
        std::vector<int> idx;
        for (int i = 0; i < n; ++i) idx.push_back(i);                // 前导精确点
        for (int j = 0; j < M; ++j) idx.push_back(n + j * K);        // 原划分实际计算点
        return idx;
    }();

    const std::vector<double> baseSeq((size_t)total, 0.30);
    const auto t0 = std::chrono::steady_clock::now();
    const SequencePredictor::Predictor predBase = makePredictor(t0);
    const SequencePredictor::Result resBase =
        predictor.predict(makeState(baseSeq, 1), predBase, t0, bulletV);
    check(resBase.valid, "predict(rgr::RobotState)：结果为 valid");
    check((int)resBase.items.size() == total,
          "predict(rgr::RobotState)：返回点数 = (M-1)*K+1+n = " + std::to_string(total));
    check(resBase.integral_enable, "tracking_switch == 1 时 integral_enable = true");
    check(resBase.items.front().success, "首点 success");

    const Eigen::Matrix3d Rc = eulerZXY(chassisYaw, chassisPitch, chassisRoll);
    const Eigen::Vector3d cp(0.0, 0.0, 0.0);   // SelfMotionState 默认底盘位置 0
    auto virtualMuzzleAt = [&](double thetaBig, double yawV,
                               double pitchV) -> Eigen::Vector3d {
        const Eigen::Vector3d Kv = g.big + Rz(thetaBig) * g.eff;
        return cp + Rc * (Kv + Rz(yawV) * (g.pitch + Rx(pitchV) * g.muzzle));
    };
    auto virtualDirAt = [&](double yawV, double pitchV) -> Eigen::Vector3d {
        return Rc * Rz(yawV) * Rx(pitchV) * Eigen::Vector3d(0.0, 1.0, 0.0);
    };
    auto xyMissDistance = [](const Eigen::Vector3d& muzzle, const Eigen::Vector3d& dir,
                             const Eigen::Vector3d& target) {
        const Eigen::Vector2d d(dir.x(), dir.y());
        const Eigen::Vector2d r(target.x() - muzzle.x(), target.y() - muzzle.y());
        return std::fabs(d.x() * r.y() - d.y() * r.x()) / d.norm();
    };

    // 精确解算点：item.gimbal_yaw/gimbal_pitch 为虚拟解，muzzle 指向目标几何；
    // ROLL_GIMBAL 的 yaw 使用子模组坐标（chassis = R_G，yaw_big 节点为世界大 yaw），
    // item.yaw 直接等于解出的世界 yaw（无底盘 yaw 修正）
    for (int i : exactIdx) {
        const SequencePredictor::Item& it = resBase.items[(size_t)i];
        check(it.success, "精确点 " + std::to_string(i) + " success");
        const double thetaBig = baseSeq[(size_t)i];
        const Eigen::Vector3d vm = virtualMuzzleAt(thetaBig, it.gimbal_yaw, it.gimbal_pitch);
        const Eigen::Vector3d vd = virtualDirAt(it.gimbal_yaw, it.gimbal_pitch);
        const double miss = xyMissDistance(vm, vd, targetW);
        if (!(miss < 5e-3)) {
            std::printf("  [FAIL] 精确点 %d 虚拟 muzzle xy 射线偏差 %.3g m\n", i, miss);
            ++g_fail;
        }
        ++g_checks;
        checkAngle((double)it.yaw, (double)it.gimbal_yaw, 1e-4,
                   "精确点 " + std::to_string(i) + "：item.yaw = gimbal_yaw（世界 yaw）");
    }

    // 精确点经 RollGimbalKinematics 换算后，实际链（单独构造的树）指向与虚拟解一致
    {
        const int i = exactIdx.back();
        const SequencePredictor::Item& it = resBase.items[(size_t)i];
        const double thetaBig = baseSeq[(size_t)i];
        const rgr::JointAim j = rgr::virtualAimToJoints(it.gimbal_yaw, it.gimbal_pitch,
                                                         thetaBig, g.r);
        RobotTfTree tree;
        tree.unlock();
        tree.setChassisPosition(0.0f, 0.0f, 0.0f);
        tree.setChassisEuler((float)chassisYaw, (float)chassisPitch, (float)chassisRoll);
        tree.setYawBig((float)thetaBig);
        tree.setYawSmall((float)j.small_yaw);
        tree.setRoll((float)g.r);   // 与状态包 roll_angle 一致的控制器 roll 角
        tree.setPitch((float)j.pitch);
        tree.lockAndComputeCache();
        const Eigen::Vector3d actualDir = toE(tree.transformVector(
            RobotTfTree::MUZZLE, RobotTfTree::WORLD, cv::Vec3f(0.0f, 1.0f, 0.0f)));
        const Eigen::Vector3d actualMuzzle = toE(tree.transformPoint(
            RobotTfTree::MUZZLE, RobotTfTree::WORLD, cv::Vec3f(0.0f, 0.0f, 0.0f)));
        const Eigen::Vector3d vd = virtualDirAt(it.gimbal_yaw, it.gimbal_pitch);
        const Eigen::Vector3d vm = virtualMuzzleAt(thetaBig, it.gimbal_yaw, it.gimbal_pitch);
        checkNearVec(actualDir, vd, 1e-5,
                     "预测精确点：实际链 muzzle +y 方向 = 虚拟解方向");
        check((actualMuzzle - vm).norm() < 0.01,
              "预测精确点：实际链 muzzle 原点与虚拟 muzzle 相差 < 1 cm");
        check(xyMissDistance(actualMuzzle, actualDir, targetW) < 0.01,
              "预测精确点：实际链 muzzle xy 射线指向目标 xy");
    }

    // 行时间轴：pred_big_azimuth_seq 行 i 对应 (i+1)·dt_control
    // 基线 seq 全为 0.30；变体只改一行（改 0.60 → 有效 yaw 中心 K 改变约 5 cm，
    // 对应解算 yaw 变化约 1e-2 rad）。
    const int row0 = 0;
    const int row8 = exactIdx[4];   // 原划分第 2 个实际计算点（索引 3 + 1*K = 8）
    check(row8 == 8, "Sentry2 配置下原划分第 2 个实际计算点索引为 8");

    std::vector<double> seqRow0 = baseSeq;
    seqRow0[(size_t)row0] = 0.90;
    std::vector<double> seqRow8 = baseSeq;
    seqRow8[(size_t)row8] = 0.90;

    const auto t1 = std::chrono::steady_clock::now();
    const SequencePredictor::Predictor predRow0 = makePredictor(t1);
    const SequencePredictor::Result resRow0 =
        predictor.predict(makeState(seqRow0, 1), predRow0, t1, bulletV);
    const auto t2 = std::chrono::steady_clock::now();
    const SequencePredictor::Predictor predRow8 = makePredictor(t2);
    const SequencePredictor::Result resRow8 =
        predictor.predict(makeState(seqRow8, 1), predRow8, t2, bulletV);
    check(resRow0.valid && resRow8.valid, "行时间轴变体预测均 valid");
    check((int)resRow0.items.size() == total && (int)resRow8.items.size() == total,
          "行时间轴变体返回点数一致");

    const double diffRow0 = std::fabs(angleDiff(
        (double)resRow0.items[(size_t)row0].gimbal_yaw,
        (double)resBase.items[(size_t)row0].gimbal_yaw));
    check(diffRow0 > 2e-3,
          "改 pred_big_azimuth_seq 第 0 行改变返回点 0（行 0 ↔ (0+1)·dt）");
    const double diffRow8 = std::fabs(angleDiff(
        (double)resRow8.items[(size_t)row8].gimbal_yaw,
        (double)resBase.items[(size_t)row8].gimbal_yaw));
    check(diffRow8 > 2e-3,
          "改 pred_big_azimuth_seq 第 8 行改变返回点 8（行 8 ↔ (8+1)·dt）");
    // 第 8 行之前的精确点（0,1,2,3）不受第 8 行影响
    for (int i = 0; i <= 3; ++i) {
        const double d = std::fabs(angleDiff(
            (double)resRow8.items[(size_t)i].gimbal_yaw,
            (double)resBase.items[(size_t)i].gimbal_yaw));
        check(d < 1e-7, "第 8 行变体不改变返回点 " + std::to_string(i));
    }
    // 第 0 行之前没有返回点：第 1 行之后精确点的 ψ_big 不变，但第 0 点解变化会经
    // 热启动传入后续点；此处只检查第 0 行的改动确实未改变第 8 行的 ψ_big 输入这一前提
    // （通过第 0 行变体的第 8 行差值应远小于第 8 行变体的差值来体现）。
    const double diffRow0At8 = std::fabs(angleDiff(
        (double)resRow0.items[(size_t)row8].gimbal_yaw,
        (double)resBase.items[(size_t)row8].gimbal_yaw));
    check(diffRow0At8 < 1e-3,
          "改第 0 行不改变返回点 8 的 ψ_big（差值仅来自热启动数值路径）");

    // tracking_switch == 0 → integral_enable = false
    const auto t3 = std::chrono::steady_clock::now();
    const SequencePredictor::Predictor predOff = makePredictor(t3);
    const SequencePredictor::Result resOff =
        predictor.predict(makeState(baseSeq, 0), predOff, t3, bulletV);
    check(resOff.valid, "tracking_switch == 0 时预测仍 valid");
    check(!resOff.integral_enable, "tracking_switch == 0 时 integral_enable = false");

    // 无预测序列（空 pred_big_azimuth_seq）时回退不退化为 NaN，预测仍有效
    {
        std::vector<double> emptySeq;
        const auto t4 = std::chrono::steady_clock::now();
        const SequencePredictor::Predictor predEmpty = makePredictor(t4);
        const SequencePredictor::Result resEmpty =
            predictor.predict(makeState(emptySeq, 1), predEmpty, t4, bulletV);
        check(resEmpty.valid, "pred_big_azimuth_seq 为空时退回上一轮序列，预测仍 valid");
        check(resEmpty.items.front().success, "空序列回退时首点 success");
        check(std::isfinite((double)resEmpty.items.front().gimbal_yaw),
              "空序列回退时 gimbal_yaw 有限");
        check(std::isfinite((double)resEmpty.items.front().gimbal_pitch),
              "空序列回退时 gimbal_pitch 有限");
    }
}

} // namespace

int main() {
    const RobotConfig& cfg = RobotConfig::instance();
    if (cfg.common.bigSmallYaw.mode != YawMode::ROLL_GIMBAL) {
        std::cerr << "本用例需要 selector 指向 roll_gimbal 构型的机器配置（如 Sentry2），"
                     "当前 mode 不是 ROLL_GIMBAL" << std::endl;
        return 2;
    }
    const RollGeom g = loadGeom(cfg);
    std::cout << "ROLL_GIMBAL 几何自测（配置：roll 角 = " << g.r
              << " rad, dt_control = " << cfg.common.dtControl() << " s）" << std::endl;

    testTfTree(cfg, g);
    testTfTreeMisuse();
    testTfTreeSync(g);
    testGimbalSolver(cfg, g);
    testSequencePredictor(cfg, g);

    if (g_fail == 0) {
        std::cout << "全部通过（" << g_checks << " 项检查）" << std::endl;
        return 0;
    }
    std::cout << "失败 " << g_fail << " / " << g_checks << " 项" << std::endl;
    return 1;
}
