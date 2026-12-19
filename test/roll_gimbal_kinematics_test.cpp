// roll_gimbal_kinematics_test.cpp — ROLL_GIMBAL 精确关节换算（RollGimbalKinematics）的纯数学自测
//
// 不读取机器配置、不依赖 config/selector.yaml 与任何控制器；只验证 rgr::virtualAimToJoints
// 与 rgr::jointsToVirtualAim 的数学关系：
//   1) 精确链方向匹配：Rz(θ_big)·Ry(r)·Rz(θ_s)·Rx(q_p)·e_y == Rz(ψ_v)·Rx(p_v)·e_y；
//   2) 联合往返：virtualAimToJoints → jointsToVirtualAim 与 jointsToVirtualAim →
//      virtualAimToJoints 在各自定义域内还原输入；
//   3) 网格覆盖：roll = 0 与 0.0092934（子模组 kCalibratedRoll）以及多组
//      θ_big / ψ_v / p_v / θ_s / q_p；
//   4) roll = 0 的闭式解：θ_s = ψ_v − θ_big，q_p = p_v（cos p_v > 0）。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "common/RollGimbal/RollGimbalKinematics.h"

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
        std::printf("  [FAIL] %s: got %.17g want %.17g (|diff|=%.3g > %.3g)\n",
                    what.c_str(), got, want, std::fabs(got - want), tol);
        ++g_fail;
    }
}

// 角度差归一到 (-π, π]
double angleDiff(double a, double b) {
    return std::remainder(a - b, 2.0 * M_PI);
}

void checkAngle(double got, double want, double tol, const std::string& what) {
    ++g_checks;
    const double d = angleDiff(got, want);
    if (!(std::fabs(d) <= tol)) {
        std::printf("  [FAIL] %s: got %.17g want %.17g (wrapped diff=%.3g > %.3g)\n",
                    what.c_str(), got, want, d, tol);
        ++g_fail;
    }
}

// 独立实现的旋转矩阵作用（不调用被测头文件），用于核对链方向
struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

Vec3 applyRz(double a, const Vec3& v) {
    const double c = std::cos(a), s = std::sin(a);
    return {c * v.x - s * v.y, s * v.x + c * v.y, v.z};
}

Vec3 applyRy(double a, const Vec3& v) {
    const double c = std::cos(a), s = std::sin(a);
    return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
}

Vec3 applyRx(double a, const Vec3& v) {
    const double c = std::cos(a), s = std::sin(a);
    return {v.x, c * v.y - s * v.z, s * v.y + c * v.z};
}

Vec3 applyChain(double big, double small, double pitch, double roll, const Vec3& v) {
    return applyRz(big, applyRy(roll, applyRz(small, applyRx(pitch, v))));
}

Vec3 applyVirtual(double total_yaw, double pitch, const Vec3& v) {
    return applyRz(total_yaw, applyRx(pitch, v));
}

double norm(const Vec3& v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

double dist(const Vec3& a, const Vec3& b) {
    const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

const std::vector<double> kRolls = {0.0, 0.0092934, -0.0092934, 0.2, -0.5, 0.8};
const std::vector<double> kBigYaws = {-3.1, -2.0, -1.0, -0.35, 0.0, 0.35, 1.0, 2.0, 3.1};
const std::vector<double> kDeltas = {-2.8, -1.9, -1.0, -0.4, -0.1, 0.0, 0.1, 0.4, 1.0, 1.9, 2.8};
const std::vector<double> kVirtualPitches = {-1.3, -0.8, -0.4256, -0.1, 0.0, 0.153, 0.5, 1.0, 1.3};
const std::vector<double> kJointPitches = {-1.3, -0.8, -0.4256, -0.1, 0.0, 0.153, 0.5, 1.0, 1.3};
const std::vector<double> kSmallYaws = {-2.5, -1.5, -0.9, -0.4256, -0.1, 0.0,
                                        0.1, 0.5, 0.9346, 1.5, 2.5};

void testWrapToPi() {
    const double angles[] = {0.0, 0.5, -0.5, M_PI, -M_PI, 1.5 * M_PI, -1.5 * M_PI,
                             7.3, -7.3, 100.0, -100.0};
    for (double a : angles) {
        const double w = rgr::wrapToPi(a);
        check(w >= -M_PI && w <= M_PI, "wrapToPi 结果落在 [-π, π]");
        checkNear(angleDiff(w, a), 0.0, 1e-12, "wrapToPi 与输入同角");
    }
}

// θ_big / ψ_v / p_v / roll 网格：virtualAimToJoints 输出关节的精确链方向必须等于虚拟指向
void testVirtualAimToJointsDirection() {
    for (double roll : kRolls) {
        for (double big : kBigYaws) {
            for (double delta : kDeltas) {
                const double total = big + delta;
                for (double pitch : kVirtualPitches) {
                    const rgr::JointAim j = rgr::virtualAimToJoints(total, pitch, big, roll);
                    checkNear(j.big_yaw, big, 0.0, "virtualAimToJoints 原样返回给定 θ_big");

                    const Vec3 ey{0.0, 1.0, 0.0};
                    const Vec3 virtual_dir = applyVirtual(total, pitch, ey);
                    const Vec3 chain_dir = applyChain(j.big_yaw, j.small_yaw, j.pitch, roll, ey);
                    checkNear(dist(virtual_dir, chain_dir), 0.0, 1e-12,
                              "virtualAimToJoints 精确链方向与虚拟指向一致");
                    checkNear(norm(chain_dir), 1.0, 1e-12, "链方向为单位向量");

                    // 反解回虚拟指向（-π, π] 内还原）
                    const rgr::VirtualAim v =
                        rgr::jointsToVirtualAim(j.big_yaw, j.small_yaw, j.pitch, roll);
                    checkAngle(v.total_yaw_joint, total, 1e-12,
                               "virtualAimToJoints → jointsToVirtualAim 还原总 yaw");
                    checkNear(v.pitch, pitch, 1e-12,
                              "virtualAimToJoints → jointsToVirtualAim 还原 pitch");
                }
            }
        }
    }
}

// 关节角网格：jointsToVirtualAim 输出虚拟指向的精确链方向必须等于关节链方向，
// 再经 virtualAimToJoints 还原全部关节角
void testJointsToVirtualAimRoundTrip() {
    for (double roll : kRolls) {
        for (double big : kBigYaws) {
            for (double small : kSmallYaws) {
                for (double pitch : kJointPitches) {
                    const Vec3 ey{0.0, 1.0, 0.0};
                    const Vec3 chain_dir = applyChain(big, small, pitch, roll, ey);
                    const rgr::VirtualAim v = rgr::jointsToVirtualAim(big, small, pitch, roll);
                    const Vec3 virtual_dir = applyVirtual(v.total_yaw_joint, v.pitch, ey);
                    checkNear(dist(chain_dir, virtual_dir), 0.0, 1e-12,
                              "jointsToVirtualAim 虚拟指向与关节链方向一致");
                    checkNear(norm(virtual_dir), 1.0, 1e-12, "虚拟指向为单位向量");

                    const rgr::JointAim j =
                        rgr::virtualAimToJoints(v.total_yaw_joint, v.pitch, big, roll);
                    checkNear(j.big_yaw, big, 0.0,
                              "jointsToVirtualAim → virtualAimToJoints 还原 θ_big");
                    checkAngle(j.small_yaw, small, 1e-12,
                               "jointsToVirtualAim → virtualAimToJoints 还原 θ_small");
                    checkNear(j.pitch, pitch, 1e-12,
                              "jointsToVirtualAim → virtualAimToJoints 还原 pitch");

                    // 还原后的关节角直接给出的链方向也必须一致
                    const Vec3 chain_dir2 = applyChain(j.big_yaw, j.small_yaw, j.pitch, roll, ey);
                    checkNear(dist(chain_dir2, chain_dir), 0.0, 1e-12,
                              "往返后的关节链方向保持不变");
                }
            }
        }
    }
}

// roll = 0 的闭式解与逆运算：θ_s = wrap(ψ_v − θ_big)，q_p = p_v
void testRollZeroClosedForm() {
    for (double big : kBigYaws) {
        for (double delta : kDeltas) {
            const double total = big + delta;
            for (double pitch : kJointPitches) {
                const rgr::JointAim j = rgr::virtualAimToJoints(total, pitch, big, 0.0);
                checkAngle(j.small_yaw, delta, 1e-12,
                           "roll=0：θ_small = ψ_v − θ_big（mod 2π）");
                checkNear(j.pitch, pitch, 1e-12, "roll=0：q_pitch = p_v");

                const rgr::VirtualAim v = rgr::jointsToVirtualAim(big, j.small_yaw, j.pitch, 0.0);
                checkAngle(v.total_yaw_joint, total, 1e-12, "roll=0：反解总 yaw 还原");
                checkNear(v.pitch, pitch, 1e-12, "roll=0：反解 pitch 还原");
            }
        }
    }
}

} // namespace

int main() {
    testWrapToPi();
    testVirtualAimToJointsDirection();
    testJointsToVirtualAimRoundTrip();
    testRollZeroClosedForm();
    std::printf("checks = %d, failed = %d\n", g_checks, g_fail);
    std::cout << (g_fail == 0 ? "ALL PASS" : "FAILED") << std::endl;
    return g_fail == 0 ? 0 : 1;
}
