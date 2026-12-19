// RobotTfTree.h
#ifndef ROBOT_TF_TREE_H
#define ROBOT_TF_TREE_H

#include <string>

#include <opencv2/opencv.hpp>

#include "common/RobotConfig.h"          // YawMode
#include "common/TransformTree/TransformTreeManager.h"

// 基于 TransformTreeManager 实现的机器人坐标系变换树。
//
// yaw 构型在**构造时**由 RobotConfig::common.big_small_yaw.mode 定型，运行中不可切换：
//   - YawMode::SINGLE（单 yaw）：
//        root -> world -> chassis -> yaw -> pitch -> head -> (imu, camera, muzzle)
//        yaw 节点（setYaw）即云台 yaw 关节（相对底盘单关节）；
//   - YawMode::BIG_SMALL（大/小双 yaw）：
//        root -> world -> chassis -> yaw_big -> yaw_small -> pitch -> head -> (imu, camera, muzzle)
//        yaw_big（setYawBig）：大 yaw 关节（相对底盘）；
//        yaw_small（setYawSmall）：小 yaw 关节（相对大 yaw），其节点位置 = 配置里
//        小 yaw 轴相对大 yaw 轴的 xyz 偏移（**大 yaw 系**，随大 yaw 一起旋转）；
//        「云台瞄准方向」由两级之和决定（θ_big + θ_small），见 GimbalSolver。
//   - YawMode::ROLL_GIMBAL（大/小双 yaw + roll），全部使用子模组定义的坐标：
//        root -> world -> chassis -> yaw_big -> roll -> yaw_small -> pitch -> head -> (imu, camera, muzzle)
//        chassis 节点 = R_G(λ, γ)（坡面倾斜的 ZXY 欧拉角分解）；
//        yaw_big（setYawBig）= 子模组世界大 yaw ψ_big = base_yaw + θ_big（绕坡面法向，
//        即 TF 的 world yaw；不是相对底盘的关节角），节点角即 ExtraInputInfo::big_small.yaw_big_pos；
//        roll 节点欧拉角 (0, 0, roll)（绕 y 轴），roll 角由 setRoll 每帧写入**控制器运动学
//        锁定 roll 角**（ExtraInputInfo::big_small.roll_angle，与子模组返回底盘/关节同一模型）；
//        yaw_small（setYawSmall）为小 yaw 关节角 θ_small（相对 roll）；
//        roll / yaw_small / pitch 节点位置均取配置的 3D 关节偏移。
//
// 两种双 yaw 构型（BIG_SMALL / ROLL_GIMBAL）共用 setYawBig / setYawSmall / yawBig / yawSmall；
// BIG_SMALL 的 yaw_big 是相对底盘的关节角，ROLL_GIMBAL 的 yaw_big 是子模组世界大 yaw。
// 「云台瞄准方向」的虚拟纯 yaw 链以 effectiveSmallYawAxisOffset() 为小 yaw 轴偏移。
//
// ⚠ 给后续修改者：**越界调用立刻抛出 std::logic_error**（例如双 yaw 构型下调 setYaw /
//   用 RobotTfTree::YAW 取节点），绝不静默按另一种构型的语义执行。
class RobotTfTree {
public:
    RobotTfTree();

    // 当前构型（构造时定型）
    YawMode yawMode() const { return yaw_mode_; }
    // 严格判定：仅 BIG_SMALL 为 true（所有通用双 yaw 判断一律用 isDualYaw()）
    bool isBigSmallYaw() const { return yaw_mode_ == YawMode::BIG_SMALL; }
    bool isRollGimbal() const { return yaw_mode_ == YawMode::ROLL_GIMBAL; }
    // 是否为双 yaw 构型（BIG_SMALL 或 ROLL_GIMBAL，即 mode != SINGLE）
    bool isDualYaw() const { return yaw_mode_ != YawMode::SINGLE; }

    // chassis 位置与欧拉角设置接口（所有构型通用）
    void setChassisPosition(float x, float y, float z);
    void setChassisEuler(float yaw, float pitch, float roll);

    // ── yaw 关节设置（按构型区分，越界调用抛出 std::logic_error）──
    // 单 yaw 构型（SINGLE）：yaw 关节角（绕 z 轴）
    void setYaw(float yaw);
    // 双 yaw 构型（BIG_SMALL / ROLL_GIMBAL）：大 yaw 关节角（相对底盘，绕 z 轴）
    void setYawBig(float yaw_big);
    // 双 yaw 构型（BIG_SMALL / ROLL_GIMBAL）：小 yaw 关节角（相对前一级，绕 z 轴）
    void setYawSmall(float yaw_small);

    // ── yaw 关节读取（按构型区分，越界调用抛出 std::logic_error）──
    float yawSingle() const;   // SINGLE：yaw 关节角
    float yawBig() const;      // 双 yaw：大 yaw 关节角
    float yawSmall() const;    // 双 yaw：小 yaw 关节角

    // ROLL_GIMBAL 专用：roll 关节角（绕 y 轴，rad；控制器运动学锁定值，每帧由 TfTreeSync 写入）
    void setRoll(float roll);
    float rollAngle() const;

    // pitch 关节（绕 x 轴），所有构型通用
    void setPitch(float pitch);

    // 小 yaw 节点相对父节点的偏移（米）：
    //   BIG_SMALL  ：small yaw 轴相对大 yaw 轴的偏移（大 yaw 系，来自配置 tf.small_yaw_offset_*）；
    //   ROLL_GIMBAL：small yaw 轴相对 roll 的偏移（roll 系，来自配置 tf.small_yaw_joint_offset_*）；
    //   SINGLE     ：零向量（该构型不存在小 yaw 轴）。
    cv::Vec3f smallYawAxisOffset() const { return small_yaw_axis_offset_; }

    // 小 yaw 轴相对大 yaw 轴的**有效**偏移（**大 yaw 系**，米；GimbalSolver 解算虚拟 yaw 链用）：
    //   SINGLE     ：零向量；
    //   BIG_SMALL  ：small yaw 节点位置（= 配置小 yaw 轴偏移）；
    //   ROLL_GIMBAL：roll 节点位置 + Ry(当前 roll 关节角)·small yaw 节点位置
    //                （随 setRoll 写入的 roll 角实时变化）。
    cv::Vec3f effectiveSmallYawAxisOffset() const;

    void unlock();
    void lockAndComputeCache();
    bool isLocked() const;

    cv::Vec3f transformPoint(const std::string& from, const std::string& to, const cv::Vec3f& point) const;
    cv::Vec3f transformEuler(const std::string& from, const std::string& to, const cv::Vec3f& euler) const;
    cv::Vec3f transformVector(const std::string& from, const std::string& to, const cv::Vec3f& vector) const;

    // 全部可调状态（chassis 位姿、yaw/pitch 关节角、锁定状态）。
    // yaw / yawBig+yawSmall 两套字段**按构型只填一套**，另一套为 NaN（防止跨构型误用）。
    struct State {
        cv::Vec3f chassisPosition = cv::Vec3f(0.0f, 0.0f, 0.0f);
        cv::Vec3f chassisEuler    = cv::Vec3f(0.0f, 0.0f, 0.0f);
        float yaw      = std::numeric_limits<float>::quiet_NaN();  // SINGLE 专用
        float yawBig   = std::numeric_limits<float>::quiet_NaN();  // 双 yaw 专用
        float yawSmall = std::numeric_limits<float>::quiet_NaN();  // 双 yaw 专用
        float roll     = std::numeric_limits<float>::quiet_NaN();  // ROLL_GIMBAL 专用
        float pitch    = 0.0f;
        bool  locked   = false;
        YawMode mode   = YawMode::SINGLE;   // 保存时的构型（restoreState 会校验）
    };
    // 保存全部状态到结构体（只读节点数据，不检查锁）
    State saveState() const;
    // 从结构体恢复全部状态（内部自动 unlock 并设置各关节，若原状态为上锁则重新上锁）；
    // 状态构型与当前树构型不符时抛出 std::logic_error
    void restoreState(const State& state);

    TransformTreeManager& manager();
    const TransformTreeManager& manager() const;

    // 节点命名常量
    static constexpr const char* ROOT    = "root";
    static constexpr const char* WORLD   = "world";
    static constexpr const char* CHASSIS = "chassis";
    static constexpr const char* YAW     = "yaw";        // SINGLE 构型的 yaw 关节
    static constexpr const char* YAW_BIG   = "yaw_big";  // 双 yaw 构型的大 yaw 关节
    static constexpr const char* ROLL      = "roll";     // ROLL_GIMBAL 构型的 roll 关节
    static constexpr const char* YAW_SMALL = "yaw_small";// 双 yaw 构型的小 yaw 关节
    static constexpr const char* PITCH   = "pitch";
    static constexpr const char* HEAD    = "head";
    static constexpr const char* IMU     = "imu";
    static constexpr const char* CAMERA  = "camera";
    static constexpr const char* MUZZLE  = "muzzle";

private:
    // 构型校验：不符则抛出 std::logic_error（what = 调用者名字）
    void requireSingle(const char* what) const;
    void requireDual(const char* what) const;
    void requireRoll(const char* what) const;

    TransformTreeManager manager_;
    YawMode     yaw_mode_ = YawMode::SINGLE;
    cv::Vec3f   small_yaw_axis_offset_ = cv::Vec3f(0.0f, 0.0f, 0.0f);
};

#endif // ROBOT_TF_TREE_H
