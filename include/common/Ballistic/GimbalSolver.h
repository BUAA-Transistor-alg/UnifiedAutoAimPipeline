// GimbalSolver.h — 云台角度解算器与只读枪口几何接口。
// 保留原 yaw / pitch 搜索，并为联合 Newton 解算提供世界系初始状态及角度导数。
#ifndef GIMBAL_SOLVER_H
#define GIMBAL_SOLVER_H

#include <chrono>
#include <limits>
#include <memory>

#include <Eigen/Core>

#include <opencv2/opencv.hpp>

#include "common/Ballistic/BallisticSolver.h"
#include "common/SelfMotionState.h"
#include "common/TaskPool.h"
#include "common/TransformTree/RobotTfTree.h"

// 云台角度解算器：将目标点（world 系 3D 坐标）解算为云台 yaw / pitch 角度。
//
// - 内部维护一个独立的 RobotTfTree（各节点偏移参数来自 RobotConfig；yaw 构型同样
//   由配置定型，见 RobotTfTree），供坐标解算使用，与外部实时变换树互不影响；
// - yaw 解算（由 RobotTfTree::computeYawToAimTarget 迁移而来，语义不变）：
//   在 pitch 关节为 0 时，使 muzzle 系 +y 射线在 world xy 平面上的投影经过目标点 xy 投影；
//   ★ 双 yaw 构型（YawMode::BIG_SMALL / YawMode::ROLL_GIMBAL）下的推广：原 yaw 关节拆成
//     串联的两级绕 z 旋转，两级旋转**可合并**，但小 yaw 轴相对大 yaw 轴有横向偏移
//     p_s（RobotTfTree::effectiveSmallYawAxisOffset()，大 yaw 系），该偏移随大 yaw
//     一起旋转。因此把「有效 yaw 旋转中心」取为
//         K_s(θ_big) = chassis + Rc·( p_big + Rz(θ_big)·p_s )
//     后，原来的解算公式**完全不变**，解出的 yaw = θ_total = θ_big + θ_small。
//     BIG_SMALL：yaw_big 节点为相对底盘的大 yaw 关节角 θ_big，θ_total 加底盘 yaw 修正后
//     为小 yaw 输出世界方位角；ROLL_GIMBAL：chassis 节点为 R_G(λ,γ) 的 ZXY 分解，
//     yaw_big 节点为子模组世界大 yaw ψ_big = base_yaw + θ_big，θ_total 直接就是世界方位角，
//     p_s 已把锁定 roll 折进大 yaw 系（roll 偏移 + Ry(r)·small yaw 偏移），pitchPos 取
//     PITCH 节点位置（3D）；精确关节换算见 RollGimbalKinematics.h。
//     yawBig 由调用方按预测时刻给定（见 solveAim(..., yawBig) /
//     computeYawToAimTarget(..., yawBig)），单 yaw 构型下等价于原来的行为。
// - pitch 解算：给定 yaw，把「world 系下目标点 3D 坐标相对 muzzle 系原点的相对位置」
//   连同该 yaw 一起传入 BallisticSolver，取使弹道最近点 distance 最短的 pitch；
//   最短 distance 超过阈值（RobotConfig::gimbal.distanceThreshold）时解算失效；
// - solveAim：打包解算 yaw + pitch，任意一步失效即返回 success = false。
class GimbalSolver {
public:
    // ============ 发射几何快照与初始状态（世界系） ============
    // 一次求解期间保持不变；yaw_position 为有效 yaw 中心在 chassis 系中的位置。
    // 双 yaw 构型下固定快照的 yaw_big 节点角（BIG_SMALL 为关节角，ROLL_GIMBAL 为世界大 yaw），
    // 待求 yaw 为 yaw_big 节点角 + yaw_small 节点角。
    struct LaunchGeometry {
        Eigen::Vector3d chassis_position = Eigen::Vector3d::Zero();
        // 自身平动速度（world 系，m/s）：发射时刻的平台速度，叠加进弹丸世界初速度。
        // 来源为 SelfMotionState::velocityAt(该点发射时刻)；当前占位实现恒为 0。
        Eigen::Vector3d chassis_velocity = Eigen::Vector3d::Zero();
        Eigen::Matrix3d chassis_rotation = Eigen::Matrix3d::Identity();
        Eigen::Vector3d yaw_position = Eigen::Vector3d::Zero();
        Eigen::Vector3d pitch_position = Eigen::Vector3d::Zero();
        Eigen::Vector3d muzzle_offset = Eigen::Vector3d::Zero(); // headPos + muzzlePos
        double current_yaw = 0.0;
        double current_pitch = 0.0;
        double bullet_velocity = 0.0;
        double pitch_min = 0.0;
        double pitch_max = 0.0;
        double stop_z = 0.0;
    };

    struct LaunchState {
        Eigen::Vector3d position = Eigen::Vector3d::Zero();  // 枪口位置（m）
        Eigen::Vector3d velocity = Eigen::Vector3d::Zero();  // 弹丸初速度（m/s）
        // 第 0 / 1 列分别为对 yaw / pitch（rad）的偏导，包含枪口偏心影响。
        Eigen::Matrix<double, 3, 2> position_jacobian = Eigen::Matrix<double, 3, 2>::Zero();
        Eigen::Matrix<double, 3, 2> velocity_jacobian = Eigen::Matrix<double, 3, 2>::Zero();
    };

    // 只读内部树；双 yaw 构型且 yawBig 有限时使用给定大 yaw，其余情况使用当前树状态。
    LaunchGeometry captureLaunchGeometry(
        float yawBig = std::numeric_limits<float>::quiet_NaN()) const;
    // 只计算候选发射姿态，不修改坐标树，可对同一快照并行调用。
    static LaunchState evaluateLaunchState(const LaunchGeometry& geometry,
                                          double yaw, double pitch);

    // 打包解算结果
    struct AimResult {
        bool   success = false;   // 是否解算成功
        float  yaw     = 0.0f;    // 解算出的 yaw（弧度，归一化到 (-pi, pi]）；
                                  // 双 yaw 构型下为 θ_total = θ_big + θ_small
        float  pitch   = 0.0f;    // 解算出的 pitch（弧度）
        double distance = 0.0;    // 弹道最近点与目标的距离（米）
        double flight_time = 0.0; // 解算成功时选取的云台角度参数所用的弹道飞行时间（秒）
    };

    // self_motion：自身运动状态提供器（不能为空）。构造后由调用方在每次取几何快照前
    // 调 setSelfMotionTime() 按发射时刻同步底盘位置与自身速度。
    explicit GimbalSolver(std::shared_ptr<SelfMotionState> self_motion);

    // 内部坐标系树（调用方可直接同步底盘位姿 / 云台角度 / 状态）
    RobotTfTree& tree() { return *tree_; }
    const RobotTfTree& tree() const { return *tree_; }

    // 当前 yaw 构型（由内部树构造时定型）：
    //   isDualYaw()：BIG_SMALL 或 ROLL_GIMBAL（所有通用双 yaw 判断一律用它）；
    //   isBigSmallYaw() / isRollGimbal()：严格构型判断。
    bool isDualYaw() const { return tree_->isDualYaw(); }
    bool isBigSmallYaw() const { return tree_->isBigSmallYaw(); }
    bool isRollGimbal() const { return tree_->isRollGimbal(); }

    // 有效 yaw 旋转中心相对 chassis 的位置（米，chassis 系）：
    //   SINGLE    ：yaw 节点位置；
    //   双 yaw    ：p_big + Rz(yaw_big)·effectiveSmallYawAxisOffset()。
    // 无参版用内部树当前 yaw_big 节点角；带 yawBig 版用于并行解算（双 yaw 专用）。
    cv::Vec3f effectiveYawPos() const;
    cv::Vec3f effectiveYawPos(float yawBig) const;

    // 按发射时刻查询 SelfMotionState，写入内部树底盘位置与自身速度（供
    // captureLaunchGeometry 快照、muzzleWorldOrigin / yawWorldOrigin 及旧解算路径使用）。
    // 内部树需处于解锁状态。
    void setSelfMotionTime(std::chrono::steady_clock::time_point timestamp);

    // 便捷同步接口（作用于内部树，调用前需确保内部树处于解锁状态）
    void setChassisPosition(float x, float y, float z);
    void setChassisEuler(float yaw, float pitch, float roll);
    void setYaw(float yaw);
    void setYawBig(float yaw_big);
    void setYawSmall(float yaw_small);
    void setPitch(float pitch);

    // 默认弹丸初速（m/s），可在运行时覆盖
    void setBulletVelocity(double v) { bullet_velocity_ = v; }
    double bulletVelocity() const { return bullet_velocity_; }
    double distanceThreshold() const { return distance_threshold_; }

    // 运行时调整 pitch 搜索范围 / 步长（弧度），默认来自 RobotConfig::gimbal
    void setPitchRange(float min, float max) {
        pitch_min_ = min;
        pitch_max_ = max;
    }
    void setPitchSearchStep(float step) { pitch_step_ = step; }

    // yaw 解算：在给定 pitch 下，使 muzzle 系 +y 方向（Rz(yaw)*Rx(pitch)*[0,1,0]）在 world xy
    // 平面上的投影经过目标点 xy 投影（muzzle 原点位置随 pitch 一并计入）。pitch = 0 时退化为
    // 原有"水平瞄准"语义。只读取内部树节点数据，不依赖变换缓存，不受上锁限制。
    // 成功返回 true 并写入 yawOut（归一化到 (-pi, pi]）；
    // 失败（退化 / 无解 / 射线背向目标等）返回 false，yawOut 置为内部树当前 yaw。
    // ★ 双 yaw 构型下解出的是 θ_total = yaw_big 节点角 + yaw_small 节点角（用内部树**当前**
    //   yaw_big 节点角算有效旋转中心；预测时域内应改用下面的带 yawBig 重载逐点给定）。
    bool computeYawToAimTarget(const cv::Vec3f& targetWorld, float pitch, float& yawOut) const;

    // 双 yaw 构型专用重载：显式给出该预测时刻的 yaw_big 节点角（BIG_SMALL 为相对底盘的大 yaw
    // 关节角；ROLL_GIMBAL 为世界大 yaw ψ_big），有效 yaw 旋转中心随之 =
    // p_big + Rz(yaw_big)·effectiveSmallYawAxisOffset()，解出的 yaw = θ_total。
    // 单 yaw 构型下调用本重载抛出 std::logic_error（构型不匹配，防止误用）。
    bool computeYawToAimTarget(const cv::Vec3f& targetWorld, float pitch, float yawBig,
                               float& yawOut) const;

    // pitch 解算：给定 yaw（需附加），求使 BallisticSolver 最近点 distance 最短的 pitch。
    // 每个候选 pitch 都会重新计算 muzzle 原点（随 pitch 移动）并求相对位置后传入 BallisticSolver。
    // 当 pitch 允许范围较大时，距离曲线可能存在多个局部极小值（弹道较水平 / 较高，非线性阻力下
    // 可能更多）：收集全部局部极小值点，取其中 pitch 最小的一个进行黄金分割细化。
    // 粗搜索的各候选 pitch 评估相互独立，交由内部线程池（TaskPool）并行执行以加速求解；
    // 评估函数只读树数据、不修改内部树（线程安全）。
    // 成功（细化后最短 distance <= 阈值）返回 true 并写入 pitchOut / minDistanceOut /
    // minDistancePlaneOut（弹道平面内距离分量）；否则返回 false。
    bool computePitchToAimTarget(const cv::Vec3f& targetWorld, float yaw, double bulletVelocity,
                                 float& pitchOut, double& minDistanceOut,
                                 double& minDistancePlaneOut) const;
    // 详细版：额外输出选中 pitch 对应的弹道飞行时间 flightTimeOut（秒）
    bool computePitchToAimTarget(const cv::Vec3f& targetWorld, float yaw, double bulletVelocity,
                                 float& pitchOut, double& minDistanceOut,
                                 double& minDistancePlaneOut, double& flightTimeOut) const;
    // 双 yaw 构型专用重载：额外显式给出 yaw_big 节点角（BIG_SMALL 为 θ_big，ROLL_GIMBAL 为 ψ_big）
    bool computePitchToAimTarget(const cv::Vec3f& targetWorld, float yaw, double bulletVelocity,
                                 float yawBig,
                                 float& pitchOut, double& minDistanceOut,
                                 double& minDistancePlaneOut, double& flightTimeOut) const;

    // 当前 muzzle 系原点在 world 系下的坐标（使用内部树当前的 yaw/pitch 关节角；
    // 只读节点数据，不依赖变换缓存/上锁）。muzzleWorldOrigin 调用前需先同步内部树关节角。
    cv::Vec3f muzzleWorldOrigin() const;

    // yaw 系原点（yaw 关节旋转中心）在 world 系下的坐标（只读节点数据，不依赖缓存/上锁）。
    // 供 fire 判定的动态角度阈值计算（瞄准目标与 yaw 原点在 world xy 平面的投影距离）。
    // 双 yaw 构型下取**小 yaw 轴**的旋转中心（含随 θ_big 旋转的偏移）。
    cv::Vec3f yawWorldOrigin() const;

    // 打包解算：先以 pitch = 0 解 yaw，再以该 yaw 解 pitch；
    // 若首轮最近距离超过 distance_iterate_threshold（迭代触发阈值），则用新 pitch 重算 yaw
    // 并再次解 pitch（两轮保留更优者）；最终最近距离不超过 distance_threshold（原阈值）才算成功。
    // 任意一步失效返回 success = false。
    AimResult solveAim(const cv::Vec3f& targetWorld, double bulletVelocity) const;
    // 使用初始弹速（config mcu_telemetry.bullet_velocity.initial，可经
    // setBulletVelocity 覆盖；实际解算时由 SequencePredictor 每帧同步最新遥测值）
    AimResult solveAim(const cv::Vec3f& targetWorld) const;
    // 双 yaw 构型专用：显式给出该预测时刻的 yaw_big 节点角（BIG_SMALL 为 θ_big，ROLL_GIMBAL 为 ψ_big）
    AimResult solveAim(const cv::Vec3f& targetWorld, double bulletVelocity, float yawBig) const;

private:
    // pitch 搜索期间不变的树数据（构造一次后供并行评估读取，避免各线程竞争内部树）
    struct EvalContext {
        cv::Vec3f chassisPos;        // chassis 位置（world）
        cv::Mat   Rc;                // chassis 旋转（chassis -> world）
        cv::Vec3f yawPos;            // **有效** yaw 旋转中心相对 chassis 的位置（见 effectiveYawPos）
        cv::Vec3f pitchPos;          // pitch 节点相对 yaw_small（= 该旋转中心）的位置
        cv::Vec3f u;                 // headPos + muzzlePos（muzzle 原点在 pitch 系中的位置）
        float     totalYaw;          // 当前两级 yaw 关节角之和（SINGLE = yaw 关节角）
        double    stopZ;             // 弹道计算截止高度（world 系，米，由 buildContext 从配置赋值）
    };
    EvalContext buildContext() const;
    // 带显式 yaw_big 节点角（双 yaw 专用；构造时由配置定型，SINGLE 下调用抛出异常）
    EvalContext buildContext(float yawBig) const;

    // 当前两级 yaw 关节角之和（SINGLE = yaw 关节角；双 yaw = θ_big + θ_small）
    float currentTotalYaw() const;

    // yaw 解算主体（几何快照 ctx + 给定 pitch；ctx.yawPos = 有效 yaw 旋转中心）
    bool computeYawToAimTargetImpl(const EvalContext& ctx, const cv::Vec3f& targetWorld,
                                   float pitch, float& yawOut) const;
    // solveAim 主体（useYawBig = true 时用显式 yaw_big 节点角，仅双 yaw）
    AimResult solveAimImpl(const cv::Vec3f& targetWorld, double bulletVelocity,
                           bool useYawBig, float yawBig) const;
    // pitch 解算主体（几何快照 ctx + 给定 yaw）
    bool computePitchToAimTargetImpl(const EvalContext& ctx, const cv::Vec3f& targetWorld,
                                     float yaw, double bulletVelocity,
                                     float& pitchOut, double& minDistanceOut,
                                     double& minDistancePlaneOut, double& flightTimeOut) const;

    // 单个 (yaw, pitch) 下：解析求 muzzle 原点/指向（不修改内部树，线程安全）→ 相对位置
    // → BallisticSolver 最近点结果
    BallisticSolver::NearestResult evaluateDistance(const EvalContext& ctx,
                                                    const cv::Vec3f& targetWorld,
                                                    float yaw, float pitch,
                                                    double bulletVelocity) const;
    // 以粗搜索最优点为中心做黄金分割细化
    float refinePitch(const EvalContext& ctx, const cv::Vec3f& targetWorld, float yaw,
                      double bulletVelocity, float coarseBest) const;

    std::shared_ptr<RobotTfTree>     tree_;      // 内部专用坐标系树（偏移来自 RobotConfig）
    std::shared_ptr<BallisticSolver> ballistic_; // 弹道解算器（弹丸参数来自 RobotConfig）
    std::shared_ptr<SelfMotionState> self_motion_;  // 自身位置/速度来源（非空）
    Eigen::Vector3d self_velocity_ = Eigen::Vector3d::Zero();  // 最近一次 setSelfMotionTime 的自身速度
    mutable TaskPool pool_;        // 线程池：并行加速 pitch 粗搜索评估（始终保持并行）
    // 以下参数均在构造函数中从 RobotConfig（机器配置文件）读取，代码中不写默认值
    double bullet_velocity_;               // 默认弹丸初速（m/s）
    double distance_threshold_;            // 成功阈值（米）：最终最近距离不超过该值才算解算成功
    double distance_iterate_threshold_;    // 迭代触发阈值（米）：首轮距离大于该值则触发迭代优化
    double stop_z_;                        // 弹道计算截止高度（world 系，米），低于该高度停止积分
    float  pitch_min_;                     // pitch 搜索下界（弧度）
    float  pitch_max_;                     // pitch 搜索上界（弧度）
    float  pitch_step_;                    // pitch 粗搜索步长（弧度）
};

#endif // GIMBAL_SOLVER_H
