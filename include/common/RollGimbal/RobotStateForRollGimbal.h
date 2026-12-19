// RobotStateForRollGimbal.h — 新控制器（TorqueControllerForRollGimbal 子模组，tcrg::control::）
// 的适配器：状态包 + 控制器封装（本项目直接接触 tcrg 类型的地方，除输出模式外）。
//
// 构型：chassis -> yaw_big(z) -> roll(y，机械锁定角 r) -> yaw_small(z) -> pitch(x) -> head。
// 子模组接口要点（详见 sub_module/TorqueControllerForRollGimbal/include/RobotController.h）：
//   - set_targets(big_yaw, small_yaw, pitch)：**大 yaw 为世界系方位角**
//     psi_b = base_yaw + 大 yaw 关节角（任意有限值，子模组按底盘 yaw 及其导数外推换算为
//     关节目标，自动补偿底盘旋转）；小 yaw 与 pitch 为关节角。点间隔 10 ms，较短轴保持末点；
//   - 状态：raw.mcu（原始 4 轴角度/速度/力矩/温度，顺序 big、roll、small、pitch）、
//     raw.imu（标定前头部 IMU 欧拉角/陀螺）、raw.chassis（MpcChassisFilter：MPC 使用的
//     底盘滤波链完整数据）、raw.mpc（MpcSnapshot：solution.angle/velocity 为 MPC 实际使用
//     的三轴关节角与角速度，predicted_angle/target_window 为未来 10..200 ms 的三轴关节角）；
//   - 拍摄控制：set_capture_control(shutter_release, lens_heater_enable)（流水线 fire → 快门）；
//   - roll 已机械锁定，子模组在所有写入路径将 roll 设为纯力矩 0 N·m。
//
// 姿态与状态来源约定（全部取子模组返回数据，与变换树一致）：
//   1) 底盘姿态取返回的 State::chassis（PoseTracker 滤波与修正后的结果）：
//      R0 = R_G(λ, γ) · Rz(ψ)，其中 λ = slope_angle、γ = slope_direction、ψ = base_yaw；
//      分解为 ZXY 欧拉角写入 info_chassis_yaw/pitch/roll，供 TF、弹道解算与可视化使用。
//      controller_base_yaw = base_yaw（多圈连续，子模组大 yaw 世界系目标的换算基准）。
//   2) 报告关节角取 mpc.solution->angle（大 yaw 连续多圈 / 小 yaw / 标定 pitch），
//      角速度取 mpc.solution->velocity（与 MPC 同源）；无解算时使用 field_calibration
//      标定后的原始关节反馈。
//   3) 返回的底盘姿态与关节由子模组在锁定 roll 角 r = kCalibratedRoll 的链条上解算
//      （PoseTracker 的固定 roll 模式；修正后的底盘、关节与残余旋转共同复现标定 IMU 姿态）：
//      R_head = R0 · Rz(θ_big) · Ry(r) · Rz(θ_small) · Rx(q_pitch)。
//      本工程 TF 的 roll 节点使用同一 r（roll_locked_angle，构造时校验等于 kCalibratedRoll），
//      与同一组返回状态组合后 head 姿态与子模组模型严格一致；raw.mcu.angle[1] 的原始 roll
//      反馈保留在 raw 中供诊断。
//   4) 本工程 TF 世界方位角按虚拟纯 yaw 链定义：ψ_big = info_chassis_yaw + θ_big，
//      ψ_small = info_chassis_yaw + θ_big + θ_small（拆分器/可视化/火控用；输出目标换算经
//      RollGimbalKinematics 精确考虑 roll）。底盘有坡度时 info_chassis_yaw（ZXY 分解的
//      yaw）与 base_yaw（绕坡面法向的 yaw）相差一个随坡度变化的量。
//   5) 子模组大 yaw 世界系目标以 base_yaw 为基准：psi_b = base_yaw + 大 yaw 关节角。
//      下发大 yaw 世界系目标时加 delta = controller_base_yaw - info_chassis_yaw，将本工程
//      TF 方位角换算到该基准；小 yaw / pitch 关节目标经 RollGimbalKinematics 计算。
//   6) 标定后的头部 IMU 欧拉角仅用于显示与记录，不参与底盘位姿解算。
//   ExtraInputInfo 复用 big_small 包（single 包保持 NaN）；未使用的语义不混用。
#ifndef RGR_ROBOT_STATE_FOR_ROLL_GIMBAL_H
#define RGR_ROBOT_STATE_FOR_ROLL_GIMBAL_H

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "RobotController.h"
#include "common/Input/IInputMode.h"
#include "common/RobotConfig.h"

namespace rgr {

// ── ROLL_GIMBAL 状态包 ──
struct RobotState {
    bool valid = false;   // MCU 收到过有效数据（raw.mcu.valid）
    bool ready = false;   // MCU 与 IMU 都收到过有效数据（原始反馈就绪）
    bool simulated = false;  // 子模组离线仿真（无反馈，仅解算数据）

    // 底盘姿态（ZXY 欧拉角，与 ExtraInputInfo / 变换树同一约定）：由返回的
    // State::chassis（base_yaw、slope_angle、slope_direction）按 R0 = R_G(λ, γ)·Rz(ψ)
    // 分解得到，不使用原始 IMU 与关节自行反解。
    double info_chassis_yaw = 0.0, info_chassis_pitch = 0.0, info_chassis_roll = 0.0;
    // 返回的 State::chassis.base_yaw（底盘对地 yaw，多圈连续）：子模组把大 yaw 世界系目标
    // psi_b 换算为关节目标时以它为基准；无解算时为 0。
    double controller_base_yaw = 0.0;
    // 底盘世界坐标（米）：子模组无平动观测量，恒为 0（世界原点取在底盘上）
    double chassis_x = 0.0, chassis_y = 0.0, chassis_z = 0.0;

    // 报告关节角（rad）：优先取 solution->angle（大 yaw 连续多圈 / 小 yaw / 标定 pitch）；
    // roll 为子模组运动学锁定 roll 角（roll_locked_angle，与返回底盘/关节同一模型解算），
    // 原始 MCU roll 保留在 raw.mcu.angle[1]。
    double yaw_big_joint = 0.0;
    double yaw_small_joint = 0.0;
    double pitch_joint = 0.0;
    double roll_joint = 0.0;
    // 关节角速度（rad/s；优先取 solution->velocity，否则取标定后的原始反馈）
    double yaw_big_velocity = 0.0, yaw_small_velocity = 0.0, pitch_velocity = 0.0;

    // 本工程 TF 世界虚拟方位角（多圈连续；ψ_big = info_chassis_yaw + θ_big，
    // ψ_small = ψ_big + θ_small）
    double yaw_big_azimuth = 0.0;
    double yaw_small_azimuth = 0.0;

    // 标定后的头部 IMU 欧拉角（ZXY，rad；仅用于显示/记录，不参与底盘位姿解算）
    double imu_euler_yaw = 0.0, imu_euler_pitch = 0.0, imu_euler_roll = 0.0;

    // MCU 状态位
    uint8_t tracking_switch = 0;   // 电控自瞄开关（只读；本控制器无主机下发的自瞄总开关）
    uint8_t color = 0;             // 颜色标记

    // MPC 预测/目标序列（行 i 对应未来 (i+1)*10 ms；世界虚拟方位角与关节角）
    std::vector<double> pred_big_joint_seq;      // solution->predicted_angle 大 yaw 关节角
    std::vector<double> pred_small_azimuth_seq;  // chassis_yaw + predicted big + predicted small
    std::vector<double> ref_small_azimuth_seq;   // chassis_yaw + target big + target small

    // 子模组原始分组（供可视化/诊断；不参与解算与下发）
    tcrg::control::RobotController::State raw;
};

// 子模组状态 → 本项目状态包（唯一转换点；roll_fallback 为控制器运动学锁定 roll 角，
// 传配置 roll_locked_angle，构造时已校验等于子模组 kCalibratedRoll；与返回底盘/关节配套使用）
RobotState toRobotState(const tcrg::control::RobotController::State& st,
                        double roll_fallback);

// 状态包 → ExtraInputInfo：底盘位姿 + **big_small 包**（single 包保持 NaN）
ExtraInputInfo toExtraInputInfo(const RobotState& st);

// ============================================================================
// RobotControllerAdapter — tcrg::control::RobotController 的构造、状态读取与安全交还
// ============================================================================
class RobotControllerAdapter {
public:
    // simulate=false：按配置 deviceName 启动现场控制（start 会请求设备控制权）；
    // simulate=true ：调用子模组 start_simulation（离线，无反馈；仅用于离线验证）。
    explicit RobotControllerAdapter(bool simulate = false);
    ~RobotControllerAdapter();

    RobotControllerAdapter(const RobotControllerAdapter&) = delete;
    RobotControllerAdapter& operator=(const RobotControllerAdapter&) = delete;

    tcrg::control::RobotController& controller() { return *rc_; }
    /// 本构型（roll_gimbal）配置分支
    const RobotConfig::BigSmallYawParams::RollGimbalBranch& params() const { return params_; }
    /// 目标序列间隔（秒），= roll_gimbal.robot_controller.dt_control（0.01）
    double dtControl() const { return dt_control_; }

    /// 当前状态快照（线程安全：内部 getState 自带锁；首次收到解算时记录接管姿态）
    RobotState state();
    /// 供 CameraInputMode 的后台采样线程使用
    ExtraInputInfo sampleExtraInfo();

    /// 安全停止（幂等）：闭环回到接管姿态并确认静止后交还设备，打印交还结果；
    /// 仿真模式只停止线程。须在输出线程停止后调用。
    void stop();

private:
    bool simulate_ = false;
    bool stopped_ = false;
    double dt_control_ = 0.0;
    RobotConfig::BigSmallYawParams::RollGimbalBranch params_;
    std::unique_ptr<tcrg::control::RobotController> rc_;

    // 接管姿态（首次就绪时记录；stop() 回程目标）
    std::mutex takeover_mtx_;
    bool has_takeover_ = false;
    double takeover_big_ = 0.0, takeover_small_ = 0.0, takeover_pitch_ = 0.0;
};

}  // namespace rgr

#endif // RGR_ROBOT_STATE_FOR_ROLL_GIMBAL_H
