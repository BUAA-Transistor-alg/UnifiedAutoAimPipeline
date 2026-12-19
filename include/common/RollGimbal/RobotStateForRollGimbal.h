// RobotStateForRollGimbal.h — 新控制器（TorqueControllerForRollGimbal 子模组，tcrg::control::）
// 的适配器：状态包 + 控制器封装（本项目直接接触 tcrg 类型的地方，除输出模式外）。
//
// 构型：chassis -> yaw_big(z) -> roll(y，机械锁定角 r) -> yaw_small(z) -> pitch(x) -> head。
// 子模组接口要点（详见 sub_module/TorqueControllerForRollGimbal/include/RobotController.h）：
//   - set_targets(big_yaw, small_yaw, pitch)：**大 yaw 为世界系方位角**
//     psi_b = base_yaw + 大 yaw 关节角（任意有限值，子模组按底盘 yaw 及其导数外推换算为
//     关节目标，自动补偿底盘旋转）；小 yaw 与 pitch 为关节角。点间隔 10 ms，较短轴保持末点；
//   - 状态：raw.mcu（原始 4 轴角度/速度/力矩/温度，顺序 big、roll、small、pitch）、
//     raw.imu（标定前头部 IMU 欧拉角/陀螺）、raw.mpc（MpcSnapshot：solution.angle 为
//     解算用三轴关节角；solution->base_yaw 为子模组反解底盘世界系 yaw；predicted_angle/
//     target_window 为未来 10..200 ms 的三轴关节角）；
//   - 拍摄控制：set_capture_control(shutter_release, lens_heater_enable)（流水线 fire → 快门）；
//   - roll 已机械锁定，子模组在所有写入路径将 roll 设为纯力矩 0 N·m。
//
// 姿态来源约定（可逆算、与变换树严格一致）：
//   1) 用子模组 field_calibration（device_ipc/field_calibration.hpp）把原始 MCU 关节与
//      原始头部 IMU 转为标定后的关节与标定后 IMU 欧拉角；roll 固定为 kCalibratedRoll；
//   2) 报告关节角优先取 mpc.solution->angle（大 yaw 连续多圈 / 小 yaw / 标定 pitch），
//      无解算时取标定后的原始关节值；**roll 取控制器反馈的真实 roll 关节角**
//      （raw.mcu.angle[1]，'标定前'原值）；仅无 MCU 反馈（仿真）时退回配置锁定角；
//   3) 头部真实姿态 R_imu = Rz(imu.yaw)·Rx(imu.pitch)·Ry(imu.roll)（标定后，ZXY）；
//      链 B(q) = Rz(θ_big)·Ry(r)·Rz(θ_small)·Rx(q_pitch)（r = 真实 roll 角）；底盘姿态
//      R0 = R_imu·B(q)^T，分解为 ZXY 欧拉角作为 chassis_yaw/pitch/roll（构造上保证树头部
//      姿态 = 标定 IMU 姿态）；
//   4) 本工程世界方位角按虚拟纯 yaw 链定义：ψ_big = info_chassis_yaw + θ_big，
//      ψ_small = info_chassis_yaw + θ_big + θ_small（拆分器/可视化/火控用；输出目标换算经
//      RollGimbalKinematics 精确考虑 roll）。
//   5) 子模组对“世界系大 yaw 目标”的换算基准是它自己的底盘反解 yaw（solution->base_yaw，
//      滤波后、吸收后的值）；本工程 TF 的底盘 yaw（info_chassis_yaw）由标定 IMU + 报告
//      关节（含真实 roll）反解。两者定义差 delta = controller_base_yaw - info_chassis_yaw；
//      下发大 yaw 世界系目标时加 delta，换算回本工程世界系即一致。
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
    bool ready = false;   // MCU 与 IMU 都收到过有效数据（可反解底盘姿态）
    bool simulated = false;  // 子模组离线仿真（无反馈，仅解算数据）

    // 底盘姿态（ZXY 欧拉角，与 ExtraInputInfo / 变换树同一约定）
    double info_chassis_yaw = 0.0, info_chassis_pitch = 0.0, info_chassis_roll = 0.0;
    // 子模组反解底盘世界系 yaw（多圈连续，solution->base_yaw；无解算时回退 info_chassis_yaw）：
    // 子模组把大 yaw 世界系目标 psi_b 换算为关节目标时以它为基准。
    double controller_base_yaw = 0.0;
    // 底盘世界坐标（米）：子模组无平动观测量，恒为 0（世界原点取在底盘上）
    double chassis_x = 0.0, chassis_y = 0.0, chassis_z = 0.0;

    // 报告关节角（rad）：roll 为控制器反馈的真实 roll 关节角（无反馈时为配置回退值）；
    // 大 yaw 有解算时为连续多圈值
    double yaw_big_joint = 0.0;
    double yaw_small_joint = 0.0;
    double pitch_joint = 0.0;
    double roll_joint = 0.0;
    // 关节角速度（rad/s；优先取 solution->velocity，否则取标定后的原始反馈）
    double yaw_big_velocity = 0.0, yaw_small_velocity = 0.0, pitch_velocity = 0.0;

    // 虚拟世界方位角（多圈连续；ψ_big = chassis_yaw + θ_big，ψ_small = ψ_big + θ_small）
    double yaw_big_azimuth = 0.0;
    double yaw_small_azimuth = 0.0;

    // 标定后的头部 IMU 欧拉角（ZXY，rad）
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

// 子模组状态 → 本项目状态包（唯一转换点；roll_fallback 仅用于无 MCU 反馈的仿真/回退，
// 真实反馈存在时 roll 取 st.mcu.angle[1]）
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

    /// 当前状态快照（线程安全：内部 getState 自带锁；首次就绪时记录接管姿态）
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
