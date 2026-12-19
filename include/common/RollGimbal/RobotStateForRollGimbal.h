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
//   - 拍摄控制：set_capture_control(shutter_release, lens_heater_enable)（fire → 快门，
//     auto_aim → 镜头加热通道）；
//   - roll 已机械锁定，子模组在所有写入路径将 roll 设为纯力矩 0 N·m。
//
// 姿态与状态来源约定（全部使用子模组定义的坐标）：
//   1) 子模组底盘旋转为 R0 = R_G(λ, γ) · Rz(ψ)，λ = slope_angle、γ = slope_direction、
//      ψ = base_yaw。本工程 TF 的 chassis 节点直接使用 R_G（坡面倾斜，ZXY 欧拉角写入
//      info_chassis_yaw/pitch/roll；该 yaw 分量只是 R_G 倾斜分解的一部分，不是另一套
//      世界 yaw），绕坡面法向的 yaw 写在大 yaw 节点：
//      yaw_big 节点 = ψ_big = base_yaw + θ_big（即子模组的 world_big_yaw），yaw_small 节点 =
//      θ_small（相对 roll 的小 yaw 关节角）。controller_base_yaw = base_yaw（多圈连续）。
//   2) 报告关节角取返回的 PoseTracker 吸收关节角 State::chassis.absorbed_angle（顺序大 yaw、
//      roll、小 yaw、pitch；大 yaw 按与 solution->angle 的连续圈数展开）；无吸收数据时退回
//      mpc.solution->angle（大 yaw 连续多圈 / 小 yaw / 标定 pitch）；无解算时使用
//      field_calibration 标定后的原始关节反馈。角速度取 mpc.solution->velocity。
//   3) PoseTracker 的吸收关节角与返回底盘姿态（R_G、base_yaw）在锁定 roll r 下严格复现
//      标定 IMU 姿态：R_head = R_G · Rz(base_yaw + θ_big_吸收) · Ry(r) · Rz(θ_small_吸收) ·
//      Rx(q_pitch_吸收) = R_IMU。本工程 TF 使用同一组吸收角度与 r，head 姿态与 IMU 实测姿态
//      一致；子模组 MPC 的大 yaw / 小 yaw 状态仍为原始电机角，输出目标换算到其 raw 关节系
//      时减去吸收偏差 absorb_delta_*。
//   4) 世界方位角直接采用子模组定义（绕坡面法向）：ψ_big = base_yaw + θ_big_吸收，
//      ψ_small = ψ_big + θ_small_吸收。拆分器、哨兵扫描、可视化、火控、弹道解算与输出目标
//      全部使用这一套 yaw；输出大 yaw 世界目标 = ψ_big − absorb_delta_big，小 yaw / pitch
//      关节目标 = 运动学换算结果 − absorb_delta_small / absorb_delta_pitch。
//   5) 预测序列由返回的 predicted_angle / target_window 关节角（raw 大/小 yaw、吸收 pitch）
//      加吸收偏差与底盘 yaw 外推 base_yaw + base_yaw_rate·t + 0.5·base_yaw_acceleration·t²
//      得到物理世界 yaw 序列（行 i 对应 t = (i+1)·10 ms）。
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

    // chassis 节点姿态：R_G(λ, γ) 的 ZXY 欧拉角分解（坡面倾斜；其 yaw 分量属于 R_G 的
    // 倾斜分解，世界 yaw 在 yaw_big 节点）。该 R_G 与 base_yaw 均取返回 State::chassis。
    double info_chassis_yaw = 0.0, info_chassis_pitch = 0.0, info_chassis_roll = 0.0;
    // 返回的 State::chassis.base_yaw（绕坡面法向的底盘 yaw，多圈连续，ψ）。
    double controller_base_yaw = 0.0;
    // 底盘世界坐标（米）：子模组无平动观测量，恒为 0（世界原点取在底盘上）
    double chassis_x = 0.0, chassis_y = 0.0, chassis_z = 0.0;

    // 报告关节角（rad）：PoseTracker 吸收关节角（大 yaw 连续多圈 / 小 yaw / pitch / roll），
    // 使返回底盘姿态 + 本组关节角 + 锁定 roll 严格复现标定 IMU 姿态；无吸收数据时退回
    // solution->angle（大 yaw / 小 yaw / pitch）与配置/返回的锁定 roll。
    double yaw_big_joint = 0.0;
    double yaw_small_joint = 0.0;
    double pitch_joint = 0.0;
    double roll_joint = 0.0;
    // 吸收关节角 − 子模组控制器实际使用的 raw 关节角（rad）：大 yaw（按连续圈数取差）、
    // 小 yaw、pitch。输出目标换算到控制器 raw 关节系时使用；无吸收数据时为 0。
    double absorb_delta_big = 0.0, absorb_delta_small = 0.0, absorb_delta_pitch = 0.0;
    // 关节角速度（rad/s；取 solution->velocity，与 MPC 同源）
    double yaw_big_velocity = 0.0, yaw_small_velocity = 0.0, pitch_velocity = 0.0;

    // 子模组定义的世界方位角（绕坡面法向，多圈连续）：
    // ψ_big = base_yaw + θ_big（= 子模组 world_big_yaw，也是 TF yaw_big 节点角），
    // ψ_small = ψ_big + θ_small（小 yaw 输出世界方位角）。
    double yaw_big_azimuth = 0.0;
    double yaw_small_azimuth = 0.0;

    // 标定后的头部 IMU 欧拉角（ZXY，rad；仅用于显示/记录，不参与底盘位姿解算）
    double imu_euler_yaw = 0.0, imu_euler_pitch = 0.0, imu_euler_roll = 0.0;

    // MCU 状态位
    uint8_t tracking_switch = 0;   // 电控自瞄开关（只读；本控制器无主机下发的自瞄总开关）
    uint8_t color = 0;             // 颜色标记

    // MPC 预测/目标序列（行 i 对应未来 (i+1)*10 ms；物理世界方位角，含吸收偏差）
    std::vector<double> pred_big_azimuth_seq;   // base_yaw 外推 + 预测大 yaw + absorb_delta_big
    std::vector<double> pred_small_azimuth_seq; // base_yaw 外推 + 预测大/小 yaw + 吸收偏差
    std::vector<double> ref_small_azimuth_seq;  // base_yaw 外推 + 目标大/小 yaw + 吸收偏差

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
