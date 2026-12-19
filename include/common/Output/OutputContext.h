// OutputContext.h — 输出上下文（流水线阶段间传递的附加信息载体）
//
// 每帧由处理线程（process_thread）产生，随 BallisticRequest / GimbalRequest /
// VisualizeRequest 沿"弹道 → 云台 → 可视化"级联逐级转发，最终传给各输出模式
// （IOutputMode::update 的 ctx 参数）。
// 内容由各级写入/消费：
//  - predict_result  main 弹道线程每帧经 SequencePredictor::predict 产生的结果
//                    （预测云台控制序列 + 瞄准点序列 + yaw 系原点；预测不可用时
//                    为默认无效结果）。GimbalOutput / VisualizeOutput 直接消费，
//                    不再各自持有 SequencePredictor 引用（瞄准点预测仍由 main
//                    每帧统一调用 SequencePredictor 完成）；
//  - fire_out        云台输出阶段（GimbalOutput::update）计算出的 fire 序列，
//                    可视化阶段取首元素控制井形叉丝颜色；
//  - gimbal_enabled  当前是否开启 gimbal 输出模式（main 云台线程转发时写入）；
//  - bsy_sent        大小 yaw 构型下"本帧实际下发给子模组的内容"快照
//                    （GimbalOutputForBigSmallYaw::update 回写；序列取首元素+长度）。
#ifndef OUTPUT_CONTEXT_H
#define OUTPUT_CONTEXT_H

#include <vector>
#include <optional>
#include <cstdint>

#include "common/Ballistic/SequencePredictor.h"
#include "common/BigSmallYaw/RobotStateForBigSmallYaw.h"
#include "common/RollGimbal/RobotStateForRollGimbal.h"
#include "common/RobotConfig.h"

struct OutputContext {
    /// 日志模块分配的预测计划编号，随输出上下文传递。
    std::optional<std::uint64_t> diagnostic_plan_id;
    // 当前 yaw 构型（config common.big_small_yaw.mode；两构型的信息包互不混用，
    // 下游据此决定读哪一包 / 是否绘制大小 yaw 叠加）
    YawMode yaw_mode = YawMode::SINGLE;

    // 新构型（大小 yaw）当帧控制器状态快照：**仅** mode = BIG_SMALL 时由 main 弹道线程
    // 填充（供新构型云台输出模式与可视化使用）；其他构型下保持默认值（valid = false）
    bsy::RobotState bsy_state;

    // roll_gimbal 构型当帧控制器状态快照：**仅** mode = ROLL_GIMBAL 时由 main 弹道线程
    // 填充（供云台输出模式与可视化使用）；其他构型下保持默认值（valid = false）
    rgr::RobotState rgr_state;

    // main 弹道线程每帧写入：当帧 SequencePredictor::predict 的结果
    // （无有效预测 / 已被 invalidate 时保持默认无效 Result，输出模式进入保持模式）
    SequencePredictor::Result predict_result;

    // 大小 yaw 拆分器诊断（GimbalOutputForBigSmallYaw::update 每帧回写；
    // 单 yaw 构型恒为 valid = false）——供可视化显示“角度/参考/越限标志”
    struct BigSmallSplitDiag {
        bool   valid = false;
        int    jump_count = 0;              // 本帧被修正的点数
        int    unlimited_episodes = 0;      // 本帧无限幅运动段数（连续修正算一段）
        bool   over_limit = false;          // 本帧是否发生越软限位修正
        double theta_small_max_abs = 0.0;   // |θ_small| 最大值（rad）
        double soft_min = 0.0, soft_max = 0.0;   // 小 yaw 软限位边界（rad）
        double big_ref_front = 0.0;         // ψ_big* 序列首元素（世界方位角）
        double small_ref_front = 0.0;       // ψ_small* 序列首元素（世界方位角）
    } split_diag;

    std::vector<bool> fire_out;   // GimbalOutput::update 计算出的 fire 序列（首元素供可视化绘制）
    // 与 fire_out.front() 同一火控点的门控结果（已经应用 fire_seq_lead）。
    // valid=false 表示没有判定数据，不能把缺失数据显示成门控失败。
    struct FireGateStatus {
        bool valid = false;
        bool track_ok = false;
        bool second_ok = false;  // 该输出分支实际使用的第二门控
        // 该火控点是否被"目标观测太旧"禁止开火（Armor 专用：所选目标距最近一次真正
        // 观测到该类实体的时长超过 armor.fire_observation_timeout，见
        // ArmorPerception::fire_forbidden）。true 时 fire 恒 false，与 track_ok /
        // second_ok 分开显示，便于区分"云台没跟上 / 枪线不对 / 观测太旧"。
        bool fire_forbidden = false;
    } fire_gate_front;
    bool gimbal_enabled = false;  // 是否开启 gimbal 输出模式

    // 大小 yaw 构型：本帧**实际下发给子模组**的内容快照（GimbalOutputForBigSmallYaw
    // 在每次 tcbs::RobotController 序列 set() 前回写；单 yaw 构型 / 未开启云台输出时
    // valid = false）。序列类字段只记录"长度 + 首元素"，供覆盖层显示当前下发信息。
    struct BigSmallSent {
        bool        valid = false;
        const char* kind = "";                 // 下发路径：predict / scan / hold
        bool        auto_aim_enable = false;
        bool        big_torque_only = false, small_torque_only = false;  // 两轴各自的
                                                                        // yaw_torque_only_mode
        bool        integral_enable = false;   // 积分补偿开关（v2 分大小 yaw 两路，本工程
                                               // 当前把同一值传给两轴，故只记一份）
        double      big_yaw_front = 0.0, small_yaw_front = 0.0;  // 世界方位角（rad）
        double      pitch_front = 0.0;                            // pitch（rad）
        bool        fire_front = false;
        int         big_len = 0, small_len = 0, pitch_len = 0, fire_len = 0;
    } bsy_sent;

    // roll_gimbal 构型：本帧**实际下发给子模组**的内容快照（GimbalOutputForRollGimbal
    // 在每次 tcrg::control::RobotController::set() 前回写；其他构型 / 未开启云台输出时
    // valid = false）。子模组当前语义：大 yaw 为**世界系方位角** psi_b = base_yaw + 大 yaw
    // 关节角（绕坡面法向，与本工程 TF/扫描/火控世界 yaw 同一套），小 yaw / pitch 为**关节
    // 目标角**（rad）。拍摄控制：fire → 快门，auto_aim → 镜头加热通道。
    // 序列类字段只记录首元素 + 长度，供覆盖层显示当前下发信息。
    struct RollGimbalSent {
        bool        valid = false;
        const char* kind = "";                 // 下发路径：predict / scan / hold / hold(sentry)
        bool        auto_aim_enable = false;   // 下发的 auto_aim_enable（CaptureControl.lens_heater_enable）
        double      big_yaw_front = 0.0;       // 实际下发大 yaw 世界目标 ψ_big−Δ（rad，控制器 raw 关节系）
        double      small_yaw_front = 0.0;     // 小 yaw 关节目标（rad）
        double      pitch_front = 0.0;         // pitch 关节目标（rad）
        bool        fire_front = false;        // 本帧快门状态（fire_out 首元素）
        int         big_len = 0, small_len = 0, pitch_len = 0;
    } rgr_sent;
};

#endif // OUTPUT_CONTEXT_H
