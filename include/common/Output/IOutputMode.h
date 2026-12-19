// IOutputMode.h — 输出模式统一接口
//
// 输出模式消费流水线的感知结果（PipelineResult，经 tryPopFrame 获取），
// 并直接读取 tcs::RobotController 串口/MPC 状态（不经流水线）。
// 弹道解算 + 控制序列生成（GimbalOutput）与可视化（VisualizeOutput）
// 都是输出模式；流水线只负责感知。
#ifndef IOUTPUT_MODE_H
#define IOUTPUT_MODE_H

#include <string>

#include "common/PipelineResult.h"
#include "common/Output/OutputContext.h"
#include "tcs/RobotController.h"

// GIMBAL          ：单 yaw 构型云台输出（tcs::RobotController，见 GimbalOutput）
// GIMBAL_BIG_SMALL：大小 yaw 构型云台输出（tcbs::RobotController + 大小 yaw 拆分器，
//                   见 common/BigSmallYaw/GimbalOutputForBigSmallYaw）
// GIMBAL_ROLL     ：roll 锁定构型云台输出（tcrg::control::RobotController + 大小 yaw 拆分器，
//                   见 common/RollGimbal/GimbalOutputForRollGimbal）
// 三者互斥（由 config common.big_small_yaw.mode 决定用哪一个）。
enum class OutputMode { NONE, VISUALIZE, GIMBAL, GIMBAL_BIG_SMALL, GIMBAL_ROLL };

class IOutputMode {
public:
    virtual ~IOutputMode() = default;

    /**
     * @brief 每周期调用：处理最新一帧流水线输出。
     * @param result 流水线感知结果（valid 为 false 表示本周期没有到时帧）
     * @param rc     tcs::RobotController 指针（可能为 nullptr；串口状态应直接读取）
     * @param ctx    输出上下文（process_thread 每帧产生并沿级联逐级转发；
     *               GimbalOutput 回写 fire_out 等，可视化等下游读取）
     */
    virtual void update(const PipelineResult& result, tcs::RobotController* rc,
                        OutputContext& ctx) = 0;

    virtual OutputMode type() const = 0;
    virtual std::string getName() const = 0;
};

#endif // IOUTPUT_MODE_H
