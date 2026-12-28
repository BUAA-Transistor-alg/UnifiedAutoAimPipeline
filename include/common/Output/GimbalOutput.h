// GimbalOutput.h — 云台控制输出模式
//
// 消费 OutputContext 携带的预测云台控制序列（yaw/pitch，已含底盘修正与偏置）：
//  - 计算 fire 序列（MPC ref/pred 逐对判定 + 动态角度阈值）并按配置截取
//    （pitch 截第 m 个之后 / fire 截第 o 个之后）后发送到 tcs::RobotController；
//  - 预测不可用时进入保持模式（自瞄关闭，保持当前严格反解位置）；若开启哨兵扫描
//    控制器（config common.sentry_controller.enabled），无目标超过 idle_timeout_sec
//    后进入扫描模式（yaw 匀速旋转 + pitch 锯齿波，见 common/SentryController.h）。
// 瞄准点预测由 SequencePredictor 统一完成（main 每帧调用并把结果写入当帧
// OutputContext），本模式不做解算、不持有 SequencePredictor。
#ifndef GIMBAL_OUTPUT_H
#define GIMBAL_OUTPUT_H

#include "common/Output/IOutputMode.h"
#include "common/SentryController.h"
#include "tcs/RobotController.h"

#include <opencv2/opencv.hpp>
#include <vector>

class GimbalOutput : public IOutputMode {
public:
    explicit GimbalOutput(tcs::RobotController& rc, bool camera_input = false);
    ~GimbalOutput() override;

    /// @param rc 参数为 nullptr（本模式构造时已持有 tcs::RobotController 引用）
    /// @param ctx 输出上下文（读取本帧预测结果，回写本帧 fire 序列等，
    ///            供可视化等下游消费）
    void update(const PipelineResult& result, tcs::RobotController* rc,
                OutputContext& ctx) override;

    OutputMode type() const override { return OutputMode::GIMBAL; }
    std::string getName() const override { return "Gimbal"; }

    /// 本帧生成的序列输入（供显示/调试）
    struct LastOutput {
        bool auto_aim_enable = false;
        cv::Vec3f predicted_point = cv::Vec3f(0, 0, 0);
        double predict_time = 0.0;
        std::vector<double> yaw_seq;
        std::vector<double> pitch_seq;
        std::vector<bool>   fire_seq;
        bool mpc_available = false;
        double fire_threshold = 0.0;
    };
    const LastOutput& lastOutput() const { return last_; }

private:
    // 单对 (ref, pred) 的 fire 判定：角度差解缠绕后小于动态阈值
    static bool computeFire(double ref, double pred, double threshold);

    tcs::RobotController& rc_;

    // ── 配置（构造时从 RobotConfig common 读取）──
    bool   fixed_yaw_;
    bool   camera_input_;
    bool   yaw_torque_only_mode_;
    int    pitch_seq_lead_;
    int    fire_seq_lead_;
    double fire_angle_lower_limit_;
    double fire_angle_length_;
    // fast_target 枪线判定（需求5）用的时间轴参数：火控点 index 的开火时刻 =
    // extra_predict_time + (index+1)·dt_control（与返回点索引时间同一时间轴）
    double extra_predict_time_;
    double dt_control_;

    // ── 哨兵扫描控制器（可选功能，config common.sentry_controller）──
    // enabled = false 时 sentry_ 所有接口为空操作，下面 else 分支走原有保持逻辑，
    // 行为与未引入本功能时完全一致（见 common/SentryController.h）。
    sentry::SentryController sentry_;
    int    scan_seq_points_;        // 扫描/保持段序列长度 = 正常预测序列总点数
                                    // (prediction_points-1)*interpolation_refine+1+exact_lead_points
    // 上一个有效输出序列的首值（进入扫描前的保持段用它填充整条序列；
    // 从未有过有效输出时退化为本帧实测严格反解位置）
    bool   have_last_valid_ = false;
    double last_valid_yaw_   = 0.0;
    double last_valid_pitch_ = 0.0;

    LastOutput last_;
};

#endif // GIMBAL_OUTPUT_H
