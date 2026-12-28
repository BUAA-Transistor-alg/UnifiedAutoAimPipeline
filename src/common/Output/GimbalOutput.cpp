// GimbalOutput.cpp — 云台控制输出模式实现
#include "common/Output/GimbalOutput.h"
#include "common/Output/PitchOnly.h"
#include "common/Ballistic/SequencePredictor.h"
#include "common/RobotConfig.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

// 截取前 skip 个元素，保证结果至少有一个元素：
// - 原始序列非空时，截取后为空则至少保留最后一个元素；
// - 原始序列为空时，补一个 fallback 值（yaw/pitch 用 0.0，fire 用 false）。
template <typename T>
std::vector<T> truncateKeepLast(const std::vector<T>& seq, int skip, const T& fallback) {
    if (seq.empty()) {
        return std::vector<T>{fallback};
    }
    const size_t s = std::min((size_t)std::max(0, skip), seq.size());
    if (s >= seq.size()) {
        return std::vector<T>{seq.back()};
    }
    return std::vector<T>(seq.begin() + (long)s, seq.end());
}

}  // namespace

GimbalOutput::GimbalOutput(tcs::RobotController& rc, bool camera_input)
    : rc_(rc),
      fixed_yaw_(RobotConfig::instance().common.singleYawRobotController().fixedYaw),
      camera_input_(camera_input),
      yaw_torque_only_mode_(
          RobotConfig::instance().common.singleYawRobotController().yawTorqueOnlyMode),
      pitch_seq_lead_(RobotConfig::instance().common.predictSequence.pitchSeqLead),
      fire_seq_lead_(RobotConfig::instance().common.predictSequence.fireSeqLead),
      fire_angle_lower_limit_(RobotConfig::instance().common.predictSequence.fireAngleLowerLimit),
      fire_angle_length_(RobotConfig::instance().common.predictSequence.fireAngleLength),
      extra_predict_time_(RobotConfig::instance().common.predictedBallistic.extraPredictTime),
      dt_control_(RobotConfig::instance().common.dtControl()),
      sentry_(RobotConfig::instance().common.sentryController),
      scan_seq_points_((RobotConfig::instance().common.predictSequence.predictionPoints - 1)
                           * RobotConfig::instance().common.predictSequence.interpolationRefine
                       + 1
                       + RobotConfig::instance().common.predictSequence.exactLeadPoints) {}

GimbalOutput::~GimbalOutput() {
    if (!fixed_yaw_) return;
    // 关闭云台输出时清空尚未消费的 pitch 序列，避免后台线程继续发送旧目标。
    const auto st = rc_.getState();
    rc_.set(false, true, std::vector<double>{st.strict.imu_euler_yaw},
            std::vector<double>{st.strict.pitch_angle}, std::vector<bool>{false}, false);
}

bool GimbalOutput::computeFire(double ref, double pred, double threshold) {
    // 角度差先解缠绕到 (-π, π]
    const double diff = std::remainder(ref - pred, 2.0 * M_PI);
    return std::fabs(diff) < threshold;
}

void GimbalOutput::update(const PipelineResult& result, tcs::RobotController*,
                          OutputContext& ctx)
{
    // 无新帧时不重发序列，让 McuMpcController 后台 100Hz 线程正常消费已发送序列
    ctx.fire_gate_front = {};  // 每帧清空，避免无效预测沿用旧门控结果
    if (!result.valid) return;

    // ── 直接读取串口/MPC 状态（不经流水线）──
    const tcs::RobotController::State st = rc_.getState();

    // ── 取当帧预测（main 弹道线程经 SequencePredictor::predict 写入 ctx：
    //    含预测云台控制序列 + 瞄准点 + yaw 系原点）──
    const SequencePredictor::Result& seq = ctx.predict_result;

    if (fixed_yaw_) {
        const bool armor = result.predictor.source.kind == SequencePredictor::PredictorSource::Kind::ARMOR;
        const bool permit = camera_input_ && armor && result.armor.target_valid &&
                            !result.armor.fire_forbidden && st.mcu.auto_aim_switch == 1;
        const auto cmd = pitch_only::makeCommand(seq, RobotConfig::instance().common.predictSequence,
                                                camera_input_ && st.mcu.valid && st.imu.valid,
                                                st.strict.imu_euler_yaw, st.strict.pitch_angle, permit);
        last_ = {};
        last_.auto_aim_enable = cmd.enabled;
        last_.yaw_seq = cmd.yaw;
        last_.pitch_seq = cmd.pitch;
        last_.fire_seq = cmd.fire;
        if (cmd.enabled) {
            last_.fire_threshold = cmd.threshold;
            ctx.fire_gate_front = {true, cmd.horizontal_ok, cmd.front, result.armor.fire_forbidden};
            last_.predicted_point = seq.items[pitch_seq_lead_].predicted_point;
            last_.predict_time = seq.items[pitch_seq_lead_].predict_time;
        }
        ctx.fire_out = cmd.fire;
        if (result.extra_info.diagnostic_frame_id && ctx.diagnostic_plan_id) {
            rc_.set(cmd.enabled, true, cmd.yaw, cmd.pitch, cmd.fire, false,
                    result.extra_info.diagnostic_frame_id, ctx.diagnostic_plan_id);
        } else {
            rc_.set(cmd.enabled, true, cmd.yaw, cmd.pitch, cmd.fire, false);
        }
        return;
    }

    if (seq.valid && !seq.items.empty()) {
        // ── fire 序列：ref/pred 每一对按当前方法计算 ──
        std::vector<bool> fire_seq;
        std::vector<OutputContext::FireGateStatus> gate_seq;
        bool mpc_available = false;
        const size_t ns = std::min(st.mpc.ref_sequence.size(), st.mpc.pred_sequence.size());
        if (ns > 0) {
            // 动态阈值：基于首个序列元素瞄准目标与 yaw 系原点在 world xy 平面的投影距离
            double threshold = fire_angle_lower_limit_;
            const cv::Vec3f yaw_origin = seq.yaw_world_origin;   // 随当帧预测结果传入
            const cv::Vec3f target = seq.first_point;
            const double dist_xy = std::hypot((double)target[0] - (double)yaw_origin[0],
                                              (double)target[1] - (double)yaw_origin[1]);
            if (dist_xy > 1e-6) {
                threshold = std::max(threshold, fire_angle_length_ / dist_xy);
            }
            mpc_available = true;
            last_.fire_threshold = threshold;
            fire_seq.reserve(ns);
            gate_seq.reserve(ns);
            
            using Kind = SequencePredictor::PredictorSource::Kind;

            for (size_t k = 0; k < ns; ++k) {
                // 条件1：MPC 预测轨迹与目标轨迹（参考）误差在动态角度阈值内
                const bool track_ok = computeFire(st.mpc.ref_sequence[k], st.mpc.pred_sequence[k],
                                                  threshold);
                // 条件2（需求5，仅 fast_target 帧）：该火控点命中时刻有目标（装甲板）在
                // 枪线上（匀速旋转模型；非 fast_target 时恒 true，保持原行为）
                const bool line_ok = SequencePredictor::fastGunLineOk(
                    seq, (int)k, extra_predict_time_, dt_control_);
                if (result.predictor.source.kind == Kind::ARMOR){
                    // 条件3（Armor 专用）：所选目标距"最近一次真正观测到该类实体"的时长
                    // 未超过 armor.fire_observation_timeout（只在惯性外推时禁止开火；
                    // 见 ArmorPerception::fire_forbidden）。瞄准序列照常下发，只禁开火。
                    const bool observed_recently = !result.armor.fire_forbidden;
                    fire_seq.push_back(track_ok && line_ok && observed_recently);
                    gate_seq.push_back({true, track_ok, line_ok, !observed_recently});
                }
                else if (result.predictor.source.kind == Kind::POWER_RUNE){
                    // 条件2（PowerRune）：保证开火一定打击到正在激活的靶点——该火控点
                    // 命中时刻的靶点年龄（弹道飞行时间 + target_age）仍在激活窗口内
                    // （见 SequencePredictor::powerRuneActiveTimeOk，与大小 yaw 构型共用）
                    const bool time_ok = SequencePredictor::powerRuneActiveTimeOk(seq, (int)k);
                    fire_seq.push_back(track_ok && time_ok);
                    gate_seq.push_back({true, track_ok, time_ok, false});
                }
            }
        }

        // ── 序列组装与截取：yaw 原样；pitch 截第 m 个之后；fire 截第 o 个之后 ──
        std::vector<double> yaw_seq, pitch_seq;
        yaw_seq.reserve(seq.items.size());
        pitch_seq.reserve(seq.items.size());
        for (const auto& item : seq.items) {
            yaw_seq.push_back(item.yaw);
            pitch_seq.push_back(item.pitch);
        }
        const std::vector<double> yaw_out   = truncateKeepLast(yaw_seq, 0, 0.0);
        const std::vector<double> pitch_out = truncateKeepLast(pitch_seq, pitch_seq_lead_, 0.0);
        const std::vector<bool>   fire_out  = truncateKeepLast(fire_seq, fire_seq_lead_, false);
        // 与 fire_out 使用相同截取规则（短序列保留末点，空序列标记无数据）。
        ctx.fire_gate_front = truncateKeepLast(
            gate_seq, fire_seq_lead_, OutputContext::FireGateStatus{}).front();

        // ── 哨兵扫描控制器：本帧有有效预测 → 复位“无目标”计时并退出扫描；
        //    同时记录本帧下发序列首值，供进入扫描前的保持段填充整条序列 ──
        sentry_.update(/*valid=*/true, result.frame_timestamp);
        last_valid_yaw_   = yaw_out.front();
        last_valid_pitch_ = pitch_out.front();
        have_last_valid_  = true;

        last_.auto_aim_enable = seq.valid;
        last_.predicted_point = seq.first_point;
        last_.predict_time    = seq.first_predict_time;
        last_.yaw_seq         = yaw_out;
        last_.pitch_seq       = pitch_out;
        last_.fire_seq        = fire_out;
        last_.mpc_available   = mpc_available;
        ctx.fire_out = fire_out;   // 回写 fire 序列（可视化取首元素控制井形叉丝颜色）
        rc_.set(/*auto_aim_enable=*/true, /*yaw_torque_only_mode=*/yaw_torque_only_mode_,
                yaw_out, pitch_out, fire_out,
                /*integral_enable=*/seq.integral_enable,
                result.extra_info.diagnostic_frame_id, ctx.diagnostic_plan_id);

    } else {
        // 预测不可用：自瞄关闭。
        //  - 哨兵扫描控制器关闭（enabled = false）：**原行为完全不变**——用单元素
        //    序列保持当前严格反解位置；
        //  - 开启且已进入扫描模式：按配置生成扫描序列（yaw 匀速旋转 + pitch 锯齿波，
        //    见 common/SentryController.h），auto_aim_enable =
        //    common.sentry_controller.scan_auto_aim_enable、fire 全 false；
        //  - 开启但尚未超过 idle_timeout_sec：保持段——用上一个有效输出序列的首值
        //    填充整条序列（从未有过有效输出时退化为本帧严格反解位置），
        //    auto_aim_enable = common.sentry_controller.hold_auto_aim_enable。
        //  两种情况（保持段 / 扫描段）**全程禁止开火**：fire 序列恒全 false。
        sentry_.update(/*valid=*/false, result.frame_timestamp);

        last_ = LastOutput{};
        std::vector<double> yaw_out, pitch_out;
        if (sentry_.enabled()) {
            const int n = std::max(1, scan_seq_points_);
            // auto_aim_enable 两段分别由配置给出（common.sentry_controller.
            // hold_auto_aim_enable / scan_auto_aim_enable）：默认保持段 = 上一有效
            // 输出、扫描段 = 扫描轨迹，是否让电控进入自瞄分支由配置决定。
            bool auto_aim = sentry_.holdAutoAimEnable();
            if (sentry_.scanning()) {
                sentry_.buildYawSequence(n, dt_control_, st.strict.yaw_pos,
                                         result.frame_timestamp, yaw_out);
                sentry_.buildPitchSequence(n, dt_control_, result.frame_timestamp, pitch_out);
                auto_aim = sentry_.scanAutoAimEnable();
            } else {
                const double hold_yaw   = have_last_valid_ ? last_valid_yaw_ : st.strict.yaw_pos;
                const double hold_pitch = have_last_valid_ ? last_valid_pitch_ : st.strict.pitch_angle;
                yaw_out.assign((size_t)n, hold_yaw);
                pitch_out.assign((size_t)n, hold_pitch);
            }
            last_.auto_aim_enable = auto_aim;
            last_.yaw_seq         = yaw_out;
            last_.pitch_seq       = pitch_out;
            // 保持段与扫描段**全程禁止开火**（与 auto_aim_enable 配置值无关：
            // 那一位只决定电控是否进入自瞄分支，火控位在此恒为 0）。
            last_.fire_seq.assign((size_t)n, false);
            ctx.fire_out = last_.fire_seq;   // 预测不可用：无有效 fire（首元素 false）
            ctx.fire_gate_front = OutputContext::FireGateStatus{};   // 无火控判定数据
            rc_.set(auto_aim, /*yaw_torque_only_mode=*/yaw_torque_only_mode_,
                    yaw_out, pitch_out, last_.fire_seq,
                    /*integral_enable=*/false);
        } else {
            // 原行为（未开启哨兵控制器时与引入本功能前完全一致）
            const double hold_yaw   = st.strict.yaw_pos;
            const double hold_pitch = st.strict.pitch_angle;
            ctx.fire_out = std::vector<bool>{false};   // 预测不可用：无有效 fire（首元素为 false）
            rc_.set(/*auto_aim_enable=*/false, /*yaw_torque_only_mode=*/yaw_torque_only_mode_,
                    std::vector<double>{hold_yaw},
                    std::vector<double>{hold_pitch},
                    std::vector<bool>{false},
                    /*integral_enable=*/false);
        }
    }
}
