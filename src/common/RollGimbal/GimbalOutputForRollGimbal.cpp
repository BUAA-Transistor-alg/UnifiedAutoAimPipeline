// GimbalOutputForRollGimbal.cpp — ROLL_GIMBAL 构型云台控制输出模式实现
#include "common/RollGimbal/GimbalOutputForRollGimbal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "common/Ballistic/SequencePredictor.h"
#include "common/RobotConfig.h"
#include "common/RollGimbal/RollGimbalKinematics.h"

namespace {

// 截取前 skip 个元素，保证结果至少有一个元素（与 GimbalOutput 同一语义）：
// - 原始序列非空时，截取后为空则至少保留最后一个元素；
// - 原始序列为空时，补一个 fallback 值（pitch 用 0.0，fire 用 false）。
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

} // namespace

namespace rgr {

GimbalOutputForRollGimbal::GimbalOutputForRollGimbal(RobotControllerAdapter& ctrl)
    : ctrl_(ctrl),
      splitter_(bsy::BigSmallYawSplitterConfig{
          ctrl.params().joints.smallMinAngle,
          ctrl.params().joints.smallMaxAngle,
          ctrl.params().joints.smallCenterAngle,
          ctrl.params().splitter.smallSoftLimitRatio,
          ctrl.params().splitter.plannerMaxVelocity,
          ctrl.params().splitter.plannerMaxAcceleration,
          ctrl.params().splitter.plannerMaxJerk,
          ctrl.params().splitter.plannerSubsteps}),
      pitch_seq_lead_(RobotConfig::instance().common.predictSequence.pitchSeqLead),
      fire_seq_lead_(RobotConfig::instance().common.predictSequence.fireSeqLead),
      fire_angle_lower_limit_(RobotConfig::instance().common.predictSequence.fireAngleLowerLimit),
      fire_angle_length_(RobotConfig::instance().common.predictSequence.fireAngleLength),
      dt_control_(ctrl.dtControl()),
      extra_predict_time_(RobotConfig::instance().common.predictedBallistic.extraPredictTime),
      small_limit_min_(ctrl.params().robotController.targetLimits.smallYawMin),
      small_limit_max_(ctrl.params().robotController.targetLimits.smallYawMax),
      pitch_limit_min_(ctrl.params().robotController.targetLimits.pitchMin),
      pitch_limit_max_(ctrl.params().robotController.targetLimits.pitchMax),
      hold_horizon_((double)std::max(1, RobotConfig::instance().common.predictSequence.predictionPoints) *
                    ctrl.dtControl()),
      sentry_(RobotConfig::instance().common.sentryController),
      scan_seq_points_((RobotConfig::instance().common.predictSequence.predictionPoints - 1) *
                           RobotConfig::instance().common.predictSequence.interpolationRefine
                       + 1
                       + RobotConfig::instance().common.predictSequence.exactLeadPoints) {}

bool GimbalOutputForRollGimbal::computeFire(double ref, double pred, double threshold) {
    // 角度差先解缠绕到 (-π, π]
    const double diff = std::remainder(ref - pred, 2.0 * M_PI);
    return std::fabs(diff) < threshold;
}

void GimbalOutputForRollGimbal::convertToJoints(const RobotState& st,
                                                const std::vector<double>& big_azimuth,
                                                const std::vector<double>& small_azimuth,
                                                const std::vector<double>& virtual_pitch,
                                                std::vector<double>& big_out,
                                                std::vector<double>& small_out,
                                                std::vector<double>& pitch_out) const {
    const size_t n = big_azimuth.size();
    if (small_azimuth.size() != n || virtual_pitch.size() != n) {
        throw std::logic_error("GimbalOutputForRollGimbal: 世界虚拟方位角与虚拟 pitch 序列长度不一致");
    }
    big_out.resize(n);
    small_out.resize(n);
    pitch_out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        // 大 yaw / 小 yaw 方位角为吸收关节角对应的物理世界方位角（绕坡面法向）：
        // ψ_big = base_yaw + θ_big_吸收（TF yaw_big 节点角），ψ_small = ψ_big + θ_small_吸收。
        // 子模组控制器的大/小 yaw 状态为 raw 电机角、pitch 状态为吸收 pitch，因此目标换算到
        // 控制器 raw 关节系时减去吸收偏差：大 yaw 世界目标 ψ_big − absorb_delta_big，
        // 小 yaw / pitch 关节目标 = RollGimbalKinematics 结果 − absorb_delta_small/pitch。
        const JointAim j = virtualAimToJoints(small_azimuth[i], virtual_pitch[i],
                                               big_azimuth[i], st.roll_joint);
        big_out[i] = big_azimuth[i] - st.absorb_delta_big;
        small_out[i] = std::clamp(j.small_yaw - st.absorb_delta_small,
                                  small_limit_min_, small_limit_max_);
        pitch_out[i] = std::clamp(j.pitch - st.absorb_delta_pitch,
                                  pitch_limit_min_, pitch_limit_max_);
    }
}

void GimbalOutputForRollGimbal::update(const PipelineResult& result, tcs::RobotController*,
                                       OutputContext& ctx) {
    // 无新帧时不重发序列，让控制器后台 200 Hz 线程正常消费已发送序列
    if (!result.valid) return;

    // ── 直接读取控制器状态（不经流水线）──
    const RobotState st = ctrl_.state();
    const SequencePredictor::Result& seq = ctx.predict_result;

    // 记录“本帧实际下发给子模组的内容”（供可视化覆盖层与测试；序列类字段取首元素 + 长度）
    auto recordSent = [&](const char* kind, bool auto_aim_enable,
                          const std::vector<double>& big_seq,
                          const std::vector<double>& small_seq, const std::vector<double>& pitch_seq,
                          const std::vector<bool>& fire_seq) {
        ctx.rgr_sent = OutputContext::RollGimbalSent{};
        ctx.rgr_sent.valid = true;
        ctx.rgr_sent.kind = kind;
        ctx.rgr_sent.auto_aim_enable = auto_aim_enable;
        ctx.rgr_sent.big_yaw_front = big_seq.empty() ? 0.0 : big_seq.front();
        ctx.rgr_sent.small_yaw_front = small_seq.empty() ? 0.0 : small_seq.front();
        ctx.rgr_sent.pitch_front = pitch_seq.empty() ? 0.0 : pitch_seq.front();
        ctx.rgr_sent.fire_front = fire_seq.empty() ? false : fire_seq.front();
        ctx.rgr_sent.big_len = (int)big_seq.size();
        ctx.rgr_sent.small_len = (int)small_seq.size();
        ctx.rgr_sent.pitch_len = (int)pitch_seq.size();
    };

    // 统一出口：检查“不允许序列为空/越界”后回写快照并下发
    auto send = [&](const char* kind, bool auto_aim_enable,
                    const std::vector<double>& big_seq,
                    const std::vector<double>& small_seq, const std::vector<double>& pitch_seq,
                    const std::vector<bool>& fire_seq) {
        if (big_seq.empty() || small_seq.empty() || pitch_seq.empty() || fire_seq.empty()) {
            throw std::logic_error("GimbalOutputForRollGimbal: 下发序列不能为空");
        }
        // 大 yaw 目标为世界系方位角，子模组接受任意有限值（按相邻最短角差展开多圈）。
        for (double v : big_seq) {
            if (!std::isfinite(v)) {
                throw std::logic_error("GimbalOutputForRollGimbal: 大 yaw 世界系目标含有非有限值");
            }
        }
        for (double v : small_seq) {
            if (!(v >= small_limit_min_ && v <= small_limit_max_)) {
                throw std::logic_error("GimbalOutputForRollGimbal: 小 yaw 关节目标超出配置目标限位");
            }
        }
        for (double v : pitch_seq) {
            if (!(v >= pitch_limit_min_ && v <= pitch_limit_max_)) {
                throw std::logic_error("GimbalOutputForRollGimbal: pitch 关节目标超出配置目标限位");
            }
        }
        recordSent(kind, auto_aim_enable, big_seq, small_seq, pitch_seq, fire_seq);
        // 拍摄控制两个字段对应旧接口：shutter_release = fire，lens_heater_enable = auto_aim_enable。
        ctrl_.controller().set(big_seq, small_seq, pitch_seq,
                               tcrg::control::CaptureControl{fire_seq.front(), auto_aim_enable});
    };

    if (seq.valid && !seq.items.empty()) {
        holding_ = false;
        last_ = LastOutput{};

        // ── fire 序列：用控制器 MPC 的小 yaw 参考/预测序列逐对判定（与 BIG_SMALL 同构）──
        std::vector<bool> fire_seq;
        std::vector<OutputContext::FireGateStatus> gate_seq;
        bool mpc_available = false;
        const size_t ns = std::min(st.ref_small_azimuth_seq.size(),
                                   st.pred_small_azimuth_seq.size());
        if (ns > 0) {
            // 动态阈值：基于首个序列元素瞄准目标与 yaw 系原点在 world xy 平面的投影距离
            double threshold = fire_angle_lower_limit_;
            const cv::Vec3f yaw_origin = seq.yaw_world_origin;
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
                const bool track_ok = computeFire(st.ref_small_azimuth_seq[k],
                                                  st.pred_small_azimuth_seq[k], threshold);
                // 条件2（仅 fast_target 帧）：该火控点命中时刻有目标在枪线上
                // （匀速旋转模型；非 fast_target 时恒 true）
                const bool line_ok = SequencePredictor::fastGunLineOk(
                    seq, (int)k, extra_predict_time_, dt_control_);
                if (result.predictor.source.kind == Kind::ARMOR) {
                    // Armor：所选目标距最近一次真正观测到该类实体超过
                    // armor.fire_observation_timeout 时禁止开火；瞄准序列照常下发
                    const bool observed_recently = !result.armor.fire_forbidden;
                    fire_seq.push_back(track_ok && line_ok && observed_recently);
                    gate_seq.push_back({true, track_ok, line_ok, !observed_recently});
                } else if (result.predictor.source.kind == Kind::POWER_RUNE) {
                    // PowerRune：该火控点命中时刻的靶点年龄仍在激活窗口内
                    const bool time_ok = SequencePredictor::powerRuneActiveTimeOk(seq, (int)k);
                    fire_seq.push_back(track_ok && time_ok);
                    gate_seq.push_back({true, track_ok, time_ok, false});
                }
            }
        }
        // 与 fire_out 相同的截取规则（短序列保留末点，空序列标记无数据）
        ctx.fire_gate_front = truncateKeepLast(
            gate_seq, fire_seq_lead_, OutputContext::FireGateStatus{}).front();

        // ── 瞄准世界虚拟方位角序列（= 每个返回点的 item.yaw）──
        std::vector<double> aim_azimuth;
        aim_azimuth.reserve(seq.items.size());
        for (const auto& item : seq.items) aim_azimuth.push_back((double)item.yaw);

        // ── 大小 yaw 拆分：平滑大 yaw 轨迹 + 越软限位时的无限幅运动 ──
        const bsy::BigSmallYawSplitter::Output sp =
            splitter_.split(aim_azimuth, dt_control_, st.yaw_small_azimuth, result.frame_timestamp);

        // ── 逐点换算：大 yaw 世界系方位角 + 小 yaw / pitch 关节目标（pitch 先全量生成，
        //    再按 pitch_seq_lead 截取）──
        std::vector<double> virtual_pitch;
        virtual_pitch.reserve(seq.items.size());
        for (const auto& item : seq.items) virtual_pitch.push_back((double)item.pitch);

        std::vector<double> big_seq, small_seq, pitch_full;
        convertToJoints(st, sp.big_azimuth, sp.small_azimuth, virtual_pitch,
                        big_seq, small_seq, pitch_full);
        const std::vector<double> pitch_out = truncateKeepLast(pitch_full, pitch_seq_lead_, 0.0);
        const std::vector<bool>   fire_out  = truncateKeepLast(fire_seq, fire_seq_lead_, false);

        // ── 哨兵扫描控制器：本帧有有效预测 → 复位“无目标”计时并退出扫描；
        //    记录本帧下发序列首元素目标，供进入扫描前的保持段填充整条序列 ──
        sentry_.update(/*valid=*/true, result.frame_timestamp);
        last_valid_big_   = big_seq.front();
        last_valid_small_ = small_seq.front();
        last_valid_pitch_ = pitch_out.front();
        have_last_valid_  = true;

        last_.predicted_point = seq.first_point;
        last_.predict_time    = seq.first_predict_time;
        last_.big_yaw_seq     = big_seq;
        last_.small_yaw_seq   = small_seq;
        last_.pitch_seq       = pitch_out;
        last_.fire_seq        = fire_out;
        last_.theta_small_seq = sp.theta_small;
        last_.mpc_available   = mpc_available;
        last_.jump_count      = sp.jump_count;
        last_.unlimited_episodes = sp.unlimited_episodes;
        last_.over_limit      = sp.over_limit;
        last_.theta_small_max_abs = sp.theta_small_max_abs;
        last_.soft_min = sp.soft_min;
        last_.soft_max = sp.soft_max;

        ctx.fire_out = fire_out;   // 回写 fire 序列（可视化取首元素控制井形叉丝颜色）
        // 回写拆分器诊断（可视化叠加“大小 yaw 角 / 参考 / 越限标志”）
        ctx.split_diag.valid            = true;
        ctx.split_diag.jump_count       = sp.jump_count;
        ctx.split_diag.unlimited_episodes = sp.unlimited_episodes;
        ctx.split_diag.over_limit       = sp.over_limit;
        ctx.split_diag.theta_small_max_abs = sp.theta_small_max_abs;
        ctx.split_diag.soft_min         = sp.soft_min;
        ctx.split_diag.soft_max         = sp.soft_max;
        ctx.split_diag.big_ref_front    = sp.big_azimuth.empty() ? 0.0 : sp.big_azimuth.front();
        ctx.split_diag.small_ref_front  = sp.small_azimuth.empty() ? 0.0 : sp.small_azimuth.front();

        send("predict", /*auto_aim_enable=*/true, big_seq, small_seq, pitch_out, fire_out);
    } else {
        // ── 预测不可用：清空本帧输出内容 ──
        sentry_.update(/*valid=*/false, result.frame_timestamp);
        last_ = LastOutput{};
        ctx.split_diag = OutputContext::BigSmallSplitDiag{};
        ctx.fire_gate_front = OutputContext::FireGateStatus{};

        if (sentry_.enabled()) {
            const int n = std::max(1, scan_seq_points_);
            std::vector<double> big_seq, small_seq, pitch_seq;
            if (sentry_.scanning()) {
                // 扫描段：与 BIG_SMALL 扫描路径一致，大 yaw / 小 yaw 共用哨兵生成的同一条
                // 世界虚拟方位角序列（回中目标为 0 ⇒ 小 yaw 关节目标接近 0，大 yaw 承担
                // 转动），不经过 BigSmallYawSplitter，避免拆分器上一轮计划位置与限幅首点
                // 的反馈在底盘旋转时压低世界系扫描速度。roll 已锁定时两构型链条相同，
                // 直接经 RollGimbalKinematics 换算：大 yaw 目标为世界系方位角，小 yaw /
                // pitch 为关节目标（等长）。
                std::vector<double> yaw_scan, pitch_scan;
                sentry_.buildYawSequence(n, dt_control_, st.yaw_small_azimuth,
                                         result.frame_timestamp, yaw_scan);
                sentry_.buildPitchSequence(n, dt_control_, result.frame_timestamp, pitch_scan);
                convertToJoints(st, yaw_scan, yaw_scan, pitch_scan, big_seq, small_seq, pitch_seq);
                // 拆分器不参与扫描；清空跨帧计划，使扫描结束后的自瞄从当前瞄准序列重新起步
                splitter_.reset();
                last_.theta_small_seq.assign((size_t)n, 0.0);
                last_.theta_small_max_abs = 0.0;
                last_.soft_min = splitter_.softMin();
                last_.soft_max = splitter_.softMax();
            } else {
                // 保持段：用上一个有效输出序列的首元素目标填充整条序列；
                // 从未有过有效输出时用本帧实测姿态换算的控制器世界系大 yaw 方位角
                const double hold_big = have_last_valid_
                                            ? last_valid_big_
                                            : st.yaw_big_azimuth - st.absorb_delta_big;
                const double hold_small = std::clamp(
                    have_last_valid_ ? last_valid_small_
                                     : st.yaw_small_joint - st.absorb_delta_small,
                    small_limit_min_, small_limit_max_);
                const double hold_pitch = std::clamp(
                    have_last_valid_ ? last_valid_pitch_
                                     : st.pitch_joint - st.absorb_delta_pitch,
                    pitch_limit_min_, pitch_limit_max_);
                big_seq.assign((size_t)n, hold_big);
                small_seq.assign((size_t)n, hold_small);
                pitch_seq.assign((size_t)n, hold_pitch);
            }
            // 保持段与扫描段全程禁止开火
            const std::vector<bool> fire_scan((size_t)n, false);
            last_.big_yaw_seq = big_seq;
            last_.small_yaw_seq = small_seq;
            last_.pitch_seq = pitch_seq;
            last_.fire_seq = fire_scan;
            ctx.fire_out = fire_scan;
            const bool auto_aim = sentry_.scanning() ? sentry_.scanAutoAimEnable()
                                                     : sentry_.holdAutoAimEnable();
            send(sentry_.scanning() ? "scan" : "hold(sentry)", auto_aim,
                 big_seq, small_seq, pitch_seq, fire_scan);
        } else {
            // 哨兵扫描关闭：保持当前姿态（大 yaw 为控制器世界系当前方位角，小 yaw / pitch
            // 夹取到目标限位）
            const double hold_big = st.yaw_big_azimuth - st.absorb_delta_big;
            const double hold_small = std::clamp(st.yaw_small_joint - st.absorb_delta_small,
                                                  small_limit_min_, small_limit_max_);
            const double hold_pitch = std::clamp(st.pitch_joint - st.absorb_delta_pitch,
                                                  pitch_limit_min_, pitch_limit_max_);
            const std::vector<double> big_seq{hold_big};
            const std::vector<double> small_seq{hold_small};
            const std::vector<double> pitch_seq{hold_pitch};
            const std::vector<bool>   fire_seq{false};
            last_.big_yaw_seq = big_seq;
            last_.small_yaw_seq = small_seq;
            last_.pitch_seq = pitch_seq;
            last_.fire_seq = fire_seq;
            ctx.fire_out = fire_seq;
            send("hold", /*auto_aim_enable=*/false, big_seq, small_seq, pitch_seq, fire_seq);
        }

        // 持续保持超过一个规划时域（一个序列时长）后，拆分器的“上一轮计划”已无参考价值：
        // 复位，重新捕获目标时从当前瞄准序列重新起步
        if (!holding_) {
            holding_ = true;
            hold_start_ = result.frame_timestamp;
        } else {
            const double hold_s = std::chrono::duration<double>(
                result.frame_timestamp - hold_start_).count();
            if (hold_s > hold_horizon_) {
                splitter_.reset();
            }
        }
    }
}

} // namespace rgr
