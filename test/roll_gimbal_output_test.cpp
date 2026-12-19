// roll_gimbal_output_test.cpp — ROLL_GIMBAL 云台输出模式端到端离线自测
//
// 使用真实 tcrg::control::RobotController（start_simulation 仿真，无反馈、无串口）+
// rgr::RobotControllerAdapter(true) + rgr::GimbalOutputForRollGimbal；需要 selector 指向
// roll_gimbal 构型的机器配置（Sentry2），否则以退出码 2 结束。
//
// 检查项：
//   1) 适配器与输出模式构造；仿真控制器发布首帧解算（solution 存在、ref/pred 序列非空）；
//   2) 有效预测：大 yaw / 小 yaw 序列长度 = 预测返回点数；大 yaw 为有限的世界系方位角
//      （子模组语义，不设旋转角限位）；小 yaw / pitch 为关节角且逐点在配置目标限位内；
//      pitch 与 fire 按 lead 截取；
//   3) 拆分器世界虚拟 θ_small 逐点在软限位内，split_diag 与 lastOutput 一致；
//   4) 逐点运动学换算：由 θ_small 反推关节目标并与下发值比较；下发关节可复现虚拟指向；
//   5) fire / shutter：状态门控、fire_seq_lead 截取、快门 = fire_out.front()、
//      Armor fire_forbidden、PowerRune 激活窗口、fast_target 枪线门控；
//   6) 预测不可用：保持当前关节（或哨兵保持段），全部快门关闭；
//   7) 哨兵开启时进入扫描段（Sentry2 默认开启，条件化执行）：三轴等长、关节限位内、
//      软限位内、快门全 false、扫描序列随时间变化；
//   8) 每次 update 等待控制器 latest().solution->sequence_id 递增，确认目标序列被接收。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "common/Ballistic/SequencePredictor.h"
#include "common/Output/OutputContext.h"
#include "common/RobotConfig.h"
#include "common/RollGimbal/GimbalOutputForRollGimbal.h"
#include "common/RollGimbal/RobotStateForRollGimbal.h"
#include "common/RollGimbal/RollGimbalKinematics.h"

namespace {

using Clock = std::chrono::steady_clock;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  [ok]   " : "  [FAIL] ") << what << std::endl;
    if (!ok) ++g_fail;
}

void checkNear(double got, double want, double tol, const std::string& what) {
    const bool ok = std::fabs(got - want) <= tol;
    if (!ok) {
        std::printf("  [FAIL] %s: got %.17g want %.17g (|diff|=%.3g > %.3g)\n",
                    what.c_str(), got, want, std::fabs(got - want), tol);
        ++g_fail;
    } else {
        std::cout << "  [ok]   " << what << std::endl;
    }
}

// 合成一帧预测结果：N 个返回点，yaw 按给定角速度扫过，pitch 恒定
SequencePredictor::Result makeSeq(int n, double yaw0, double yaw_rate, double dt,
                                  double pitch) {
    SequencePredictor::Result r;
    r.valid = true;
    r.integral_enable = false;
    for (int i = 0; i < n; ++i) {
        SequencePredictor::Item it;
        it.success = true;
        const double t = (i + 1) * dt;
        it.yaw = (float)(yaw0 + yaw_rate * t);
        it.pitch = (float)pitch;
        it.gimbal_yaw = it.yaw;
        it.gimbal_pitch = it.pitch;
        it.predicted_point = cv::Vec3f(5.0f, 1.0f, 1.0f);
        it.predict_time = t;
        it.flight_time = t;
        it.target_index = 0;
        r.items.push_back(it);
    }
    r.first_point = r.items.front().predicted_point;
    r.first_predict_time = r.items.front().predict_time;
    r.yaw_world_origin = cv::Vec3f(0.0f, 0.0f, 0.4f);
    return r;
}

std::uint64_t latestSequenceId(tcrg::control::RobotController& rc) {
    const auto snap = rc.latest();
    return snap.solution ? snap.solution->sequence_id : 0;
}

// 轮询等待控制器发布指定 sequence_id 的解算（= 目标序列已被取用）
bool waitSequenceId(tcrg::control::RobotController& rc, std::uint64_t expected,
                    int timeout_ms = 2000) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (Clock::now() < deadline) {
        const auto snap = rc.latest();
        if (snap.solution && snap.solution->sequence_id == expected) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

double clampd(double v, double lo, double hi) {
    return std::clamp(v, lo, hi);
}

} // namespace

int main() {
    const RobotConfig& cfg = RobotConfig::instance();
    if (cfg.common.bigSmallYaw.mode != YawMode::ROLL_GIMBAL) {
        std::cerr << "本用例需要 selector 指向 roll_gimbal 构型的机器配置（如 Sentry2）" << std::endl;
        return 2;
    }
    const auto& branch = cfg.common.bigSmallYaw.rollGimbal;
    const double dt = cfg.common.dtControl();
    const double roll = branch.tf.rollLockedAngle;
    const auto& lim = branch.robotController.targetLimits;
    const int N = (cfg.common.predictSequence.predictionPoints - 1) *
                      cfg.common.predictSequence.interpolationRefine
                  + 1 + cfg.common.predictSequence.exactLeadPoints;
    const int pitch_lead = cfg.common.predictSequence.pitchSeqLead;
    const int fire_lead = cfg.common.predictSequence.fireSeqLead;
    const double span = branch.joints.smallMaxAngle - branch.joints.smallMinAngle;
    const double soft_min = branch.joints.smallMinAngle +
                            (1.0 - branch.splitter.smallSoftLimitRatio) * span;
    const double soft_max = branch.joints.smallMaxAngle -
                            (1.0 - branch.splitter.smallSoftLimitRatio) * span;
    const size_t fire_source_points = tcrg::control::Trajectory{}.size();
    const double extra_predict_time = cfg.common.predictedBallistic.extraPredictTime;

    std::printf("mode=ROLL_GIMBAL dt=%.4f N=%d pitch_lead=%d fire_lead=%d\n",
                dt, N, pitch_lead, fire_lead);
    std::printf("limits: big=不限幅 small=[%.6f, %.6f] pitch=[%.6f, %.6f]\n",
                lim.smallYawMin, lim.smallYawMax, lim.pitchMin, lim.pitchMax);
    std::printf("soft: [%.6f, %.6f] roll=%.9f sentry_enabled=%d\n",
                soft_min, soft_max, roll, (int)cfg.common.sentryController.enabled);

    rgr::RobotControllerAdapter adapter(true);   // 仿真：子模组 start_simulation({0,0,0})
    rgr::GimbalOutputForRollGimbal out(adapter);

    // ── 等仿真控制器发布首帧解算 ──
    bool have_solution = false;
    {
        const auto deadline = Clock::now() + std::chrono::seconds(3);
        while (Clock::now() < deadline) {
            const auto snap = adapter.controller().latest();
            if (snap.solution) {
                have_solution = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    check(have_solution, "仿真控制器已发布首帧解算（solution 存在）");
    const rgr::RobotState st0 = adapter.state();
    std::printf("  state: valid=%d ready=%d simulated=%d ref#=%zu pred#=%zu "
                "joints=(%.4f, %.4f, %.4f) chassis_yaw=%.4f\n",
                (int)st0.valid, (int)st0.ready, (int)st0.simulated,
                st0.ref_small_azimuth_seq.size(), st0.pred_small_azimuth_seq.size(),
                st0.yaw_big_joint, st0.yaw_small_joint, st0.pitch_joint, st0.info_chassis_yaw);
    check(st0.ref_small_azimuth_seq.size() == fire_source_points &&
              st0.pred_small_azimuth_seq.size() == fire_source_points,
          "状态包 ref/pred 小 yaw 方位角序列长度 = MPC 预测步数");

    cv::Mat frame(8, 8, CV_8UC3, cv::Scalar(0, 0, 0));
    auto ts = Clock::now();

    auto makeFrame = [&](const Clock::time_point& t) {
        PipelineResult res;
        res.valid = true;
        res.frame = frame;
        res.extra_info.fillCurrentPackZeros(YawMode::ROLL_GIMBAL);
        res.frame_timestamp = t;
        return res;
    };

    auto makeCtx = [&](const SequencePredictor::Result& seq) {
        OutputContext ctx;
        ctx.yaw_mode = YawMode::ROLL_GIMBAL;
        ctx.rgr_state = adapter.state();
        ctx.predict_result = seq;
        return ctx;
    };

    // 下发并等待控制器接收（sequence_id 期望递增 1）
    auto runUpdate = [&](const PipelineResult& res, OutputContext& ctx,
                         const std::string& tag) {
        const std::uint64_t prev_id = latestSequenceId(adapter.controller());
        out.update(res, nullptr, ctx);
        const bool accepted = waitSequenceId(adapter.controller(), prev_id + 1);
        check(accepted, tag + "：控制器已接收本帧目标序列（sequence_id 递增）");
    };

    // ── 通用检查：关节限位 ──
    auto checkHardLimits = [&](const rgr::GimbalOutputForRollGimbal::LastOutput& lo,
                               const std::string& tag) {
        check(!lo.big_yaw_seq.empty() && !lo.small_yaw_seq.empty() && !lo.pitch_seq.empty(),
              tag + "：下发序列非空");
        bool big_ok = true, small_ok = true, pitch_ok = true;
        for (double v : lo.big_yaw_seq) {
            big_ok = big_ok && std::isfinite(v);
        }
        for (double v : lo.small_yaw_seq) {
            small_ok = small_ok && v >= lim.smallYawMin - 1e-12 && v <= lim.smallYawMax + 1e-12;
        }
        for (double v : lo.pitch_seq) {
            pitch_ok = pitch_ok && v >= lim.pitchMin - 1e-12 && v <= lim.pitchMax + 1e-12;
        }
        check(big_ok, tag + "：大 yaw 世界系目标逐点为有限值（不限幅）");
        check(small_ok, tag + "：小 yaw 关节目标逐点落在配置目标限位内");
        check(pitch_ok, tag + "：pitch 关节目标逐点落在配置目标限位内");
    };

    // ── 通用检查：ctx.rgr_sent / fire_out / 控制器快门 ──
    auto checkSent = [&](const rgr::GimbalOutputForRollGimbal::LastOutput& lo,
                         const OutputContext& ctx, const std::string& kind,
                         const std::string& tag) {
        const auto& sent = ctx.rgr_sent;
        check(sent.valid, tag + "：ctx.rgr_sent.valid");
        check(kind == std::string(sent.kind), tag + "：ctx.rgr_sent.kind = " + kind);
        check(sent.big_len == (int)lo.big_yaw_seq.size() &&
                  sent.small_len == (int)lo.small_yaw_seq.size() &&
                  sent.pitch_len == (int)lo.pitch_seq.size(),
              tag + "：ctx.rgr_sent 序列长度与 lastOutput 一致");
        checkNear(sent.big_yaw_front, lo.big_yaw_seq.front(), 1e-12,
                  tag + "：ctx.rgr_sent.big_yaw_front = 首元素大 yaw 世界系目标");
        checkNear(sent.small_yaw_front, lo.small_yaw_seq.front(), 1e-12,
                  tag + "：ctx.rgr_sent.small_yaw_front = 首元素小 yaw 关节目标");
        checkNear(sent.pitch_front, lo.pitch_seq.front(), 1e-12,
                  tag + "：ctx.rgr_sent.pitch_front = 首元素 pitch 关节目标");
        check(sent.fire_front == lo.fire_seq.front(),
              tag + "：ctx.rgr_sent.fire_front = fire_out.front()");
        check(ctx.fire_out == lo.fire_seq, tag + "：ctx.fire_out 与 lastOutput.fire_seq 一致");
        const auto cap = adapter.controller().capture_control();
        check(cap.shutter_release == lo.fire_seq.front(),
              tag + "：控制器快门 = fire_out.front()");
        check(!cap.lens_heater_enable, tag + "：镜头加热保持关闭");
    };

    // ── 有效预测帧检查：长度、拆分器软限位、split_diag、运动学换算 ──
    auto checkPredictFrame = [&](const rgr::GimbalOutputForRollGimbal::LastOutput& lo,
                                 const OutputContext& ctx, const SequencePredictor::Result& seq,
                                 const rgr::RobotState& st, const std::string& tag) {
        check((int)lo.big_yaw_seq.size() == N, tag + "：大 yaw 序列长度 = 预测返回点数");
        check((int)lo.small_yaw_seq.size() == N, tag + "：小 yaw 序列长度 = 预测返回点数");
        check((int)lo.theta_small_seq.size() == N, tag + "：拆分器 θ_small 序列长度 = 预测返回点数");

        // fire / pitch 截取长度
        const size_t ns = std::min(st.ref_small_azimuth_seq.size(),
                                   st.pred_small_azimuth_seq.size());
        const size_t fire_skip = (size_t)std::max(0, fire_lead);
        const size_t fire_len = (ns == 0 || fire_skip >= ns) ? 1 : ns - fire_skip;
        const size_t pitch_skip = (size_t)std::max(0, pitch_lead);
        const size_t pitch_len = ((size_t)N <= pitch_skip) ? 1 : (size_t)N - pitch_skip;
        check(lo.fire_seq.size() == fire_len, tag + "：fire 序列按 fire_seq_lead 截取");
        check(lo.pitch_seq.size() == pitch_len, tag + "：pitch 序列按 pitch_seq_lead 截取");

        // 软限位（世界虚拟 θ_small = ψ_small* − ψ_big*）
        bool soft_ok = true;
        double theta_max_abs = 0.0;
        for (double th : lo.theta_small_seq) {
            soft_ok = soft_ok && th >= soft_min - 1e-9 && th <= soft_max + 1e-9;
            theta_max_abs = std::max(theta_max_abs, std::fabs(th));
        }
        check(soft_ok, tag + "：拆分器 θ_small 逐点落在软限位内");
        checkNear(lo.soft_min, soft_min, 1e-12, tag + "：lastOutput.soft_min 与配置公式一致");
        checkNear(lo.soft_max, soft_max, 1e-12, tag + "：lastOutput.soft_max 与配置公式一致");
        checkNear(lo.theta_small_max_abs, theta_max_abs, 1e-12,
                  tag + "：lastOutput.theta_small_max_abs = max|θ_small|");

        // split_diag 与 lastOutput 一致
        const auto& diag = ctx.split_diag;
        check(diag.valid, tag + "：ctx.split_diag.valid");
        check(diag.jump_count == lo.jump_count &&
                  diag.unlimited_episodes == lo.unlimited_episodes &&
                  diag.over_limit == lo.over_limit,
              tag + "：split_diag 计数/越限标志与 lastOutput 一致");
        checkNear(diag.theta_small_max_abs, lo.theta_small_max_abs, 1e-12,
                  tag + "：split_diag.theta_small_max_abs 一致");
        checkNear(diag.soft_min, soft_min, 1e-12, tag + "：split_diag.soft_min 一致");
        checkNear(diag.soft_max, soft_max, 1e-12, tag + "：split_diag.soft_max 一致");
        checkNear(diag.small_ref_front - diag.big_ref_front, lo.theta_small_seq.front(), 1e-9,
                  tag + "：split_diag 参考首元素之差 = 首点 θ_small");

        // 逐点运动学换算与虚拟指向复现
        const size_t n = seq.items.size();
        std::vector<double> exp_pitch_full(n);
        bool kin_ok = true, aim_ok = true;
        for (size_t i = 0; i < n; ++i) {
            const double aim = (double)seq.items[i].yaw;
            const double p_v = (double)seq.items[i].pitch;
            const double phi = aim - st.info_chassis_yaw;
            const double theta_big_cont = phi - lo.theta_small_seq[i];
            const rgr::JointAim j =
                rgr::virtualAimToJoints(phi, p_v, theta_big_cont, roll);
            // 子模组语义：大 yaw 下发世界系方位角（controller 底盘反解 yaw 所在世界系）：
            // psi_b = controller_base_yaw + theta_big（本工程世界系下 theta_big =
            // theta_big_cont = big_azimuth - info_chassis_yaw）；小 yaw / pitch 为关节角。
            const double big_world = theta_big_cont + st.controller_base_yaw;
            const double small = clampd(j.small_yaw, lim.smallYawMin, lim.smallYawMax);
            const double pitch = clampd(j.pitch, lim.pitchMin, lim.pitchMax);
            exp_pitch_full[i] = pitch;
            if (std::fabs(lo.big_yaw_seq[i] - big_world) > 1e-9 ||
                std::fabs(lo.small_yaw_seq[i] - small) > 1e-9) {
                kin_ok = false;
            }
            // 未触发限幅时，下发目标按子模组语义还原出的关节应复现原虚拟指向
            const bool unclamped = j.small_yaw >= lim.smallYawMin &&
                                   j.small_yaw <= lim.smallYawMax &&
                                   j.pitch >= lim.pitchMin && j.pitch <= lim.pitchMax;
            if (unclamped) {
                const double big_joint = lo.big_yaw_seq[i] - st.controller_base_yaw;
                const rgr::VirtualAim va =
                    rgr::jointsToVirtualAim(big_joint, lo.small_yaw_seq[i], j.pitch, roll);
                if (std::fabs(std::remainder(va.total_yaw_joint - phi, 2.0 * M_PI)) > 1e-9 ||
                    std::fabs(va.pitch - p_v) > 1e-9) {
                    aim_ok = false;
                }
            }
        }
        check(kin_ok, tag + "：逐点目标 = 大 yaw 世界系方位角 + 小 yaw/pitch 关节换算结果（含限幅）");
        check(aim_ok, tag + "：未限幅点下发目标复现虚拟指向（总 yaw 与 pitch）");
        bool pitch_match = true;
        for (size_t k = 0; k < lo.pitch_seq.size(); ++k) {
            const size_t idx = (n <= pitch_skip) ? (n - 1) : (k + pitch_skip);
            if (std::fabs(lo.pitch_seq[k] - exp_pitch_full[idx]) > 1e-9) pitch_match = false;
        }
        check(pitch_match, tag + "：截取后的 pitch[k] = 全量 pitch[k + pitch_seq_lead]");
    };

    // ════════════════════════════════════════════════════════════════════
    // 阶段一：原点静止目标上的 fire / shutter 门控（控制器状态在原点，跟踪误差≈0）
    // ════════════════════════════════════════════════════════════════════
    auto homeSeq = [&]() {
        auto seq = makeSeq(N, 0.0, 0.0, dt, 0.0);
        seq.first_point = cv::Vec3f(0.3f, 0.1f, 1.0f);   // 与 yaw 原点 xy 距离≈0.316 m
        seq.yaw_world_origin = cv::Vec3f(0.0f, 0.0f, 0.4f);
        return seq;
    };

    // 1) Armor 允许开火
    {
        auto seq = homeSeq();
        auto ctx = makeCtx(seq);
        auto res = makeFrame(ts);
        res.predictor.source = SequencePredictor::PredictorSource::armor(0);
        res.armor.fire_forbidden = false;
        res.armor.since_observation_s = 0.0;
        runUpdate(res, ctx, "Armor 允许开火");
        const auto& lo = out.lastOutput();
        checkHardLimits(lo, "Armor 允许开火");
        checkPredictFrame(lo, ctx, seq, ctx.rgr_state, "Armor 允许开火");
        checkSent(lo, ctx, "predict", "Armor 允许开火");
        const int ntrue = (int)std::count(lo.fire_seq.begin(), lo.fire_seq.end(), true);
        std::printf("  Armor 允许开火: fire true=%d/%zu threshold=%.6f\n",
                    ntrue, lo.fire_seq.size(), lo.fire_threshold);
        check(lo.mpc_available, "Armor 允许开火：mpc_available = true");
        check(lo.fire_threshold > 0.0, "Armor 允许开火：动态阈值已计算");
        check(ntrue > 0, "Armor 允许开火：存在 fire = true");
        check(lo.fire_seq.front(), "Armor 允许开火：fire 首元素为 true（快门释放）");
        check(ctx.fire_gate_front.valid && ctx.fire_gate_front.track_ok &&
                  ctx.fire_gate_front.second_ok && !ctx.fire_gate_front.fire_forbidden,
              "Armor 允许开火：门控三条件全部通过");
        check(adapter.controller().capture_control().shutter_release,
              "Armor 允许开火：控制器快门已释放");
    }

    // 2) Armor fire_forbidden 禁火（瞄准序列照常下发）
    {
        auto seq = homeSeq();
        auto ctx = makeCtx(seq);
        auto res = makeFrame(ts);
        res.predictor.source = SequencePredictor::PredictorSource::armor(0);
        res.armor.fire_forbidden = true;
        res.armor.since_observation_s = 9.0;
        runUpdate(res, ctx, "Armor fire_forbidden");
        const auto& lo = out.lastOutput();
        checkHardLimits(lo, "Armor fire_forbidden");
        checkPredictFrame(lo, ctx, seq, ctx.rgr_state, "Armor fire_forbidden");
        checkSent(lo, ctx, "predict", "Armor fire_forbidden");
        check(std::none_of(lo.fire_seq.begin(), lo.fire_seq.end(), [](bool b) { return b; }),
              "Armor fire_forbidden：fire 整条全 false");
        check(ctx.fire_gate_front.valid && ctx.fire_gate_front.fire_forbidden,
              "Armor fire_forbidden：门控状态带出 fire_forbidden");
        check(ctx.fire_gate_front.track_ok && ctx.fire_gate_front.second_ok,
              "Armor fire_forbidden：跟踪与枪线门控仍通过");
        check(!ctx.fire_out.empty() && !ctx.fire_out.front(),
              "Armor fire_forbidden：回写 fire_out 首元素为 false");
        check(!adapter.controller().capture_control().shutter_release,
              "Armor fire_forbidden：控制器快门关闭");
        check(lo.big_yaw_seq.size() == (size_t)N && lo.small_yaw_seq.size() == (size_t)N,
              "Armor fire_forbidden：仍照常下发大/小 yaw 瞄准序列");
    }

    // 3) PowerRune 激活窗口门控
    {
        auto drive_pr = [&](double flight_time, double target_age, bool age_valid,
                            const std::string& tag) {
            auto seq = homeSeq();
            for (auto& it : seq.items) {
                it.flight_time = flight_time;
                it.target_age = target_age;
                it.target_age_valid = age_valid;
            }
            auto ctx = makeCtx(seq);
            auto res = makeFrame(ts);
            res.predictor.source = SequencePredictor::PredictorSource::powerRune();
            res.predictor_valid = true;
            runUpdate(res, ctx, tag);
            const auto& lo = out.lastOutput();
            checkHardLimits(lo, tag);
            checkPredictFrame(lo, ctx, seq, ctx.rgr_state, tag);
            checkSent(lo, ctx, "predict", tag);
            return std::make_pair(std::count(lo.fire_seq.begin(), lo.fire_seq.end(), true),
                                  ctx.fire_gate_front);
        };
        const auto fresh = drive_pr(0.10, 0.20, true, "PowerRune 窗口内");
        std::printf("  PowerRune 窗口内: fire true=%ld\n", (long)fresh.first);
        check(fresh.first > 0, "PowerRune 窗口内：fire 序列存在 true");
        check(fresh.second.valid && fresh.second.track_ok && fresh.second.second_ok,
              "PowerRune 窗口内：门控通过");
        check(adapter.controller().capture_control().shutter_release,
              "PowerRune 窗口内：控制器快门释放");

        const auto stale = drive_pr(0.10, 2.45, true, "PowerRune 超窗口");
        check(stale.first == 0, "PowerRune 超窗口：fire 整条全 false");
        check(stale.second.valid && !stale.second.second_ok,
              "PowerRune 超窗口：第二门控失败");
        check(!adapter.controller().capture_control().shutter_release,
              "PowerRune 超窗口：控制器快门关闭");

        const auto no_age = drive_pr(0.10, 0.20, false, "PowerRune 年龄无效");
        check(no_age.first == 0, "PowerRune 年龄无效：fire 整条全 false");
        check(no_age.second.valid && !no_age.second.second_ok,
              "PowerRune 年龄无效：第二门控失败");
    }

    // 4) fast_target 枪线门控（fastGunLineOk）
    {
        const double t_impact5 = extra_predict_time + 6.0 * dt + 0.10;
        auto drive_fast = [&](double tol, const std::string& tag) {
            auto seq = homeSeq();
            seq.fast_target = true;
            seq.fast_omega = 1.0;
            seq.fast_ref_time = 0.0;
            seq.fast_ref_plate = 0;
            seq.fast_flight_time = 0.10;
            seq.fast_ref_center_aim_angle = 0.0;
            seq.fast_plate_tolerance.assign(4, (float)tol);
            auto ctx = makeCtx(seq);
            auto res = makeFrame(ts);
            res.predictor.source = SequencePredictor::PredictorSource::armor(0);
            res.armor.fire_forbidden = false;
            runUpdate(res, ctx, tag);
            const auto& lo = out.lastOutput();
            checkHardLimits(lo, tag);
            checkPredictFrame(lo, ctx, seq, ctx.rgr_state, tag);
            checkSent(lo, ctx, "predict", tag);
            return ctx.fire_gate_front;
        };
        const auto pass = drive_fast(t_impact5 + 0.05, "fast_target 枪线通过");
        check(pass.valid && pass.track_ok && pass.second_ok,
              "fast_target 枪线通过：第二门控 = fastGunLineOk 通过");
        check(adapter.controller().capture_control().shutter_release,
              "fast_target 枪线通过：快门释放");
        const auto fail = drive_fast(t_impact5 - 0.05, "fast_target 枪线偏离");
        check(fail.valid && fail.track_ok && !fail.second_ok,
              "fast_target 枪线偏离：第二门控失败");
        check(!adapter.controller().capture_control().shutter_release,
              "fast_target 枪线偏离：快门关闭");
    }

    // ════════════════════════════════════════════════════════════════════
    // 阶段二：连续多帧移动目标（拆分器跨帧跟踪、运动学换算与目标接收）
    // ════════════════════════════════════════════════════════════════════
    {
        int frames = 0;
        bool all_len_ok = true, all_soft_ok = true, all_sent_ok = true, all_kin_ok = true;
        for (int f = 0; f < 20; ++f) {
            auto seq = makeSeq(N, 0.2 * f * 4 * dt, 1.0, dt, 0.05);
            seq.first_point = cv::Vec3f(0.3f, 0.1f, 1.0f);
            seq.yaw_world_origin = cv::Vec3f(0.0f, 0.0f, 0.4f);
            auto ctx = makeCtx(seq);
            auto res = makeFrame(ts);
            res.predictor.source = SequencePredictor::PredictorSource::armor(0);
            res.armor.fire_forbidden = false;
            const std::string tag = "移动帧 " + std::to_string(f);
            runUpdate(res, ctx, tag);
            const auto& lo = out.lastOutput();
            if ((int)lo.big_yaw_seq.size() != N || (int)lo.small_yaw_seq.size() != N ||
                (int)lo.pitch_seq.size() != (int)std::max(1, N - pitch_lead)) {
                all_len_ok = false;
            }
            for (double v : lo.big_yaw_seq) {
                if (!std::isfinite(v)) all_len_ok = false;
            }
            for (double th : lo.theta_small_seq) {
                if (th < soft_min - 1e-9 || th > soft_max + 1e-9) all_soft_ok = false;
            }
            if (!ctx.rgr_sent.valid || ctx.rgr_sent.big_len != (int)lo.big_yaw_seq.size() ||
                std::string(ctx.rgr_sent.kind) != "predict" ||
                !ctx.split_diag.valid) {
                all_sent_ok = false;
            }
            // 逐点关节换算（与 checkPredictFrame 同一判据，这里聚合统计）
            const size_t n = seq.items.size();
            for (size_t i = 0; i < n; ++i) {
                const double aim = (double)seq.items[i].yaw;
                const double p_v = (double)seq.items[i].pitch;
                const double phi = aim - ctx.rgr_state.info_chassis_yaw;
                const double theta_big_cont = phi - lo.theta_small_seq[i];
                const rgr::JointAim j =
                    rgr::virtualAimToJoints(phi, p_v, theta_big_cont, roll);
                const double big_world =
                    theta_big_cont + ctx.rgr_state.controller_base_yaw;
                if (std::fabs(lo.big_yaw_seq[i] - big_world) > 1e-9 ||
                    std::fabs(lo.small_yaw_seq[i] -
                              clampd(j.small_yaw, lim.smallYawMin, lim.smallYawMax)) > 1e-9) {
                    all_kin_ok = false;
                }
            }
            ++frames;
            ts += std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(4.0 * dt));
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
        }
        check(frames == 20, "移动目标阶段完成 20 帧连续 update");
        check(all_len_ok, "移动目标：每帧大/小 yaw 长度 = N 且大 yaw 世界系目标为有限值");
        check(all_soft_ok, "移动目标：每帧拆分器 θ_small 在软限位内");
        check(all_sent_ok, "移动目标：每帧 ctx.rgr_sent 与 split_diag 有效");
        check(all_kin_ok, "移动目标：每帧逐点关节换算与运动学一致");
    }

    // ════════════════════════════════════════════════════════════════════
    // 阶段三：大幅跳变目标（拆分器触发越软限位修正；控制器未跟上时跟踪门控为 false）
    // ════════════════════════════════════════════════════════════════════
    {
        auto seq = makeSeq(N, 2.5, 0.0, dt, 0.05);
        seq.first_point = cv::Vec3f(5.0f, 1.0f, 1.0f);   // 与 yaw 原点 xy 距离≈5.1 m（阈值≈0.002 rad）
        seq.yaw_world_origin = cv::Vec3f(0.0f, 0.0f, 0.4f);

        // 第一帧：下发跳变目标（此时 fire 仍基于跳变前的状态，不作门控判定）
        {
            auto ctx = makeCtx(seq);
            auto res = makeFrame(ts);
            res.predictor.source = SequencePredictor::PredictorSource::armor(0);
            res.armor.fire_forbidden = false;
            runUpdate(res, ctx, "跳变下发帧");
            const auto& lo = out.lastOutput();
            checkHardLimits(lo, "跳变下发帧");
            checkPredictFrame(lo, ctx, seq, ctx.rgr_state, "跳变下发帧");
            checkSent(lo, ctx, "predict", "跳变下发帧");
            std::printf("  跳变下发帧: over_limit=%d jump_count=%d unlimited_episodes=%d "
                        "theta_max=%.6f big0=%.4f small0=%.4f\n",
                        (int)lo.over_limit, lo.jump_count, lo.unlimited_episodes,
                        lo.theta_small_max_abs, lo.big_yaw_seq.front(), lo.small_yaw_seq.front());
            check(lo.over_limit, "跳变下发帧：拆分器发生越软限位修正（over_limit）");
            check(lo.jump_count > 0, "跳变下发帧：jump_count > 0");
        }
        ts += std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(4.0 * dt));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));

        // 第二帧：控制器目标已切换、预测尚未跟上 ⇒ 跟踪门控失败，快门关闭
        {
            auto ctx = makeCtx(seq);
            auto res = makeFrame(ts);
            res.predictor.source = SequencePredictor::PredictorSource::armor(0);
            res.armor.fire_forbidden = false;
            runUpdate(res, ctx, "跳变跟踪失败帧");
            const auto& lo = out.lastOutput();
            checkHardLimits(lo, "跳变跟踪失败帧");
            checkPredictFrame(lo, ctx, seq, ctx.rgr_state, "跳变跟踪失败帧");
            checkSent(lo, ctx, "predict", "跳变跟踪失败帧");
            check(ctx.fire_gate_front.valid && !ctx.fire_gate_front.track_ok,
                  "跳变跟踪失败帧：跟踪门控 track_ok = false");
            check(!ctx.fire_out.front(), "跳变跟踪失败帧：fire 首元素为 false（快门关闭）");
            check(!adapter.controller().capture_control().shutter_release,
                  "跳变跟踪失败帧：控制器快门关闭");
            std::printf("  跳变跟踪失败帧: fire_threshold=%.6f track_ok=%d second_ok=%d\n",
                        lo.fire_threshold, (int)ctx.fire_gate_front.track_ok,
                        (int)ctx.fire_gate_front.second_ok);
        }
        ts += std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(4.0 * dt));
        std::this_thread::sleep_for(std::chrono::milliseconds(450));   // 等控制器收敛到当前目标
    }

    // 记录最后一个有效帧的首元素关节目标（哨兵保持段使用）
    double last_valid_big = 0.0, last_valid_small = 0.0, last_valid_pitch = 0.0;
    {
        // 最后有效帧（跳变跟踪失败帧）的首元素：由 lastOutput 得到
        const auto& lo = out.lastOutput();
        last_valid_big = lo.big_yaw_seq.front();
        last_valid_small = lo.small_yaw_seq.front();
        last_valid_pitch = lo.pitch_seq.front();
    }

    // ════════════════════════════════════════════════════════════════════
    // 阶段四：预测不可用（保持 / 哨兵保持段 / 哨兵扫描段）
    // ════════════════════════════════════════════════════════════════════
    {
        const rgr::RobotState st_before = adapter.state();
        const double expect_big = st_before.controller_base_yaw + st_before.yaw_big_joint;
        const double expect_small = clampd(st_before.yaw_small_joint, lim.smallYawMin, lim.smallYawMax);
        const double expect_pitch = clampd(st_before.pitch_joint, lim.pitchMin, lim.pitchMax);

        auto ctx = makeCtx(SequencePredictor::Result{});
        auto res = makeFrame(ts);
        runUpdate(res, ctx, "预测不可用保持帧");
        const auto& lo = out.lastOutput();
        const bool sentry_on = cfg.common.sentryController.enabled;
        checkHardLimits(lo, "预测不可用保持帧");
        checkSent(lo, ctx, sentry_on ? "hold(sentry)" : "hold", "预测不可用保持帧");
        check(std::none_of(lo.fire_seq.begin(), lo.fire_seq.end(), [](bool b) { return b; }),
              "预测不可用保持帧：fire 序列全 false");
        check(std::none_of(ctx.fire_out.begin(), ctx.fire_out.end(), [](bool b) { return b; }),
              "预测不可用保持帧：ctx.fire_out 全 false");
        check(!ctx.split_diag.valid, "预测不可用保持帧：清空 split_diag");
        check(!ctx.fire_gate_front.valid, "预测不可用保持帧：清空 fire_gate_front");
        check(lo.theta_small_seq.empty(), "预测不可用保持帧：theta_small_seq 为空");
        check(!adapter.controller().capture_control().shutter_release,
              "预测不可用保持帧：控制器快门关闭");
        check(!lo.mpc_available && lo.fire_threshold == 0.0,
              "预测不可用保持帧：lastOutput 门控诊断已清空");

        if (!sentry_on) {
            check(lo.big_yaw_seq.size() == 1 && lo.small_yaw_seq.size() == 1 &&
                      lo.pitch_seq.size() == 1 && lo.fire_seq.size() == 1,
                  "未开启哨兵：保持序列长度为 1");
            checkNear(lo.big_yaw_seq.front(), expect_big, 0.01,
                      "未开启哨兵：大 yaw 保持当前控制器世界系方位角");
            checkNear(lo.small_yaw_seq.front(), expect_small, 0.01,
                      "未开启哨兵：小 yaw 保持当前关节（限幅内）");
            checkNear(lo.pitch_seq.front(), expect_pitch, 0.01,
                      "未开启哨兵：pitch 保持当前关节（限幅内）");
            check(std::isfinite(lo.big_yaw_seq.front()),
                  "未开启哨兵：保持大 yaw 为有限值");
            std::cout << "  [skip] 哨兵扫描未启用（common.sentry_controller.enabled = false）"
                      << std::endl;
        } else {
            const size_t n = (size_t)N;
            check(lo.big_yaw_seq.size() == n && lo.small_yaw_seq.size() == n &&
                      lo.pitch_seq.size() == n && lo.fire_seq.size() == n,
                  "哨兵开启：保持段三轴序列长度 = 扫描序列点数 N");
            bool rep_ok = true;
            for (size_t i = 0; i < n; ++i) {
                rep_ok = rep_ok && std::fabs(lo.big_yaw_seq[i] - last_valid_big) <= 1e-12 &&
                         std::fabs(lo.small_yaw_seq[i] - last_valid_small) <= 1e-12 &&
                         std::fabs(lo.pitch_seq[i] - last_valid_pitch) <= 1e-12;
            }
            check(rep_ok, "哨兵开启：保持段用上一有效帧首元素关节目标填充整条序列");
            checkNear(lo.big_yaw_seq.front(), last_valid_big, 1e-12,
                      "哨兵开启：保持段首元素 = 上一有效帧首元素大 yaw 世界系目标");
            checkNear(lo.small_yaw_seq.front(), last_valid_small, 1e-12,
                      "哨兵开启：保持段首元素 = 上一有效帧首元素小 yaw 关节目标");
            checkNear(lo.pitch_seq.front(), last_valid_pitch, 1e-12,
                      "哨兵开启：保持段首元素 = 上一有效帧首元素 pitch 关节目标");
            check(!std::string(ctx.rgr_sent.kind).empty() &&
                      std::string(ctx.rgr_sent.kind) == "hold(sentry)",
                  "哨兵开启：保持段 ctx.rgr_sent.kind = hold(sentry)");

            // 推进时间超过 idle_timeout_sec 进入扫描段
            ts += std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(cfg.common.sentryController.idleTimeoutSec + 0.5));
            auto scan_check_frame = [&](const std::string& tag) {
                auto sctx = makeCtx(SequencePredictor::Result{});
                auto sres = makeFrame(ts);
                runUpdate(sres, sctx, tag);
                const auto& slo = out.lastOutput();
                checkHardLimits(slo, tag);
                checkSent(slo, sctx, "scan", tag);
                check((int)slo.big_yaw_seq.size() == N && (int)slo.small_yaw_seq.size() == N &&
                          (int)slo.pitch_seq.size() == N,
                      tag + "：扫描段三轴序列等长（= N）");
                check((int)slo.fire_seq.size() == N &&
                          std::none_of(slo.fire_seq.begin(), slo.fire_seq.end(),
                                       [](bool b) { return b; }),
                      tag + "：扫描段 fire 全 false");
                check((int)sctx.fire_out.size() == N &&
                          std::none_of(sctx.fire_out.begin(), sctx.fire_out.end(),
                                       [](bool b) { return b; }),
                      tag + "：扫描段 ctx.fire_out 全 false");
                check(!sctx.split_diag.valid, tag + "：扫描段 split_diag 无效（同 BIG_SMALL）");
                check(!sctx.fire_gate_front.valid, tag + "：扫描段 fire_gate_front 无效");
                check(!adapter.controller().capture_control().shutter_release,
                      tag + "：扫描段控制器快门关闭");
                check((int)slo.theta_small_seq.size() == N, tag + "：扫描段 θ_small 序列长度 = N");
                bool soft_ok = true;
                for (double th : slo.theta_small_seq) {
                    soft_ok = soft_ok && th >= soft_min - 1e-9 && th <= soft_max + 1e-9;
                }
                check(soft_ok, tag + "：扫描段 θ_small 在软限位内");
                check(std::all_of(slo.theta_small_seq.begin(), slo.theta_small_seq.end(),
                                  [](double th) { return std::fabs(th) <= 1e-12; }),
                      tag + "：扫描段大/小 yaw 共用同一世界方位角（θ_small = 0，不经过拆分器）");
                // 未触发 pitch 限幅的点：下发关节复现的虚拟 θ_small = 拆分器 θ_small
                bool recon_ok = true;
                for (int i = 0; i < N; ++i) {
                    const double p = slo.pitch_seq[(size_t)i];
                    const bool pitch_clamped = p <= lim.pitchMin + 1e-9 || p >= lim.pitchMax - 1e-9;
                    if (pitch_clamped) continue;
                    // 大 yaw 世界系目标还原为关节角：theta_big = psi_b - controller_base_yaw
                    const double big_joint =
                        slo.big_yaw_seq[(size_t)i] - sctx.rgr_state.controller_base_yaw;
                    const rgr::VirtualAim va = rgr::jointsToVirtualAim(
                        big_joint, slo.small_yaw_seq[(size_t)i], p, roll);
                    const double delta =
                        std::remainder(va.total_yaw_joint - big_joint, 2.0 * M_PI);
                    if (std::fabs(delta - slo.theta_small_seq[(size_t)i]) > 1e-9) recon_ok = false;
                }
                check(recon_ok, tag + "：扫描段未限幅点下发关节复现共用世界方位角（θ_small = 0）");
                return slo;
            };
            const auto scan0 = scan_check_frame("哨兵扫描首帧");
            ts += std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(4.0 * dt));
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            const auto scan1 = scan_check_frame("哨兵扫描次帧");
            const bool yaw_moves = std::fabs(
                                        scan1.big_yaw_seq.front() - scan0.big_yaw_seq.front()) > 1e-4;
            const bool pitch_moves = std::fabs(scan1.pitch_seq.front() - scan0.pitch_seq.front()) > 1e-5;
            check(yaw_moves || pitch_moves, "扫描段：连续两帧的扫描目标随时间变化");
        }
    }

    std::cout << (g_fail == 0 ? "\nALL PASS" : "\nFAILED: " + std::to_string(g_fail))
              << std::endl;
    return g_fail == 0 ? 0 : 1;
}
