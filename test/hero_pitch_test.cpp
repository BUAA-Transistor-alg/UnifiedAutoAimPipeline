#include "common/Output/PitchOnly.h"
#include "common/RobotConfig.h"
#include "tcs/mpc/mpc_controller.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// 使用圆周运动的解析轨迹，分别解算两块板，再核对联合选板时每个点的角度和位置。
static void checkRotatingTarget(const RobotConfig& config) {
    RobotConfig::instance() = config;
    SequencePredictor solver(std::make_shared<SelfMotionState>());
    tcs::RobotController::State state{};
    state.strict.imu_euler_yaw = 0.03;
    state.strict.yaw_pos = 0.03;
    SequencePredictor::Predictor target;
    target.source = SequencePredictor::PredictorSource::armor(1);
    target.timestamp = std::chrono::steady_clock::now();
    target.omega_valid = true;
    target.target_omega = 3.0;
    target.function = [w = target.target_omega](double t) {
        PredictedBallisticSolver::PredictorResult pose;
        pose.first = {0.10f, 5.0f, 0.5f};
        for (int j = 0; j < 4; ++j) {
            const double a = w * t - 1.9 + j * M_PI / 2;
            pose.second.push_back(pose.first + cv::Point3f(
                0.25 * std::sin(a), -0.25 * std::cos(a), (j % 2) * 0.10));
        }
        return pose;
    };
    auto solve = [&](std::vector<int> mask) {
        target.masked_indices = std::move(mask);
        auto r = solver.predict(state, target, target.timestamp, config.mcuTelemetry.bulletVelocity.initial);
        check(r.valid && !r.fast_target && !r.items.empty(), "高速目标未使用真实装甲板");
        return r;
    };
    const auto a = solve({1, 2, 3});
    const auto b = solve({0, 2, 3});
    const auto both = solve({2, 3});
    for (size_t i = 0; i < both.items.size(); ++i) {
        const auto& x = a.items.at(i);
        const auto& y = b.items.at(i);
        const auto& actual = both.items[i];
        check(x.fixed_yaw_front && y.fixed_yaw_front, "测试中两块板应朝向相机");
        const double yaw = state.strict.imu_euler_yaw;
        const auto& expected = std::abs(x.yaw - yaw) <= std::abs(y.yaw - yaw) ? x : y;
        check(actual.target_index == expected.target_index && std::abs(actual.pitch - expected.pitch) < 1e-5,
              "水平选板与 pitch 解算不一致");
        const auto p = target.function(actual.predict_time).second.at(actual.target_index);
        check(cv::norm(actual.predicted_point - cv::Vec3f(p.x, p.y, p.z)) < 1e-4,
              "命中时刻的预测位置偏离真实装甲板轨迹");
    }
}

int main() {
    std::vector<PredictedBallisticSolver::Result> plates(2);
    for (int j = 0; j < 2; ++j) {
        plates[j].target_index = j;
        plates[j].success = true;
    }
    plates[0].gimbal.yaw = 2.9f;
    plates[1].gimbal.yaw = -3.14f;
    std::vector<double> angles{0.0, 0.2};
    check(fixed_yaw::closest(plates, &angles, 3.14, 0) == 1, "跨越 ±π 选板错误");
    check(fixed_yaw::closest(plates, &angles, 3.14, 0.24) == 0, "yaw 偏置未生效");
    angles[1] = M_PI;
    check(fixed_yaw::closest(plates, &angles, 3.14, 0) == 0, "优先选择了背面");
    plates[1].masked = true;
    check(fixed_yaw::closest(plates, nullptr, 3.14, 0) == 0, "选择了屏蔽板");
    plates[0].success = false;
    check(fixed_yaw::closest(plates, nullptr, 3.14, 0) < 0, "没有可用候选时仍选板");
    const auto config = RobotConfig::load(PROJECT_ROOT "/config/robots/hero.yaml");
    checkRotatingTarget(config);
    const auto infantry = RobotConfig::load(PROJECT_ROOT "/config/robots/Infantry1.yaml");
    const auto& normal = infantry.common.singleYawRobotController();
    check(!normal.fixedYaw && normal.outputTorqueLimit() == normal.maxTorque,
          "原有单 yaw 配置的力矩上限发生变化");
    const auto& rp = config.common.singleYawRobotController();
    check(rp.fixedYaw && rp.sequenceMode && rp.yawTorqueOnlyMode, "hero 控制配置错误");
    tcs::MPCController mpc(rp.dtControl, rp.dtControl, rp.J, rp.tauC, rp.b, rp.tauD,
                           rp.outputTorqueLimit(), rp.maxTorqueRate, rp.mpcPredN,
                           rp.Q, rp.R, rp.Rd, rp.maxIter, rp.smoothEps);
    for (double ref : {-2.0, 0.0, 1.5}) {
        const auto out = mpc.step(0.33, 0.8, std::vector<double>(rp.mpcPredN, ref));
        check(out.torque == 0.0, "yaw 力矩非零");
    }
    SequencePredictor::Result seq;
    auto params = config.common.predictSequence;
    const int skip = params.pitchSeqLead;
    auto command = [&](bool pose = true, bool permit = true) {
        auto cmd = pitch_only::makeCommand(seq, params, pose, 0.42, 0.15, permit);
        check(cmd.yaw == std::vector<double>{0.42}, "未保持实测 yaw");
        check(!cmd.fire.empty() && !cmd.fire.back(), "末点未撤销许可");
        return cmd;
    };
    check(!command().enabled && command().pitch.front() == 0.15, "预测无效时未保持");
    seq.valid = true;
    seq.items.resize(skip + 2);
    for (auto& item : seq.items) {
        item.success = true;
        item.target_index = 1;
        item.fixed_yaw_front = true;
        item.predicted_point = {0, 5, 0};
        item.yaw = 0.42f;
    }
    seq.items[skip].pitch = 0.25f;
    seq.items[skip + 1].pitch = 0.5f;
    check(command().enabled && command().pitch == std::vector<double>{0.25, 0.5},
          "pitch 序列截取错误");
    check(!command(false).enabled, "姿态缺失时仍下发预测");
    check(!command(true, false).fire.front(), "禁止条件未生效");
    seq.items[skip].yaw = 0.44f;
    check(command().fire == std::vector<bool>{false, true, false}, "水平偏差判定错误");
    seq.items[skip].yaw = 0.42f;
    seq.items[skip].fixed_yaw_front = false;
    check(!command().fire.front(), "背面未禁止");
    seq.items[skip].fixed_yaw_front = true;
    params.fireSeqLead = skip + 1;
    seq.items[skip + 1].target_index = 2;
    check(!command().fire.front(), "换板时使用了另一块板的 pitch");
    params.fireSeqLead = skip;
    seq.items[skip + 1].success = false;
    check(command().pitch.size() == 1, "无效预测点未截断");
    seq.items[skip].pitch = std::numeric_limits<float>::quiet_NaN();
    check(!command().enabled, "非有限角度未被拒绝");
    seq.items.resize(skip);
    check(!command().enabled, "短序列未被拒绝");
    std::cout << "hero_pitch_test passed\n";
}
