#include "common/Debug/Log.h"
#include "common/Input/IInputMode.h"
#include "common/PathResolver.h"
#include "common/PipelineResult.h"
#include "common/Output/OutputContext.h"
#include "tcs/communication/ImuMountCompensation.h"
#include "tcs/communication/Infantry2PoseCompensation.h"
#include <Eigen/Geometry>

#include <nlohmann/json.hpp>
#include <yaml-cpp/yaml.h>

#include <fstream>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <thread>

namespace {
using Json = nlohmann::json;
namespace d = diagnostics;
namespace fs = std::filesystem;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Error, typename Function>
void expectError(Function function) {
    bool reported = false;
    try { function(); }
    catch (const Error&) { reported = true; }
    check(reported, "没有报告预期的错误");
}

fs::path sessionDirectory(const fs::path& root) {
    std::vector<fs::path> directories;
    for (const auto& entry : fs::directory_iterator(root))
        if (entry.is_directory()) directories.push_back(entry.path());
    check(directories.size() == 1, "会话目录数量不符");
    return directories.front();
}

Json readJson(const fs::path& path) {
    std::ifstream input(path);
    input.exceptions(std::ios::badbit);
    check(input.is_open(), "无法打开 JSON 文件");
    Json value;
    input >> value;
    return value;
}

std::vector<Json> readRecords(const fs::path& path) {
    std::ifstream input(path);
    input.exceptions(std::ios::badbit);
    check(input.is_open(), "无法打开 JSONL 文件");
    std::vector<Json> rows;
    std::string line;
    while (std::getline(input, line)) rows.push_back(Json::parse(line));
    return rows;
}

void checkControlAdapter(const fs::path& root, Log& log, d::SessionInfo info) {
    info.output_directory = root / "control_adapter";
    log.startSession(info);
    // 实际后台控制线程提供记录；未连接通信设备，不产生设备反馈或发送确认。
    tcs::McuMpcController controller(nullptr, 0.01, 3, 0.1, 0, 0, 0,
                                     1, 10, 1, 1, 1, 5, 0, 0.002);
    log.recordControlData(controller);
    controller.set(true, false, std::vector<double>{0.1, 0.2, 0.3}, {0.125}, {false}, false, 42, 72);
    auto wait_until = [&](std::uint64_t tick) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            const auto stamp = controller.state().stamp;
            if (stamp.control_tick_id && *stamp.control_tick_id >= tick) return;
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        throw std::runtime_error("等待实际控制日志周期超时");
    };
    controller.start();
    wait_until(5);
    controller.stop();
    const auto first_tick = *controller.state().stamp.control_tick_id;
    if (!log.enabled(d::Stage::Control))
        check(controller.takeControlRecords().records.empty(), "control 开关关闭时子模组仍然采集记录");
    log.recordControlData(controller);
    controller.set(true, false, std::vector<double>{0.4, 0.5}, {0.25}, {false}, true, 43, 73);
    controller.start();
    wait_until(first_tick + 3);
    controller.stop();
    const auto last_tick = *controller.state().stamp.control_tick_id;
    log.recordControlData(controller, true);
    controller.start();
    wait_until(last_tick + 3);
    controller.stop();
    check(controller.takeControlRecords().records.empty(), "日志结束后没有关闭子模组采集");
    log.finishSession();
    const auto session = sessionDirectory(info.output_directory);
    if (!log.enabled(d::Stage::Control)) {
        check(!fs::exists(session / "control.jsonl"), "关闭 control 后仍然创建了日志文件");
        return;
    }
    const auto rows = readRecords(session / "control.jsonl");
    check(rows.size() == 2 * (last_tick + 1), "实际控制周期没有完整转换为 yaw 和 pitch 记录");
    for (std::uint64_t tick = 0; tick <= last_tick; ++tick) {
        const auto& yaw = rows[2 * tick];
        const auto& pitch = rows[2 * tick + 1];
        const bool first_plan = tick <= first_tick;
        const auto index = first_plan ? std::min<std::uint64_t>(tick, 2)
                                     : std::min<std::uint64_t>(tick - first_tick - 1, 1);
        check(yaw.at("joint") == "yaw" && pitch.at("joint") == "pitch" &&
              yaw.at("stamp").at("control_tick_id") == tick &&
              pitch.at("stamp").at("control_tick_id") == tick, "实际周期编号或关节标记错误");
        check(yaw.at("stamp").at("frame_id") == (first_plan ? 42 : 43) &&
              yaw.at("stamp").at("plan_id") == (first_plan ? 72 : 73) &&
              yaw.at("stamp").at("reference_index") == index, "实际控制周期与参考计划不匹配");
        check(!pitch.at("stamp").contains("reference_index"), "pitch 使用了 yaw 的参考下标");
        check(pitch.at("command_position_rad") == (first_plan ? 0.125 : 0.25), "实际 pitch 命令提取错误");
        check(yaw.contains("actual_period_s") == (tick > 0) &&
              yaw.contains("integral_increment_nm") == (tick > 0), "跨批次周期差值缺失或首周期出现差值");
        check(!yaw.contains("solution_valid") && !yaw.contains("mpc_torque_nm") &&
              !yaw.contains("measured_position_rad") && !yaw.contains("command_send_succeeded") &&
              !yaw.contains("command_submitted_at_ns") && !yaw.contains("reference_source"),
              "日志填写了子模组未提供的数据");
    }
    check(readJson(session / "session.json").at("control_dropped_records") == 0,
          "控制队列溢出数量统计错误");
}

void checkStageAdapters(const fs::path& root, Log& log, d::TimePoint now, d::SessionInfo info) {
    if (!log.enabled(d::Stage::Perception) || !log.enabled(d::Stage::Tracking) ||
        !log.enabled(d::Stage::Predict)) return;
    info.output_directory = root / "stage_adapters";
    log.startSession(info);
    PipelineResult result;
    result.valid = true;
    result.armor.valid = true;
    result.frame_timestamp = now;
    result.extra_info.fillCurrentPackZeros(YawMode::SINGLE);
    ExtraInputInfo discarded = result.extra_info;
    const auto discarded_stamp = log.recordInputData(now, discarded);
    const auto stamp = log.recordInputData(now, result.extra_info);
    check(stamp.frame_id != discarded_stamp.frame_id, "相同时间戳的不同图像共用了编号");
    check(result.extra_info.diagnostic_frame_id == stamp.frame_id, "输入编号没有随帧传递");
    ArmorDetect::Object object{};
    object.label = 2;
    object.prob = 0.75f;
    for (std::size_t k = 0; k < 4; ++k) {
        object.landmarks[2 * k] = 10.0f + k;
        object.landmarks[2 * k + 1] = 20.0f + k;
    }
    result.armor.objects = {object, object};
    result.armor.pose_valid = {false, true};
    result.armor.world_positions = {cv::Vec3f(0, 0, 0), cv::Vec3f(1, 2, 3)};
    std::vector<cv::Point2f> projected;
    for (std::size_t k = 0; k < 4; ++k)
        projected.emplace_back(object.landmarks[2 * k] + 3, object.landmarks[2 * k + 1] + 4);
    result.armor.reprojected_points = {projected};
    result.armor.target_valid = true;
    result.armor.target_label = 2;
    result.armor.target_pos = cv::Vec3d(4, 5, 6);
    result.predictor_valid = true;
    result.predictor.timestamp = now - std::chrono::milliseconds(20);
    result.predictor.omega_valid = true;
    result.predictor.target_omega = -1.25;
    log.recordPerceptionData(result);
    log.recordTrackingData(result);
    OutputContext context;
    context.predict_result.valid = true;
    SequencePredictor::Item item{};
    item.success = true;
    item.target_index = SequencePredictor::kFastAimTargetIndex;
    item.predicted_point = cv::Vec3f(7, 8, 9);
    item.predict_time = 0.25;
    item.flight_time = 0.1;
    item.gimbal_yaw = 0.5f;
    item.gimbal_pitch = -0.25f;
    item.yaw = 0.75f;
    item.pitch = -0.125f;
    context.predict_result.items = {item, SequencePredictor::Item{}};
    log.recordPredictData(result, context, now);
    const auto plan_id = context.diagnostic_plan_id;
    check(plan_id.has_value(), "预测编号没有传入输出上下文");
    result.armor.objects[1].landmarks[0] = 999;
    result.armor.target_pos = cv::Vec3d(999, 999, 999);
    context.predict_result.items.clear();

    PipelineResult empty;
    empty.valid = true;
    empty.armor.valid = true;
    empty.extra_info.fillCurrentPackZeros(YawMode::SINGLE);
    empty.frame_timestamp = now;
    log.recordInputData(now, empty.extra_info);
    log.recordPerceptionData(empty);
    log.recordTrackingData(empty);
    OutputContext no_plan;
    log.recordPredictData(empty, no_plan, now);
    check(no_plan.diagnostic_plan_id == *plan_id + 1, "无目标帧没有产生独立预测记录编号");

    PipelineResult rune;
    rune.valid = true;
    rune.power_rune.valid = true;
    rune.extra_info.fillCurrentPackZeros(YawMode::SINGLE);
    rune.frame_timestamp = now;
    log.recordInputData(now, rune.extra_info);
    PoseDetection detection{};
    detection.class_id = 3;
    detection.confidence = 0.5f;
    detection.keypoints = {{10, 20, 1}};
    rune.power_rune.detections.push_back(detection);
    rune.power_rune.pose_valid = true;
    rune.power_rune.pr_world_posi = cv::Vec3f(2, 3, 4);
    rune.power_rune.filtered_R = cv::Mat::eye(3, 3, CV_32F);
    rune.power_rune.filtered_pos = cv::Vec3f(2.5f, 3.5f, 4.5f);
    rune.power_rune.filtered_omega = 8;
    log.recordPerceptionData(rune);
    log.recordTrackingData(rune);
    auto invalid = PipelineResult{};
    invalid.valid = true;
    invalid.armor.valid = true;
    invalid.extra_info.fillCurrentPackZeros(YawMode::SINGLE);
    expectError<std::invalid_argument>([&] { log.recordPerceptionData(invalid); });
    log.finishSession();

    const auto session = sessionDirectory(info.output_directory);
    const auto perceptions = readRecords(session / "perception.jsonl");
    const auto tracks = readRecords(session / "tracking.jsonl");
    const auto plans = readRecords(session / "predict.jsonl");
    check(perceptions.size() == 3 && tracks.size() == 3 && plans.size() == 2,
          "阶段接口写入数量不符");
    for (const auto& row : {perceptions[0], tracks[0], plans[0]})
        check(row.at("stamp").at("frame_id") == *stamp.frame_id, "阶段记录关联了错误图像");
    check(!perceptions[0].contains("started_at_ns") && !plans[0].contains("started_at_ns"),
          "日志填写了业务结果没有提供的阶段开始时间");
    const auto& objects = perceptions[0].at("objects");
    check(objects[0].at("pose_valid") == false && !objects[0].contains("position_world_m"),
          "PnP 失败仍然记录了有效世界位置");
    check(objects[1].at("reprojection_rms_px") == 5.0 && objects[1].at("image_points")[0][0] == 10,
          "重投影计算或检测副本错误");
    check(tracks[0].at("filtered_position_world_m")[0] == 4 && !tracks[0].contains("track_id") &&
          !tracks[0].contains("detection_index"), "滤波状态副本或缺省关联信息错误");
    check(perceptions[1].at("objects").empty() && tracks[1].at("state_valid") == false &&
          plans[1].at("valid") == false && plans[1].at("points").empty(), "无目标帧记录不完整");
    const auto& points = plans[0].at("points");
    check(points.size() == 2 && points[0].at("target_index") == -2 &&
          points[0].at("aim_position_world_m")[0] == 7 && points[1].at("valid") == false &&
          !points[1].contains("aim_position_world_m"), "成功及失败的计划点提取错误");
    check(points[0].at("stamp").at("plan_id") == *plan_id &&
          points[1].at("stamp").at("reference_index") == 1, "计划点关联编号错误");
    const auto& common = RobotConfig::instance().common;
    check(plans[0].at("extra_predict_time_s") == common.predictedBallistic.extraPredictTime + 0.02,
          "实际额外预测时间没有包含预测器快照年龄");
    const auto execution = now + std::chrono::duration_cast<d::TimePoint::duration>(
        std::chrono::duration<double>(common.predictedBallistic.extraPredictTime + common.dtControl()));
    check(points[0].at("execution_timestamp_ns") ==
          std::chrono::duration_cast<std::chrono::nanoseconds>(execution.time_since_epoch()).count(),
          "计划执行时间计算错误");
    check(perceptions[2].at("pipeline") == "power_rune" &&
          tracks[2].at("observed_position_world_m")[0] == 2 &&
          !tracks[2].contains("target_angular_velocity_rad_s"), "能量机关数据提取或角速度语义错误");
}
void checkMcuInputAssociation(const fs::path& root, Log& log, d::TimePoint now, d::SessionInfo info) {
    info.output_directory = root / "mcu_input_association";
    log.startSession(info);
    // 直接检查日志数据接口的副本、编号和时间约束，不连接通信设备。
    d::McuData first{};
    first.context.stamp.mcu_sample_id = 0;
    first.sample.sample_id = 0;
    first.sample.received_at = now;
    first.sample.packet.pitch_angle = 23.75f;
    first.sample.packet.yaw_angle = 12.5;
    first.sample.packet.yaw_omega = -0.25f;
    first.sample.packet.chassis_imu_yaw = 1.5f;
    first.sample.packet.chassis_imu_omega = -0.125f;
    first.sample.packet.bullet_velocity = 25;
    first.sample.packet.mark = 255;
    first.sample.packet.fold = 1;
    log.recordMcuData(first);
    ExtraInputInfo pose;
    pose.fillCurrentPackZeros(YawMode::SINGLE);
    pose.single.pitch_angle = -0.125;
    pose.diagnostic_mcu_sample = first.sample;
    pose.diagnostic_state_sampled_at = now + std::chrono::milliseconds(1);
    const auto stamp0 = log.recordInputData(now + std::chrono::milliseconds(20), pose);
    const auto stamp1 = log.recordInputData(now + std::chrono::milliseconds(21), pose);
    auto second = first;
    second.sample.sample_id = 9007199254740993ULL;
    second.context.stamp.mcu_sample_id = second.sample.sample_id;
    second.sample.received_at = now + std::chrono::milliseconds(2);
    second.sample.packet.mark = 0;
    log.recordMcuData(second);
    pose.diagnostic_mcu_sample = second.sample;
    pose.diagnostic_state_sampled_at = now + std::chrono::milliseconds(3);
    log.recordInputData(now + std::chrono::milliseconds(23), pose);
    pose.diagnostic_mcu_sample->packet.yaw_angle = 99;
    first.sample.packet.yaw_angle = 100;
    if (log.enabled(d::Stage::Mcu)) {
        auto invalid = second;
        invalid.context.stamp.mcu_sample_id.reset();
        expectError<std::invalid_argument>([&] { log.recordMcuData(invalid); });
        invalid = second;
        invalid.sample.packet.yaw_omega = std::numeric_limits<float>::infinity();
        expectError<std::invalid_argument>([&] { log.recordMcuData(invalid); });
    }
    if (log.enabled(d::Stage::Input)) {
        auto invalid = pose;
        invalid.diagnostic_state_sampled_at = now;
        expectError<std::invalid_argument>([&] {
            log.recordInputData(now + std::chrono::milliseconds(25), invalid);
        });
    }
    log.finishSession();
    const auto session = sessionDirectory(info.output_directory);
    const auto metadata = readJson(session / "session.json");
    check(metadata.at("schema_version") == 5 && metadata.at("mcu_dropped_records") == 0,
          "MCU 会话版本或丢失统计错误");
    check(fs::exists(session / "mcu.jsonl") == log.enabled(d::Stage::Mcu), "MCU 独立开关与文件不符");
    check(metadata.at("records").at("mcu").at("written") == (log.enabled(d::Stage::Mcu) ? 2 : 0),
          "MCU 接收记录数量错误");
    if (log.enabled(d::Stage::Input)) {
        const auto input = readRecords(session / "input.jsonl");
        check(input.size() == 3 && stamp0.mcu_sample_id == 0 && stamp1.mcu_sample_id == 0,
              "不同图像无法关联同一个 MCU 样本");
        check(input[0].at("stamp").at("frame_id") != input[1].at("stamp").at("frame_id"),
              "两幅图像共用了 frame_id");
        check(input[0].at("mcu").at("packet").at("yaw_angle") == 12.5 &&
              input[2].at("mcu").at("packet").at("yaw_angle") == 12.5,
              "输入记录的 MCU 副本受到后续状态修改影响");
        check(input[0].at("pitch_rad") == -0.125 &&
              input[0].at("mcu").at("packet").at("pitch_angle") == 23.75,
              "原始 MCU pitch 与配对关节角混淆");
        check(input[2].at("stamp").at("mcu_sample_id") == second.sample.sample_id,
              "MCU 64 位样本编号精度丢失");
        check(input[0].at("state_sampled_at_ns") ==
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  (now + std::chrono::milliseconds(1)).time_since_epoch()).count(),
              "输入状态采样时间被帧时间替换");
        if (log.enabled(d::Stage::Mcu)) {
            const auto mcu = readRecords(session / "mcu.jsonl");
            check(input[0].at("mcu").at("packet") == mcu[0].at("packet") &&
                  input[2].at("mcu").at("packet") == mcu[1].at("packet"),
                  "图像关联的原始报文与独立 MCU 记录不一致");
            check(mcu[0].at("stamp").at("mcu_sample_id") == 0 &&
                  !mcu[0].at("stamp").contains("frame_id") &&
                  mcu[1].at("packet").at("mark") == 0,
                  "MCU 编号零值、独立关联或 mark 循环记录错误");
        }
    }
}
void checkImuInputAssociation(const fs::path& root, Log& log, d::TimePoint now, d::SessionInfo info) {
    info.output_directory = root / "imu_input_association";
    log.startSession(info);
    // 检查实际日志接口的所有权、原始值与补偿值，不连接通信设备。
    d::ImuData first{};
    first.context.stamp.imu_sample_id = 0;
    first.sample.received_at = now;
    auto& p = first.sample.packet;
    p.gx = .5f; p.gy = -.25f; p.gz = 1.5f;
    p.ax = .125f; p.ay = .25f; p.az = 9.75f;
    p.euler_yaw = 1.25; p.euler_pitch = -.125; p.euler_roll = 3;
    p.dt_one_tenth_ms = 10;
    first.sample.compensated_packet = tcs::compensateImuMount(p);
    log.recordImuData(first);
    ExtraInputInfo pose;
    pose.fillCurrentPackZeros(YawMode::SINGLE);
    pose.diagnostic_imu_sample = first.sample;
    pose.diagnostic_state_sampled_at = now + std::chrono::milliseconds(1);
    const auto stamp0 = log.recordInputData(now + std::chrono::milliseconds(20), pose);
    auto second = first;
    second.sample.sample_id = 9007199254740993ULL;
    second.context.stamp.imu_sample_id = second.sample.sample_id;
    second.sample.received_at = now + std::chrono::milliseconds(2);
    log.recordImuData(second);
    pose.diagnostic_imu_sample = second.sample;
    pose.diagnostic_state_sampled_at = now + std::chrono::milliseconds(3);
    log.recordInputData(now + std::chrono::milliseconds(23), pose);
    pose.diagnostic_imu_sample->packet.euler_yaw = 99;
    if (log.enabled(d::Stage::Imu)) {
        auto invalid = second;
        invalid.context.stamp.imu_sample_id.reset();
        expectError<std::invalid_argument>([&] { log.recordImuData(invalid); });
        invalid = second;
        invalid.sample.packet.gx = std::numeric_limits<float>::quiet_NaN();
        expectError<std::invalid_argument>([&] { log.recordImuData(invalid); });
    }
    if (log.enabled(d::Stage::Input)) {
        auto invalid = pose;
        invalid.diagnostic_state_sampled_at = now;
        expectError<std::invalid_argument>([&] { log.recordInputData(now, invalid); });
    }
    log.finishSession();
    const auto session = sessionDirectory(info.output_directory);
    const auto metadata = readJson(session / "session.json");
    check(metadata.at("imu_dropped_records") == 0, "IMU 丢失统计错误");
    check(fs::exists(session / "imu.json") == log.enabled(d::Stage::Imu), "IMU 独立开关与文件不符");
    check(metadata.at("records").at("imu").at("written") == (log.enabled(d::Stage::Imu) ? 2 : 0),
          "IMU 写入计数错误");
    if (log.enabled(d::Stage::Imu)) {
        const auto imu = readJson(session / "imu.json");
        check(imu.is_array() && imu.size() == 2, "imu.json 没有形成完整的 JSON 数组");
        check(metadata.at("files").at("imu") == "imu.json", "IMU 文件名元数据不符");
        check(imu[0].at("stamp").at("imu_sample_id") == 0 &&
              imu[1].at("stamp").at("imu_sample_id") == second.sample.sample_id,
              "IMU 零值或 64 位编号精度丢失");
        check(imu[0].at("packet").at("euler_yaw") == 1.25 &&
              imu[0].at("packet").at("gx") == .5 &&
              imu[0].at("packet").at("dt_one_tenth_ms") == 10,
              "IMU 原始姿态、gyro 或设备时间信息丢失");
        check(imu[0].at("mount_compensated").at("gx") == first.sample.compensated_packet.gx &&
              imu[0].at("mount_compensated").at("euler_roll") == first.sample.compensated_packet.euler_roll,
              "IMU 安装补偿数据不符");
        if (log.enabled(d::Stage::Input)) {
            const auto input = readRecords(session / "input.jsonl");
            check(input.size() == 2 && stamp0.imu_sample_id == 0 &&
                  input[1].at("stamp").at("imu_sample_id") == second.sample.sample_id,
                  "图像与 IMU 样本编号关联错误");
            check(input[0].at("imu").at("packet") == imu[0].at("packet") &&
                  input[1].at("imu").at("packet") == imu[1].at("packet"),
                  "输入的 IMU 快照受到后续状态修改影响");
        }
    }
}
} // namespace

int checkInfantry2Replay(const fs::path& source, const fs::path& matrices, const fs::path& output) {
#if IS_INFANTRY_2
    const auto runtime = readJson(matrices);
    const auto& samples = runtime.at("samples");
    const auto frames = readRecords(source / "input.jsonl");
    const auto mcu = readRecords(source / "mcu.jsonl");
    const auto origin = mcu.front().at("received_at_ns").get<std::int64_t>();
    std::ifstream config(source / "effective_config.yaml");
    check(config.good(), "无法读取真实配置");
    const std::string config_text((std::istreambuf_iterator<char>(config)), {});
    const auto root = output / std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    auto& log = Log::instance();
    log.startSession({root, config_text, "infantry2-real-input-replay", true});
    std::vector<ExtraInputInfo> expected;
    std::size_t sample_index = 0;
    for (std::size_t i = 0; i < frames.size(); i += 100) {
        const auto& frame = frames[i];
        const double time = (frame.at("state_sampled_at_ns").get<std::int64_t>()-origin)*1e-9;
        if (time > samples.back().at("time_s").get<double>()) break;
        tcs::YawChassisFusion::StrictPose original;
        original.imu_euler_yaw = frame.at("imu_euler_yaw_rad");
        original.imu_euler_pitch = frame.at("imu_euler_pitch_rad");
        original.imu_euler_roll = frame.at("imu_euler_roll_rad");
        original.yaw_pos = frame.at("yaw_rad");
        original.pitch_angle = frame.at("pitch_rad");
        const Eigen::Matrix3d head = (Eigen::AngleAxisd(original.imu_euler_yaw, Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(original.imu_euler_pitch, Eigen::Vector3d::UnitX()) *
            Eigen::AngleAxisd(original.imu_euler_roll, Eigen::Vector3d::UnitY())).toRotationMatrix();
        const Eigen::Matrix3d chain = (Eigen::AngleAxisd(original.yaw_pos, Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(original.pitch_angle, Eigen::Vector3d::UnitX())).toRotationMatrix();
        const auto euler = (head*chain.transpose()).eval().eulerAngles(2,0,1);
        original.chassis_yaw = euler[0];
        original.chassis_pitch = euler[1];
        original.chassis_roll = euler[2];
        auto pose = original;
        if (time >= samples.front().at("time_s").get<double>()) {
            while (sample_index+1 < samples.size() && samples[sample_index+1].at("time_s").get<double>() <= time) ++sample_index;
            tcs::Infantry2Kinematics::Matrix a{};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) a[r][c] = samples[sample_index].at("A").at(r).at(c);
            pose = tcs::compensateInfantry2StrictPose(original, a,
                frame.at("mcu").at("packet").at("yaw_angle"), original.pitch_angle);
        }
        ExtraInputInfo info;
        info.single = {pose.yaw_pos, pose.pitch_angle, pose.imu_euler_yaw, pose.imu_euler_pitch, pose.imu_euler_roll, pose.infantry2};
        info.chassis_yaw = pose.chassis_yaw;
        info.chassis_pitch = pose.chassis_pitch;
        info.chassis_roll = pose.chassis_roll;
        const d::TimePoint timestamp(std::chrono::nanoseconds(frame.at("frame_timestamp_ns").get<std::int64_t>()));
        log.recordInputData(timestamp, info);
        expected.push_back(info);
    }
    log.finishSession();
    const auto recorded = readRecords(sessionDirectory(root) / "input.jsonl");
    check(recorded.size() == expected.size() && expected.size() > 50, "真实姿态日志回放数量不符");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& pose = expected[i];
        check(recorded[i].contains("A") == pose.single.infantry2.has_value(), "A 日志与当前帧的补偿状态不符");
        if (!pose.single.infantry2) continue;
        const auto& packet = *pose.single.infantry2;
        check(recorded[i].at("A") == packet.deformation, "A 日志与当前帧实际补偿矩阵不符");
    }
    std::cout << "真实帧 A 日志验证通过，帧数=" << expected.size() << '\n';
    return 0;
#else
    throw std::invalid_argument("此真实回放模式需要 IS_INFANTRY_2");
#endif
}

int checkMpcReplay(const fs::path& source, const fs::path& samples_path, const fs::path& output) {
    const auto samples = readJson(samples_path);
    const auto config = YAML::LoadFile((source / "effective_config.yaml").string());
    const auto params = config["common"]["big_small_yaw"]["single"]["robot_controller"];
    auto controller = [&](double first_torque_change_weight) {
        const double dt = params["dt_control"].as<double>();
        return tcs::MPCController(dt, dt, params["J"].as<double>(), params["tau_c"].as<double>(),
            params["b"].as<double>(), params["tau_d"].as<double>(), params["max_torque"].as<double>(),
            params["max_torque_rate"].as<double>(), params["mpc_pred_n"].as<int>(),
            params["Q"].as<double>(), params["R"].as<double>(), params["Rd"].as<double>(),
            params["max_iter"].as<int>(), params["smooth_eps"].as<double>(), 0.0,
            first_torque_change_weight);
    };
    auto recorded = controller(100.0);
    auto plain = controller(100.0);
    auto unpenalized = controller(0.0);
    for (double weight : {-1.0, std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()})
        expectError<std::invalid_argument>([&] { controller(weight); });
    // 单步速度平方代价的最优力矩具有解析解，输入取自实测状态。
    for (double weight : {0.0, 10.0, 100.0}) {
        const double dt = params["dt_control"].as<double>();
        const double inertia = params["J"].as<double>();
        const double friction = params["tau_c"].as<double>();
        const double damping = params["b"].as<double>();
        const double disturbance = params["tau_d"].as<double>();
        const double limit = params["max_torque"].as<double>();
        const double rate = params["max_torque_rate"].as<double>() * dt;
        const double effort = params["R"].as<double>();
        constexpr double velocity_scale = 1.4;
        auto analytic = tcs::MPCController(dt, dt, inertia, friction, damping, disturbance,
            limit, params["max_torque_rate"].as<double>(), 1, 0.0, effort,
            params["Rd"].as<double>(), 100, params["smooth_eps"].as<double>(), velocity_scale, weight);
        double previous = 0.0;
        for (std::size_t i = 0; i < std::min<std::size_t>(samples.size(), 100); ++i) {
            const auto& sample = samples[i];
            const double omega = sample.at("omega");
            const double g = dt / inertia;
            const double c = omega + g * (-friction * std::tanh(100.0 * omega) - damping * omega + disturbance);
            double expected = (weight * previous - velocity_scale * velocity_scale * g * c) /
                (effort + weight + velocity_scale * velocity_scale * g * g);
            expected = std::clamp(expected, std::max(-limit, previous - rate), std::min(limit, previous + rate));
            const auto result = analytic.step(sample.at("theta"), omega,
                {sample.at("reference")[0].get<double>()}, true);
            const auto objective = [&](double torque) {
                const double speed = c + g * torque;
                const double change = torque - previous;
                return 0.5 * (effort * torque * torque + velocity_scale * velocity_scale * speed * speed +
                              weight * change * change);
            };
            // 按 Ceres 的 function_tolerance 检查解析最小代价，并独立检查硬约束。
            check(objective(result.torque) - objective(expected) <= 1e-8 * (1.0 + objective(expected)) &&
                  std::abs(result.torque) <= limit + 1e-12 && std::abs(result.torque - previous) <= rate + 1e-12,
                  "首步力矩变化惩罚的最优代价或硬约束与解析解不符");
            check(std::abs(result.diagnostics->final_residuals.back() - std::sqrt(weight) *
                  result.diagnostics->optimized_increments.front()) < 1e-12,
                  "首步力矩变化残差没有使用独立权重");
            previous = result.torque;
        }
    }
    auto& log = Log::instance();
    std::ifstream config_file(source / "effective_config.yaml");
    check(config_file.good(), "无法读取实测配置");
    const std::string config_text((std::istreambuf_iterator<char>(config_file)), {});
    log.startSession({output, config_text, "mpc-diagnostics-replay", true});
    std::vector<tcs::MPCController::Diagnostics> expected;
    double previous_torque = 0.0;
    double previous_unpenalized = 0.0;
    double change_cost = 0.0, unpenalized_change_cost = 0.0;
    for (const auto& sample : samples) {
        const double theta = sample.at("theta");
        const double omega = sample.at("omega");
        const auto reference = sample.at("reference").get<std::vector<double>>();
        const auto result = recorded.step(theta, omega, reference, true);
        const auto without_log = plain.step(theta, omega, reference);
        const auto baseline = unpenalized.step(theta, omega, reference);
        change_cost += (result.torque - previous_torque) * (result.torque - previous_torque);
        unpenalized_change_cost += (baseline.torque - previous_unpenalized) * (baseline.torque - previous_unpenalized);
        previous_unpenalized = baseline.torque;
        check(!without_log.diagnostics && result.diagnostics.has_value(), "MPC 内部采集开关无效");
        check(result.torque == without_log.torque && result.theta == without_log.theta &&
              result.omega == without_log.omega, "采集内部数据改变了 MPC 求解结果");
        const auto& solver = *result.diagnostics;
        check(solver.first_torque_change_weight == 100.0 &&
              std::abs(solver.final_residuals.back() - 10.0 * solver.optimized_increments.front()) < 1e-12,
              "记录的首步力矩变化权重或残差错误");
        check(solver.solution_valid && solver.previous_torque == previous_torque &&
              solver.reference == reference, "求解快照没有保存本次实际输入");
        check(solver.started_at <= solver.finished_at && solver.duration_s >= 0.0 &&
              solver.predicted_positions.front() == result.theta &&
              solver.predicted_velocities.front() == result.omega &&
              solver.optimized_torques.front() == result.torque, "求解轨迹和实际输出不匹配");
        // 从实际保存的 Ceres 残差独立复算代价，检查残差、参数和记录的关联。
        double cost = 0.0;
        for (double residual : solver.final_residuals) cost += residual * residual;
        check(solver.evaluation_valid && solver.final_residuals.size() == 4 * reference.size() &&
              solver.final_gradient.size() == reference.size() &&
              std::abs(cost * 0.5 - solver.evaluated_cost) < 1e-12 * (1.0 + cost),
              "保存的 Ceres 残差与求值结果不匹配");
        d::ControlData data{};
        data.context.stamp.control_tick_id = expected.size();
        data.joint = d::Joint::Yaw;
        data.started_at = solver.started_at;
        data.solution_valid = solver.solution_valid;
        data.solver_iterations = solver.iterations;
        data.solve_duration_s = solver.duration_s;
        data.measured_position_rad = theta;
        data.measured_velocity_rad_s = omega;
        data.solver_position_rad = theta;
        data.solver_velocity_rad_s = omega;
        data.mpc_torque_nm = result.torque;
        data.mpc.emplace();
        data.mpc->feedback_valid = true;
        data.mpc->feedback_read_started_at = solver.started_at;
        data.mpc->feedback_read_finished_at = solver.started_at;
        data.mpc->measured_position = theta;
        data.mpc->measured_velocity = omega;
        data.mpc->solver_position = theta;
        data.mpc->solver_velocity = omega;
        data.mpc->mpc_torque = result.torque;
        data.mpc->solver = solver;
        log.recordControlData(data);
        expected.push_back(solver);
        previous_torque = result.torque;
    }
    check(change_cost < unpenalized_change_cost, "实测输入下的跨周期力矩变化没有受到抑制");
    log.finishSession();
    const auto session = sessionDirectory(output);
    if (log.enabled(d::Stage::Control)) {
        const auto rows = readRecords(session / "control.jsonl");
        check(rows.size() == expected.size() && rows.size() > 100, "实测输入的 MPC 日志数量不符");
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& solver = rows[i].at("mpc").at("solver");
            check(rows[i].at("stamp").at("control_tick_id") == i &&
                  solver.at("reference_sequence_rad") == expected[i].reference &&
                  solver.at("initial_increments_nm") == expected[i].initial_increments &&
                  solver.at("optimized_increments_nm") == expected[i].optimized_increments &&
                  solver.at("optimized_torque_sequence_nm") == expected[i].optimized_torques &&
                  solver.at("predicted_position_sequence_rad") == expected[i].predicted_positions &&
                  solver.at("predicted_velocity_sequence_rad_s") == expected[i].predicted_velocities &&
                  solver.at("final_residuals") == expected[i].final_residuals &&
                  solver.at("final_gradient") == expected[i].final_gradient &&
                  solver.at("first_torque_change_weight") == 100.0 &&
                  solver.at("message") == expected[i].message, "MPC 内部数据序列化后发生变化");
        }
    } else {
        check(!fs::exists(session / "control.jsonl"), "关闭开关后仍然输出 MPC 日志");
    }

    // 使用实测帧保存的报文检验融合输出的样本编号与时间记录。
    tcs::YawChassisFusion fusion;
    const auto frames = readRecords(source / "input.jsonl");
    std::size_t checked = 0;
    for (const auto& frame : frames) {
        const auto& mcu = frame.at("mcu").at("packet");
        const auto& imu = frame.at("imu").at("mount_compensated");
        const auto mcu_id = frame.at("stamp").at("mcu_sample_id").get<std::uint64_t>();
        const auto imu_id = frame.at("stamp").at("imu_sample_id").get<std::uint64_t>();
        fusion.onMcu(mcu.at("yaw_angle"), mcu.at("yaw_omega"), frame.at("pitch_rad"),
                     mcu.at("chassis_imu_yaw"), mcu.at("chassis_imu_omega"), mcu_id);
        const auto before = std::chrono::steady_clock::now();
        fusion.onImu(imu.at("euler_yaw"), imu.at("euler_pitch"), imu.at("euler_roll"),
                     imu.at("gx"), imu.at("gy"), imu.at("gz"), imu_id);
        const auto after = std::chrono::steady_clock::now();
        const auto state = fusion.output();
        if (!state.valid) continue;
        check(state.imu_sample_id == imu_id && state.mcu_sample_id == mcu_id && state.updated_at &&
              *state.updated_at >= before && *state.updated_at <= after,
              "融合快照的样本编号和更新时间不匹配");
        if (++checked == 100) break;
    }
    check(checked == 100, "实测报文的融合编号检查数量不足");
    std::cout << "实测输入 MPC 采集开关、求解结果、代价复算、日志序列化及融合编号检查通过，样本数="
              << expected.size() << '\n';
    std::cout << "首步力矩变化解析检查通过，实测输入下的力矩增量平方和：weight=0 "
              << unpenalized_change_cost << "，weight=100 " << change_cost << '\n';
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 5 && std::string(argv[1]) == "mpc-replay")
        return checkMpcReplay(argv[2], argv[3], argv[4]);
    if (argc == 5 && std::string(argv[1]) == "infantry2-replay")
        return checkInfantry2Replay(argv[2], argv[3], argv[4]);
    check(argc == 2 || argc == 3, "需要指定 cache 下的检查输出目录");
    const fs::path root = argv[1];
    fs::create_directories(root);
    auto& log = Log::instance();
    check(!log.sessionActive(), "首次访问日志时不应启动会话");
    const auto now = std::chrono::steady_clock::now();
    d::RecordContext context{};
    context.stamp.frame_id = 0;
    context.pipeline = d::Pipeline::Armor;
    d::InputData input{context, now, 0.125, -0.25, 0.5, -0.375, 0.0};
    d::SessionInfo info{root / "first", "common:\n  diagnostic_test: true\n", "diagnostic-log-test", false};

    if (argc == 3 && (std::string(argv[2]) == "auto-input" || std::string(argv[2]) == "auto-perception")) {
        const fs::path logs = PathResolver::resolvePath("logs");
        std::set<fs::path> previous;
        if (fs::exists(logs))
            for (const auto& entry : fs::directory_iterator(logs)) previous.insert(entry.path());
        ExtraInputInfo pose;
        pose.fillCurrentPackZeros(YawMode::SINGLE);
        pose.single.yaw_pos = 0.375;
        pose.single.pitch_angle = -0.125;
        log.recordInputData(now, pose);
        if (std::string(argv[2]) == "auto-perception") {
            PipelineResult result;
            result.valid = true;
            result.armor.valid = true;
            result.extra_info = pose;
            result.frame_timestamp = now;
            log.recordPerceptionData(result);
        }
        check(log.sessionActive(), "输入记录没有自动开启会话");
        log.finishSession();
        std::vector<fs::path> created;
        for (const auto& entry : fs::directory_iterator(logs))
            if (!previous.count(entry.path())) created.push_back(entry.path());
        check(created.size() == 1, "自动建立的会话数量不符");
        if (log.enabled(d::Stage::Input)) {
            const auto rows = readRecords(created.front() / "input.jsonl");
            check(rows.size() == 1 && rows.front().at("yaw_rad") == 0.375,
                  "自动会话没有记录配对姿态");
        }
        if (std::string(argv[2]) == "auto-perception") {
            const auto rows = readRecords(created.front() / "perception.jsonl");
            check(rows.size() == 1 && rows.front().at("stamp").at("frame_id") == *pose.diagnostic_frame_id,
                  "感知接口自动创建会话后丢失输入编号");
        }
        const auto selector = YAML::LoadFile(PathResolver::resolvePath("config/selector.yaml"));
        const auto config_path = PathResolver::resolvePath(
            "config/robots/" + selector["active_config"].as<std::string>() + ".yaml");
        std::ifstream selected(config_path), saved(created.front() / "effective_config.yaml");
        check(selected.is_open() && saved.is_open(), "无法打开配置快照");
        const std::string expected_config{std::istreambuf_iterator<char>(selected), {}};
        const std::string saved_config{std::istreambuf_iterator<char>(saved), {}};
        check(expected_config == saved_config, "自动会话配置快照不符");
        const auto metadata = readJson(created.front() / "session.json");
        check(metadata.at("status") == "complete", "自动会话没有完整关闭");
        check(metadata.at("infantry2_imu_compensation_enabled") == static_cast<bool>(IS_INFANTRY_2),
              "自动会话的构建补偿标记不符");
        std::cout << "输入接口自动创建会话及配置快照检查通过：" << created.front() << '\n';
        return 0;
    }

    // 在单独进程退出时检查析构排空。
    if (argc == 3) {
        log.startSession(info);
        log.recordInputData(input);
        std::cout << sessionDirectory(info.output_directory) << '\n';
        return 0;
    }
    if (log.enabled(d::Stage::Input)) expectError<std::logic_error>([&] { log.recordInputData(input); });
    log.startSession(info);
    check(log.sessionActive(), "会话没有开启");
    expectError<std::logic_error>([&] { log.startSession(info); });
    log.recordInputData(input);

    d::PerceptionData perception{};
    perception.context = context;
    perception.started_at = now;
    perception.finished_at = now;
    d::PerceptionObject detection{};
    detection.detection_index = 0;
    detection.class_id = 2;
    detection.confidence = 0.95;
    detection.image_points = {{{10.5, 20.5}}, {{30.5, 40.5}}};
    detection.pose_valid = false;
    perception.objects.push_back(detection);
    log.recordPerceptionData(perception);
    perception.objects.front().image_points.front()[0] = 999;

    d::TrackingData tracking{};
    tracking.context = context;
    tracking.track_id = std::numeric_limits<std::uint64_t>::max();
    tracking.class_id = 2;
    tracking.detection_index = 0;
    tracking.state_timestamp = now;
    tracking.state_valid = false;
    tracking.target_angular_velocity_rad_s = 0.0;
    log.recordTrackingData(tracking);

    d::PredictData prediction{};
    prediction.context = context;
    prediction.context.stamp.plan_id = 0;
    prediction.predictor_timestamp = now;
    prediction.started_at = now;
    prediction.finished_at = now;
    prediction.valid = true;
    prediction.selection_reason = "选靶,\"原因\"\n换行";
    const auto reason = prediction.selection_reason;
    d::PredictPoint point{};
    point.stamp = prediction.context.stamp;
    point.stamp.reference_index = 0;
    point.execution_timestamp = now;
    point.valid = false;
    point.fire_allowed = false;
    prediction.points.push_back(point);
    log.recordPredictData(prediction);
    prediction.selection_reason = "已修改";
    prediction.points.clear();

    d::ControlData control{};
    control.context = context;
    control.context.stamp.control_tick_id = 0;
    control.context.stamp.plan_id = 0;
    control.context.stamp.reference_index = 0;
    control.joint = d::Joint::Yaw;
    control.reference_source = d::ReferenceSource::Plan;
    control.started_at = now;
    control.integral_enabled = false;
    control.solution_valid = false;
    control.command_torque_nm = 0.0;
    control.command_send_succeeded = false;
    log.recordControlData(control);

    if (log.enabled(d::Stage::Predict)) {
        auto invalid = prediction;
        invalid.context.stamp.plan_id.reset();
        expectError<std::invalid_argument>([&] { log.recordPredictData(invalid); });
        invalid = prediction;
        invalid.selection_reason.assign(17 * 1024 * 1024, 'x');
        expectError<std::length_error>([&] { log.recordPredictData(invalid); });
    }
    if (log.enabled(d::Stage::Control)) {
        auto invalid = control;
        invalid.measured_position_rad = std::numeric_limits<double>::infinity();
        expectError<std::invalid_argument>([&] { log.recordControlData(invalid); });
        invalid = control;
        invalid.context.stamp.control_tick_id.reset();
        expectError<std::invalid_argument>([&] { log.recordControlData(invalid); });
    }

    std::vector<std::thread> producers;
    for (std::uint64_t producer = 0; producer < 4; ++producer) {
        producers.emplace_back([&, producer] {
            auto data = control;
            for (std::uint64_t i = 0; i < 150; ++i) {
                data.context.stamp.control_tick_id = 1 + producer * 150 + i;
                log.recordControlData(data);
            }
        });
    }
    for (auto& producer : producers) producer.join();
    log.finishSession();
    log.finishSession();
    check(!log.sessionActive(), "会话没有关闭");

    const auto session = sessionDirectory(info.output_directory);
    const auto metadata = readJson(session / "session.json");
    check(metadata.at("status") == "complete", "没有记录会话完整结束状态");
    check(metadata.at("infantry2_imu_compensation_enabled") == false, "丢失了可选布尔值 false");
    const std::array<const char*, 5> names{"input", "perception", "tracking", "predict", "control"};
    const std::array<std::uint64_t, 5> expected{1, 1, 1, 1, 601};
    for (std::size_t i = 0; i < names.size(); ++i) {
        const bool enabled = metadata.at("stages").at(names[i]);
        const fs::path path = session / (std::string(names[i]) + ".jsonl");
        check(fs::exists(path) == enabled, "阶段开关与输出文件不符");
        const auto count = enabled ? expected[i] : 0;
        check(metadata.at("records").at(names[i]).at("accepted") == count, "接收计数不符");
        check(metadata.at("records").at(names[i]).at("written") == count, "写入计数不符");
        if (!enabled) continue;
        const auto rows = readRecords(path);
        check(rows.size() == count, "输出记录数量不符");
        check(rows.front().at("stamp").at("frame_id") == 0, "编号 0 未保留");
        check(rows.front().at("written_at_ns").is_number_integer(), "写入时间没有使用整数纳秒");
        if (i == 0) {
            check(rows.front().at("yaw_rad") == 0.125, "输入角度写入错误");
            check(rows.front().at("imu_euler_yaw_rad") == 0.5 &&
                  rows.front().at("imu_euler_pitch_rad") == -0.375 &&
                  rows.front().at("imu_euler_roll_rad") == 0.0, "IMU 欧拉角写入错误");
        }
        if (i == 1) check(rows.front().at("objects")[0].at("image_points")[0][0] == 10.5, "未持有感知数据副本");
        if (i == 2) {
            check(rows.front().at("track_id") == std::numeric_limits<std::uint64_t>::max(), "64 位编号精度丢失");
            check(!rows.front().contains("filtered_position_world_m"), "未提供的可选字段仍被写入");
            check(rows.front().at("target_angular_velocity_rad_s") == 0.0, "可选数值 0 丢失");
        }
        if (i == 3) {
            check(rows.front().at("selection_reason") == reason, "字符串转义或数据副本错误");
            check(rows.front().at("points").size() == 1, "未持有计划数组副本");
            check(rows.front().at("points")[0].at("fire_allowed") == false, "可选 false 丢失");
        }
        if (i == 4) {
            std::set<std::uint64_t> ids;
            for (const auto& row : rows)
                ids.insert(row.at("stamp").at("control_tick_id").get<std::uint64_t>());
            check(ids.size() == count, "并发记录发生重复或丢失");
            check(!rows.front().contains("measured_torque_nm"), "缺失的实际力矩被写入");
            check(rows.front().at("command_torque_nm") == 0.0, "零指令力矩丢失");
        }
    }

    info.output_directory = root / "second";
    log.startSession(info);
    log.finishSession();
    check(readJson(sessionDirectory(info.output_directory) / "session.json").at("status") == "complete",
          "第二次会话未正常关闭");
    if (log.enabled(d::Stage::Imu))
        check(readJson(sessionDirectory(info.output_directory) / "imu.json").empty(),
              "空 IMU 会话没有生成空数组");
    if (log.enabled(d::Stage::Input)) {
        info.output_directory = root / "input_adapter";
        log.startSession(info);
        ExtraInputInfo pose;
        pose.fillCurrentPackZeros(YawMode::SINGLE);
        pose.single.yaw_pos = 0.375;
        pose.single.pitch_angle = -0.125;
        pose.single.imu_euler_yaw = 0.75;
        pose.single.imu_euler_pitch = -0.5;
        pose.single.imu_euler_roll = 0.125;
        const auto first_stamp = log.recordInputData(now, pose);
        pose.single.yaw_pos = -0.5;
        pose.single.pitch_angle = 0.25;
        pose.single.imu_euler_yaw = -0.25;
        pose.single.imu_euler_pitch = 0.375;
        pose.single.imu_euler_roll = 0.0;
        const auto later = now + std::chrono::milliseconds(10);
        const auto second_stamp = log.recordInputData(later, pose);
        for (auto member : {&ExtraInputInfo::SingleYawPose::imu_euler_yaw,
                            &ExtraInputInfo::SingleYawPose::imu_euler_pitch,
                            &ExtraInputInfo::SingleYawPose::imu_euler_roll}) {
            const auto saved = pose.single.*member;
            for (double value : {std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity()}) {
                pose.single.*member = value;
                expectError<std::invalid_argument>([&] { log.recordInputData(later, pose); });
            }
            pose.single.*member = saved;
        }
        pose.single.yaw_pos = std::numeric_limits<double>::quiet_NaN();
        expectError<std::invalid_argument>([&] { log.recordInputData(later, pose); });
        ExtraInputInfo big_small;
        big_small.fillCurrentPackZeros(YawMode::BIG_SMALL);
        log.recordInputData(later, big_small);
        log.finishSession();
        const auto rows = readRecords(sessionDirectory(info.output_directory) / "input.jsonl");
        check(rows.size() == 2, "输入接口记录数量不符");
        check(first_stamp.frame_id == 0 && second_stamp.frame_id == 1, "输入编号没有递增");
        check(rows[0].at("yaw_rad") == 0.375 && rows[0].at("pitch_rad") == -0.125,
              "首幅图像的配对姿态被后续修改影响");
        check(rows[1].at("yaw_rad") == -0.5 && rows[1].at("pitch_rad") == 0.25,
              "第二幅图像的配对姿态不符");
        check(rows[0].at("imu_euler_yaw_rad") == 0.75 &&
              rows[0].at("imu_euler_pitch_rad") == -0.5 &&
              rows[0].at("imu_euler_roll_rad") == 0.125,
              "首幅图像的 IMU 姿态被后续修改影响");
        check(rows[1].at("imu_euler_yaw_rad") == -0.25 &&
              rows[1].at("imu_euler_pitch_rad") == 0.375 &&
              rows[1].at("imu_euler_roll_rad") == 0.0,
              "第二幅图像的 IMU 姿态不符");
        check(rows[0].at("frame_timestamp_ns") ==
                  std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count() &&
              rows[1].at("frame_timestamp_ns") ==
                  std::chrono::duration_cast<std::chrono::nanoseconds>(later.time_since_epoch()).count(),
              "输入接口改变了帧时间戳");
    }
    checkStageAdapters(root, log, now, info);
    checkControlAdapter(root, log, info);
    checkMcuInputAssociation(root, log, now, info);
    checkImuInputAssociation(root, log, now, info);
    info.output_directory = root / "regular_file";
    { std::ofstream file(info.output_directory); file << "file"; }
    expectError<fs::filesystem_error>([&] { log.startSession(info); });
    std::cout << "分阶段输出、MCU/IMU 关联、可选字段、并发记录及会话排空检查通过：" << session << '\n';
}
