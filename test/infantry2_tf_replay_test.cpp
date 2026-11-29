#include "common/Ballistic/GimbalSolver.h"
#include "common/Ballistic/NewtonPredictedBallisticSolver.h"
#include "common/Input/IInputMode.h"
#include "common/TransformTree/TfTreeSync.h"
#include "tcs/communication/Infantry2PoseCompensation.h"

#include <nlohmann/json.hpp>
#include <Eigen/Geometry>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>

namespace {
using Json = nlohmann::json;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Json readJson(const char* path) {
    std::ifstream stream(path);
    check(stream.good(), "无法读取真实回放文件");
    return Json::parse(stream);
}

Eigen::Matrix3d rotation(double y, double p, double r) {
    return (Eigen::AngleAxisd(y, Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(p, Eigen::Vector3d::UnitX()) *
            Eigen::AngleAxisd(r, Eigen::Vector3d::UnitY())).toRotationMatrix();
}

cv::Vec3f cvVector(const Eigen::Vector3d& value) {
    return {float(value[0]), float(value[1]), float(value[2])};
}

Eigen::Vector3d eigenVector(const cv::Vec3f& value) {
    return {value[0], value[1], value[2]};
}
}

int main(int argc, char** argv) {
    check(argc == 5, "需要实际配置、input.jsonl、矩阵回放和 perception.jsonl 路径");
    RobotConfig::instance() = RobotConfig::load(argv[1]);
    check(RobotConfig::instance().common.bigSmallYaw.mode == YawMode::SINGLE, "本回放需要单 yaw 实际配置");
    const auto runtime = readJson(argv[3]);
    const auto& samples = runtime.at("samples");
    std::vector<double> matrix_times;
    for (const auto& sample : samples) matrix_times.push_back(sample.at("time_s"));
    std::ifstream input(argv[2]);
    check(input.good(), "无法读取实际帧记录");
    std::ifstream perception(argv[4]);
    check(perception.good(), "无法读取实际视觉记录");
    std::map<std::uint64_t, cv::Vec3f> targets;
    std::string line;
    while (std::getline(perception, line)) {
        const auto frame = Json::parse(line);
        for (const auto& object : frame.at("objects")) {
            if (!object.at("pose_valid")) continue;
            const auto& point = object.at("position_world_m");
            targets.emplace(frame.at("stamp").at("frame_id"), cv::Vec3f(point.at(0), point.at(1), point.at(2)));
            break;
        }
    }
    auto solver_pointer = std::make_shared<GimbalSolver>(std::make_shared<SelfMotionState>());
    auto& solver = *solver_pointer;
    NewtonPredictedBallisticSolver newton(solver_pointer);
    std::size_t count = 0, yaw_count = 0, newton_count = 0;
    double origin_ns = 0, max_rotation_error = 0, max_position_error = 0, max_derivative_error = 0;
    const auto& offsets = RobotConfig::instance().common.tf();
    const Eigen::Vector3d yaw_position(0, 0, offsets.yawJointZOffset);
    const Eigen::Vector3d pitch_position(0, offsets.pitchJointYOffset, 0);
    const Eigen::Vector3d camera_offset(offsets.cameraOffsetX, offsets.cameraOffsetY, offsets.cameraOffsetZ);
    const Eigen::Vector3d muzzle_offset(offsets.muzzleOffsetX, offsets.muzzleOffsetY, offsets.muzzleOffsetZ);
    // 第一条 MCU 报文的接收时间作为回放时间零点。
    const std::string input_path(argv[2]);
    const auto separator = input_path.find_last_of('/');
    std::ifstream mcu(input_path.substr(0, separator+1)+"mcu.jsonl");
    check(bool(std::getline(mcu, line)), "无法读取实际 MCU 起始记录");
    origin_ns = Json::parse(line).at("received_at_ns").get<double>();
    std::vector<double> tracking_times;
    std::vector<cv::Point3f> tracking_positions;
    std::ifstream tracking(input_path.substr(0, separator+1)+"tracking.jsonl");
    check(tracking.good(), "无法读取实际跟踪记录");
    while (std::getline(tracking, line)) {
        const auto row = Json::parse(line);
        if (!row.at("state_valid") || !row.contains("filtered_position_world_m")) continue;
        tracking_times.push_back((row.at("state_timestamp_ns").get<double>()-origin_ns)*1e-9);
        const auto& point = row.at("filtered_position_world_m");
        tracking_positions.emplace_back(point.at(0), point.at(1), point.at(2));
    }
    while (std::getline(input, line)) {
        const auto frame = Json::parse(line);
        const double time = (frame.at("state_sampled_at_ns").get<double>()-origin_ns)*1e-9;
        if (time < matrix_times.front() || time > matrix_times.back()) continue;
        const auto index = std::upper_bound(matrix_times.begin(), matrix_times.end(), time)-matrix_times.begin()-1;
        const auto& sample = samples.at(index);
        tcs::Infantry2Kinematics::Matrix a{};
        Eigen::Matrix3d ae;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) ae(i,j) = a[i][j] = sample.at("A").at(i).at(j);
        tcs::YawChassisFusion::StrictPose original;
        original.imu_euler_yaw = frame.at("imu_euler_yaw_rad");
        original.imu_euler_pitch = frame.at("imu_euler_pitch_rad");
        original.imu_euler_roll = frame.at("imu_euler_roll_rad");
        original.yaw_pos = frame.at("yaw_rad");
        original.pitch_angle = frame.at("pitch_rad");
        const auto head = rotation(original.imu_euler_yaw, original.imu_euler_pitch, original.imu_euler_roll);
        const auto fused_chain = rotation(original.yaw_pos, original.pitch_angle, 0);
        const Eigen::Matrix3d fused_base = head*fused_chain.transpose();
        cv::Matx33f fb;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) fb(i,j) = fused_base(i,j);
        const auto fused_euler = CoordinateTransform::rotationMatrixToEuler(cv::Mat(fb));
        original.chassis_yaw = fused_euler[0];
        original.chassis_pitch = fused_euler[1];
        original.chassis_roll = fused_euler[2];
        const double encoder_yaw = frame.at("mcu").at("packet").at("yaw_angle");
        const double encoder_pitch = original.pitch_angle;
        auto pose = original;
#if IS_INFANTRY_2
        pose = tcs::compensateInfantry2StrictPose(original, a, encoder_yaw, encoder_pitch);
        check(pose.infantry2.has_value(), "编码器补偿姿态未输出");
#endif
        check(pose.yaw_pos == original.yaw_pos && pose.chassis_yaw == original.chassis_yaw &&
              pose.chassis_pitch == original.chassis_pitch && pose.chassis_roll == original.chassis_roll,
              "融合姿态字段发生变化");
        ExtraInputInfo info;
        info.single = {pose.yaw_pos, pose.pitch_angle, pose.imu_euler_yaw, pose.imu_euler_pitch, pose.imu_euler_roll, pose.infantry2};
        info.chassis_yaw = pose.chassis_yaw;
        info.chassis_pitch = pose.chassis_pitch;
        info.chassis_roll = pose.chassis_roll;
        syncTreeFromExtraInfo(solver.tree(), info);
        Eigen::Matrix3d expected_base = fused_base;
        Eigen::Matrix3d expected_chain = fused_chain;
#if IS_INFANTRY_2
        expected_chain = rotation(encoder_yaw, encoder_pitch, 0);
        expected_base = head*ae.transpose()*expected_chain.transpose();
        check(std::abs(std::remainder(solver.tree().yawSingle()-encoder_yaw, 2*CV_PI)) < 1e-6,
              "TF 使用的关节角与编码器不符");
#endif
        for (int c = 0; c < 3; ++c) {
            const cv::Vec3f unit(c == 0, c == 1, c == 2);
            const auto actual = solver.tree().transformVector(RobotTfTree::HEAD, RobotTfTree::WORLD, unit);
            max_rotation_error = std::max(max_rotation_error, cv::norm(actual-cvVector(head.col(c))));
        }
        const auto pitch_rotation = rotation(
#if IS_INFANTRY_2
            encoder_yaw,
#else
            original.yaw_pos,
#endif
            0, 0);
        const Eigen::Vector3d head_position = expected_base*(yaw_position+pitch_rotation*pitch_position);
        const auto actual_camera = solver.tree().transformPoint(RobotTfTree::CAMERA, RobotTfTree::WORLD, {0,0,0});
        max_position_error = std::max(max_position_error, cv::norm(actual_camera-cvVector(head_position+head*camera_offset)));
        const auto geometry = solver.captureLaunchGeometry();
        const auto launch = GimbalSolver::evaluateLaunchState(geometry, geometry.current_yaw, geometry.current_pitch);
        max_position_error = std::max(max_position_error, (launch.position-(head_position+head*muzzle_offset)).norm());
        max_position_error = std::max(max_position_error, (eigenVector(solver.muzzleWorldOrigin())-launch.position).norm());
        const Eigen::Vector3d actual_direction = (launch.velocity-geometry.chassis_velocity)/geometry.bullet_velocity;
        max_rotation_error = std::max(max_rotation_error, (actual_direction-head.col(1)).norm());
        if (count % 100 == 0) {
            for (int c = 0; c < 2; ++c) {
                const double step = 1e-6;
                const auto plus = GimbalSolver::evaluateLaunchState(geometry, geometry.current_yaw+(c == 0 ? step : 0), geometry.current_pitch+(c == 1 ? step : 0));
                const auto minus = GimbalSolver::evaluateLaunchState(geometry, geometry.current_yaw-(c == 0 ? step : 0), geometry.current_pitch-(c == 1 ? step : 0));
                max_derivative_error = std::max(max_derivative_error, ((plus.velocity-minus.velocity)/(2*step)-launch.velocity_jacobian.col(c)).norm());
            }
            const auto saved = solver.tree().saveState();
            solver.tree().unlock();
            solver.tree().resetHeadDeformation();
            solver.tree().restoreState(saved);
            const auto restored = solver.tree().transformPoint(RobotTfTree::CAMERA, RobotTfTree::WORLD, {0,0,0});
            check(cv::norm(restored-actual_camera) < 2e-6, "TF 保存恢复未保留 A");
            info.single.infantry2.reset();
            syncTreeFromExtraInfo(solver.tree(), info);
            check(cv::norm(solver.tree().manager().getNode(RobotTfTree::HEAD)->getEuler()) == 0, "TF 未清除上一帧 A");
            info.single.infantry2 = pose.infantry2;
            syncTreeFromExtraInfo(solver.tree(), info);
        }
        const auto target = targets.find(frame.at("stamp").at("frame_id"));
        if (target != targets.end() && count % 10 == 0) {
            float yaw = 0;
            check(solver.computeYawToAimTarget(target->second, geometry.current_pitch, yaw), "实际视觉目标的含 A yaw 解算失败");
            const auto aim = GimbalSolver::evaluateLaunchState(geometry, yaw, geometry.current_pitch);
            const Eigen::Vector3d delta = eigenVector(target->second)-aim.position;
            const Eigen::Vector3d direction = aim.velocity-geometry.chassis_velocity;
            const double cross = delta[0]*direction[1]-delta[1]*direction[0];
            check(std::abs(cross)/(delta.head<2>().norm()*direction.head<2>().norm()) < 2e-5,
                  "含 A 的 yaw 解析解与实际发射几何不一致");
            const double world_target = yaw+singleYawWorldReferenceOffset(info.single);
            const double mpc_reference = world_target-(info.single.imu_euler_yaw-info.single.yaw_pos);
#if IS_INFANTRY_2
            const double expected = yaw+original.yaw_pos-pose.infantry2->encoder_yaw;
#else
            const double expected = yaw;
#endif
            check(std::abs(mpc_reference-expected) < 1e-6, "编码器目标到 MPC 融合坐标的转换不一致");
            ++yaw_count;
            if (count % 100 == 0 && time >= 45 && time <= 105) {
                // 使用记录中的后续跟踪位置进行插值，作为离线拦截目标轨迹。
                const auto predictor = [&](double future) -> PredictedBallisticSolver::PredictorResult {
                    const double query = time+future;
                    const auto upper = std::upper_bound(tracking_times.begin(), tracking_times.end(), query);
                    if (upper == tracking_times.begin() || upper == tracking_times.end()) return {};
                    const auto i = upper-tracking_times.begin()-1;
                    const float fraction = (query-tracking_times[i])/(tracking_times[i+1]-tracking_times[i]);
                    const auto position = tracking_positions[i]*(1-fraction)+tracking_positions[i+1]*fraction;
                    return {position, {position}};
                };
                const auto result = newton.solveTarget(predictor, 0, 0, geometry);
                check(result.result.success && std::isfinite(result.residual_norm) && result.residual_norm < solver.distanceThreshold(),
                      "实际跟踪轨迹的含 A Newton 拦截解算失败");
                ++newton_count;
            }
        }
        ++count;
    }
    check(count > 1000 && yaw_count > 100 && newton_count > 10, "实际数据回放覆盖不足");
    check(max_rotation_error < 3e-6 && max_position_error < 3e-6 && max_derivative_error < 1e-5,
          "含 A 的 TF、发射状态或解析导数校验失败");
    std::cout << "frames=" << count << " real_target_yaw_checks=" << yaw_count << " newton_checks=" << newton_count
              << " rotation_error=" << max_rotation_error << " position_error=" << max_position_error
              << " derivative_error=" << max_derivative_error << " IS_INFANTRY_2=" << IS_INFANTRY_2 << '\n';
}
