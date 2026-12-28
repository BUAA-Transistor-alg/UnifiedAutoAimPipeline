// RobotConfig.cpp — 从 yaml 配置文件加载全局参数（common / armor / power_rune 三结构）
#include "common/RobotConfig.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "common/PathResolver.h"
#include "common/Infer/InferShm.h"

namespace {

// armor 模型类别数（须与 include/Armor/ArmorInfer.h 的 NUM_CLASSES 一致）：
// 0~5 = 哨兵 / 1~5 号机器人，6 = 装甲板，7 = 基地，8 = 基地大装甲。
constexpr int kArmorNumClasses = 9;

// 读取 section[key] 为标量 T；缺失或类型错误抛出 std::runtime_error。
template <typename T>
T requireScalar(const YAML::Node& section, const std::string& key, const std::string& sectionName) {
    const YAML::Node& n = section[key];
    if (!n || !n.IsDefined()) {
        throw std::runtime_error("RobotConfig: 配置段 '" + sectionName + "' 缺少配置项 '" + key + "'");
    }
    try {
        return n.as<T>();
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("RobotConfig: 配置项 '" + sectionName + "." + key + "' 类型错误: " + e.what());
    }
}

// 读取 section[key] 为长度恰为 expectSize 的数值列表。
std::vector<double> requireList(const YAML::Node& section, const std::string& key,
                                const std::string& sectionName, size_t expectSize) {
    const YAML::Node& n = section[key];
    if (!n || !n.IsDefined()) {
        throw std::runtime_error("RobotConfig: 配置段 '" + sectionName + "' 缺少配置项 '" + key + "'");
    }
    std::vector<double> v;
    try {
        v = n.as<std::vector<double>>();
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("RobotConfig: 配置项 '" + sectionName + "." + key + "' 类型错误: " + e.what());
    }
    if (v.size() != expectSize) {
        throw std::runtime_error("RobotConfig: 配置项 '" + sectionName + "." + key +
                                 "' 需要 " + std::to_string(expectSize) + " 个元素，实际 " +
                                 std::to_string(v.size()));
    }
    return v;
}

// 解析一套相机参数（common.input_mode.camera_mode / video_mode）。
// ⚠ 不设任何默认值：每个模式段中的所有参数都必须显式出现在机器配置文件
//   （config/robots/*.yaml），缺字段即抛出异常。
void parseCameraParams(const YAML::Node& camNode, const std::string& name,
                       RobotConfig::CameraParams& out, bool cameraMode) {
    const YAML::Node& res = camNode["resolution"];
    if (!res || !res.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + name + ".resolution' 配置段");
    out.width  = requireScalar<int>(res, "width", name + ".resolution");
    out.height = requireScalar<int>(res, "height", name + ".resolution");
    std::vector<double> cm = requireList(camNode, "camera_matrix", name, 9);
    std::vector<double> dc = requireList(camNode, "dist_coeffs", name, 5);
    out.cameraMatrix = (cv::Mat_<double>(3, 3) <<
        cm[0], cm[1], cm[2], cm[3], cm[4], cm[5], cm[6], cm[7], cm[8]);
    out.distCoeffs.create((int)dc.size(), 1, CV_64F);
    for (size_t i = 0; i < dc.size(); ++i) {
        out.distCoeffs.at<double>((int)i, 0) = dc[i];
    }
    if (cameraMode) {
        // 相机模式（实机相机：IP / 曝光 / 增益）
        out.deviceIp  = requireScalar<std::string>(camNode, "device_ip", name);
        out.netIp     = requireScalar<std::string>(camNode, "net_ip", name);
        out.exposure  = requireScalar<float>(camNode, "exposure", name);
        out.gain      = requireScalar<float>(camNode, "gain", name);
        out.rotate180 = requireScalar<bool>(camNode, "rotate_180", name);
    } else {
        // 视频/交互模式（测试最大帧率开关）
        out.rotate180 = false;
        out.testMaxFps = requireScalar<bool>(camNode, "test_max_fps", name);
    }
}

// ── 解析 armor.inference.class_handling（类别处理：忽略列表 + 映射列表）──
//   ignore  ：类别列表，模型直接检测出的这些类别在解码阶段即被丢弃；
//   mapping ：键值对（原类别 -> 新类别），忽略过滤之后做一次类别映射。
// 两个列表都必须显式出现在配置文件中（可为空列表 / 空映射）；类别取值必须落在
// [0, kArmorNumClasses) 内（与 ArmorInfer.h 的 NUM_CLASSES 一致），重复项视为配置错误。
void parseClassHandling(const YAML::Node& node, const std::string& name,
                        RobotConfig::ArmorParams::ClassHandlingParams& out) {
    if (!node || !node.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 '" + name + "' 配置段");

    // ---- ignore：忽略列表（类别列表，可为空） ----
    const YAML::Node& ign = node["ignore"];
    if (!ign || !ign.IsDefined())
        throw std::runtime_error("RobotConfig: 配置段 '" + name + "' 缺少配置项 'ignore'");
    if (!ign.IsSequence())
        throw std::runtime_error("RobotConfig: 配置项 '" + name + ".ignore' 必须是类别列表"
                                 "（如 [6, 8]，空列表 [] 表示不忽略任何类别）");
    out.ignore.assign(kArmorNumClasses, false);
    for (size_t i = 0; i < ign.size(); ++i) {
        int label = 0;
        try {
            label = ign[i].as<int>();
        } catch (const YAML::Exception& e) {
            throw std::runtime_error("RobotConfig: 配置项 '" + name + ".ignore[" +
                                     std::to_string(i) + "]' 类型错误（须为整数类别）: " + e.what());
        }
        if (label < 0 || label >= kArmorNumClasses) {
            throw std::runtime_error("RobotConfig: 配置项 '" + name + ".ignore[" +
                                     std::to_string(i) + "]' = " + std::to_string(label) +
                                     " 越界，类别必须在 [0, " + std::to_string(kArmorNumClasses - 1) + "] 内");
        }
        if (out.ignore[label]) {
            throw std::runtime_error("RobotConfig: 配置项 '" + name + ".ignore' 中类别 " +
                                     std::to_string(label) + " 重复");
        }
        out.ignore[label] = true;
    }

    // ---- mapping：映射列表（原类别 -> 新类别 的键值对，可为空；未命中的类别保持原样） ----
    const YAML::Node& map = node["mapping"];
    if (!map || !map.IsDefined())
        throw std::runtime_error("RobotConfig: 配置段 '" + name + "' 缺少配置项 'mapping'");
    if (!map.IsMap())
        throw std::runtime_error("RobotConfig: 配置项 '" + name + ".mapping' 必须是键值对映射"
                                 "（如 {6: 0}，空映射 {} 表示不做类别映射）");
    out.mapping.resize(kArmorNumClasses);
    for (int i = 0; i < kArmorNumClasses; ++i) out.mapping[i] = i;   // 默认恒等映射
    std::vector<bool> seen(kArmorNumClasses, false);
    for (const auto& kv : map) {
        int from = 0, to = 0;
        try {
            from = kv.first.as<int>();
            to   = kv.second.as<int>();
        } catch (const YAML::Exception& e) {
            throw std::runtime_error("RobotConfig: 配置项 '" + name + ".mapping' 的键/值类型错误"
                                     "（须为整数类别）: " + e.what());
        }
        if (from < 0 || from >= kArmorNumClasses) {
            throw std::runtime_error("RobotConfig: 配置项 '" + name + ".mapping' 的键 " +
                                     std::to_string(from) + " 越界，类别必须在 [0, " +
                                     std::to_string(kArmorNumClasses - 1) + "] 内");
        }
        if (to < 0 || to >= kArmorNumClasses) {
            throw std::runtime_error("RobotConfig: 配置项 '" + name + ".mapping' 中 " +
                                     std::to_string(from) + " 的值 " + std::to_string(to) +
                                     " 越界，类别必须在 [0, " + std::to_string(kArmorNumClasses - 1) + "] 内");
        }
        if (seen[from]) {
            throw std::runtime_error("RobotConfig: 配置项 '" + name + ".mapping' 中键 " +
                                     std::to_string(from) + " 重复");
        }
        seen[from] = true;
        out.mapping[from] = to;
    }
}

// 解析流水线缓冲队列与批量参数段（armor.pipeline / power_rune.pipeline）：
// queue_max_sizes 必为 6 个正整数（[输入, 阶段间×4, 输出]）；preprocess_batch /
// inference_batch / postprocess_batch 必为正整数，且 inference_batch 不得超过
// 该流水线 inference.max_batch（模型编译的动态批量上限，maxBatch 参数传入）。
void parsePipelineParams(const YAML::Node& node, const std::string& name,
                         int maxBatch, RobotConfig::PipelineParams& out) {
    const YAML::Node& qs = node["queue_max_sizes"];
    if (!qs || !qs.IsDefined())
        throw std::runtime_error("RobotConfig: 配置段 '" + name + "' 缺少配置项 'queue_max_sizes'");
    std::vector<int> qv;
    try {
        qv = qs.as<std::vector<int>>();
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("RobotConfig: 配置项 '" + name + ".queue_max_sizes' 类型错误: " + e.what());
    }
    if (qv.size() != 6) {
        throw std::runtime_error("RobotConfig: 配置项 '" + name + ".queue_max_sizes' 需要 6 个元素"
                                 "（输入 + 阶段间×4 + 输出），实际 " + std::to_string(qv.size()));
    }
    for (size_t i = 0; i < 6; ++i) {
        if (qv[i] < 1) {
            throw std::runtime_error("RobotConfig: 配置项 '" + name + ".queue_max_sizes[" +
                                     std::to_string(i) + "]' 必须 >= 1");
        }
        out.queueMaxSizes[i] = qv[i];
    }
    out.preprocessBatch  = requireScalar<int>(node, "preprocess_batch", name);
    out.inferenceBatch   = requireScalar<int>(node, "inference_batch", name);
    out.postprocessBatch = requireScalar<int>(node, "postprocess_batch", name);
    if (out.preprocessBatch < 1)
        throw std::runtime_error("RobotConfig: 配置项 '" + name + ".preprocess_batch' 必须 >= 1");
    if (out.inferenceBatch < 1)
        throw std::runtime_error("RobotConfig: 配置项 '" + name + ".inference_batch' 必须 >= 1");
    if (out.postprocessBatch < 1)
        throw std::runtime_error("RobotConfig: 配置项 '" + name + ".postprocess_batch' 必须 >= 1");
    if (out.inferenceBatch > maxBatch) {
        throw std::runtime_error("RobotConfig: 配置项 '" + name + ".inference_batch' (" +
                                 std::to_string(out.inferenceBatch) + ") 不能超过该流水线 "
                                 "inference.max_batch (" + std::to_string(maxBatch) + ")");
    }
}

// ── 解析 tf 偏移段（两构型共用同一套字段名；big_small 额外要求小 yaw 偏移）──
void parseTfOffsets(const YAML::Node& tf, const std::string& S,
                    RobotConfig::TfOffsets& out, bool needSmallYawOffset) {
    if (!tf || !tf.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + "' 配置段");
    out.yawJointZOffset   = requireScalar<float>(tf, "yaw_joint_z_offset", S);
    out.pitchJointYOffset = requireScalar<float>(tf, "pitch_joint_y_offset", S);
    out.imuOffsetX        = requireScalar<float>(tf, "imu_offset_x", S);
    out.imuOffsetY        = requireScalar<float>(tf, "imu_offset_y", S);
    out.imuOffsetZ        = requireScalar<float>(tf, "imu_offset_z", S);
    out.cameraOffsetX     = requireScalar<float>(tf, "camera_offset_x", S);
    out.cameraOffsetY     = requireScalar<float>(tf, "camera_offset_y", S);
    out.cameraOffsetZ     = requireScalar<float>(tf, "camera_offset_z", S);
    out.muzzleOffsetX     = requireScalar<float>(tf, "muzzle_offset_x", S);
    out.muzzleOffsetY     = requireScalar<float>(tf, "muzzle_offset_y", S);
    out.muzzleOffsetZ     = requireScalar<float>(tf, "muzzle_offset_z", S);
    if (needSmallYawOffset) {
        // 小 yaw 轴相对大 yaw 轴的偏移（大 yaw 系，米）：变换树 yaw_small 节点位置 +
        // 平面模型 dx/dy（只配置这一处）
        out.smallYawOffsetX = requireScalar<float>(tf, "small_yaw_offset_x", S);
        out.smallYawOffsetY = requireScalar<float>(tf, "small_yaw_offset_y", S);
        out.smallYawOffsetZ = requireScalar<float>(tf, "small_yaw_offset_z", S);
    }
}

// ── 解析 single 支：tf + tcs::RobotController 构造参数（原 common.tf / common.robot_controller）──
void parseSingleYawBranch(const YAML::Node& node, RobotConfig::BigSmallYawParams::SingleBranch& out) {
    const std::string S = "common.big_small_yaw.single";
    if (!node || !node.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + "' 配置段");
    parseTfOffsets(node["tf"], S + ".tf", out.tf, /*needSmallYawOffset=*/false);

    const YAML::Node& rc = node["robot_controller"];
    if (!rc || !rc.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 '" + S + ".robot_controller' 配置段");
    const std::string R = S + ".robot_controller";
    auto& k = out.robotController;
    k.fixedYaw = rc["fixed_yaw"] ? requireScalar<bool>(rc, "fixed_yaw", R) : false;
    k.sequenceMode        = requireScalar<bool>(rc, "sequence_mode", R);
    k.yawTorqueOnlyMode   = requireScalar<bool>(rc, "yaw_torque_only_mode", R);
    if (k.fixedYaw && (!k.sequenceMode || !k.yawTorqueOnlyMode))
        throw std::runtime_error(R + ".fixed_yaw 要求 sequence_mode 和 yaw_torque_only_mode 同时开启");
    k.dtControl           = requireScalar<double>(rc, "dt_control", R);
    k.mpcPredN            = requireScalar<int>(rc, "mpc_pred_n", R);
    k.J                   = requireScalar<double>(rc, "J", R);
    k.tauC                = requireScalar<double>(rc, "tau_c", R);
    k.b                   = requireScalar<double>(rc, "b", R);
    k.tauD                = requireScalar<double>(rc, "tau_d", R);
    k.maxTorque           = requireScalar<double>(rc, "max_torque", R);
    k.maxTorqueRate       = requireScalar<double>(rc, "max_torque_rate", R);
    k.Q                   = requireScalar<double>(rc, "Q", R);
    k.R                   = requireScalar<double>(rc, "R", R);
    k.Rd                  = requireScalar<double>(rc, "Rd", R);
    k.maxIter             = requireScalar<int>(rc, "max_iter", R);
    k.integralGain        = requireScalar<double>(rc, "integral_gain", R);
    k.smoothEps           = requireScalar<double>(rc, "smooth_eps", R);
    k.imuMountFlip        = requireScalar<bool>(rc, "imu_mount_flip", R);
    k.sendPitchScale      = requireScalar<double>(rc, "send_pitch_scale", R);
    k.sendPitchOffset     = requireScalar<double>(rc, "send_pitch_offset", R);
    k.recvPitchScale      = requireScalar<double>(rc, "recv_pitch_scale", R);
    k.recvPitchOffset     = requireScalar<double>(rc, "recv_pitch_offset", R);
    // ── MCU yaw 数据映射（同属 McuDataPreprocessor::LinearParams）──
    k.yawScale            = requireScalar<double>(rc, "yaw_scale", R);
    k.yawUnwrapEnabled    = requireScalar<bool>(rc, "yaw_unwrap_enabled", R);
    // ── pitch 输出限幅（McuDataPreprocessor::PitchLimitParams）──
    const YAML::Node& pl = rc["pitch_limit"];
    if (!pl || !pl.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 '" + R + ".pitch_limit' 配置段");
    const std::string P = R + ".pitch_limit";
    k.pitchLimitEnabled   = requireScalar<bool>(pl, "enabled", P);
    k.pitchLimitMin       = requireScalar<double>(pl, "min", P);
    k.pitchLimitMax       = requireScalar<double>(pl, "max", P);
    if (!std::isfinite(k.yawScale) || k.yawScale == 0.0)
        throw std::runtime_error("RobotConfig: '" + R + ".yaw_scale' 必须为非零有限值");
    if (!std::isfinite(k.pitchLimitMin) || !std::isfinite(k.pitchLimitMax) ||
        k.pitchLimitMin > k.pitchLimitMax)
        throw std::runtime_error("RobotConfig: '" + P + "' 的 min / max 必须为有限值且 min <= max");
    if (k.dtControl <= 0.0)
        throw std::runtime_error("RobotConfig: '" + R + ".dt_control' 必须 > 0");
    if (k.mpcPredN < 1)
        throw std::runtime_error("RobotConfig: '" + R + ".mpc_pred_n' 必须 >= 1");
    if (k.maxIter < 1)
        throw std::runtime_error("RobotConfig: '" + R + ".max_iter' 必须 >= 1");
    if (!(k.maxTorque > 0.0) || !(k.maxTorqueRate > 0.0))
        throw std::runtime_error("RobotConfig: '" + R + "' 的 max_torque / max_torque_rate 必须 > 0");
}

// ── 解析 big_small 支：tf（含小 yaw 偏移）+ tcbs::RobotController（v2）构造参数
//    + joints（小 yaw 行程 / 回中）+ splitter（大小 yaw 拆分器）──
//
// 参数结构对应子模组 TorqueControllerForBigSmallYaw_v2（tag: 拆分大小 yaw 控制位后）：
//   model        ↔ tcbs::dm::Params（Dx/Dy 是**模型辨识量**，与 tf 的机械小 yaw 偏移
//                  不同口径，各自独立配置）
//   mpc          ↔ tcbs::mpc::MPCController::Options（dt 取 dt_control）
//   dual_yaw_mpc ↔ tcbs::mpc::DualYawMpcController::Options
//   mcu_linear   ↔ tcbs::com::McuDataPreprocessor::LinearParams
//   imu_location ↔ tcbs::com::FullStrictPoseBuilder::ImuLocation
void parseBigSmallYawBranch(const YAML::Node& node,
                            RobotConfig::BigSmallYawParams::BigSmallBranch& out) {
    const std::string S = "common.big_small_yaw.big_small";
    if (!node || !node.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + "' 配置段");
    parseTfOffsets(node["tf"], S + ".tf", out.tf, /*needSmallYawOffset=*/true);

    // ── robot_controller（tcbs::RobotController 构造实参 + set() 整机模式位）──
    const YAML::Node& rc = node["robot_controller"];
    if (!rc || !rc.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 '" + S + ".robot_controller' 配置段");
    const std::string R = S + ".robot_controller";
    auto& k = out.robotController;
    k.sequenceMode       = requireScalar<bool>(rc, "sequence_mode", R);
    k.imuLocation        = requireScalar<int>(rc, "imu_location", R);
    k.dtControl          = requireScalar<double>(rc, "dt_control", R);
    k.mpcLoopPeriod      = requireScalar<double>(rc, "mpc_loop_period", R);
    k.yawTorqueOnlyModeB = requireScalar<bool>(rc, "yaw_torque_only_mode_b", R);
    k.yawTorqueOnlyModeS = requireScalar<bool>(rc, "yaw_torque_only_mode_s", R);
    if (!k.sequenceMode) {
        throw std::runtime_error("RobotConfig: '" + R + ".sequence_mode' 必须为 true"
                                 "（大/小 yaw 输出按序列下发）");
    }
    if (k.imuLocation != 0 && k.imuLocation != 1) {
        throw std::runtime_error("RobotConfig: '" + R + ".imu_location' 只能是 0（ON_BIG_YAW）"
                                 " 或 1（ON_HEAD）");
    }
    if (!(k.dtControl > 0.0))
        throw std::runtime_error("RobotConfig: '" + R + ".dt_control' 必须 > 0");
    if (!(k.mpcLoopPeriod > 0.0))
        throw std::runtime_error("RobotConfig: '" + R + ".mpc_loop_period' 必须 > 0");

    // model（tcbs::dm::Params；Dx/Dy 取 tf 的小 yaw 偏移，不重复配置）
    const YAML::Node& md = rc["model"];
    if (!md || !md.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + R + ".model' 配置段");
    const std::string M = R + ".model";
    auto& m = k.model;
    // 连杆 b（大 yaw 侧）
    m.mb    = requireScalar<double>(md, "mb", M);
    m.Ib    = requireScalar<double>(md, "Ib", M);
    m.Pbx   = requireScalar<double>(md, "Pbx", M);
    m.Pby   = requireScalar<double>(md, "Pby", M);
    // 连杆 s（小 yaw 侧）
    m.ms    = requireScalar<double>(md, "ms", M);
    m.Is    = requireScalar<double>(md, "Is", M);
    m.Psx   = requireScalar<double>(md, "Psx", M);
    m.Psy   = requireScalar<double>(md, "Psy", M);
    // 重力分量初值（运行期由严格反解覆盖）
    m.gx    = requireScalar<double>(md, "gx", M);
    m.gy    = requireScalar<double>(md, "gy", M);
    // 关节 s 相对关节 b 的平面偏移：**动力学模型辨识量**，独立于 tf 的机械小 yaw 偏移
    m.Dx    = requireScalar<double>(md, "Dx", M);
    m.Dy    = requireScalar<double>(md, "Dy", M);
    // 摩擦
    m.fbc   = requireScalar<double>(md, "fbc", M);
    m.fbv   = requireScalar<double>(md, "fbv", M);
    m.fsc   = requireScalar<double>(md, "fsc", M);
    m.fsv   = requireScalar<double>(md, "fsv", M);
    m.lambda = requireScalar<double>(md, "lambda", M);
    // 控制力矩通道增益
    m.kb    = requireScalar<double>(md, "kb", M);
    m.ks    = requireScalar<double>(md, "ks", M);
    if (!(m.mb > 0.0) || !(m.ms > 0.0))
        throw std::runtime_error("RobotConfig: '" + M + "' 的 mb / ms（连杆质量）必须 > 0");
    if (!(m.Ib >= 0.0) || !(m.Is >= 0.0))
        throw std::runtime_error("RobotConfig: '" + M + "' 的 Ib / Is（转动惯量）必须 >= 0");
    if (!(m.lambda > 0.0))
        throw std::runtime_error("RobotConfig: '" + M + ".lambda' 必须 > 0（摩擦软符号系数）");
    if (m.kb == 0.0 || m.ks == 0.0)
        throw std::runtime_error("RobotConfig: '" + M + "' 的 kb / ks（力矩通道增益）不能为 0");

    // mpc（tcbs::mpc::MPCController::Options；dt 取 robot_controller.dt_control）
    const YAML::Node& mp = rc["mpc"];
    if (!mp || !mp.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + R + ".mpc' 配置段");
    const std::string P = R + ".mpc";
    auto& c = k.mpc;
    c.n          = requireScalar<int>(mp, "pred_n", P);
    c.refinement = requireScalar<int>(mp, "refinement", P);
    c.maxIter    = requireScalar<int>(mp, "max_iter", P);
    c.maxTorqueB = requireScalar<double>(mp, "max_torque_b", P);
    c.maxTorqueS = requireScalar<double>(mp, "max_torque_s", P);
    c.wPsiB      = requireScalar<double>(mp, "w_psi_b", P);
    c.wPsiS      = requireScalar<double>(mp, "w_psi_s", P);
    c.wDpsiB     = requireScalar<double>(mp, "w_dpsi_b", P);
    c.wDpsiS     = requireScalar<double>(mp, "w_dpsi_s", P);
    c.wTauB      = requireScalar<double>(mp, "w_tau_b", P);
    c.wTauS      = requireScalar<double>(mp, "w_tau_s", P);
    c.wXB        = requireScalar<double>(mp, "w_x_b", P);
    c.wXS        = requireScalar<double>(mp, "w_x_s", P);
    c.wDxB       = requireScalar<double>(mp, "w_dx_b", P);
    c.wDxS       = requireScalar<double>(mp, "w_dx_s", P);
    c.useGravity = requireScalar<bool>(mp, "use_gravity", P);
    // 数值约束与子模组 MPCController 构造时的校验一致（dm::validateTrajectoryConfig）：
    //   dt > 0、N >= 1、refinement ∈ [1, 4096]、λ > 0、力矩软限幅 > 0、权重 >= 0、max_iter >= 1
    if (c.n < 1) throw std::runtime_error("RobotConfig: '" + P + ".pred_n' 必须 >= 1");
    if (c.refinement < 1 || c.refinement > 4096)
        throw std::runtime_error("RobotConfig: '" + P + ".refinement' 必须落在 [1, 4096]"
                                 "（每控制步 RK4 子步数，太小会让解析梯度数值发散）");
    if (c.maxIter < 1)
        throw std::runtime_error("RobotConfig: '" + P + ".max_iter' 必须 >= 1");
    if (!(c.maxTorqueB > 0.0) || !(c.maxTorqueS > 0.0))
        throw std::runtime_error("RobotConfig: '" + P + "' 的 max_torque_b / max_torque_s 必须 > 0");
    {
        const double weights[] = {c.wPsiB, c.wPsiS, c.wDpsiB, c.wDpsiS, c.wTauB,
                                  c.wTauS, c.wXB, c.wXS, c.wDxB, c.wDxS};
        for (double w : weights) {
            if (!(w >= 0.0))
                throw std::runtime_error("RobotConfig: '" + P + "' 的各代价权重必须 >= 0");
        }
    }

    // dual_yaw_mpc（tcbs::mpc::DualYawMpcController::Options）
    const YAML::Node& dw = rc["dual_yaw_mpc"];
    if (!dw || !dw.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 '" + R + ".dual_yaw_mpc' 配置段");
    const std::string W = R + ".dual_yaw_mpc";
    auto& w = k.dualYawMpc;
    w.integralGainB = requireScalar<double>(dw, "integral_gain_b", W);
    w.integralGainS = requireScalar<double>(dw, "integral_gain_s", W);
    if (!(w.integralGainB >= 0.0) || !(w.integralGainS >= 0.0))
        throw std::runtime_error("RobotConfig: '" + W + "' 的 integral_gain_b / integral_gain_s "
                                 "必须 >= 0");

    // mcu_linear（tcbs::McuDataPreprocessor::LinearParams）
    const YAML::Node& ml = rc["mcu_linear"];
    if (!ml || !ml.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + R + ".mcu_linear' 配置段");
    const std::string L = R + ".mcu_linear";
    auto& l = k.mcuLinear;
    l.sendPitchScale         = requireScalar<double>(ml, "send_pitch_scale", L);
    l.sendPitchOffset        = requireScalar<double>(ml, "send_pitch_offset", L);
    l.recvPitchScale         = requireScalar<double>(ml, "recv_pitch_scale", L);
    l.recvPitchOffset        = requireScalar<double>(ml, "recv_pitch_offset", L);
    l.recvBigYawScale        = requireScalar<double>(ml, "recv_big_yaw_scale", L);
    l.recvBigYawOffset       = requireScalar<double>(ml, "recv_big_yaw_offset", L);
    l.recvBigOmegaScale      = requireScalar<double>(ml, "recv_big_omega_scale", L);
    l.sendBigYawScale        = requireScalar<double>(ml, "send_big_yaw_scale", L);
    l.sendBigYawOffset       = requireScalar<double>(ml, "send_big_yaw_offset", L);
    l.sendBigVelocityScale   = requireScalar<double>(ml, "send_big_velocity_scale", L);
    l.sendBigTorqueScale     = requireScalar<double>(ml, "send_big_torque_scale", L);
    l.recvSmallYawScale      = requireScalar<double>(ml, "recv_small_yaw_scale", L);
    l.recvSmallYawOffset     = requireScalar<double>(ml, "recv_small_yaw_offset", L);
    l.recvSmallOmegaScale    = requireScalar<double>(ml, "recv_small_omega_scale", L);
    l.sendSmallYawScale      = requireScalar<double>(ml, "send_small_yaw_scale", L);
    l.sendSmallYawOffset     = requireScalar<double>(ml, "send_small_yaw_offset", L);
    l.sendSmallVelocityScale = requireScalar<double>(ml, "send_small_velocity_scale", L);
    l.sendSmallTorqueScale   = requireScalar<double>(ml, "send_small_torque_scale", L);

    // ── joints（**仅小 yaw** 行程与回中目标；v2 的 MPC 已无关节限位，
    //    这三项只由大小 yaw 拆分器使用）──
    const YAML::Node& jn = node["joints"];
    if (!jn || !jn.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + ".joints' 配置段");
    const std::string J = S + ".joints";
    auto& j = out.joints;
    j.smallMinAngle    = requireScalar<double>(jn, "small_min_angle", J);
    j.smallMaxAngle    = requireScalar<double>(jn, "small_max_angle", J);
    j.smallCenterAngle = requireScalar<double>(jn, "small_center_angle", J);
    if (!(j.smallMinAngle < j.smallMaxAngle))
        throw std::runtime_error("RobotConfig: '" + J + "' 的 small_min_angle 必须小于 small_max_angle");
    if (j.smallCenterAngle < j.smallMinAngle || j.smallCenterAngle > j.smallMaxAngle)
        throw std::runtime_error("RobotConfig: '" + J + ".small_center_angle' 必须落在小 yaw 行程内");

    // ── splitter（大小 yaw 拆分器：软限位比例 + 大 yaw 平滑轨迹规划器）──
    const YAML::Node& sp = node["splitter"];
    if (!sp || !sp.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + ".splitter' 配置段");
    const std::string SP = S + ".splitter";
    auto& s = out.splitter;
    s.smallSoftLimitRatio    = requireScalar<double>(sp, "small_soft_limit_ratio", SP);
    s.plannerMaxVelocity     = requireScalar<double>(sp, "planner_max_velocity", SP);
    s.plannerMaxAcceleration = requireScalar<double>(sp, "planner_max_acceleration", SP);
    s.plannerMaxJerk         = requireScalar<double>(sp, "planner_max_jerk", SP);
    s.plannerSubsteps        = requireScalar<int>(sp, "planner_substeps", SP);
    if (!(s.smallSoftLimitRatio > 0.0 && s.smallSoftLimitRatio <= 1.0))
        throw std::runtime_error("RobotConfig: '" + SP + ".small_soft_limit_ratio' 必须落在 (0, 1]");
    if (!(s.plannerMaxVelocity > 0.0) || !(s.plannerMaxAcceleration > 0.0) ||
        !(s.plannerMaxJerk > 0.0))
        throw std::runtime_error("RobotConfig: '" + SP + "' 的 planner_max_velocity / "
                                 "planner_max_acceleration / planner_max_jerk 必须 > 0");
    if (s.plannerSubsteps < 1)
        throw std::runtime_error("RobotConfig: '" + SP + ".planner_substeps' 必须 >= 1");
}

// ── 解析 roll_gimbal 支：tf（3D 关节偏移 + roll 锁定角）+ tcrg::control::RobotController
//    构造与目标限位 + joints（小 yaw 行程 / 回中）+ splitter（大小 yaw 拆分器）──
void parseRollGimbalBranch(const YAML::Node& node,
                           RobotConfig::BigSmallYawParams::RollGimbalBranch& out) {
    const std::string S = "common.big_small_yaw.roll_gimbal";
    if (!node || !node.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + "' 配置段");

    // ── tf：关节几何（与动力学模型一致的机械偏移）──
    const YAML::Node& tf = node["tf"];
    if (!tf || !tf.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + ".tf' 配置段");
    const std::string T = S + ".tf";
    auto& t = out.tf;
    t.bigYawOffsetX = requireScalar<float>(tf, "big_yaw_joint_offset_x", T);
    t.bigYawOffsetY = requireScalar<float>(tf, "big_yaw_joint_offset_y", T);
    t.bigYawOffsetZ = requireScalar<float>(tf, "big_yaw_joint_offset_z", T);
    t.rollOffsetX   = requireScalar<float>(tf, "roll_joint_offset_x", T);
    t.rollOffsetY   = requireScalar<float>(tf, "roll_joint_offset_y", T);
    t.rollOffsetZ   = requireScalar<float>(tf, "roll_joint_offset_z", T);
    t.rollLockedAngle = requireScalar<double>(tf, "roll_locked_angle", T);
    t.smallYawOffsetX = requireScalar<float>(tf, "small_yaw_joint_offset_x", T);
    t.smallYawOffsetY = requireScalar<float>(tf, "small_yaw_joint_offset_y", T);
    t.smallYawOffsetZ = requireScalar<float>(tf, "small_yaw_joint_offset_z", T);
    t.pitchOffsetX  = requireScalar<float>(tf, "pitch_joint_offset_x", T);
    t.pitchOffsetY  = requireScalar<float>(tf, "pitch_joint_offset_y", T);
    t.pitchOffsetZ  = requireScalar<float>(tf, "pitch_joint_offset_z", T);
    t.imuOffsetX    = requireScalar<float>(tf, "imu_offset_x", T);
    t.imuOffsetY    = requireScalar<float>(tf, "imu_offset_y", T);
    t.imuOffsetZ    = requireScalar<float>(tf, "imu_offset_z", T);
    t.cameraOffsetX = requireScalar<float>(tf, "camera_offset_x", T);
    t.cameraOffsetY = requireScalar<float>(tf, "camera_offset_y", T);
    t.cameraOffsetZ = requireScalar<float>(tf, "camera_offset_z", T);
    t.muzzleOffsetX = requireScalar<float>(tf, "muzzle_offset_x", T);
    t.muzzleOffsetY = requireScalar<float>(tf, "muzzle_offset_y", T);
    t.muzzleOffsetZ = requireScalar<float>(tf, "muzzle_offset_z", T);
    const float tfValues[] = {
        t.bigYawOffsetX, t.bigYawOffsetY, t.bigYawOffsetZ,
        t.rollOffsetX, t.rollOffsetY, t.rollOffsetZ,
        t.smallYawOffsetX, t.smallYawOffsetY, t.smallYawOffsetZ,
        t.pitchOffsetX, t.pitchOffsetY, t.pitchOffsetZ,
        t.imuOffsetX, t.imuOffsetY, t.imuOffsetZ,
        t.cameraOffsetX, t.cameraOffsetY, t.cameraOffsetZ,
        t.muzzleOffsetX, t.muzzleOffsetY, t.muzzleOffsetZ};
    for (float v : tfValues) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("RobotConfig: '" + T + "' 的所有 tf 参数必须为有限值");
        }
    }
    if (!std::isfinite(t.rollLockedAngle)) {
        throw std::runtime_error("RobotConfig: '" + T + ".roll_locked_angle' 必须为有限值");
    }
    if (!(t.rollLockedAngle > -1.5707963267948966 && t.rollLockedAngle < 1.5707963267948966)) {
        throw std::runtime_error("RobotConfig: '" + T + ".roll_locked_angle' 必须落在 (-π/2, π/2)");
    }

    // ── robot_controller：设备名 + 目标序列间隔 + 目标限位 ──
    const YAML::Node& rc = node["robot_controller"];
    if (!rc || !rc.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 '" + S + ".robot_controller' 配置段");
    const std::string R = S + ".robot_controller";
    auto& k = out.robotController;
    k.deviceName = requireScalar<std::string>(rc, "device_name", R);
    if (k.deviceName.size() < 2 || k.deviceName.front() != '/' ||
        k.deviceName.find('/', 1) != std::string::npos) {
        throw std::runtime_error("RobotConfig: '" + R + ".device_name' 必须是绝对共享内存名"
                                 "（如 /bcl_serial_comm）");
    }
    k.dtControl = requireScalar<double>(rc, "dt_control", R);
    // 子模组的目标序列点间隔固定为 10 ms（200 Hz 控制线程每拍前进 5 ms）；
    // 流水线预测序列间隔 dt_control 必须与之一致。
    if (!(std::abs(k.dtControl - 0.01) < 1e-9)) {
        throw std::runtime_error("RobotConfig: '" + R + ".dt_control' 必须为 0.01"
                                 "（子模组目标序列点间隔固定 10 ms）");
    }
    const YAML::Node& tl = rc["target_limits"];
    if (!tl || !tl.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 '" + R + ".target_limits' 配置段");
    const std::string L = R + ".target_limits";
    auto& lim = k.targetLimits;
    // 大 yaw 不设旋转角限位（不读取 big_yaw_min / big_yaw_max）
    lim.smallYawMin = requireScalar<double>(tl, "small_yaw_min", L);
    lim.smallYawMax = requireScalar<double>(tl, "small_yaw_max", L);
    lim.pitchMin    = requireScalar<double>(tl, "pitch_min", L);
    lim.pitchMax    = requireScalar<double>(tl, "pitch_max", L);
    const double limValues[] = {lim.smallYawMin, lim.smallYawMax, lim.pitchMin, lim.pitchMax};
    for (double v : limValues) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("RobotConfig: '" + L + "' 的所有限位必须为有限值");
        }
    }
    if (!(lim.smallYawMin < lim.smallYawMax) || !(lim.pitchMin < lim.pitchMax)) {
        throw std::runtime_error("RobotConfig: '" + L + "' 的每个轴必须满足 min < max");
    }

    // ── joints（小 yaw 行程与回中；只由拆分器使用，必须是目标限位的子集）──
    const YAML::Node& jn = node["joints"];
    if (!jn || !jn.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + ".joints' 配置段");
    const std::string J = S + ".joints";
    auto& j = out.joints;
    j.smallMinAngle    = requireScalar<double>(jn, "small_min_angle", J);
    j.smallMaxAngle    = requireScalar<double>(jn, "small_max_angle", J);
    j.smallCenterAngle = requireScalar<double>(jn, "small_center_angle", J);
    if (!(j.smallMinAngle < j.smallMaxAngle))
        throw std::runtime_error("RobotConfig: '" + J + "' 的 small_min_angle 必须小于 small_max_angle");
    if (j.smallCenterAngle < j.smallMinAngle || j.smallCenterAngle > j.smallMaxAngle)
        throw std::runtime_error("RobotConfig: '" + J + ".small_center_angle' 必须落在小 yaw 行程内");
    if (j.smallMinAngle < lim.smallYawMin - 1e-12 || j.smallMaxAngle > lim.smallYawMax + 1e-12) {
        throw std::runtime_error("RobotConfig: '" + J + "' 的小 yaw 行程必须落在 "
                                 "'" + L + "' 的 [small_yaw_min, small_yaw_max] 内");
    }

    // ── splitter（大小 yaw 拆分器：软限位比例 + 大 yaw 平滑轨迹规划器）──
    const YAML::Node& sp = node["splitter"];
    if (!sp || !sp.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + ".splitter' 配置段");
    const std::string SP = S + ".splitter";
    auto& s = out.splitter;
    s.smallSoftLimitRatio    = requireScalar<double>(sp, "small_soft_limit_ratio", SP);
    s.plannerMaxVelocity     = requireScalar<double>(sp, "planner_max_velocity", SP);
    s.plannerMaxAcceleration = requireScalar<double>(sp, "planner_max_acceleration", SP);
    s.plannerMaxJerk         = requireScalar<double>(sp, "planner_max_jerk", SP);
    s.plannerSubsteps        = requireScalar<int>(sp, "planner_substeps", SP);
    if (!(s.smallSoftLimitRatio > 0.0 && s.smallSoftLimitRatio <= 1.0))
        throw std::runtime_error("RobotConfig: '" + SP + ".small_soft_limit_ratio' 必须落在 (0, 1]");
    if (!(s.plannerMaxVelocity > 0.0) || !(s.plannerMaxAcceleration > 0.0) ||
        !(s.plannerMaxJerk > 0.0))
        throw std::runtime_error("RobotConfig: '" + SP + "' 的 planner_max_velocity / "
                                 "planner_max_acceleration / planner_max_jerk 必须 > 0");
    if (s.plannerSubsteps < 1)
        throw std::runtime_error("RobotConfig: '" + SP + ".planner_substeps' 必须 >= 1");
}

// 解析 common.big_small_yaw：构型开关 + 三支（single / big_small / roll_gimbal）。
// ⚠ 约定：**只需填写当前 mode 那一支**；其他支可以整段省略，若写了则同样严格校验
//   （缺字段报错），当前构型那一支缺失或字段不全一律抛出异常。
void parseBigSmallYawParams(const YAML::Node& bs, RobotConfig::BigSmallYawParams& out) {
    const std::string S = "common.big_small_yaw";
    if (!bs || !bs.IsMap()) throw std::runtime_error("RobotConfig: 缺少 '" + S + "' 配置段");

    // 构型开关（字符串，仅接受 single / big_small / roll_gimbal）
    const std::string modeStr = requireScalar<std::string>(bs, "mode", S);
    if (modeStr == "single")           out.mode = YawMode::SINGLE;
    else if (modeStr == "big_small")   out.mode = YawMode::BIG_SMALL;
    else if (modeStr == "roll_gimbal") out.mode = YawMode::ROLL_GIMBAL;
    else throw std::runtime_error("RobotConfig: " + S + ".mode 只能是 'single'、'big_small' 或 "
                                  "'roll_gimbal'，实际为 '" + modeStr + "'");

    // 三支：存在即严格校验
    out.singlePresent      = (bool)bs["single"];
    out.bigSmallPresent    = (bool)bs["big_small"];
    out.rollGimbalPresent  = (bool)bs["roll_gimbal"];
    if (out.singlePresent)     parseSingleYawBranch(bs["single"], out.single);
    if (out.bigSmallPresent)   parseBigSmallYawBranch(bs["big_small"], out.bigSmall);
    if (out.rollGimbalPresent) parseRollGimbalBranch(bs["roll_gimbal"], out.rollGimbal);

    // 当前构型那一支必须存在（其他支缺失是允许的）
    if (out.mode == YawMode::SINGLE && !out.singlePresent) {
        throw std::runtime_error("RobotConfig: " + S + ".mode = 'single' 时必须提供 "
                                 "'" + S + ".single' 配置段（本构型的 tf / robot_controller）");
    }
    if (out.mode == YawMode::BIG_SMALL && !out.bigSmallPresent) {
        throw std::runtime_error("RobotConfig: " + S + ".mode = 'big_small' 时必须提供 "
                                 "'" + S + ".big_small' 配置段"
                                 "（本构型的 tf / robot_controller / joints / splitter）");
    }
    if (out.mode == YawMode::ROLL_GIMBAL && !out.rollGimbalPresent) {
        throw std::runtime_error("RobotConfig: " + S + ".mode = 'roll_gimbal' 时必须提供 "
                                 "'" + S + ".roll_gimbal' 配置段"
                                 "（本构型的 tf / robot_controller / joints / splitter）");
    }
}

} // namespace


// ⚠ 给后续修改者：所有参数均无代码默认值，必须由机器配置文件
//   （config/robots/<active_config>.yaml）提供；
//   缺段或缺字段直接抛出异常（不静默采用默认值）。
RobotConfig RobotConfig::load(const std::string& yamlPath) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(yamlPath);
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("RobotConfig: 读取/解析配置文件失败 '" + yamlPath + "': " + e.what());
    }
    if (!root || !root.IsMap()) {
        throw std::runtime_error("RobotConfig: 配置文件 '" + yamlPath + "' 为空或不是映射结构");
    }

    RobotConfig cfg;

    // ══════════════ common（共用参数） ══════════════
    const YAML::Node& cm = root["common"];
    if (!cm || !cm.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'common' 配置段");

    // ── common.big_small_yaw（yaw 构型开关 + **构型相关参数**）──
    // 本段内按构型分为 single / big_small 两支，**只需填写当前 mode 那一支**；
    // 当前构型那一支内的字段全部必填（缺字段抛出异常，绝不静默采用默认值），
    // 变换树偏移（tf）与控制器参数（robot_controller）都在此段内，见文件头约定。
    parseBigSmallYawParams(cm["big_small_yaw"], cfg.common.bigSmallYaw);

    // ── common.input_mode（按输入模式自动选择：camera_mode / video_mode）──
    const YAML::Node& im = cm["input_mode"];
    if (!im || !im.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'common.input_mode' 配置段");
    const YAML::Node& cam = im["camera_mode"];
    if (!cam || !cam.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'common.input_mode.camera_mode' 配置段");
    parseCameraParams(cam, "common.input_mode.camera_mode", cfg.common.inputMode.cameraMode,
                      /*cameraMode=*/true);
    const YAML::Node& vid = im["video_mode"];
    if (!vid || !vid.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'common.input_mode.video_mode' 配置段");
    parseCameraParams(vid, "common.input_mode.video_mode", cfg.common.inputMode.videoMode,
                      /*cameraMode=*/false);

    // ── common.input_mode.camera_mode.extra_info_delay（相机输入模式 extra_info
    //    延迟；相机模式，无默认值）──
    cfg.common.inputMode.cameraMode.extraInfoDelay =
        requireScalar<double>(cam, "extra_info_delay", "common.input_mode.camera_mode");

    // ── common.min_delay_seconds（两个流水线共用）──
    cfg.common.minDelaySeconds = requireScalar<double>(cm, "min_delay_seconds", "common");

    // ── common.infer_process_lazy──
    //   false：启动时启动全部推理进程并后台闲置（launch_all.py 预启动）；
    //   true：仅启动当前流水线所需推理进程，切换时立即关闭不需要的进程（主程序管理）
    cfg.common.inferProcessLazy = requireScalar<bool>(cm, "infer_process_lazy", "common");

    // ── common.infer_force_restart_timeout_sec（推理卡死强制重启时限）──
    // 推理客户端（InferShmClient）每次推理响应超时（2s）返回时，检测距上一次
    // 推理正常返回的间隔，超过该时限则判定推理进程卡死，经 InferProcessManager::
    // forceRestart 强制重启对应推理进程（见 InferShmClient 文件头注释）。
    // 0 = 关闭该功能。
    cfg.common.inferForceRestartTimeoutSec =
        requireScalar<double>(cm, "infer_force_restart_timeout_sec", "common");
    if (cfg.common.inferForceRestartTimeoutSec < 0.0) {
        throw std::runtime_error("RobotConfig: common.infer_force_restart_timeout_sec "
                                 "必须 >= 0（0 = 关闭推理卡死强制重启）");
    }

    // ── common.sentry_controller（哨兵扫描控制器，可选功能）──
    // 总开关 enabled 必填；其余字段**仅当 enabled = true 时必填**（缺字段 / 非法值
    // 直接抛出异常，不静默采用默认值）；enabled = false 时不读取、不校验这些字段，
    // 两个云台输出模式保持原有行为（见 common/SentryController.h）。
    const YAML::Node& sc = cm["sentry_controller"];
    if (!sc || !sc.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'common.sentry_controller' 配置段");
    cfg.common.sentryController.enabled =
        requireScalar<bool>(sc, "enabled", "common.sentry_controller");
    if (cfg.common.sentryController.enabled) {
        cfg.common.sentryController.idleTimeoutSec =
            requireScalar<double>(sc, "idle_timeout_sec", "common.sentry_controller");
        cfg.common.sentryController.yawScanAngularVelocity =
            requireScalar<double>(sc, "yaw_scan_angular_velocity", "common.sentry_controller");
        cfg.common.sentryController.yawScanMaxDeviation =
            requireScalar<double>(sc, "yaw_scan_max_deviation", "common.sentry_controller");
        cfg.common.sentryController.pitchScanMin =
            requireScalar<double>(sc, "pitch_scan_min", "common.sentry_controller");
        cfg.common.sentryController.pitchScanMax =
            requireScalar<double>(sc, "pitch_scan_max", "common.sentry_controller");
        cfg.common.sentryController.pitchScanRiseTimeSec =
            requireScalar<double>(sc, "pitch_scan_rise_time_sec", "common.sentry_controller");
        cfg.common.sentryController.pitchScanFallTimeSec =
            requireScalar<double>(sc, "pitch_scan_fall_time_sec", "common.sentry_controller");
        // 保持段 / 扫描段下发给电控的 auto_aim_enable（两段分别配置）
        cfg.common.sentryController.holdAutoAimEnable =
            requireScalar<bool>(sc, "hold_auto_aim_enable", "common.sentry_controller");
        cfg.common.sentryController.scanAutoAimEnable =
            requireScalar<bool>(sc, "scan_auto_aim_enable", "common.sentry_controller");
        // 取值校验（非法值在此报错，不静默修正）
        if (cfg.common.sentryController.idleTimeoutSec < 0.0) {
            throw std::runtime_error("RobotConfig: common.sentry_controller.idle_timeout_sec "
                                     "必须 >= 0");
        }
        if (cfg.common.sentryController.yawScanAngularVelocity == 0.0) {
            throw std::runtime_error("RobotConfig: common.sentry_controller.yaw_scan_angular_velocity "
                                     "必须 != 0（正值 / 负值 = 两个相反的扫描方向）");
        }
        if (cfg.common.sentryController.yawScanMaxDeviation <= 0.0) {
            throw std::runtime_error("RobotConfig: common.sentry_controller.yaw_scan_max_deviation "
                                     "必须 > 0");
        }
        if (cfg.common.sentryController.pitchScanMax <= cfg.common.sentryController.pitchScanMin) {
            throw std::runtime_error("RobotConfig: common.sentry_controller.pitch_scan_max "
                                     "必须 > pitch_scan_min");
        }
        if (cfg.common.sentryController.pitchScanRiseTimeSec <= 0.0 ||
            cfg.common.sentryController.pitchScanFallTimeSec <= 0.0) {
            throw std::runtime_error("RobotConfig: common.sentry_controller.pitch_scan_rise_time_sec / "
                                     "pitch_scan_fall_time_sec 必须 > 0");
        }
        // roll_gimbal 构型：扫描段的虚拟 pitch 目标必须落在控制器 pitch 行程（目标限位）内，
        // 否则扫描序列会被输出端夹限位、上界处出现平台段。
        if (cfg.common.bigSmallYaw.mode == YawMode::ROLL_GIMBAL) {
            const auto& pitchLimit =
                cfg.common.bigSmallYaw.rollGimbal.robotController.targetLimits;
            if (cfg.common.sentryController.pitchScanMin < pitchLimit.pitchMin ||
                cfg.common.sentryController.pitchScanMax > pitchLimit.pitchMax) {
                throw std::runtime_error(
                    "RobotConfig: roll_gimbal 构型下 common.sentry_controller.pitch_scan_min / "
                    "pitch_scan_max 必须落在 roll_gimbal.robot_controller.target_limits 的 "
                    "pitch 行程内");
            }
        }
    }

    // ── common.backlog_adaptive_delay（队列积压自适应额外延迟，v6 PID 式 PI）──
    // 开启后（见 BacklogAdaptiveDelay）：
    //   - 以 target_backlog 为目标做 PI 直接输出：extra_delay = gain_p*e +
    //     ∫gain_i*e·dt（增益单位分别为 秒/单位积压、秒/单位积压/秒，内部换算
    //     为 µs；e 为积压总数与目标的差，无 EMA 平滑），钳位
    //     [0, max_extra_delay_seconds]（抗饱和，无速率上限）。稳态时积压
    //     收敛到 target_backlog，误差归零。
    //   若要在机器配置文件中新增本功能的参数，需同步修改
    //   RobotConfig::BacklogAdaptiveDelayParams 与本段解析。
    const YAML::Node& bad = cm["backlog_adaptive_delay"];
    if (!bad || !bad.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'common.backlog_adaptive_delay' 配置段");
    cfg.common.backlogAdaptiveDelay.enabled =
        requireScalar<bool>(bad, "enabled", "common.backlog_adaptive_delay");
    cfg.common.backlogAdaptiveDelay.targetBacklog =
        requireScalar<double>(bad, "target_backlog", "common.backlog_adaptive_delay");
    cfg.common.backlogAdaptiveDelay.maxExtraDelaySeconds =
        requireScalar<double>(bad, "max_extra_delay_seconds", "common.backlog_adaptive_delay");
    cfg.common.backlogAdaptiveDelay.gainP =
        requireScalar<double>(bad, "gain_p", "common.backlog_adaptive_delay");
    cfg.common.backlogAdaptiveDelay.gainI =
        requireScalar<double>(bad, "gain_i", "common.backlog_adaptive_delay");
    // 取值校验：非法值同样在此处报错（不静默修正）
    if (cfg.common.backlogAdaptiveDelay.targetBacklog < 1.0 ||
        cfg.common.backlogAdaptiveDelay.maxExtraDelaySeconds < 0.0 ||
        cfg.common.backlogAdaptiveDelay.gainP < 0.0 ||
        cfg.common.backlogAdaptiveDelay.gainI < 0.0) {
        throw std::runtime_error("RobotConfig: common.backlog_adaptive_delay."
                                 "target_backlog 必须 >= 1，"
                                 "max_extra_delay_seconds 必须 >= 0，"
                                 "gain_p / gain_i 必须 >= 0");
    }

    // ── common.recording ──
    //   output_dir        ：录制输出目录（相对项目根目录或以 / 开头为绝对路径）
    //   min_free_space_mb ：剩余空间低于该值（MB）时停止写入（0 = 不检查；
    //                       加载时换算为字节存入 minFreeSpaceBytes）
    const YAML::Node& rec = cm["recording"];
    if (!rec || !rec.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'common.recording' 配置段");
    cfg.common.recording.outputDir =
        requireScalar<std::string>(rec, "output_dir", "common.recording");
    cfg.common.recording.minFreeSpaceBytes = static_cast<int64_t>(
        requireScalar<double>(rec, "min_free_space_mb", "common.recording") * 1024.0 * 1024.0);

    // ── common.gimbal ──
    // 注：弹速不在此段——已移至顶层 mcu_telemetry 段（合法初始值 + 更新开关，
    //     见下方解析与 RobotConfig::McuTelemetryParams）。
    const YAML::Node& gim = cm["gimbal"];
    if (!gim || !gim.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'common.gimbal' 配置段");
    cfg.common.gimbal.bulletDiameter    = requireScalar<double>(gim, "bullet_diameter", "common.gimbal");
    cfg.common.gimbal.bulletMass        = requireScalar<double>(gim, "bullet_mass", "common.gimbal");
    cfg.common.gimbal.integrationStep   = requireScalar<double>(gim, "integration_step", "common.gimbal");
    cfg.common.gimbal.distanceThreshold = requireScalar<double>(gim, "distance_threshold", "common.gimbal");
    cfg.common.gimbal.distanceIterateThreshold = requireScalar<double>(gim, "distance_iterate_threshold", "common.gimbal");
    cfg.common.gimbal.stopZ             = requireScalar<double>(gim, "stop_z", "common.gimbal");
    cfg.common.gimbal.pitchMin          = requireScalar<float>(gim, "pitch_min", "common.gimbal");
    cfg.common.gimbal.pitchMax          = requireScalar<float>(gim, "pitch_max", "common.gimbal");
    cfg.common.gimbal.pitchSearchStep   = requireScalar<float>(gim, "pitch_search_step", "common.gimbal");

    // ── common.predicted_ballistic ──
    const YAML::Node& pb = cm["predicted_ballistic"];
    if (!pb || !pb.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'common.predicted_ballistic' 配置段");
    cfg.common.predictedBallistic.extraPredictTime   = requireScalar<double>(pb, "extra_predict_time", "common.predicted_ballistic");
    cfg.common.predictedBallistic.maxIterations      = requireScalar<int>(pb, "max_iterations", "common.predicted_ballistic");
    cfg.common.predictedBallistic.timeErrorTolerance = requireScalar<double>(pb, "time_error_tolerance", "common.predicted_ballistic");

    // ── common.robot_controller ──
    // 注：原本的 common.tf / common.robot_controller 两段已并入
    //     common.big_small_yaw 的构型分支（single / big_small），此处不再解析。

    // ── common.predict_sequence ──
    const YAML::Node& ic = cm["predict_sequence"];
    if (!ic || !ic.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'common.predict_sequence' 配置段");
    cfg.common.predictSequence.predictionPoints    = requireScalar<int>(ic, "prediction_points", "common.predict_sequence");
    cfg.common.predictSequence.interpolationRefine = requireScalar<int>(ic, "interpolation_refine", "common.predict_sequence");
    cfg.common.predictSequence.exactLeadPoints         = requireScalar<int>(ic, "exact_lead_points", "common.predict_sequence");
    cfg.common.predictSequence.pitchSeqLead        = requireScalar<int>(ic, "pitch_seq_lead", "common.predict_sequence");
    cfg.common.predictSequence.fireSeqLead         = requireScalar<int>(ic, "fire_seq_lead", "common.predict_sequence");
    cfg.common.predictSequence.pitchBias           = requireScalar<double>(ic, "pitch_bias", "common.predict_sequence");
    cfg.common.predictSequence.yawBias             = requireScalar<double>(ic, "yaw_bias", "common.predict_sequence");
    cfg.common.predictSequence.fireAngleLowerLimit = requireScalar<double>(ic, "fire_angle_lower_limit", "common.predict_sequence");
    cfg.common.predictSequence.fireAngleLength     = requireScalar<double>(ic, "fire_angle_length", "common.predict_sequence");
    cfg.common.predictSequence.aimStickRatio       = requireScalar<double>(ic, "aim_stick_ratio", "common.predict_sequence");
    cfg.common.predictSequence.minRotationToleranceAngle = requireScalar<double>(ic, "min_rotation_tolerance_angle", "common.predict_sequence");

    // 交叉校验：预测点数/插值倍数 >= 1；前导精确点数 >= 0；
    // pitch 序列提前数 m 必须小于总返回点数 (M-1)*K+1+n
    if (cfg.common.predictSequence.predictionPoints < 1) {
        throw std::runtime_error("RobotConfig: common.predict_sequence.prediction_points 必须 >= 1");
    }
    if (cfg.common.predictSequence.interpolationRefine < 1) {
        throw std::runtime_error("RobotConfig: common.predict_sequence.interpolation_refine 必须 >= 1");
    }
    if (cfg.common.predictSequence.exactLeadPoints < 0) {
        throw std::runtime_error("RobotConfig: common.predict_sequence.exact_lead_points 必须 >= 0");
    }
    const int total_points = (cfg.common.predictSequence.predictionPoints - 1)
                             * cfg.common.predictSequence.interpolationRefine + 1
                             + cfg.common.predictSequence.exactLeadPoints;
    if (cfg.common.predictSequence.pitchSeqLead < 0 ||
        cfg.common.predictSequence.pitchSeqLead >= total_points) {
        throw std::runtime_error("RobotConfig: common.predict_sequence.pitch_seq_lead 必须小于总返回点数 "
                                 "(prediction_points-1)*interpolation_refine+1+exact_lead_points = " +
                                 std::to_string(total_points));
    }
    if (cfg.common.predictSequence.fireSeqLead < 0) {
        throw std::runtime_error("RobotConfig: common.predict_sequence.fire_seq_lead 必须 >= 0");
    }
    if (cfg.common.bigSmallYaw.mode == YawMode::SINGLE && cfg.common.singleYawRobotController().fixedYaw &&
        (cfg.common.predictSequence.interpolationRefine != 1 ||
         cfg.common.predictSequence.fireSeqLead >= total_points)) {
        throw std::runtime_error("fixed_yaw 要求 interpolation_refine=1 且 fire_seq_lead 小于序列长度");
    }
    if (cfg.common.predictSequence.aimStickRatio < 0.0) {
        throw std::runtime_error("RobotConfig: common.predict_sequence.aim_stick_ratio 必须 >= 0");
    }
    if (cfg.common.predictSequence.minRotationToleranceAngle < 0.0) {
        throw std::runtime_error("RobotConfig: common.predict_sequence.min_rotation_tolerance_angle 必须 >= 0");
    }

    // ══════════════ armor（独占参数） ══════════════
    const YAML::Node& op = root["armor"];
    if (!op || !op.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'armor' 配置段");
    const YAML::Node& oinf = op["inference"];
    if (!oinf || !oinf.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'armor.inference' 配置段");
    // 缺少 selector 段的配置文件按 0526 约定处理。
    cfg.armor.modelName = oinf["model"]
        ? requireScalar<std::string>(oinf, "model", "armor.inference") : "0526";
    if (cfg.armor.modelName != "0526" && cfg.armor.modelName != "0726")
        throw std::runtime_error("RobotConfig: armor.inference.model must be 0526 or 0726");
    const YAML::Node model_cfg = oinf["model"]
        ? oinf["models"][cfg.armor.modelName] : oinf;
    if (!model_cfg || !model_cfg.IsMap())
        throw std::runtime_error("RobotConfig: missing armor.inference.models." + cfg.armor.modelName);
    cfg.armor.modelPath = requireScalar<std::string>(model_cfg, "model_path", "armor.inference selected model");
    cfg.armor.device    = requireScalar<std::string>(oinf, "device", "armor.inference");

    // ── armor.inference.resolution（YOLO 推理输入分辨率）──
    const YAML::Node& ores = model_cfg["resolution"];
    if (!ores || !ores.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'armor.inference.resolution' 配置段");
    cfg.armor.inputWidth  = requireScalar<int>(ores, "width", "armor.inference.resolution");
    cfg.armor.inputHeight = requireScalar<int>(ores, "height", "armor.inference.resolution");
    if (cfg.armor.inputWidth <= 0 || cfg.armor.inputHeight <= 0) {
        throw std::runtime_error("RobotConfig: armor.inference.resolution 宽高必须为正整数");
    }
    cfg.armor.maxBatch = requireScalar<int>(model_cfg, "max_batch", "armor.inference selected model");
    if (cfg.armor.maxBatch < 1) {
        throw std::runtime_error("RobotConfig: armor.inference.max_batch 必须 >= 1");
    }
    if (cfg.armor.modelName == "0726") {
        if (cfg.armor.inputWidth % 32 != 0 || cfg.armor.inputHeight % 32 != 0)
            throw std::runtime_error("RobotConfig: 0726 width/height must be positive multiples of 32");
        // 为共享内存传输的最大 batch 预留空间。
        const auto input_bytes = 1LL * cfg.armor.inputWidth * cfg.armor.inputHeight * 3 * InferShm::MAX_IMAGES;
        if (input_bytes > static_cast<long long>(InferShm::MAX_INPUT_BYTES))
            throw std::runtime_error("RobotConfig: 0726 resolution exceeds shared-memory input capacity (W*H <= 640*640)");
    }
    cfg.armor.shmKey   = requireScalar<int>(oinf, "shm_key", "armor.inference");
    // ── armor.inference.class_handling（类别处理：忽略列表 + 映射列表）──
    parseClassHandling(oinf["class_handling"], "armor.inference.class_handling",
                       cfg.armor.classHandling);
    cfg.armor.observationLostTimeoutSec = requireScalar<double>(op, "observation_lost_timeout", "armor");
    // ── armor.fire_observation_timeout（禁火阈值）──
    // 所选目标距"最近一次真正观测到该类实体"超过该时长即禁止开火（见
    // ArmorParams::fireObservationTimeout）。0 = 关闭该保护（不因观测年龄禁火）。
    cfg.armor.fireObservationTimeout =
        requireScalar<double>(op, "fire_observation_timeout", "armor");
    if (cfg.armor.fireObservationTimeout < 0.0) {
        throw std::runtime_error("RobotConfig: armor.fire_observation_timeout 必须 >= 0 "
                                 "（0 = 关闭按观测年龄禁火）");
    }

    // ── armor.pipeline（缓冲队列长度 + 可批处理阶段批量）──
    const YAML::Node& opipe = op["pipeline"];
    if (!opipe || !opipe.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'armor.pipeline' 配置段");
    parsePipelineParams(opipe, "armor.pipeline", cfg.armor.maxBatch, cfg.armor.pipeline);

    // ── armor.outpost_esekf（OutpostESEKF 滤波参数）──
    const YAML::Node& ek = op["outpost_esekf"];
    if (!ek || !ek.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'armor.outpost_esekf' 配置段");
    cfg.armor.esekf.positionNoise        = requireScalar<double>(ek, "position_noise", "armor.outpost_esekf");
    cfg.armor.esekf.rotationNoise        = requireScalar<double>(ek, "rotation_noise", "armor.outpost_esekf");
    cfg.armor.esekf.measurementNoise     = requireScalar<double>(ek, "measurement_noise", "armor.outpost_esekf");
    cfg.armor.esekf.orientationZRegNoise = requireScalar<double>(ek, "orientation_z_reg_noise", "armor.outpost_esekf");
    cfg.armor.esekf.dzNoise              = requireScalar<double>(ek, "dz_noise", "armor.outpost_esekf");
    cfg.armor.esekf.dzSearchRange        = requireScalar<double>(ek, "dz_search_range", "armor.outpost_esekf");
    cfg.armor.esekf.dzLimit              = requireScalar<double>(ek, "dz_limit", "armor.outpost_esekf");
    cfg.armor.esekf.initPositionNoise    = requireScalar<double>(ek, "init_position_noise", "armor.outpost_esekf");
    cfg.armor.esekf.initOrientationNoise = requireScalar<double>(ek, "init_orientation_noise", "armor.outpost_esekf");
    cfg.armor.esekf.initYawRateNoise     = requireScalar<double>(ek, "init_yaw_rate_noise", "armor.outpost_esekf");
    cfg.armor.esekf.initDz2Noise         = requireScalar<double>(ek, "init_dz2_noise", "armor.outpost_esekf");
    cfg.armor.esekf.initDz3Noise         = requireScalar<double>(ek, "init_dz3_noise", "armor.outpost_esekf");

    // ── armor.super_power_ekf（SuperPower EKF 滤波参数，label 0~5 每类一个 ClassEKF）──
    // 字段与 ClassEKF::Params 一一对应（含原接口 TrackerConfig / PairUpdateConfig /
    // 角速度拟合参数），经 ClassEKF::buildConfig 组装成原接口 YAML 配置节点下发。
    const YAML::Node& spekf = op["super_power_ekf"];
    if (!spekf || !spekf.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'armor.super_power_ekf' 配置段");
    cfg.armor.superPowerEkf.observationLostTimeoutSec =
        requireScalar<double>(spekf, "observation_lost_timeout_sec", "armor.super_power_ekf");
    cfg.armor.superPowerEkf.initialRadiusM =
        requireScalar<double>(spekf, "initial_radius_m", "armor.super_power_ekf");
    cfg.armor.superPowerEkf.jointUpdateEnabled =
        requireScalar<bool>(spekf, "joint_update_enabled", "armor.super_power_ekf");
    cfg.armor.superPowerEkf.minDetectCount =
        requireScalar<int>(spekf, "min_detect_count", "armor.super_power_ekf");
    cfg.armor.superPowerEkf.maxTempLostCount =
        requireScalar<int>(spekf, "max_temp_lost_count", "armor.super_power_ekf");
    cfg.armor.superPowerEkf.maxDtSec =
        requireScalar<double>(spekf, "max_dt_s", "armor.super_power_ekf");
    cfg.armor.superPowerEkf.armorNum =
        requireScalar<int>(spekf, "armor_num", "armor.super_power_ekf");
    const YAML::Node& ekf_fit = spekf["angular_velocity_fit"];
    if (!ekf_fit || !ekf_fit.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'armor.super_power_ekf.angular_velocity_fit' 配置段");
    cfg.armor.superPowerEkf.angularVelocityFitWindowSec =
        requireScalar<double>(ekf_fit, "window_s", "armor.super_power_ekf.angular_velocity_fit");
    cfg.armor.superPowerEkf.angularVelocityFitMinSamples =
        requireScalar<int>(ekf_fit, "min_samples", "armor.super_power_ekf.angular_velocity_fit");
    const YAML::Node& ekf_joint = spekf["joint_update"];
    if (!ekf_joint || !ekf_joint.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'armor.super_power_ekf.joint_update' 配置段");
    cfg.armor.superPowerEkf.jointMaxNis =
        requireScalar<double>(ekf_joint, "max_joint_nis", "armor.super_power_ekf.joint_update");
    cfg.armor.superPowerEkf.jointMaxSecondaryPositionErrorM =
        requireScalar<double>(ekf_joint, "max_secondary_position_error_m", "armor.super_power_ekf.joint_update");
    cfg.armor.superPowerEkf.jointMaxSecondaryAngleErrorRad =
        requireScalar<double>(ekf_joint, "max_secondary_angle_error_rad", "armor.super_power_ekf.joint_update");
    cfg.armor.superPowerEkf.jointMeasurementVarianceScale =
        requireScalar<double>(ekf_joint, "measurement_variance_scale", "armor.super_power_ekf.joint_update");
    cfg.armor.superPowerEkf.jointAngleVarianceScale =
        requireScalar<double>(ekf_joint, "angle_variance_scale", "armor.super_power_ekf.joint_update");
    // 取值校验：非法值同样在此处报错（不静默修正）；下界与原接口
    // SuperPowerPredictor 的内置钳位（window_s ≥ 0.02、min_samples ≥ 2）保持一致。
    if (cfg.armor.superPowerEkf.observationLostTimeoutSec <= 0.0 ||
        cfg.armor.superPowerEkf.initialRadiusM <= 0.0 ||
        cfg.armor.superPowerEkf.minDetectCount < 1 ||
        cfg.armor.superPowerEkf.maxTempLostCount < 0 ||
        cfg.armor.superPowerEkf.maxDtSec <= 0.0 ||
        cfg.armor.superPowerEkf.armorNum < 1 ||
        cfg.armor.superPowerEkf.angularVelocityFitWindowSec < 0.02 ||
        cfg.armor.superPowerEkf.angularVelocityFitMinSamples < 2 ||
        cfg.armor.superPowerEkf.jointMaxNis <= 0.0 ||
        cfg.armor.superPowerEkf.jointMaxSecondaryPositionErrorM <= 0.0 ||
        cfg.armor.superPowerEkf.jointMaxSecondaryAngleErrorRad <= 0.0 ||
        cfg.armor.superPowerEkf.jointMeasurementVarianceScale <= 0.0 ||
        cfg.armor.superPowerEkf.jointAngleVarianceScale <= 0.0) {
        throw std::runtime_error("RobotConfig: armor.super_power_ekf 取值非法："
                                 "observation_lost_timeout_sec / initial_radius_m / max_dt_s 必须 > 0，"
                                 "min_detect_count 必须 >= 1，max_temp_lost_count 必须 >= 0，"
                                 "armor_num 必须 >= 1，angular_velocity_fit.window_s 必须 >= 0.02，"
                                 "angular_velocity_fit.min_samples 必须 >= 2，"
                                 "joint_update 各门控阈值必须 > 0");
    }

    // ── armor.target_selection（目标选取滞回参数）──
    const YAML::Node& sel = op["target_selection"];
    if (!sel || !sel.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'armor.target_selection' 配置段");
    cfg.armor.targetSelection.stage5StickPriorityM =
        requireScalar<double>(sel, "stage5_stick_priority_m", "armor.target_selection");
    cfg.armor.targetSelection.slowAngularVelocityLower =
        requireScalar<double>(sel, "slow_angular_velocity_lower", "armor.target_selection");
    cfg.armor.targetSelection.slowAngularVelocityUpper =
        requireScalar<double>(sel, "slow_angular_velocity_upper", "armor.target_selection");
    cfg.armor.targetSelection.fastAngularVelocityLower =
        requireScalar<double>(sel, "fast_angular_velocity_lower", "armor.target_selection");
    cfg.armor.targetSelection.fastAngularVelocityUpper =
        requireScalar<double>(sel, "fast_angular_velocity_upper", "armor.target_selection");
    cfg.armor.targetSelection.plateSelectionTimeBiasS =
        requireScalar<double>(sel, "plate_selection_time_bias_s", "armor.target_selection");
    if (!std::isfinite(cfg.armor.targetSelection.plateSelectionTimeBiasS)) {
        throw std::runtime_error(
            "RobotConfig: armor.target_selection.plate_selection_time_bias_s 必须为有限数值");
    }
    if (cfg.armor.targetSelection.stage5StickPriorityM < 0.0 ||
        cfg.armor.targetSelection.slowAngularVelocityLower < 0.0 ||
        cfg.armor.targetSelection.slowAngularVelocityUpper <=
            cfg.armor.targetSelection.slowAngularVelocityLower ||
        cfg.armor.targetSelection.fastAngularVelocityLower <=
            cfg.armor.targetSelection.slowAngularVelocityUpper ||
        cfg.armor.targetSelection.fastAngularVelocityUpper <=
            cfg.armor.targetSelection.fastAngularVelocityLower) {
        throw std::runtime_error("RobotConfig: armor.target_selection 取值非法："
                                 "stage5_stick_priority_m / slow_angular_velocity_lower 必须 >= 0，"
                                 "slow_angular_velocity_upper 必须 > slow_angular_velocity_lower，"
                                 "fast_angular_velocity_lower 必须 > slow_angular_velocity_upper，"
                                 "fast_angular_velocity_upper 必须 > fast_angular_velocity_lower");
    }

    // ── armor.roi（自适应 ROI 参数；规划器见 ArmorRoiPlanner）──
    // 全部字段必填：ROI 规划依赖目标距离与目标 ROI 最小短边、全画面监视间隔、
    // 全画面保持时长、分块扫描间隔与重叠、包围矩形放大倍数、边界判定内缩，
    // 缺一项即报错退出。
    const YAML::Node& roi = op["roi"];
    if (!roi || !roi.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'armor.roi' 配置段");
    cfg.armor.roi.enabled = requireScalar<bool>(roi, "enabled", "armor.roi");
    cfg.armor.roi.targetSpanM = requireScalar<double>(roi, "target_span_m", "armor.roi");
    cfg.armor.roi.targetMinRoiShortSidePx =
        requireScalar<int>(roi, "target_min_roi_short_side_px", "armor.roi");
    cfg.armor.roi.monitorInterval = requireScalar<int>(roi, "monitor_interval", "armor.roi");
    cfg.armor.roi.fullFrameHoldSec = requireScalar<double>(roi, "full_frame_hold_s", "armor.roi");
    cfg.armor.roi.scanInterval = requireScalar<int>(roi, "scan_interval", "armor.roi");
    cfg.armor.roi.tileOverlapPx = requireScalar<int>(roi, "tile_overlap_px", "armor.roi");
    cfg.armor.roi.bboxExpandFactor = requireScalar<double>(roi, "bbox_expand_factor", "armor.roi");
    cfg.armor.roi.boundaryMarginPx = requireScalar<int>(roi, "boundary_margin_px", "armor.roi");
    if (cfg.armor.roi.targetSpanM <= 0.0 ||
        cfg.armor.roi.targetMinRoiShortSidePx < 1 ||
        cfg.armor.roi.monitorInterval < 1 ||
        cfg.armor.roi.fullFrameHoldSec < 0.0 ||
        cfg.armor.roi.scanInterval < 1 ||
        cfg.armor.roi.tileOverlapPx < 0 ||
        cfg.armor.roi.tileOverlapPx >= std::min(cfg.armor.inputWidth, cfg.armor.inputHeight) ||
        cfg.armor.roi.bboxExpandFactor < 1.0 ||
        cfg.armor.roi.boundaryMarginPx < 0) {
        throw std::runtime_error("RobotConfig: armor.roi 取值非法："
                                 "target_span_m 必须 > 0，target_min_roi_short_side_px 必须 >= 1，"
                                 "monitor_interval / scan_interval 必须 >= 1，"
                                 "full_frame_hold_s / boundary_margin_px 必须 >= 0，"
                                 "tile_overlap_px 必须在 [0, min(输入宽, 输入高)) 内，"
                                 "bbox_expand_factor 必须 >= 1");
    }

    // ══════════════ power_rune（独占参数） ══════════════
    const YAML::Node& pr = root["power_rune"];
    if (!pr || !pr.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'power_rune' 配置段");
    const YAML::Node& prinf = pr["inference"];
    if (!prinf || !prinf.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'power_rune.inference' 配置段");
    cfg.powerRune.modelPath     = requireScalar<std::string>(prinf, "model_path", "power_rune.inference");
    cfg.powerRune.device        = requireScalar<std::string>(prinf, "device", "power_rune.inference");

    // ── power_rune.inference.resolution（YOLO 推理输入分辨率）──
    const YAML::Node& prres = prinf["resolution"];
    if (!prres || !prres.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'power_rune.inference.resolution' 配置段");
    cfg.powerRune.inputWidth  = requireScalar<int>(prres, "width", "power_rune.inference.resolution");
    cfg.powerRune.inputHeight = requireScalar<int>(prres, "height", "power_rune.inference.resolution");
    if (cfg.powerRune.inputWidth <= 0 || cfg.powerRune.inputHeight <= 0) {
        throw std::runtime_error("RobotConfig: power_rune.inference.resolution 宽高必须为正整数");
    }
    cfg.powerRune.manualNms     = requireScalar<bool>(prinf, "manual_nms", "power_rune.inference");
    cfg.powerRune.confThreshold = requireScalar<float>(prinf, "conf_threshold", "power_rune.inference");
    cfg.powerRune.maxBatch      = requireScalar<int>(prinf, "max_batch", "power_rune.inference");
    cfg.powerRune.shmKey        = requireScalar<int>(prinf, "shm_key", "power_rune.inference");

    // ── power_rune.pipeline（缓冲队列长度 + 可批处理阶段批量）──
    const YAML::Node& prpipe = pr["pipeline"];
    if (!prpipe || !prpipe.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'power_rune.pipeline' 配置段");
    parsePipelineParams(prpipe, "power_rune.pipeline", cfg.powerRune.maxBatch, cfg.powerRune.pipeline);

    // ── power_rune.y_axis_filter（第一级滤波 YAxisFilter 全部参数）──
    const YAML::Node& pryl = pr["y_axis_filter"];
    if (!pryl || !pryl.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'power_rune.y_axis_filter' 配置段");
    {
        RobotConfig::PowerRuneParams::YAxisFilterParams& y = cfg.powerRune.yAxisFilter;
        const std::string S = "power_rune.y_axis_filter";
        y.alphaSlow  = requireScalar<double>(pryl, "alpha_slow", S);
        y.alphaFast  = requireScalar<double>(pryl, "alpha_fast", S);
        y.alphaPos   = requireScalar<double>(pryl, "alpha_pos", S);
        y.alphaOmega = requireScalar<double>(pryl, "alpha_omega", S);
        y.alphaReg   = requireScalar<double>(pryl, "alpha_reg", S);
        y.jumpAngleThresholdRad =
            requireScalar<double>(pryl, "jump_angle_threshold_rad", S);
        y.specialSearchRange = requireScalar<int>(pryl, "special_search_range", S);
        y.specialSearchRangeWithPredictor =
            requireScalar<int>(pryl, "special_search_range_with_predictor", S);
        y.anomalyAbsLimit = requireScalar<double>(pryl, "anomaly_abs_limit", S);
        y.posXyRadiusM    = requireScalar<double>(pryl, "pos_xy_radius_m", S);
        y.posZHalfRangeM  = requireScalar<double>(pryl, "pos_z_half_range_m", S);
        if (y.alphaSlow < 0.0 || y.alphaFast < 0.0 || y.alphaPos < 0.0 ||
            y.alphaOmega < 0.0 || y.alphaReg < 0.0 ||
            y.jumpAngleThresholdRad <= 0.0 || y.anomalyAbsLimit <= 0.0 ||
            y.specialSearchRange < 0 || y.specialSearchRangeWithPredictor < 0 ||
            y.posXyRadiusM < 0.0 || y.posZHalfRangeM < 0.0) {
            throw std::runtime_error("RobotConfig: power_rune.y_axis_filter 取值非法："
                                     "增益/半径必须 >= 0，jump_angle_threshold_rad 与 "
                                     "anomaly_abs_limit 必须 > 0，搜索半范围必须 >= 0");
        }
    }

    // ── power_rune.roll_predictor（第二级拟合预测 RollPredictor 全部参数）──
    const YAML::Node& prrp = pr["roll_predictor"];
    if (!prrp || !prrp.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'power_rune.roll_predictor' 配置段");
    {
        RobotConfig::PowerRuneParams::RollPredictorParams& r = cfg.powerRune.rollPredictor;
        const std::string S = "power_rune.roll_predictor";
        r.looseFit = requireScalar<bool>(prrp, "loose_fit", S);
        r.maxTimeWindowSec = requireScalar<double>(prrp, "max_time_window_s", S);
        r.minDataPoints    = requireScalar<int>(prrp, "min_data_points", S);
        r.queueTimeThresholdSec =
            requireScalar<double>(prrp, "queue_time_threshold_s", S);
        r.correctionWindow = requireScalar<int>(prrp, "correction_window", S);
        r.gridSearchIntervalSec =
            requireScalar<double>(prrp, "grid_search_interval_s", S);
        r.visualizationSamples = requireScalar<int>(prrp, "visualization_samples", S);
        r.ceresMaxIterations = requireScalar<int>(prrp, "ceres_max_iterations", S);
        r.ceresFunctionTolerance =
            requireScalar<double>(prrp, "ceres_function_tolerance", S);
        r.bigLinearCoefficient = requireScalar<double>(prrp, "big_linear_coefficient", S);
        r.bigOmegaStep  = requireScalar<double>(prrp, "big_omega_step", S);
        r.bigOtStep     = requireScalar<double>(prrp, "big_ot_step", S);
        r.smallSlopeFixed = requireScalar<double>(prrp, "small_slope_fixed", S);
        r.unwrapThresholdRad = requireScalar<double>(prrp, "unwrap_threshold_rad", S);

        // BIG 两组参数范围（strict / loose）：各自一个子映射
        auto parseBigRange = [&](const char* key,
                                 RobotConfig::PowerRuneParams::BigRangeParams& out) {
            const YAML::Node& n = prrp[key];
            if (!n || !n.IsMap())
                throw std::runtime_error("RobotConfig: 缺少 'power_rune.roll_predictor." +
                                         std::string(key) + "' 配置段");
            const std::string s = S + "." + key;
            out.aMin     = requireScalar<double>(n, "a_min", s);
            out.aMax     = requireScalar<double>(n, "a_max", s);
            out.omegaMin = requireScalar<double>(n, "omega_min", s);
            out.omegaMax = requireScalar<double>(n, "omega_max", s);
            if (out.aMin > out.aMax || out.omegaMin > out.omegaMax ||
                out.omegaMin <= 0.0) {
                throw std::runtime_error("RobotConfig: power_rune.roll_predictor." +
                                         std::string(key) +
                                         " 取值非法：须满足 a_min <= a_max、"
                                         "0 < omega_min <= omega_max");
            }
        };
        parseBigRange("strict", r.strict);
        parseBigRange("loose", r.loose);

        if (r.maxTimeWindowSec <= 0.0 || r.minDataPoints < 1 ||
            r.queueTimeThresholdSec <= 0.0 || r.correctionWindow < 1 ||
            r.visualizationSamples < 2 ||
            r.ceresMaxIterations < 1 || r.ceresFunctionTolerance <= 0.0 ||
            r.bigLinearCoefficient == 0.0 || r.bigOmegaStep <= 0.0 ||
            r.bigOtStep <= 0.0 || r.smallSlopeFixed == 0.0 ||
            r.unwrapThresholdRad <= 0.0) {
            throw std::runtime_error("RobotConfig: power_rune.roll_predictor 取值非法："
                                     "max_time_window_s/queue_time_threshold_s/"
                                     "big_omega_step/big_ot_step/unwrap_threshold_rad/"
                                     "ceres_function_tolerance 必须 > 0，"
                                     "min_data_points/correction_window/ceres_max_iterations "
                                     "必须 >= 1，visualization_samples 必须 >= 2，"
                                     "big_linear_coefficient/small_slope_fixed 必须非 0");
        }
    }

    // ── power_rune.cascade（两级滤波/预测与位姿输入的级联阈值）──
    const YAML::Node& prcs = pr["cascade"];
    if (!prcs || !prcs.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'power_rune.cascade' 配置段");
    cfg.powerRune.cascade.continuityThresholdSec =
        requireScalar<double>(prcs, "continuity_threshold_s", "power_rune.cascade");
    cfg.powerRune.cascade.rollRmseGate =
        requireScalar<double>(prcs, "roll_rmse_gate", "power_rune.cascade");
    cfg.powerRune.cascade.resetTimeoutSec =
        requireScalar<double>(prcs, "reset_timeout_s", "power_rune.cascade");
    if (cfg.powerRune.cascade.continuityThresholdSec < 0.0 ||
        cfg.powerRune.cascade.rollRmseGate < 0.0 ||
        cfg.powerRune.cascade.resetTimeoutSec < 0.0) {
        throw std::runtime_error("RobotConfig: power_rune.cascade 取值非法："
                                 "continuity_threshold_s / roll_rmse_gate / "
                                 "reset_timeout_s 必须 >= 0");
    }

    // ── power_rune.target_selection（PredictedPointSelector 状态机阈值）──
    const YAML::Node& prts = pr["target_selection"];
    if (!prts || !prts.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'power_rune.target_selection' 配置段");
    cfg.powerRune.targetSelection.establishDurationSec =
        requireScalar<double>(prts, "establish_duration_s", "power_rune.target_selection");
    cfg.powerRune.targetSelection.lostTimeoutSec =
        requireScalar<double>(prts, "lost_timeout_s", "power_rune.target_selection");
    if (cfg.powerRune.targetSelection.establishDurationSec < 0.0 ||
        cfg.powerRune.targetSelection.lostTimeoutSec < 0.0) {
        throw std::runtime_error("RobotConfig: power_rune.target_selection 取值非法："
                                 "establish_duration_s / lost_timeout_s 必须 >= 0");
    }

    // ══════════════ mcu_telemetry（电控遥测：合法初始值 + 更新开关） ══════════════
    // 顶层独立大项（见 RobotConfig::McuTelemetryParams）。main 的遥测线程把控制器
    // 实时弹速 / 颜色写入 common/McuTelemetry.h 的 McuTelemetry；本段给出这两个值的
    // 合法初值，以及是否允许用控制器实时值覆盖（update = false ⇒ 始终保持初值）。
    const YAML::Node& mt = root["mcu_telemetry"];
    if (!mt || !mt.IsMap()) throw std::runtime_error("RobotConfig: 缺少 'mcu_telemetry' 配置段");

    const YAML::Node& mtbv = mt["bullet_velocity"];
    if (!mtbv || !mtbv.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'mcu_telemetry.bullet_velocity' 配置段");
    cfg.mcuTelemetry.bulletVelocity.initial =
        requireScalar<double>(mtbv, "initial", "mcu_telemetry.bullet_velocity");
    cfg.mcuTelemetry.bulletVelocity.update =
        requireScalar<bool>(mtbv, "update", "mcu_telemetry.bullet_velocity");
    cfg.mcuTelemetry.bulletVelocity.min =
        requireScalar<double>(mtbv, "min", "mcu_telemetry.bullet_velocity");
    cfg.mcuTelemetry.bulletVelocity.max =
        requireScalar<double>(mtbv, "max", "mcu_telemetry.bullet_velocity");
    cfg.mcuTelemetry.bulletVelocity.lowPassCoefficient =
        requireScalar<double>(mtbv, "low_pass_coefficient", "mcu_telemetry.bullet_velocity");
    // 取值范围校验：min < max；initial 落在 [min, max] 内（保证初值本身合法）；
    // 低通系数 α ∈ (0, 1]（α = 1 = 不滤波；α <= 0 会使弹速永不更新，应由 update=false 表达）
    if (!(cfg.mcuTelemetry.bulletVelocity.min < cfg.mcuTelemetry.bulletVelocity.max)) {
        throw std::runtime_error("RobotConfig: mcu_telemetry.bullet_velocity.min 必须 < max");
    }
    if (cfg.mcuTelemetry.bulletVelocity.initial < cfg.mcuTelemetry.bulletVelocity.min ||
        cfg.mcuTelemetry.bulletVelocity.initial > cfg.mcuTelemetry.bulletVelocity.max) {
        throw std::runtime_error("RobotConfig: mcu_telemetry.bullet_velocity.initial 必须在 "
                                 "[min, max] 范围内");
    }
    if (!(cfg.mcuTelemetry.bulletVelocity.lowPassCoefficient > 0.0) ||
        cfg.mcuTelemetry.bulletVelocity.lowPassCoefficient > 1.0) {
        throw std::runtime_error("RobotConfig: mcu_telemetry.bullet_velocity."
                                 "low_pass_coefficient 必须在 (0, 1] 内");
    }

    const YAML::Node& mtc = mt["color"];
    if (!mtc || !mtc.IsMap())
        throw std::runtime_error("RobotConfig: 缺少 'mcu_telemetry.color' 配置段");
    cfg.mcuTelemetry.color.initial =
        requireScalar<int>(mtc, "initial", "mcu_telemetry.color");
    cfg.mcuTelemetry.color.update =
        requireScalar<bool>(mtc, "update", "mcu_telemetry.color");
    if (cfg.mcuTelemetry.color.initial < 0 || cfg.mcuTelemetry.color.initial > 255) {
        throw std::runtime_error("RobotConfig: mcu_telemetry.color.initial 必须在 0~255");
    }

    return cfg;
}

// ── 机器配置路径解析（config 读取规则 v2）──
//   1) 读取机器配置选择器 config/selector.yaml 的 active_config 条目；
//   2) 返回 config/robots/<active_config>.yaml 的绝对路径。
// 选择器缺失 / 条目缺失或非法时抛出 std::runtime_error。
std::string resolveMachineConfigPath() {
    const std::string selectorPath = PathResolver::resolvePath("config/selector.yaml");
    YAML::Node selector;
    try {
        selector = YAML::LoadFile(selectorPath);
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("RobotConfig: 无法解析机器配置选择器 '" + selectorPath +
                                 "': " + e.what());
    }
    const YAML::Node& nameNode = selector["active_config"];
    if (!nameNode || !nameNode.IsDefined()) {
        throw std::runtime_error("RobotConfig: 机器配置选择器 '" + selectorPath +
                                 "' 缺少 'active_config' 条目（应填写 config/robots/ 下"
                                 "的配置文件名，不含 .yaml 后缀）");
    }
    std::string name;
    try {
        name = nameNode.as<std::string>();
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("RobotConfig: 机器配置选择器 'active_config' 类型错误: " +
                                 std::string(e.what()));
    }
    // 仅允许纯文件名（不含路径分隔符 / ..），避免越出 config/robots/ 目录
    if (name.empty() || name.find('/') != std::string::npos ||
        name.find('\\') != std::string::npos || name.find("..") != std::string::npos) {
        throw std::runtime_error("RobotConfig: 机器配置选择器 'active_config' 非法: '" + name + "'");
    }
    return PathResolver::resolvePath("config/robots/" + name + ".yaml");
}

RobotConfig& RobotConfig::instance() {
    // 懒加载：首次调用时经机器配置选择器 config/selector.yaml 定位当前机器配置文件
    // （config/robots/<active_config>.yaml），规则见 resolveMachineConfigPath()。
    static RobotConfig cfg = load(resolveMachineConfigPath());
    return cfg;
}
