// main.cpp — 统一自瞄流水线主程序（Armor / PowerRune 双流水线 + 输入/输出模式）
//
// 用法：
//   unified_auto_aim [--pipeline armor|power_rune]
//                    [--input camera|video|interactive]
//                    [--output none|visualize|gimbal]
//                    [-v <video>] [-e <extra_info.txt>] [--record] [--skip-unaccepted] [-i] [-h]
//
// 设计要点：
//  - 两个流水线本体在启动时全部构造、且始终保持构造（阶段线程/调度器常驻）；推理器
//    （模型编译产物，占用 GPU 显存）提取到两个独立进程（armor_infer_process /
//    power_rune_infer_process），各进程只编译一个模型——2026.3 GPU 插件实测跨进程
//    驻留零影响，而进程内两套模型共存会互相拖慢（详见 InferShm.h 背景说明）；
//  - 流水线推理阶段经共享内存 + 具名信号量与推理进程通信（InferShmClient），预处理/
//    后处理仍在主进程；推理进程未启动时推理阶段阻塞等待（协议要求先启动推理进程）；
//  - 推理进程启动策略由 config common.infer_process_lazy 决定：
//      false（默认）：由 launch_all.py 启动全部推理进程并常驻，无任务时后台闲置；
//      true：由本进程按需启动/停止（InferProcessManager）——仅启动当前流水线所需
//            推理进程，切换流水线时立即关闭不再需要的进程（释放 GPU 显存）；
//  - 任意时刻只有一个是"激活"状态（接收帧），运行时可通过 API（switchPipeline）
//    或热键 '1'/'2' 切换；切换只交换指针（推理进程按上述策略常驻或按需切换）；
//  - 输入模式（相机/视频/交互）与输出模式（无/可视化/云台控制）在启动时
//    指定，运行时也可通过 API（switchPipeline / toggleOutput）或热键 '1'/'2'、'v'/'g' 切换；
//  - 控制器仅在需要时构造（相机输入或云台输出），具体是哪一个由 config
//    common.big_small_yaw.mode 决定（初始化时定型、运行中不可切换）：
//      single      → tcs::RobotController（旧单 yaw）
//      big_small   → bsy::RobotControllerAdapter（tcbs::RobotController + 大小 yaw 拆分器，
//                    适配器见 include/common/BigSmallYaw/）
//      roll_gimbal → rgr::RobotControllerAdapter（tcrg::control::RobotController + 大小 yaw
//                    拆分器，适配器见 include/common/RollGimbal/）
//    各构型的输入信息、变换树、瞄准解算与云台输出模式各不相同，互不混用
//    （信息包按构型分两包，未使用的一包整体为 NaN，取错即报错；两个双 yaw 构型共用
//    big_small 包）；
//  - 电控遥测：main 维护一个 McuTelemetry（弹速 / 颜色），由专门的遥测线程周期从
//    控制器读取并写入；**弹道解算**从这里取最新值（不要求与帧严格时序对齐），不再从
//    状态包读弹速；**可视化覆盖层仍直接读控制器状态**显示原始值（诊断用）。
//    其初始值、限位/低通与是否用控制器实时值覆盖由机器配置文件顶层段
//    mcu_telemetry 配置（见 common/McuTelemetry.h）。
#include "common/Output/VisualizationControls.h"
#include "common/Input/IInputMode.h"
#include "common/Input/CameraInputMode.h"
#include "common/Input/VideoInputMode.h"
#include "common/Input/InteractiveInputMode.h"
#include "common/BacklogAdaptiveDelay.h"
#include "common/IPipeline.h"
#include "Armor/ArmorPipeline.h"
#include "PowerRune/PowerRunePipeline.h"
#include "common/Output/IOutputMode.h"
#include "common/Output/OutputContext.h"
#include "common/Output/VisualizeOutput.h"
#include "common/Output/GimbalOutput.h"
#include "common/BigSmallYaw/GimbalOutputForBigSmallYaw.h"
#include "common/BigSmallYaw/RobotStateForBigSmallYaw.h"
#include "common/RollGimbal/GimbalOutputForRollGimbal.h"
#include "common/RollGimbal/RobotStateForRollGimbal.h"
#include "common/TransformTree/RobotTfTree.h"
#include "common/Ballistic/SequencePredictor.h"
#include "common/SelfMotionState.h"
#include "common/LatestSlot.h"
#include "common/McuTelemetry.h"
#include "common/RobotConfig.h"
#include "common/FrameRateCounter.h"
#include "common/Record/FrameRecorder.h"
#include "common/Infer/InferProcessManager.h"
#include "common/Debug/WatchdogFeed.h"
#include "common/Debug/Log.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <sstream>
#include <functional>
#include <memory>
#include <thread>
#include <atomic>
#include <csignal>

// ── backward-cpp 崩溃堆栈回溯 ──
#include "backward.hpp"
namespace {
backward::SignalHandling sh;  // 自动捕获 SIGSEGV/SIGABRT 等信号并打印堆栈
}

// ==================== 命令行选项 ====================

enum class InputKind { CAMERA, VIDEO, INTERACTIVE };

/// 输出模式组合（visualize 与 gimbal 独立开关，可同时启用）
struct OutputConfig {
    bool visualize = false;
    bool gimbal = false;
};

struct Options {
    PipelineMode pipeline = PipelineMode::ARMOR;
    InputKind    input    = InputKind::INTERACTIVE;
    OutputConfig output;    // 默认 visualize
    std::string  video_path;
    std::string  extra_info_path;
    bool         record = false;            // 开启录制（帧 + 时间戳 + extra_info）
    bool         skip_unaccepted = false;   // 回放时跳过未成功加入流水线的帧（v2 extra info）

    Options() { output.visualize = true; }
};

static void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --pipeline armor|power_rune  流水线模式 (默认 armor)\n"
              << "  --input camera|video|interactive  输入模式 (默认 interactive)\n"
              << "  --output <mode>[+<mode>...]     输出模式组合 (默认 visualize)\n"
              << "            none | visualize | gimbal | visualize+gimbal\n"
              << "  -v, --video <file>              视频路径 (input=video 时必需)\n"
              << "  -e, --extra-info <file>         视频额外信息 txt (相机位姿 / 完整 ExtraInputInfo)\n"
              << "  -i, --interactive               交互式图片输入 (等价 --input interactive)\n"
              << "  -r, --record                    开启录制：每帧保存为 MKV 视频 + 时间戳 + 完整\n"
              << "                                   extra_info txt（输出目录与剩余空间阈值见\n"
              << "                                   机器配置文件（config/robots/*.yaml）的 common.recording）\n"
              << "      --skip-unaccepted           回放视频时跳过录制中未成功加入流水线的帧\n"
              << "                                   （需 -e 指定 v2 格式的 extra info 文件）\n"
              << "  -h, --help                      显示帮助\n"
              << "无参数运行默认显示本帮助。\n"
              << "窗口行为:\n"
              << "  - 启动时未指定 visualize：不显示窗口、不绘制任何可视化，纯后台运行\n"
              << "  - 启动时指定 visualize：可视化开启时绘制检测/位姿/滤波 + 统一覆盖层\n"
              << "    (串口信息 / 帧数统计 / 热键提醒，两流水线一致)；按 'v' 关闭可视化后\n"
              << "    窗口仅显示原始画面，热键仍可用，'v' 可随时恢复\n"
              << "  - Armor 模式且可视化开启时额外打开 'Armor XY Plane' 顶视图窗口\n"
              << "    (车体中心 / 四块装甲板 t+0 预测 / 瞄准目标 / 自身底盘 + 连线)，\n"
              << "    切换出 Armor 模式或关闭可视化时自动关闭\n"
              << "热键 (窗口内):\n"
              << "  '1'/'2' 切换流水线  'v' 开关可视化  'g' 开关云台输出  'n' 关闭全部输出  'q'/ESC 退出\n";
}

static PipelineMode parsePipeline(const std::string& s) {
    if (s == "armor") return PipelineMode::ARMOR;
    if (s == "power_rune") return PipelineMode::POWER_RUNE;
    throw std::runtime_error("未知流水线模式: " + s + " (可选 armor / power_rune)");
}

static InputKind parseInput(const std::string& s) {
    if (s == "camera") return InputKind::CAMERA;
    if (s == "video") return InputKind::VIDEO;
    if (s == "interactive") return InputKind::INTERACTIVE;
    throw std::runtime_error("未知输入模式: " + s + " (可选 camera / video / interactive)");
}

/// 解析输出模式组合："none" 全关；支持 "+" 或 "," 分隔多个模式
static OutputConfig parseOutput(const std::string& s) {
    OutputConfig cfg;
    auto flush = [&](const std::string& tok) {
        if (tok.empty()) return;
        if (tok == "visualize") cfg.visualize = true;
        else if (tok == "gimbal") cfg.gimbal = true;
        else if (tok == "none") { cfg.visualize = false; cfg.gimbal = false; }
        else throw std::runtime_error("未知输出模式: " + tok +
                                      " (可选 none / visualize / gimbal / visualize+gimbal)");
    };
    std::string cur;
    for (char c : s) {
        if (c == '+' || c == ',') { flush(cur); cur.clear(); }
        else cur += c;
    }
    flush(cur);
    return cfg;
}

static Options parseArgs(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("参数 " + arg + " 缺少值");
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            exit(0);
        } else if (arg == "--pipeline") {
            opt.pipeline = parsePipeline(next());
        } else if (arg == "--input") {
            opt.input = parseInput(next());
        } else if (arg == "--output") {
            opt.output = parseOutput(next());
        } else if (arg == "-v" || arg == "--video") {
            opt.video_path = next();
        } else if (arg == "-e" || arg == "--extra-info") {
            opt.extra_info_path = next();
        } else if (arg == "-r" || arg == "--record") {
            opt.record = true;
        } else if (arg == "--skip-unaccepted") {
            opt.skip_unaccepted = true;
        } else if (arg == "-i" || arg == "--interactive") {
            opt.input = InputKind::INTERACTIVE;
        } else {
            throw std::runtime_error("未知参数: " + arg);
        }
    }
    if (opt.input == InputKind::VIDEO && opt.video_path.empty()) {
        throw std::runtime_error("input=video 时必须指定 -v <视频路径>");
    }
    return opt;
}

// ==================== 可视化统一覆盖层 ====================
// 可视化开启时，无论 Armor 还是 PowerRune 流水线，都在画面上叠加：
//   1. 热键提醒  — 顶部 (10,20)，0.6 号粗 2 绿
//   2. 队列积压  — 原 main info 位置 (10,60)，Q[in i0 i1 i2 i3 out] 格式
//   3. 帧数统计  — 原 drawFps 样式：右上角
//      "Pipeline: xx  Ballistic: xx  Gimbal: xx  Visual: xx  MPC: xx" 0.7 粗 2 黄
//      （无统计/不可用时对应项显示 N/A）+ "TS: .." 0.45 粗 1 黄
//      Pipeline=流水线输出提取帧率；Ballistic=弹道解算循环线程帧率；
//      Gimbal=云台输出循环线程帧率（未开启时 N/A）；
//      Visual=可视化绘制循环线程帧率（未开启时 N/A）；
//      MPC=McuMpcController 后台循环帧率（无 tcs::RobotController 时 N/A）
//   4. 串口输入信息 — 原 drawCommInfo 样式：(8,80) 起 0.45 粗 1 绿，按来源分块显示
//      （--- MCU --- / --- IMU --- / --- FUSED --- / --- STRICT --- / --- MPC ---），
//      MCU 块含温度行（按温度区间变色）。
//      ★ 大/小双 yaw 构型（BIG_SMALL）在**同一位置、同一分块顺序**显示完整输入信息
//      （--- MCU --- / --- IMU --- / --- STRICT --- / --- MPC (big/small) ---；
//        v2 子模组已取消 YawStateEstimator，故没有 EST 块），
//      只是字段按双级 yaw 语义展开（θ_big/θ_small、ψ_big/ψ_small、电机侧/云台侧、
//      旋转平面重力分量等），见 drawOverlay 的 bsy_state 分支；
//      末尾另加两栏：--- SENT to tcbs [rad] ---（本帧**实际下发**给子模组的 set() 实参，
//      序列取首元素 + 长度）与 --- TF world euler [rad] ---（当前变换树**所有节点**在
//      世界系下的欧拉角，ZXY；节点按链序，另一构型不存在的节点自动跳过）。
//      ★ 角度一律用 **rad**（与下发量/子模组接口一致），不做 deg 换算。

// 帧率显示：无统计（fps <= 0，尚无帧或不可用）时显示 N/A
static std::string fpsText(double fps) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1);
    if (fps > 0.0) {
        oss << fps;
    } else {
        oss << "N/A";
    }
    return oss.str();
}

// 子模组状态枚举的可读文本（roll_gimbal 覆盖层使用）
static const char* mpcStateText(tcrg::control::MpcState s) {
    using tcrg::control::MpcState;
    switch (s) {
        case MpcState::Idle: return "Idle";
        case MpcState::Starting: return "Starting";
        case MpcState::Active: return "Active";
        case MpcState::Releasing: return "Releasing";
        case MpcState::ReadOnly: return "ReadOnly";
        case MpcState::Stopped: return "Stopped";
        case MpcState::Failed: return "Failed";
    }
    return "Unknown";
}
static const char* handoverText(tcrg::control::Handover h) {
    using tcrg::control::Handover;
    switch (h) {
        case Handover::NotAcquired: return "NotAcquired";
        case Handover::InControl: return "InControl";
        case Handover::Confirmed: return "Confirmed";
        case Handover::Unconfirmed: return "Unconfirmed";
    }
    return "Unknown";
}

static void drawOverlay(cv::Mat& img,
                        const std::string& pipeline_name,
                        const std::string& output_names,
                        double pipeline_fps,
                        double ballistic_fps,
                        double gimbal_fps,
                        double visualize_fps,
                        tcs::RobotController* rc,
                        const bsy::RobotState* bsy_state,   // 新构型（大小 yaw）状态；其他构型为 nullptr
                        const rgr::RobotState* rgr_state,   // roll_gimbal 构型状态；其他构型为 nullptr
                        const RobotTfTree* tf_tree,         // 当帧变换树（节点世界欧拉角栏）；无则 nullptr
                        const OutputContext::BigSmallSent* bsy_sent,   // 本帧下发给子模组的内容；无则 nullptr
                        const OutputContext::RollGimbalSent* rgr_sent, // roll_gimbal 本帧下发内容；无则 nullptr
                        const std::chrono::steady_clock::time_point& frame_ts,
                        const PipelineResult::QueueSizes& queue_sizes,
                        double extra_delay_s, const CommonVisualizationOptions& options) {
    if (!options.status && !options.performance) return;
    // 提前获取 tcs::RobotController 状态：帧率行需显示 MPC 后台循环帧率（无统计时为 N/A），
    // 第 4 块串口信息区同样使用该状态（此处统一获取一次，避免重复加锁）
    const tcs::RobotController::State st =
        (rc != nullptr) ? rc->getState() : tcs::RobotController::State{};
    // MPC 后台/解算帧率：roll_gimbal 取子模组快照 frequency_hz；大小 yaw 取适配器 MPC 分组
    const double mpc_loop_fps = rgr_state ? rgr_state->raw.mpc.frequency_hz
                              : bsy_state ? bsy_state->mpc.loop_fps
                                          : st.mpc.loop_fps;

    // 1. 热键提醒（顶部）
    if (options.status) cv::putText(img, "Keys: 1/2 pipeline | v visualize | g gimbal | n none | q quit",
                cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

    // 2. 当前流水线各缓存积压长度（与原来 main info 的 Q[...] 格式一致）；
    //    行尾追加队列积压自适应额外延迟 extra_delay_s（BacklogAdaptiveDelay，
    //    功能关闭时为 0，单位秒）
    std::ostringstream oss;
    int baseline = 0;
    cv::Size sz;
    if (options.performance) {
        char qbuf[192];
        std::snprintf(qbuf, sizeof(qbuf), "Q[in:%d i0:%d i1:%d i2:%d i3:%d out:%d] extra:%6.3fs",
                      queue_sizes.input, queue_sizes.inter0, queue_sizes.inter1,
                      queue_sizes.inter2, queue_sizes.inter3, queue_sizes.output,
                      extra_delay_s);
        cv::putText(img, qbuf, cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 0), 2);

        // 3. 帧数统计（原 drawFps 样式，右上角）
        // Pipeline=流水线输出提取帧率（原 FPS 统计，已重命名）；
        // Ballistic=弹道解算循环线程帧率；Gimbal=云台输出循环线程帧率；
        // Visual=可视化绘制循环线程帧率；MPC=McuMpcController 后台循环帧率。
        // 各帧率无统计/不可用时显示 N/A。
        oss << "Pipeline: " << fpsText(pipeline_fps)
            << "  Ballistic: " << fpsText(ballistic_fps)
            << "  Gimbal: " << fpsText(gimbal_fps)
            << "  Visual: " << fpsText(visualize_fps)
            << "  MPC: " << fpsText(mpc_loop_fps);
        sz = cv::getTextSize(oss.str(), cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
        cv::putText(img, oss.str(), cv::Point(img.cols - sz.width - 10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);
    }
    if (!options.status) return;
    using namespace std::chrono;
    // 时间戳 + 流水线名 + 输出模式（TS 行附加信息）
    auto epoch = duration_cast<duration<double>>(frame_ts.time_since_epoch()).count();
    oss.str("");
    oss << std::fixed << std::setprecision(3) << "TS: " << epoch
        << "  |  " << pipeline_name << "  |  out: " << output_names;
    sz = cv::getTextSize(oss.str(), cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, &baseline);
    cv::putText(img, oss.str(), cv::Point(img.cols - sz.width - 10, 52),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1);

    // 4. 串口输入信息（原 drawCommInfo 样式）
    int y = 80;
    const int lineH = 18;
    auto put = [&](const std::string& t, cv::Scalar color = cv::Scalar(0, 255, 0)) {
        cv::putText(img, t, cv::Point(8, y), cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1);
        y += lineH;
    };
    if (bsy_state != nullptr) {
        // ── 新构型（大/小双 yaw）：与单 yaw 相同的分块顺序
        //    （--- MCU --- / --- IMU --- / --- STRICT --- / --- MPC ---），
        //    字段按双级 yaw 语义展开（θ_big/θ_small、ψ_big/ψ_small、电机侧/云台侧、
        //    旋转平面重力分量等），保证两种构型下左侧输入信息块一一对应。
        //    注：v2 子模组不包含 YawStateEstimator，因此没有 --- EST --- 块。 ──
        const bsy::RobotState& bs = *bsy_state;
        // 控制器未构造 / 尚未收到数据时给出与单 yaw 构型 "Serial: N/A" 对应的提示
        // （ready = MCU 与 IMU 都收到过有效样本，与子模组 control_demo 的就绪判据一致）
        if (!bs.valid && !bs.ready) {
            put("BigSmall: N/A (controller not constructed / no data)");
        }

        // ── MCU ──
        put("--- MCU ---");
        if (bs.mcu.valid) {
            oss.str(""); oss << std::fixed << std::setprecision(3);
            oss << "bullet: " << bs.mcu.bullet_velocity
                << "  pitch: " << bs.mcu.pitch_angle
                << "  yaw_big: " << bs.mcu.yaw_big_angle
                << "  yaw_small: " << bs.mcu.yaw_small_angle;
            put(oss.str());
            oss.str(""); oss << "yaw_big_w: " << bs.mcu.yaw_big_omega
                             << "  yaw_small_w: " << bs.mcu.yaw_small_omega;
            put(oss.str());
            oss.str(""); oss << "chassis_imu_yaw: " << bs.mcu.chassis_imu_yaw
                             << "  chassis_imu_w: " << bs.mcu.chassis_imu_omega;
            put(oss.str());
            oss.str(""); oss << "mark: " << (int)bs.mcu.mark
                             << "  color: " << (int)bs.mcu.color
                             << "  aim: " << (int)bs.mcu.auto_aim_switch
                             << "  mcu2_seq: " << (int)bs.mcu.mcu2_seq;
            put(oss.str());
            // 温度行（两级各一个；按较高者变色：>=70 红 / >=50 黄 / 其余绿）
            const int tbig = (int)bs.mcu.yaw_big_temperature;
            const int tsmall = (int)bs.mcu.yaw_small_temperature;
            const int tmax = (tbig > tsmall) ? tbig : tsmall;
            cv::Scalar temp_color(0, 255, 0);
            if (tmax >= 70)      temp_color = cv::Scalar(0, 0, 255);
            else if (tmax >= 50) temp_color = cv::Scalar(0, 255, 255);
            oss.str(""); oss << "temp big/small: " << tbig << " / " << tsmall;
            put(oss.str(), temp_color);
        } else {
            put("(no data)");
        }

        // ── IMU ──
        put("--- IMU ---");
        if (bs.imu.valid) {
            oss.str(""); oss << std::fixed << std::setprecision(4);
            oss << "gyro: " << bs.imu.gx << " " << bs.imu.gy << " " << bs.imu.gz;
            put(oss.str());
            oss.str(""); oss << "acc: " << bs.imu.ax << " " << bs.imu.ay << " " << bs.imu.az;
            put(oss.str());
            oss.str(""); oss << "euler: " << bs.imu.euler_yaw << " "
                             << bs.imu.euler_pitch << " " << bs.imu.euler_roll;
            put(oss.str());
            oss.str(""); oss << "dt: " << bs.imu.dt_one_tenth_ms
                             << "  loc: " << bs.imu_location
                             << " (0=big_yaw 1=head)";
            put(oss.str());
        } else {
            put("(no data)");
        }

        // ── STRICT（严格反解包；始终解算、无 valid 标志）──
        put("--- STRICT ---");
        {
            oss.str(""); oss << std::fixed << std::setprecision(4);
            // IMU 欧拉角取自 IMU 原始包（v2 的 StrictPose 不再携带）
            oss << "imu_euler: " << bs.imu_euler_yaw << " "
                << bs.imu_euler_pitch << " " << bs.imu_euler_roll;
            put(oss.str());
            oss.str(""); oss << "yaw joint: big " << bs.strict.yaw_big_angle
                             << "  small " << bs.strict.yaw_small_angle
                             << "  pitch " << bs.strict.pitch_angle;
            put(oss.str());
            oss.str(""); oss << "chassis: " << bs.strict.chassis_euler_yaw << " "
                             << bs.strict.chassis_euler_pitch << " "
                             << bs.strict.chassis_euler_roll;
            put(oss.str());
            oss.str(""); oss << "psi: big " << bs.strict.big_azimuth
                             << "  chassis " << bs.strict.chassis_azimuth
                             << "  small " << bs.strict.small_azimuth;
            put(oss.str());
            oss.str(""); oss << "omega: big " << bs.strict.big_motor_omega
                             << "  small " << bs.strict.small_motor_omega
                             << "  chassis " << bs.strict.chassis_omega;
            put(oss.str());
            oss.str(""); oss << "gravity plane: gx " << bs.strict.gx
                             << "  gy " << bs.strict.gy;
            put(oss.str());
        }

        // ── MPC（big/small）──
        put("--- MPC (big/small) ---");
        {
            oss.str(""); oss << std::fixed << std::setprecision(4);
            oss << "tau mpc: " << bs.mpc.yaw_big_torque << " / " << bs.mpc.yaw_small_torque
                << "  integral: " << bs.mpc.integral_b << " / " << bs.mpc.integral_s;
            put(oss.str());
            oss.str(""); oss << "target joint: " << bs.mpc.yaw_big_target_angle << " / "
                             << bs.mpc.yaw_small_target_angle
                             << "  vel: " << bs.mpc.yaw_big_target_velocity << " / "
                             << bs.mpc.yaw_small_target_velocity;
            put(oss.str());
            oss.str(""); oss << "ref now(delayed): " << bs.mpc.delayed_target_b << " / "
                             << bs.mpc.delayed_target_s
                             << "  set: " << bs.mpc.set_target_b << " / "
                             << bs.mpc.set_target_s;
            put(oss.str());
            oss.str(""); oss << "ref front: "
                             << (bs.mpc.ref_psi_b_seq.empty() ? 0.0
                                                              : bs.mpc.ref_psi_b_seq.front())
                             << " / "
                             << (bs.mpc.ref_psi_s_seq.empty() ? 0.0
                                                              : bs.mpc.ref_psi_s_seq.front())
                             << "  pred front: "
                             << (bs.mpc.pred_psi_b_seq.empty() ? 0.0
                                                               : bs.mpc.pred_psi_b_seq.front())
                             << " / "
                             << (bs.mpc.pred_psi_s_seq.empty() ? 0.0
                                                               : bs.mpc.pred_psi_s_seq.front());
            put(oss.str());
            // 注：v2 的 MpcData 不再有 solve_ms / solve_count / solve_fail_count /
            //     sent_ok / small_ref_over_limit；越软限位由拆分器诊断给出（见可视化叠加）。
            oss.str(""); oss << "pred psi_b/s: " << bs.mpc.pred_psi_b << " / "
                             << bs.mpc.pred_psi_s
                             << "  loop: " << bs.mpc.loop_fps << " fps"
                             << "  ticks: " << bs.mpc.ticks_since_set;
            put(oss.str());
        }

        // ── 本帧**实际下发给子模组**的信息（tcbs 序列 set() 的实参；序列取首元素）──
        //    由 GimbalOutputForBigSmallYaw::update 在每次 set() 前回写 ctx.bsy_sent，
        //    因此这里显示的就是真实下发量，不受控制器内部消费的影响。
        //    kind：predict（正常预测）/ scan（哨兵扫描）/ hold(sentry)（扫描前保持）/
        //          hold（无目标且未开哨兵）；yaw/pitch 单位 **rad**（与下发量一致）。
        put("--- SENT to tcbs [rad] ---");
        if (bsy_sent != nullptr && bsy_sent->valid) {
            oss.str(""); oss << "kind: " << bsy_sent->kind
                             << "  auto_aim: " << (bsy_sent->auto_aim_enable ? 1 : 0)
                             << "  integral: " << (bsy_sent->integral_enable ? 1 : 0)
                             << "  torque_only(b/s): " << (bsy_sent->big_torque_only ? 1 : 0)
                             << "/" << (bsy_sent->small_torque_only ? 1 : 0);
            put(oss.str());
            oss.str(""); oss << std::fixed << std::setprecision(4)
                             << "psi_big*: " << bsy_sent->big_yaw_front
                             << "  (n=" << bsy_sent->big_len << ")   psi_small*: "
                             << bsy_sent->small_yaw_front
                             << "  (n=" << bsy_sent->small_len << ")";
            put(oss.str());
            oss.str(""); oss << std::fixed << std::setprecision(4)
                             << "pitch*: " << bsy_sent->pitch_front
                             << "  (n=" << bsy_sent->pitch_len << ")   fire*: "
                             << (bsy_sent->fire_front ? 1 : 0)
                             << "  (n=" << bsy_sent->fire_len << ")";
            put(oss.str());
        } else {
            put("(no gimbal output this frame)");
        }

        // ── TF：当前变换树**所有节点**在 world 系下的欧拉角（ZXY，单位 rad）──
        //    显示值 = transformEuler(node, world, 0)（= 节点旋转传播到世界系后的
        //    ZXY 欧拉角，与各节点 getEuler() 同一约定）；节点按链序，
        //    另一构型不存在的节点（如 BIG_SMALL 下没有 yaw）自动跳过。
        put("--- TF world euler [rad] ---");
        if (tf_tree != nullptr && tf_tree->isLocked()) {
            static const char* const kTfNodes[] = {
                RobotTfTree::ROOT,     RobotTfTree::WORLD,    RobotTfTree::CHASSIS,
                RobotTfTree::YAW,      RobotTfTree::YAW_BIG,  RobotTfTree::ROLL,
                RobotTfTree::YAW_SMALL, RobotTfTree::PITCH,   RobotTfTree::HEAD,
                RobotTfTree::IMU,      RobotTfTree::CAMERA,   RobotTfTree::MUZZLE};
            for (const char* name : kTfNodes) {
                if (tf_tree->manager().getNode(name) == nullptr) continue;   // 非本构型节点
                const cv::Vec3f e = tf_tree->transformEuler(
                    name, RobotTfTree::WORLD, cv::Vec3f(0.0f, 0.0f, 0.0f));
                oss.str(""); oss << std::fixed << std::setprecision(4)
                                 << name << ": yaw=" << e[0]
                                 << " pitch=" << e[1]
                                 << " roll=" << e[2];
                put(oss.str());
            }
        } else {
            put("(tf not synced)");
        }
        return;
    }
    if (rgr_state != nullptr) {
        // ── roll_gimbal 构型：子模组原始分组（MCU/IMU）+ 标定后姿态/关节 + MPC 快照 +
        //    本帧实际下发 + 变换树全部节点世界欧拉角 ──
        const rgr::RobotState& rs = *rgr_state;
        const auto& mcu = rs.raw.mcu;
        const auto& imu = rs.raw.imu;
        const auto& mpc = rs.raw.mpc;
        if (!rs.valid && !mpc.solution) {
            put("RollGimbal: N/A (controller not constructed / no data)");
        }

        put("--- MCU (raw: big/roll/small/pitch) ---");
        if (mcu.valid) {
            oss.str(""); oss << std::fixed << std::setprecision(4);
            oss << "angle: " << mcu.angle[0] << " " << mcu.angle[1] << " "
                << mcu.angle[2] << " " << mcu.angle[3];
            put(oss.str());
            oss.str(""); oss << "vel: " << mcu.velocity[0] << " " << mcu.velocity[1] << " "
                             << mcu.velocity[2] << " " << mcu.velocity[3];
            put(oss.str());
            oss.str(""); oss << "torque: " << mcu.torque[0] << " " << mcu.torque[1] << " "
                             << mcu.torque[2] << " " << mcu.torque[3];
            put(oss.str());
            oss.str(""); oss << "temp: " << mcu.temperature[0] << " " << mcu.temperature[1]
                             << " " << mcu.temperature[2] << " " << mcu.temperature[3];
            put(oss.str());
            oss.str(""); oss << "mark: " << (int)mcu.mark
                             << "  color: " << (int)mcu.color
                             << "  aim_sw: " << (int)mcu.tracking_switch
                             << "  ctrl: " << (int)mcu.gimbal_controllable
                             << "  roll_mode: " << (mcu.roll_torque_mode ? "torque" : "other")
                             << "  roll_cmd: " << mcu.roll_command;
            put(oss.str());
            oss.str(""); oss << "focus_distance: " << mcu.focus_distance
                             << "  chassis_imu_yaw: " << mcu.chassis_imu_yaw;
            put(oss.str());
        } else {
            put("(no data)");
        }

        put("--- IMU (calibrated, ZXY) ---");
        if (imu.valid) {
            oss.str(""); oss << std::fixed << std::setprecision(4);
            oss << "euler: " << rs.imu_euler_yaw << " " << rs.imu_euler_pitch << " "
                << rs.imu_euler_roll << "  (raw roll " << imu.euler_roll << ")";
            put(oss.str());
            oss.str(""); oss << "gyro: " << imu.gx << " " << imu.gy << " " << imu.gz;
            put(oss.str());
            oss.str(""); oss << "acc: " << imu.ax << " " << imu.ay << " " << imu.az
                             << "  dt: " << imu.dt_one_tenth_ms;
            put(oss.str());
        } else {
            put("(no data)");
        }

        put("--- STATE (calibrated) ---");
        {
            oss.str(""); oss << std::fixed << std::setprecision(4);
            oss << "chassis R_G: " << rs.info_chassis_yaw << " " << rs.info_chassis_pitch << " "
                << rs.info_chassis_roll << "  base_yaw: " << rs.controller_base_yaw;
            put(oss.str());
            oss.str(""); oss << "joints(absorbed): big " << rs.yaw_big_joint
                             << "  small " << rs.yaw_small_joint
                             << "  pitch " << rs.pitch_joint
                             << "  roll " << rs.roll_joint;
            put(oss.str());
            oss.str(""); oss << "absorb_delta: big " << rs.absorb_delta_big
                             << "  small " << rs.absorb_delta_small
                             << "  pitch " << rs.absorb_delta_pitch;
            put(oss.str());
            oss.str(""); oss << "psi: big " << rs.yaw_big_azimuth
                             << "  small " << rs.yaw_small_azimuth;
            put(oss.str());
        }

        put("--- MPC (tcrg) ---");
        {
            oss.str(""); oss << "state: " << mpcStateText(mpc.state)
                             << "  handover: " << handoverText(mpc.handover)
                             << "  sim: " << (mpc.simulated ? 1 : 0)
                             << "  freq: " << std::fixed << std::setprecision(1)
                             << mpc.frequency_hz << " Hz";
            put(oss.str());
            if (mpc.solution) {
                const auto& sol = *mpc.solution;
                oss.str(""); oss << "frame/seq/offset: " << sol.frame_id << "/"
                                 << sol.sequence_id << "/" << sol.offset_ticks
                                 << "  limit: " << sol.limit_flags
                                 << "  seen: " << mpc.limits_seen;
                put(oss.str());
                oss.str(""); oss << std::fixed << std::setprecision(4);
                oss << "sol angle: " << sol.angle[0] << " " << sol.angle[1] << " "
                    << sol.angle[2];
                put(oss.str());
                oss.str(""); oss << "sol vel: " << sol.velocity[0] << " " << sol.velocity[1]
                                 << " " << sol.velocity[2];
                put(oss.str());
                oss.str(""); oss << "sol torque: " << sol.torque[0] << " " << sol.torque[1]
                                 << " " << sol.torque[2];
                put(oss.str());
                oss.str(""); oss << "target front: " << sol.target_window[0][0] << " "
                                 << sol.target_window[0][1] << " " << sol.target_window[0][2]
                                 << "  pred front: " << sol.predicted_angle[0][0] << " "
                                 << sol.predicted_angle[0][1] << " "
                                 << sol.predicted_angle[0][2];
                put(oss.str());
            } else {
                put("(no solution yet)");
            }
            if (!mpc.message.empty()) put("message: " + mpc.message);
        }

        put("--- SENT to tcrg [rad] ---");
        if (rgr_sent != nullptr && rgr_sent->valid) {
            oss.str(""); oss << "kind: " << rgr_sent->kind
                             << "  auto_aim: " << (rgr_sent->auto_aim_enable ? 1 : 0)
                             << "  fire(shutter): " << (rgr_sent->fire_front ? 1 : 0)
                             << "  n(big/small/pitch): " << rgr_sent->big_len << "/"
                             << rgr_sent->small_len << "/" << rgr_sent->pitch_len;
            put(oss.str());
            oss.str(""); oss << std::fixed << std::setprecision(4)
                             << "big_world(raw)*: " << rgr_sent->big_yaw_front
                             << "  small_joint(raw)*: " << rgr_sent->small_yaw_front
                             << "  pitch_joint(raw)*: " << rgr_sent->pitch_front;
            put(oss.str());
        } else {
            put("(no gimbal output this frame)");
        }

        put("--- TF world euler [rad] ---");
        if (tf_tree != nullptr && tf_tree->isLocked()) {
            static const char* const kTfNodes[] = {
                RobotTfTree::ROOT,     RobotTfTree::WORLD,    RobotTfTree::CHASSIS,
                RobotTfTree::YAW,      RobotTfTree::YAW_BIG,  RobotTfTree::ROLL,
                RobotTfTree::YAW_SMALL, RobotTfTree::PITCH,   RobotTfTree::HEAD,
                RobotTfTree::IMU,      RobotTfTree::CAMERA,   RobotTfTree::MUZZLE};
            for (const char* name : kTfNodes) {
                if (tf_tree->manager().getNode(name) == nullptr) continue;
                const cv::Vec3f e = tf_tree->transformEuler(
                    name, RobotTfTree::WORLD, cv::Vec3f(0.0f, 0.0f, 0.0f));
                oss.str(""); oss << std::fixed << std::setprecision(4)
                                 << name << ": yaw=" << e[0]
                                 << " pitch=" << e[1]
                                 << " roll=" << e[2];
                put(oss.str());
            }
        } else {
            put("(tf not synced)");
        }
        return;
    }
    if (rc == nullptr) {
        put("Serial: N/A (RobotController not constructed)");
        return;
    }

    // ── MCU ──
    put("--- MCU ---");
    if (st.mcu.valid) {
        oss.str("");
        oss << std::fixed << std::setprecision(3);
        oss << "bullet: " << st.mcu.bullet_velocity
            << "  pitch: " << st.mcu.pitch_angle
            << "  yaw: " << st.mcu.yaw_angle;
        put(oss.str());
        oss.str(""); oss << "yaw_omega: " << st.mcu.yaw_omega
                         << "  imu_yaw: " << st.mcu.chassis_imu_yaw
                         << "  imu_omega: " << st.mcu.chassis_imu_omega;
        put(oss.str());
        oss.str(""); oss << "mark: " << (int)st.mcu.mark
                         << "  color: " << (int)st.mcu.color
                         << "  aim: " << (int)st.mcu.auto_aim_switch;
        put(oss.str());
        // 温度行（按温度区间变色：>=70 红 / >=50 黄 / 其余绿）
        cv::Scalar temp_color(0, 255, 0);
        if (st.mcu.yaw_temperature >= 70)      temp_color = cv::Scalar(0, 0, 255);
        else if (st.mcu.yaw_temperature >= 50) temp_color = cv::Scalar(0, 255, 255);
        oss.str(""); oss << "temp: " << (int)st.mcu.yaw_temperature;
        put(oss.str(), temp_color);
    } else {
        put("(no data)");
    }

    // ── IMU ──
    put("--- IMU ---");
    if (st.imu.valid) {
        oss.str(""); oss << std::fixed << std::setprecision(4);
        oss << "gyro: " << st.imu.gx << " " << st.imu.gy << " " << st.imu.gz;
        put(oss.str());
        oss.str(""); oss << "acc: " << st.imu.ax << " " << st.imu.ay << " " << st.imu.az;
        put(oss.str());
        oss.str(""); oss << "euler: " << st.imu.euler_yaw
                         << " " << st.imu.euler_pitch
                         << " " << st.imu.euler_roll;
        put(oss.str());
        oss.str(""); oss << "dt: " << st.imu.dt_one_tenth_ms;
        put(oss.str());
    } else {
        put("(no data)");
    }

    // ── FUSED ──
    put("--- FUSED ---");
    if (st.fused.valid) {
        oss.str(""); oss << std::fixed << std::setprecision(4);
        oss << "yaw_pos: " << st.fused.yaw_pos
            << "  yaw_rate: " << st.fused.yaw_rate;
        put(oss.str());
        oss.str(""); oss << "chassis_yaw: " << st.fused.chassis_yaw
                         << "  pitch: " << st.fused.chassis_pitch
                         << "  roll: " << st.fused.chassis_roll;
        put(oss.str());
    } else {
        put("(no data)");
    }

    // ── STRICT ──
    put("--- STRICT ---");
    {
        oss.str(""); oss << std::fixed << std::setprecision(4);
        oss << "imu_euler: " << st.strict.imu_euler_yaw
            << " " << st.strict.imu_euler_pitch
            << " " << st.strict.imu_euler_roll;
        put(oss.str());
        oss.str(""); oss << "yaw_pos: " << st.strict.yaw_pos
                         << "  pitch: " << st.strict.pitch_angle;
        put(oss.str());
        oss.str(""); oss << "chassis: " << st.strict.chassis_yaw
                         << " " << st.strict.chassis_pitch
                         << " " << st.strict.chassis_roll;
        put(oss.str());
    }

    // ── MPC ──
    put("--- MPC ---");
    {
        oss.str(""); oss << std::fixed << std::setprecision(4);
        oss << "target_yaw: " << st.mpc.yaw_target_angle
            << "  target_vel: " << st.mpc.yaw_target_velocity
            << "  torque: " << st.mpc.yaw_torque;
        put(oss.str());
        oss.str(""); oss << "delayed: " << st.mpc.delayed_target
                         << "  integral: " << st.mpc.integral;
        put(oss.str());
    }
}

// ==================== 主程序 ====================

static volatile bool g_running = true;

void signalHandler(int) {
    g_running = false;
}

int main(int argc, char** argv) {
    signal(SIGINT, signalHandler);
    // SIGTERM 与 SIGINT 同语义：systemd 停服务、看门狗/launch_all.py 关闭进程组时发的
    // 是 SIGTERM，不注册则走默认动作直接杀死进程，跳过下面的收尾（录制尾帧、
    // 共享内存/信号量清理、串口线程退出等）
    signal(SIGTERM, signalHandler);

    // ── 看门狗喂狗通道（可选，见 common/Debug/WatchdogFeed.h）──
    // 仅当环境变量 WATCHDOG_SOCKET_PATH 存在（即由 auto_launch/watchdog.py 启动）时
    // 才真正开启；平时手动运行（launch_all.py / 直接跑 bin/unified_auto_aim）为空操作。
    // 处理线程每处理完一帧调用 tick() 上报；帧停滞或启动超时则停止上报，由看门狗重启。
    WatchdogFeed::instance().start();

    // ── 无参数运行：显示帮助 ──
    if (argc <= 1) {
        printUsage(argv[0]);
        return 0;
    }

    Options opt;
    try {
        opt = parseArgs(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << std::endl;
        printUsage(argv[0]);
        return 1;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Unified Auto-Aim Pipeline" << std::endl;
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "  Pipeline: " << (opt.pipeline == PipelineMode::ARMOR ? "Armor" : "PowerRune") << std::endl;
    std::cout << "  Input:    " << (opt.input == InputKind::CAMERA ? "Camera"
                                   : opt.input == InputKind::VIDEO ? "Video" : "Interactive") << std::endl;
    std::cout << "  Output:   "
              << (opt.output.visualize ? "Visualize " : "")
              << (opt.output.gimbal ? "Gimbal " : "")
              << (!opt.output.visualize && !opt.output.gimbal ? "None" : "") << std::endl;
    std::cout << "  Record:   " << (opt.record ? "ON" : "OFF")
              << (opt.skip_unaccepted ? "  (skip-unaccepted: ON)" : "") << std::endl;
    std::cout << "========================================" << std::endl;

    const RobotConfig& cfg = RobotConfig::instance();

    // ── 队列积压自适应额外延迟（可选功能，config common.backlog_adaptive_delay）──
    // 开启后：处理线程每次 tryPopFrame() 后统计除输出缓冲队列外各缓冲队列积压
    // 总数，以 target_backlog 为目标做 PI 直接输出（比例 + 积分、抗饱和，
    // 无 EMA、无速率上限；v6，见 BacklogAdaptiveDelay，稳态无极限环震荡）。
    // 全部可调参数均来自 config，此处仅组装并调用其接口。
    const RobotConfig::CommonParams::BacklogAdaptiveDelayParams& bad_cfg =
        cfg.common.backlogAdaptiveDelay;
    BacklogAdaptiveDelay backlog_delay(BacklogAdaptiveDelay::Config{
        bad_cfg.enabled, bad_cfg.targetBacklog, bad_cfg.maxExtraDelaySeconds,
        bad_cfg.gainP, bad_cfg.gainI});
    if (backlog_delay.enabled()) {
        std::ostringstream oss_bad;
        oss_bad << std::fixed << std::setprecision(6)
                << "[main] Backlog adaptive delay: ON (target "
                << bad_cfg.targetBacklog << ", max "
                << bad_cfg.maxExtraDelaySeconds << " s, gain_p "
                << bad_cfg.gainP << " s/unit, gain_i "
                << bad_cfg.gainI << " s/unit/s)";
        std::cout << oss_bad.str() << std::endl;
    }

    // 相机参数：按输入模式自动选择（camera → input_mode.camera_mode；video/interactive → input_mode.video_mode）
    const RobotConfig::CameraParams& camera_params =
        (opt.input == InputKind::CAMERA) ? cfg.common.inputMode.cameraMode : cfg.common.inputMode.videoMode;

    // ── tcs::RobotController（仅在需要时构造：相机输入需要 strict 数据，云台输出需要控制）──
    // 相机输入模式下 CameraInputMode 后台线程持续采样 rc_.getState()（延迟队列），
    // 因此相机输入需要 tcs::RobotController（无硬件时串口线程静默失败）。
    // 线程化后构造可能发生在窗口线程（运行时开启云台），读取发生在处理/弹道/
    // 窗口线程，用 rc_mtx 保护指针的按需构造与读取。
    std::mutex rc_mtx;
    // yaw 构型由 config common.big_small_yaw.mode 决定（初始化时定型）：
    //   SINGLE    → tcs::RobotController（单 yaw，旧）
    //   BIG_SMALL → bsy::RobotControllerAdapter（tcbs::RobotController 适配器，大/小双 yaw）
    // 两者互斥构造：同一时刻只存在当前构型的控制器实例。
    const YawMode yaw_mode = cfg.common.bigSmallYaw.mode;
    std::cout << "[main] Yaw mode: "
              << (yaw_mode == YawMode::SINGLE
                      ? "single (tcs::RobotController)"
                      : (yaw_mode == YawMode::BIG_SMALL
                             ? "big_small (tcbs::RobotController + 大小 yaw 拆分器)"
                             : "roll_gimbal (tcrg::control::RobotController + 大小 yaw 拆分器)"))
              << std::endl;
    // roll_gimbal 子模组不提供弹速遥测（mcu focus_distance 不是弹速）：配置不允许用实时值覆盖
    if (yaw_mode == YawMode::ROLL_GIMBAL && cfg.mcuTelemetry.bulletVelocity.update) {
        throw std::runtime_error(
            "roll_gimbal 构型的子模组不提供弹速遥测，mcu_telemetry.bullet_velocity.update 必须为 false");
    }
    std::unique_ptr<tcs::RobotController> robot_controller;
    std::unique_ptr<bsy::RobotControllerAdapter> bsy_adapter;
    std::unique_ptr<rgr::RobotControllerAdapter> rgr_adapter;
    auto ensureRobotController = [&]() {
        std::lock_guard<std::mutex> lock(rc_mtx);
        if (yaw_mode == YawMode::ROLL_GIMBAL) {
            if (rgr_adapter) return;
            rgr_adapter = std::make_unique<rgr::RobotControllerAdapter>();
            std::cout << "[main] tcrg::control::RobotController constructed via adapter "
                         "(start() requests device control; stop() returns it on exit)."
                      << std::endl;
            return;
        }
        if (yaw_mode == YawMode::BIG_SMALL) {
            if (bsy_adapter) return;
            bsy_adapter = std::make_unique<bsy::RobotControllerAdapter>();
            std::cout << "[main] tcbs::RobotController constructed via adapter "
                         "(serial threads may fail silently without hardware)." << std::endl;
            return;
        }
        if (robot_controller) return;
        const auto& rp = cfg.common.singleYawRobotController();
        robot_controller = std::make_unique<tcs::RobotController>(
            rp.dtControl, rp.mpcPredN, rp.J, rp.tauC, rp.b, rp.tauD,
            rp.outputTorqueLimit(), rp.maxTorqueRate, rp.Q, rp.R, rp.Rd, rp.maxIter,
            rp.fixedYaw ? 0.0 : rp.integralGain,
            /*mpc_loop_period=*/rp.dtControl,   // MPC 后台循环周期与 dt_control 相同
            tcs::McuDataPreprocessor::LinearParams{
                rp.sendPitchScale, rp.sendPitchOffset,
                rp.recvPitchScale, rp.recvPitchOffset,
                rp.yawScale, rp.yawUnwrapEnabled},
            rp.sequenceMode,
            /*smooth_eps=*/rp.smoothEps,
            /*feedback_delay_s=*/0.0,
            /*velocity_residual_scale=*/0.0,
            /*imu_mount_flip=*/rp.imuMountFlip,
            tcs::McuDataPreprocessor::PitchLimitParams{
                rp.pitchLimitEnabled, rp.pitchLimitMin, rp.pitchLimitMax});
        if (rp.fixedYaw) {
            // 开启相机但未开启云台输出时也要明确禁止位置控制和发射。
            robot_controller->set(false, true, std::vector<double>{0.0},
                                  std::vector<double>{0.0}, std::vector<bool>{false}, false);
            std::cout << "[hero] Manual yaw, pitch control, yaw torque = 0." << std::endl;
        }
        Log::instance().recordControlData(*robot_controller);
        Log::instance().recordMcuData(*robot_controller);
        Log::instance().recordImuData(*robot_controller);
        std::cout << "[main] RobotController constructed (serial threads may fail silently without hardware)." << std::endl;
    };
    // 线程安全读取当前 tcs::RobotController 指针（未构造时为 nullptr；新构型恒为 nullptr）
    auto robotControllerPtr = [&]() -> tcs::RobotController* {
        std::lock_guard<std::mutex> lock(rc_mtx);
        return robot_controller.get();
    };
    // 线程安全读取新构型控制器状态快照（其他构型返回 valid = false 的空包）
    auto bsyStateSnapshot = [&]() -> bsy::RobotState {
        std::lock_guard<std::mutex> lock(rc_mtx);
        if (!bsy_adapter) return bsy::RobotState{};
        return bsy_adapter->state();
    };
    auto rgrStateSnapshot = [&]() -> rgr::RobotState {
        std::lock_guard<std::mutex> lock(rc_mtx);
        if (!rgr_adapter) return rgr::RobotState{};
        return rgr_adapter->state();
    };
    // ── 电控遥测（弹速 / 颜色）最新值 ──
    // 由下方“电控遥测线程”周期从控制器读取并写入；**弹道解算**从这里 load() 取弹速，
    // 不再从状态包读（可视化覆盖层不经过本结构体，仍直接读控制器状态，见 drawOverlay）。
    // 不使用 valid 标志：**构造时给合法初始值**（来自顶层 config 段 mcu_telemetry），
    // 写入方只写有效数据 ⇒ 任何时刻 load() 都是合法值；两个值变化缓慢，不要求与帧
    // 严格时序对齐。mcu_telemetry 段中某值 update = false 时遥测线程不写该值，
    // 该值始终保持初始值不变。
    const RobotConfig::McuTelemetryParams& mt_cfg = cfg.mcuTelemetry;
    McuTelemetry mcu_telemetry(static_cast<float>(mt_cfg.bulletVelocity.initial),
                               static_cast<uint8_t>(mt_cfg.color.initial));
    if (opt.input == InputKind::CAMERA || opt.output.gimbal) {
        ensureRobotController();
    }

    // ── 输入模式 ──
    std::unique_ptr<IInputMode> input_mode;
    std::unique_ptr<Camera> camera;
    switch (opt.input) {
        case InputKind::CAMERA: {
            camera = std::make_unique<Camera>(camera_params.deviceIp, camera_params.netIp);
            camera->setExposureTime(camera_params.exposure);
            camera->setGain(camera_params.gain);
            if (!camera->start()) {
                std::cerr << "Camera start failed!" << std::endl;
                return -1;
            }
            if (yaw_mode == YawMode::ROLL_GIMBAL) {
                // roll_gimbal 构型：适配器提供取样函数（复用 big_small 包；控制器由
                // ensureRobotController 保证已构造）
                input_mode = std::make_unique<CameraInputMode>(
                    *camera, [&rgr_adapter]() { return rgr_adapter->sampleExtraInfo(); });
            } else if (yaw_mode == YawMode::BIG_SMALL) {
                // 新构型：由适配器提供“采样一次当前状态 → ExtraInputInfo”的取样函数
                // （大小 yaw 包；控制器实例由 ensureRobotController 保证已构造）
                input_mode = std::make_unique<CameraInputMode>(
                    *camera, [&bsy_adapter]() { return bsy_adapter->sampleExtraInfo(); });
            } else {
                input_mode = std::make_unique<CameraInputMode>(*camera, *robot_controller);
            }
            break;
        }
        case InputKind::VIDEO:
            input_mode = std::make_unique<VideoInputMode>(opt.video_path, opt.extra_info_path,
                                                          opt.skip_unaccepted,
                                                          cfg.common.inputMode.videoMode.testMaxFps);
            break;
        case InputKind::INTERACTIVE:
        default:
            input_mode = std::make_unique<InteractiveInputMode>();
            break;
    }

    // ── 录制器（--record 开启）：帧 + 时间戳 + extra_info 完整保存 ──
    // 输出目录与剩余空间阈值来自 config/common.recording（路径已加入 .gitignore）
    std::unique_ptr<FrameRecorder> recorder;
    if (opt.record) {
        FrameRecorder::Config rcfg;
        rcfg.outputDir = cfg.common.recording.outputDir;
        rcfg.minFreeSpaceBytes = cfg.common.recording.minFreeSpaceBytes;
        recorder = std::make_unique<FrameRecorder>(rcfg);
        if (!recorder->start()) {
            std::cerr << "[main] 录制启动失败，录制已禁用。" << std::endl;
            recorder.reset();
        }
    }

    // ── 流水线生命周期 ──
    // 两条流水线始终构造、始终持有各自的推理通信器（InferShmClient）。推理器本体
    // （模型编译产物，占 GPU）提取到两个独立进程（armor_infer_process /
    // power_rune_infer_process，各自只编译一个模型——2026.3 GPU 插件实测跨进程驻留
    // 零影响，而进程内两套模型共存会互相拖慢）。因此本进程不做 GPU 推理，切换模式
    // 只交换指针；推理进程的启停策略见 config common.infer_process_lazy：
    //   false（默认）：由 launch_all.py 启动全部推理进程并常驻（先于主程序启动）；
    //   true：由下方 InferProcessManager 按需启停（仅启动当前流水线所需进程）。
    // min_delay_seconds 共用 config common.min_delay_seconds；相机参数按输入模式选择；
    // 各流水线缓冲队列长度取自 config armor.pipeline / power_rune.pipeline
    ArmorPipeline   armor_pipeline(cfg.armor.pipeline.queueMaxSizes,
                                       cfg.common.minDelaySeconds, camera_params);
    PowerRunePipeline power_rune_pipeline(cfg.powerRune.pipeline.queueMaxSizes,
                                          cfg.common.minDelaySeconds, camera_params);
    IPipeline* active_pipeline =
        (opt.pipeline == PipelineMode::ARMOR) ? static_cast<IPipeline*>(&armor_pipeline)
                                                : static_cast<IPipeline*>(&power_rune_pipeline);

    // ── 推理进程管理器（始终构造）──
    // 主程序始终持有 InferProcessManager：
    //   - lazy 模式（common.infer_process_lazy=true）：按需启停推理进程——仅启动
    //     当前流水线所需进程，切换流水线时立即关闭不需要的进程（释放 GPU 显存），
    //     再启动新流水线所需进程；推理进程就绪后需重连该流水线的 InferShmClient
    //     （客户端先于服务端附加，服务端 sem_unlink 重建信号量后旧句柄失效）。
    //   - 非 lazy 模式（默认）：推理进程由 launch_all.py 启动并常驻，本管理器不
    //     主动启停；仅当推理客户端检测到推理进程卡死时（响应超时距上次正常返回
    //     超过 common.infer_force_restart_timeout_sec）经 forceRestart 强制重启。
    // 用 shared_ptr 持有，并让两条流水线的强制重启回调捕获其副本：管理器因此存活
    // 于任何可能调用它的推理阶段线程之后（回调随客户端析构才释放引用）。
    auto reconnectFor = [&](Infer::InferProcessManager::Kind k) {
        if (k == Infer::InferProcessManager::Kind::ARMOR)
            armor_pipeline.reconnectInferClient();
        else
            power_rune_pipeline.reconnectInferClient();
    };
    auto infer_manager = std::make_shared<Infer::InferProcessManager>(reconnectFor);

    // 推理客户端 → 管理器：推理进程疑似卡死时强制重启对应进程（两条流水线各一个
    // 客户端；强制重启对非 lazy 模式同样生效——按进程名终止外部进程后自启）
    armor_pipeline.setInferRestartHandler([mgr = infer_manager]() {
        mgr->forceRestart(Infer::InferProcessManager::Kind::ARMOR);
    });
    power_rune_pipeline.setInferRestartHandler([mgr = infer_manager]() {
        mgr->forceRestart(Infer::InferProcessManager::Kind::POWER_RUNE);
    });

    // lazy 模式：初始启动当前流水线所需推理进程（仅 lazy 模式使用管理器管理进程）
    if (cfg.common.inferProcessLazy) {
        const Infer::InferProcessManager::Kind initial_kind =
            (opt.pipeline == PipelineMode::ARMOR)
                ? Infer::InferProcessManager::Kind::ARMOR
                : Infer::InferProcessManager::Kind::POWER_RUNE;
        std::cout << "[main] lazy 模式（infer_process_lazy=true）：仅启动当前流水线所需推理进程"
                  << "，切换时立即关闭不再需要的进程。" << std::endl;
        if (!infer_manager->startAndWait(initial_kind)) {
            std::cerr << "[main] 启动初始推理进程失败（lazy 模式），退出。"
                      << "请检查模型路径/config 后重试。" << std::endl;
            return 1;
        }
    }

    // ── 共享状态与输出模式注册表 ──
    // 处理阶段线程化后，以下共享状态由多个线程访问，用互斥锁保护：
    //   pipeline_mtx —— active_pipeline（输入/处理线程读取，窗口线程切换时写）
    //   rc_mtx       —— robot_controller 的按需构造与读取
    //   output_mtx   —— output_modes（弹道线程读快照，窗口线程切换时写）
    std::mutex pipeline_mtx;
    std::mutex output_mtx;
    std::vector<std::shared_ptr<IOutputMode>> output_modes;   // shared_ptr：输出请求跨线程持有对象
    // 预测瞄准点通用类：任何情况下（无论输出模式）每帧调用，生成预测云台控制
    // 序列 + 瞄准点序列；结果写入当帧 OutputContext（predict_result），由
    // GimbalOutput 消费控制序列、VisualizeOutput 消费首个瞄准点（两者均不持有本类）
    // 自身运动状态提供器：取帧线程写、弹道线程按预测时刻读（线程安全）。
    // 析构顺序：先于 sequence_predictor 声明 ⇒ 后于它析构；SequencePredictor 与各
    // GimbalSolver 内部还各持一份 shared_ptr，且 input/ballistic 线程在 main 返回前
    // 均已 join，因此不会出现对象先于使用者析构。
    auto self_motion_state = std::make_shared<SelfMotionState>();
    SequencePredictor sequence_predictor(self_motion_state);
    // 相机投影（与输入模式绑定，两个流水线/可视化共用）
    auto camera_proj = std::make_shared<CameraProjection>(
        camera_params.cameraMatrix, camera_params.distCoeffs,
        ImageResolution{camera_params.width, camera_params.height});

    // ── 各处理阶段：缓冲位（LatestSlot，单槽最新覆盖）+ 循环线程（数据流顺序见下）──
    // 数据流：input_thread → 流水线 → process_thread（只填充弹道缓冲位）
    //   → ballistic_thread（弹道解算；只填充云台缓冲位，完整结果随请求转发）
    //   → gimbal_thread（云台输出循环线程：gimbal 模式开启时先调用
    //      GimbalOutput::update，未开启时短路直通；处理完/短路后把完整结果
    //      转发给可视化缓冲位——可视化级联在云台之后，不再与云台并行）
    //   → visualize_thread（可视化输出循环线程，模式首次开启时创建，随后不销毁）
    // 各处理阶段所需时间戳直接取最新 shared_frame_timestamp（见各线程体）。
    struct BallisticRequest {
        tcs::RobotController::State st;      // 单 yaw 构型：弹道解算所需云台/串口状态快照
        bsy::RobotState st_bsy;              // 大小 yaw 构型：新控制器状态快照（另一包，不混用）
        rgr::RobotState st_rgr;              // roll_gimbal 构型：新控制器状态快照
        tcs::RobotController* rc = nullptr;  // 转发给可视化线程
        std::unique_ptr<PipelineResult> result;  // 流水线结果（移动转发，含 predictor 快照）
        std::unique_ptr<OutputContext> ctx;      // 输出上下文（process_thread 产生，逐级转发）
    };
    struct GimbalRequest {
        // 当前云台输出模式（GimbalOutput 或 GimbalOutputForBigSmallYaw；
        // 模式关闭时为空 → 短路直通，不处理）
        std::shared_ptr<IOutputMode> gimbal;
        std::unique_ptr<PipelineResult> result; // 完整流水线结果（云台处理完/短路后转发给可视化）
        tcs::RobotController* rc = nullptr;          // 转发给可视化线程
        std::unique_ptr<OutputContext> ctx;     // 输出上下文（逐级转发给可视化）
    };
    struct VisualizeRequest {
        std::unique_ptr<PipelineResult> result;
        tcs::RobotController* rc = nullptr;
        std::unique_ptr<OutputContext> ctx;    // 输出上下文（最终传给 IOutputMode::update）
    };
    // 输出模式阶段：输入缓冲 + 循环线程 + 循环帧率
    // （云台线程是必建的级联级——可视化级联在其后，启动时无条件创建；
    //   可视化线程首次开启时创建，随后不销毁）
    struct GimbalStage {
        LatestSlot<GimbalRequest> slot;
        std::unique_ptr<std::thread> thread;
        std::atomic<double> fps{0.0};
    };
    struct VisualizeStage {
        LatestSlot<VisualizeRequest> slot;
        std::unique_ptr<std::thread> thread;
        std::atomic<double> fps{0.0};
    };
    LatestSlot<BallisticRequest> ballistic_slot;
    GimbalStage     gimbal_stage;
    VisualizeStage  visualize_stage;
    std::atomic<double> pipeline_fps{0.0};   // 流水线输出提取帧率（原 FPS 统计，已重命名）
    std::atomic<double> ballistic_fps{0.0};  // 弹道解算循环线程帧率

    // 阶段回调（std::function：线程体与切换回调互相引用，先声明后赋值）
    std::function<void(PipelineMode)> switchPipeline;
    std::function<void(OutputMode)>  toggleOutput;
    std::function<void()>            ensureGimbalThread;
    std::function<void()>            ensureVisualizeThread;

    // 输出模式查询（线程安全：加锁读 output_modes 快照）
    auto findVisualize = [&]() -> std::shared_ptr<VisualizeOutput> {
        std::lock_guard<std::mutex> lock(output_mtx);
        for (auto& m : output_modes)
            if (m->type() == OutputMode::VISUALIZE)
                return std::static_pointer_cast<VisualizeOutput>(m);
        return nullptr;
    };
    // 当前构型对应的云台输出模式（单 yaw → GIMBAL；大小 yaw → GIMBAL_BIG_SMALL；
    // roll_gimbal → GIMBAL_ROLL）
    const OutputMode gimbal_mode =
        (yaw_mode == YawMode::ROLL_GIMBAL) ? OutputMode::GIMBAL_ROLL
        : (yaw_mode == YawMode::BIG_SMALL) ? OutputMode::GIMBAL_BIG_SMALL
                                           : OutputMode::GIMBAL;
    auto findGimbal = [&]() -> std::shared_ptr<IOutputMode> {
        std::lock_guard<std::mutex> lock(output_mtx);
        for (auto& m : output_modes)
            if (m->type() == gimbal_mode)
                return m;
        return nullptr;
    };
    // 当前输出模式组合名（覆盖层显示用，如 "Visualize+Gimbal" / "None"）
    auto outputNames = [&]() -> std::string {
        std::lock_guard<std::mutex> lock(output_mtx);
        std::string s;
        for (auto& m : output_modes) {
            if (!s.empty()) s += "+";
            s += m->getName();
        }
        return s.empty() ? "None" : s;
    };

    // 初始输出模式（在 ensureGimbalThread/ensureVisualizeThread 赋值后调用，
    // 见下方"启动"处；可视化线程首次开启时创建，云台线程启动时已无条件创建）
    auto makeOutputs = [&](const OutputConfig& oc) {
        {
            std::lock_guard<std::mutex> lock(output_mtx);
            output_modes.clear();
        }
        if (oc.visualize) {
            ensureVisualizeThread();   // 首次开启时创建可视化循环线程（随后不销毁）
            auto vis = std::make_shared<VisualizeOutput>(camera_proj);
            vis->setMode(active_pipeline->mode());
            // 初始流水线为 Armor 且可视化开启：打开 XY 平面窗口
            if (active_pipeline->mode() == PipelineMode::ARMOR) {
                vis->openArmorXYWindow();
            }
            std::lock_guard<std::mutex> lock(output_mtx);
            output_modes.push_back(vis);
        }
        if (oc.gimbal) {
            ensureRobotController();
            // 云台线程已在启动时无条件创建（必建级联级，可视化级联在其后）
            std::shared_ptr<IOutputMode> gimbal;
            if (yaw_mode == YawMode::ROLL_GIMBAL) {
                gimbal = std::make_shared<rgr::GimbalOutputForRollGimbal>(*rgr_adapter);
            } else if (yaw_mode == YawMode::BIG_SMALL) {
                gimbal = std::make_shared<bsy::GimbalOutputForBigSmallYaw>(*bsy_adapter);
            } else {
                gimbal = std::make_shared<GimbalOutput>(*robot_controller, opt.input == InputKind::CAMERA);
            }
            std::lock_guard<std::mutex> lock(output_mtx);
            output_modes.push_back(gimbal);
        }
        std::cout << "[main] Output modes: " << outputNames() << std::endl;
    };

    // ── 运行时切换接口（API；热键在 visualize 线程的窗口内触发）──
    // 两条流水线始终构造，切换只交换指针 + 清空状态；推理进程按启动策略处理：
    // 非 lazy 模式推理进程始终存在；lazy 模式（infer_process_lazy=true）由
    // InferProcessManager 按需切换（立即停止不需要的进程，后台启动需要的进程）。
    switchPipeline = [&](PipelineMode m) {
        std::string new_name;
        {
            std::lock_guard<std::mutex> lock(pipeline_mtx);
            if (active_pipeline->mode() == m) return;
            active_pipeline->clear();   // 清空旧流水线（队列 + 滤波状态）
            active_pipeline = (m == PipelineMode::ARMOR)
                ? static_cast<IPipeline*>(&armor_pipeline)
                : static_cast<IPipeline*>(&power_rune_pipeline);
            active_pipeline->clear();
            new_name = active_pipeline->name();
        }
        if (std::shared_ptr<VisualizeOutput> vis = findVisualize()) {
            vis->setMode(m);
            // XY 平面窗口：进入 Armor 模式时开启、退出 Armor 模式时自动关闭
            // （仅在可视化开启时执行——findVisualize() 非空即可视化开启）
            if (m == PipelineMode::ARMOR) {
                vis->openArmorXYWindow();
            } else {
                vis->closeArmorXYWindow();
            }
        }
        // 仅 lazy 模式由 InferProcessManager 管理推理进程（切换时按需启停）；
        // 非 lazy 模式推理进程常驻，切换只交换指针，不触碰推理进程。
        if (cfg.common.inferProcessLazy) {
            infer_manager->switchTo(m == PipelineMode::ARMOR
                ? Infer::InferProcessManager::Kind::ARMOR
                : Infer::InferProcessManager::Kind::POWER_RUNE);
        }
        std::cout << "[main] Pipeline -> " << new_name << std::endl;
    };
    // 'v'：切换可视化开关（不影响云台）；'g'：切换云台开关（不影响可视化）；'n'：全部关闭
    toggleOutput = [&](OutputMode m) {
        std::shared_ptr<VisualizeOutput> removed_vis;   // 被移除的可视化输出（用于关闭 XY 窗口）
        bool add = true;
        {
            std::lock_guard<std::mutex> lock(output_mtx);
            for (auto it = output_modes.begin(); it != output_modes.end(); ++it) {
                if ((*it)->type() == m) {
                    if (m == OutputMode::VISUALIZE) {
                        removed_vis = std::static_pointer_cast<VisualizeOutput>(*it);
                    }
                    output_modes.erase(it);
                    add = false;
                    break;
                }
            }
        }
        // 可视化关闭：同步关闭 Armor XY 平面窗口（窗口操作须在窗口线程内）
        if (removed_vis) {
            removed_vis->closeArmorXYWindow();
        }
        if (add) {
            if (m == OutputMode::VISUALIZE) {
                ensureVisualizeThread();   // 首次开启时创建可视化循环线程（随后不销毁）
                auto vis = std::make_shared<VisualizeOutput>(camera_proj);
                vis->setMode(active_pipeline->mode());
                // 可视化开启且当前为 Armor 模式：打开 XY 平面窗口
                if (active_pipeline->mode() == PipelineMode::ARMOR) {
                    vis->openArmorXYWindow();
                }
                std::lock_guard<std::mutex> lock(output_mtx);
                output_modes.push_back(vis);
            } else if (m == OutputMode::GIMBAL || m == OutputMode::GIMBAL_BIG_SMALL ||
                       m == OutputMode::GIMBAL_ROLL) {
                ensureRobotController();
                // 云台线程已在启动时无条件创建（必建级联级，可视化级联在其后）
                std::shared_ptr<IOutputMode> gimbal;
                if (yaw_mode == YawMode::ROLL_GIMBAL) {
                    gimbal = std::make_shared<rgr::GimbalOutputForRollGimbal>(*rgr_adapter);
                } else if (yaw_mode == YawMode::BIG_SMALL) {
                    gimbal = std::make_shared<bsy::GimbalOutputForBigSmallYaw>(*bsy_adapter);
                } else {
                    gimbal = std::make_shared<GimbalOutput>(*robot_controller, opt.input == InputKind::CAMERA);
                }
                std::lock_guard<std::mutex> lock(output_mtx);
                output_modes.push_back(gimbal);
            }
        }
        std::cout << "[main] Output modes: " << outputNames() << std::endl;
    };

    // ── 输入线程：从 input_mode 取帧，送入激活流水线 ──
    using TimePoint = std::chrono::steady_clock::time_point;
    static_assert(std::atomic<TimePoint>::is_always_lock_free,
                  "std::atomic<steady_clock::time_point> must be lock-free");
    std::atomic<TimePoint> shared_frame_timestamp{TimePoint{}};
    std::atomic<bool> t1_done{false};
    std::atomic<bool> t2_done{false};

    // ── 电控遥测线程：周期读取控制器最新弹速 / 颜色，写入 mcu_telemetry ──
    // 仅当控制器存在时读取（纯视频 / 交互输入且未开云台输出时为空操作）；
    // 弹速变化缓慢，100 Hz 足够“实时”，且刻意不做帧对齐（见 McuTelemetry.h）。
    // 弹速实测值先限位到 mcu_telemetry.bullet_velocity.[min, max]，再按
    // low_pass_coefficient 做一阶低通（见 McuTelemetry::updateBulletVelocityLimitedFiltered）。
    // 颜色同时同步给 Armor 流水线的后处理颜色过滤（detect_color = 遥测颜色值：
    // 0=仅红 / 1=仅蓝 / 2=双色 / 其它=都不通过，见 ArmorPipeline::setDetectColor）。
    // 读取时持 rc_mtx，与 process_thread / bsyStateSnapshot 的“先 rc_mtx 后控制器内部锁”
    // 顺序一致，不会与控制器自身的内部锁形成逆序。
    std::atomic<bool> telemetry_stop{false};
    // 控制周期及 MCU/IMU 接收日志独立批量读取，记录开关和字段转换由 Log.cpp 处理。
    std::atomic<bool> control_log_stop{false};
    std::thread control_log_thread([&]() {
        while (!control_log_stop.load(std::memory_order_acquire)) {
            if (auto* rc = robotControllerPtr()) {
                Log::instance().recordControlData(*rc);
                Log::instance().recordMcuData(*rc);
                Log::instance().recordImuData(*rc);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    std::thread telemetry_thread([&]() {
        constexpr int kReadPeriodMs = 10;   // 100 Hz
        while (!telemetry_stop.load(std::memory_order_acquire) && g_running) {
            {
                std::lock_guard<std::mutex> lock(rc_mtx);
                // 只写有效数据，无效/未初始化时保留结构体的上一次合法值；
                // 配置 mcu_telemetry 段中 update = false 的值不写（始终保持初始值）
                if (yaw_mode == YawMode::ROLL_GIMBAL) {
                    // roll_gimbal：子模组只提供颜色遥测；弹速无来源（启动时已校验 update=false）
                    if (rgr_adapter) {
                        const rgr::RobotState s = rgr_adapter->state();
                        if (s.valid && mt_cfg.color.update) mcu_telemetry.setColor(s.color);
                    }
                } else if (yaw_mode == YawMode::BIG_SMALL) {
                    if (bsy_adapter) {
                        const bsy::RobotState s = bsy_adapter->state();
                        if (s.valid) {
                            if (mt_cfg.color.update) mcu_telemetry.setColor(s.mcu.color);
                            // 弹速实测更新：先限位到 [min, max]，再按低通系数与当前值融合
                            //（有效性判据沿用改造前：MCU 数据有效；NaN/±Inf 由
                            //  McuTelemetry::updateBulletVelocityLimitedFiltered 内部跳过）
                            if (mt_cfg.bulletVelocity.update) {
                                mcu_telemetry.updateBulletVelocityLimitedFiltered(
                                    s.bullet_velocity,
                                    mt_cfg.bulletVelocity.min,
                                    mt_cfg.bulletVelocity.max,
                                    mt_cfg.bulletVelocity.lowPassCoefficient);
                            }
                        }
                    }
                } else if (robot_controller) {
                    const tcs::RobotController::State s = robot_controller->getState();
                    // 单 yaw 构型：MCU 数据有效即写入（判据与改造前 has_bullet_velocity 一致）
                    if (s.mcu.valid) {
                        if (mt_cfg.color.update) mcu_telemetry.setColor(s.mcu.color);
                        // 与大小 yaw 分支同一套「限位 + 一阶低通」；NaN/±Inf 在
                        // McuTelemetry::updateBulletVelocityLimitedFiltered 内部跳过
                        if (mt_cfg.bulletVelocity.update) {
                            mcu_telemetry.updateBulletVelocityLimitedFiltered(
                                s.mcu.bullet_velocity,
                                mt_cfg.bulletVelocity.min,
                                mt_cfg.bulletVelocity.max,
                                mt_cfg.bulletVelocity.lowPassCoefficient);
                        }
                    }
                }
            }
            // 电控颜色同步给 Armor 流水线的后处理颜色过滤（detect_color）：
            // 取遥测最新值（color.update = false 时即配置初始值），不做帧对齐
            armor_pipeline.setDetectColor(static_cast<int>(mcu_telemetry.load().color));
            std::this_thread::sleep_for(std::chrono::milliseconds(kReadPeriodMs));
        }
    });

    std::thread input_thread([&]() {
        while (!t2_done.load(std::memory_order_acquire) && g_running) {
            TimePoint time_for_delay = std::chrono::steady_clock::now();

            cv::Mat frame;
            TimePoint frame_timestamp;
            ExtraInputInfo extra_info;
            if (!input_mode->getNextFrame(frame, frame_timestamp, extra_info)) break;

            // 自身运动状态：位置取与帧同步的 extra_info 底盘坐标（当前相机/大小 yaw
            // 输入恒为 0，视频回放可取记录值），时间戳取该帧时间戳。
            // 速度/加速度当前为占位（返回 0），由 SelfMotionState 内部实现决定。
            {
                SelfPositionSample self_sample;
                self_sample.position = cv::Vec3f(static_cast<float>(extra_info.chassis_x),
                                                 static_cast<float>(extra_info.chassis_y),
                                                 static_cast<float>(extra_info.chassis_z));
                self_motion_state->update(self_sample, frame_timestamp);
            }

            // 无论输入源是否产生新帧，都把 frame_timestamp 发布到共享变量：
            // 无新帧时各输入模式也会更新 frame_timestamp 与 extra_info（约定见
            // IInputMode），保证处理线程的时钟（tryPopFrame 的 min_delay 判定）
            // 在输入源停顿期间持续推进，已入队结果仍能按时提取。
            shared_frame_timestamp.store(frame_timestamp, std::memory_order_release);

            if (frame.empty()) {
                // 输入源无新帧：时间戳已发布，短暂等待后继续轮询
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            Log::instance().recordInputData(frame_timestamp, extra_info);

            // 录制：addFrame 会移动原帧，故先克隆一份（仅在录制开启时）
            cv::Mat frame_for_record;
            if (recorder && recorder->active()) {
                frame_for_record = frame.clone();
            }

            // 无论 addFrame 成败都记录该帧；accepted 标记该帧是否成功加入流水线
            // （active_pipeline 由窗口线程切换，加锁读取）
            bool accepted;
            {
                std::lock_guard<std::mutex> lock(pipeline_mtx);
                accepted = active_pipeline->addFrame(std::move(frame), frame_timestamp, extra_info);
            }
            if (recorder && !frame_for_record.empty()) {
                recorder->recordFrame(std::move(frame_for_record), frame_timestamp, extra_info, accepted);
            }

            // 测试最大帧率：test_max_fps 的作用已移入 VideoInputMode（开启时其
            // getFrameDelay() 返回 0，不做按视频帧率的节流）。
            float base_delay = input_mode->getFrameDelay();
            // 队列积压自适应额外延迟（可选功能，BacklogAdaptiveDelay；关闭时为 0）：
            // 叠加在基础帧间隔之上，流水线积压严重时放慢取帧节奏、给流水线消化时间
            float extra_delay_s = backlog_delay.extraDelaySeconds();
            float delay_s = base_delay + extra_delay_s -
                std::chrono::duration<float>(std::chrono::steady_clock::now() - time_for_delay).count();
            int delay_us = static_cast<int>(delay_s * 1e6);
            if (delay_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
            }
        }
        t1_done.store(true, std::memory_order_release);
    });

    // ── 处理线程：提取到时帧 → 填充弹道缓冲位即截止 ──
    // 本线程不再做任何输出工作（弹道/云台/可视化/窗口均由各自循环线程处理），
    // 有效帧时只组装弹道请求并发布到 ballistic_slot。
    std::thread process_thread([&]() {
        FrameRateCounter fps(60);
        while (!t1_done.load(std::memory_order_acquire) && g_running) {
            const TimePoint timestamp = shared_frame_timestamp.load(std::memory_order_acquire);
            if (timestamp == TimePoint{}) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            PipelineResult result;
            {
                std::lock_guard<std::mutex> lock(pipeline_mtx);   // active_pipeline 由窗口线程切换
                result = active_pipeline->tryPopFrame(timestamp);
            }

            // ── 队列积压自适应额外延迟：tryPopFrame 返回各缓冲队列积压个数，
            // 除输出缓冲队列外的积压总数（input + inter0..inter3）交给 // 注：若新增Pipeline阶段数不为5，需调整这里
            // BacklogAdaptiveDelay 调整取帧线程的额外延迟（功能关闭时跳过）──
            if (backlog_delay.enabled()) {
                const int non_output_backlog =
                    result.queue_sizes.input + result.queue_sizes.inter0 + result.queue_sizes.inter1 +
                    result.queue_sizes.inter2 + result.queue_sizes.inter3;
                backlog_delay.update(non_output_backlog);
            }

            // ── 有效帧：填充弹道解算缓冲位（本线程工作至此截止）──
            // 缓冲位未被取走时直接覆盖（latest-wins），流水线提取不因下游耗时阻塞。
            if (result.valid) {
                Log::instance().recordPerceptionData(result);
                Log::instance().recordTrackingData(result);
                tcs::RobotController::State st;      // 单 yaw 构型状态
                bsy::RobotState st_bsy;              // 大小 yaw 构型状态
                rgr::RobotState st_rgr;              // roll_gimbal 构型状态
                tcs::RobotController* rc = nullptr;
                {
                    std::lock_guard<std::mutex> lock(rc_mtx);
                    if (yaw_mode == YawMode::ROLL_GIMBAL) {
                        if (rgr_adapter) st_rgr = rgr_adapter->state();
                    } else if (yaw_mode == YawMode::BIG_SMALL) {
                        if (bsy_adapter) st_bsy = bsy_adapter->state();
                    } else {
                        rc = robot_controller.get();
                        if (rc) st = rc->getState();
                    }
                }
                BallisticRequest req;
                req.st = st;
                req.st_bsy = st_bsy;
                req.st_rgr = st_rgr;
                req.rc = rc;
                req.result = std::make_unique<PipelineResult>(std::move(result));
                req.ctx = std::make_unique<OutputContext>();  // 输出上下文：本线程创建并逐级转发，
                                                              // 弹道线程填入当帧预测结果（predict_result）
                ballistic_slot.publish(std::move(req));
                fps.tick();
                pipeline_fps.store(fps.fps(), std::memory_order_relaxed);
                // 看门狗喂狗：以「流水线真正产出了有效帧」为健康信号——相机断流、
                // 队列停滞、阶段线程死锁都会让这里停止推进，看门狗据此重启进程组
                WatchdogFeed::instance().tick();
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        t2_done.store(true, std::memory_order_release);
    });

    // ── 弹道解算循环线程 ──
    // 循环取弹道缓冲位中的请求处理（弹道解算），并给每一个输出模式的缓冲位填入；
    // 缓冲位空则等待，有数据即处理（不设帧率上限，最新请求覆盖未消费的旧请求）。
    // 所需时间戳直接取最新 shared_frame_timestamp。
    std::thread ballistic_thread([&]() {
        FrameRateCounter fps(60);
        BallisticRequest req;
        while (ballistic_slot.take(req)) {
            if (req.result) {
                // ── 弹道解算：目标预测器（Predictor）已由两条流水线在输出结果
                //    时组装完成并随 PipelineResult 输出（result.predictor：预测
                //    函数快照 + 来源标注 + 快照时间戳 + 屏蔽索引），此处直接调
                //    SequencePredictor::predict —— 内部依据来源自动选择目标策略
                //    （Armor→NEAREST / PowerRune→LOWEST_Z）、跳过屏蔽的瞄准点、
                //    在来源切换时重置其自身状态；当帧预测结果写入 OutputContext
                //    供输出模式消费 ──
                //    predictor_valid == false（本帧无可用目标预测器）时调
                //    invalidate() 重置 SequencePredictor 内部状态；
                //    predict_result 保持默认无效 → 输出模式进入保持模式。
                const TimePoint timestamp = shared_frame_timestamp.load(std::memory_order_acquire);
                req.ctx->yaw_mode = yaw_mode;
                if (yaw_mode == YawMode::BIG_SMALL) {
                    // 新构型：写当帧控制器状态快照（供云台输出/可视化），并用大小 yaw
                    // 状态包版本解算（逐预测点的大 yaw 关节角取自该包里的 MPC 预测序列）
                    req.ctx->bsy_state = req.st_bsy;
                } else if (yaw_mode == YawMode::ROLL_GIMBAL) {
                    // roll_gimbal：写当帧状态快照，并用 roll_gimbal 状态包版本解算
                    // （逐预测点的大 yaw 关节角取自子模组 predicted_angle 的大 yaw 分量）
                    req.ctx->rgr_state = req.st_rgr;
                }
                // 弹速取 main 维护的电控遥测最新值（不再由 SequencePredictor 从状态包读取；
                // 该值恒为合法值，见 common/McuTelemetry.h）
                const McuTelemetry::Snapshot mcu = mcu_telemetry.load();
                if (req.result->predictor_valid) {
                    if (yaw_mode == YawMode::ROLL_GIMBAL) {
                        req.ctx->predict_result = sequence_predictor.predict(
                            req.st_rgr, req.result->predictor, timestamp, mcu.bullet_velocity);
                    } else if (yaw_mode == YawMode::BIG_SMALL) {
                        req.ctx->predict_result = sequence_predictor.predict(
                            req.st_bsy, req.result->predictor, timestamp, mcu.bullet_velocity);
                    } else {
                        req.ctx->predict_result = sequence_predictor.predict(
                            req.st, req.result->predictor, timestamp, mcu.bullet_velocity);
                    }
                } else {
                    sequence_predictor.invalidate();
                }

                Log::instance().recordPredictData(*req.result, *req.ctx, timestamp);

                // 只填充云台缓冲位（级联顺序：弹道 → 云台 → 可视化）。
                // 完整结果随请求转发：gimbal 模式未开启时云台线程短路直通，
                // 开启时在 GimbalOutput::update 处理完后再转发给可视化缓冲位。
                GimbalRequest greq;
                greq.gimbal = findGimbal();
                greq.result = std::move(req.result);
                greq.rc = req.rc;
                greq.ctx = std::move(req.ctx);
                gimbal_stage.slot.publish(std::move(greq));
            }
            fps.tick();
            ballistic_fps.store(fps.fps(), std::memory_order_relaxed);
        }
    });

    // ── 云台输出循环线程（必建的级联级，启动时无条件创建，随后不销毁）──
    // 消费云台缓冲位中的请求：
    //  - gimbal 模式开启（req.gimbal 非空）：先调用 GimbalOutput::update
    //    （发送控制序列），处理完后再把完整结果转发给可视化缓冲位；
    //  - gimbal 模式未开启（req.gimbal 为空）：短路直通——跳过云台处理，
    //    直接把完整结果转发给可视化缓冲位（可视化级联在云台之后）。
    ensureGimbalThread = [&]() {
        if (gimbal_stage.thread) return;
        gimbal_stage.thread = std::make_unique<std::thread>([&]() {
            FrameRateCounter fps(60);
            GimbalRequest req;
            while (gimbal_stage.slot.take(req)) {
                if (req.gimbal) {
                    // GimbalOutput 读取 result.valid 与 ctx.predict_result（当帧预测
                    // 序列/瞄准点）；完整结果仍需转发给可视化，故此处也传完整结果
                    req.gimbal->update(*req.result, nullptr, *req.ctx);
                    fps.tick();
                    gimbal_stage.fps.store(fps.fps(), std::memory_order_relaxed);
                } else {
                    // gimbal 未开启：不处理（短路），帧率显示 N/A
                    gimbal_stage.fps.store(0.0, std::memory_order_relaxed);
                }
                // 级联：云台处理完（或未开启短路直通）后，转发给可视化缓冲位
                // （记录本帧 gimbal 模式开关状态，供可视化按 fire_out 首元素着色）
                if (req.ctx) req.ctx->gimbal_enabled = (req.gimbal != nullptr);
                VisualizeRequest vreq;
                vreq.result = std::move(req.result);
                vreq.rc = req.rc;
                vreq.ctx = std::move(req.ctx);
                visualize_stage.slot.publish(std::move(vreq));
            }
        });
    };

    // ── 可视化输出循环线程（模式首次开启时创建，随后不销毁）──
    // drawOverlay、imshow 与按键读取等窗口相关操作均在本线程；
    // 无请求时仍持续泵窗口（tryTake 非阻塞），保证按键响应。
    ensureVisualizeThread = [&]() {
        if (visualize_stage.thread) return;
        visualize_stage.thread = std::make_unique<std::thread>([&]() {
            VisualizationControls controls;
            controls.open();
            VisualizeRequest cached;
            std::shared_ptr<VisualizeOutput> render_owner;
            FrameRateCounter fps(60);
            cv::Mat to_show;           // 复用显示缓冲，HUD 不写入缓存帧
            cv::Mat last_display;      // 最近渲染画面（可视化开启时显示 + 覆盖层）
            cv::Mat last_raw_frame;    // 最近原始帧（可视化关闭时窗口显示原始画面）
            PipelineResult::QueueSizes last_qs;
            while (!t1_done.load(std::memory_order_acquire) && g_running) {
                // 取可视化缓冲位（非阻塞；窗口泵不因无请求而停顿）
                VisualizeRequest req;
                const bool got = visualize_stage.slot.tryTake(req);
                const std::shared_ptr<VisualizeOutput> vis = findVisualize();
                const bool owner_changed = render_owner != vis;
                if (owner_changed) {
                    if (render_owner) render_owner->closePowerRuneFitWindow();
                    render_owner = vis;
                    last_display.release();
                }
                if (vis) {
                    vis->setArmorOptions(controls.options);
                    vis->setPowerRuneOptions(controls.power_rune);
                    vis->setCommonOptions(controls.common);
                }
                if (got && req.result) {
                    last_qs = req.result->queue_sizes;
                    last_raw_frame = req.result->frame;
                    cached = std::move(req);
                }
                PipelineMode current_mode;
                {
                    std::lock_guard<std::mutex> lock(pipeline_mtx);
                    current_mode = active_pipeline->mode();
                }
                if (vis) {
                    const bool fit_active = current_mode == PipelineMode::POWER_RUNE &&
                                            controls.power_rune.fit_window;
                    if (!vis->syncPowerRuneFitWindow(fit_active) && fit_active) {
                        controls.setPowerRuneFitWindow(false);
                        vis->setPowerRuneOptions(controls.power_rune);
                    }
                }
                const bool matching_frame = cached.result &&
                    (current_mode == PipelineMode::ARMOR ? cached.result->armor.valid
                                                       : cached.result->power_rune.valid);
                if (vis && cached.ctx && matching_frame &&
                    (got || controls.changed || owner_changed)) {
                    vis->update(*cached.result, cached.rc, *cached.ctx);
                    last_display = vis->display();
                    if (got) {
                        fps.tick();
                        visualize_stage.fps.store(fps.fps(), std::memory_order_relaxed);
                    }
                }
                controls.changed = false;
                controls.show(vis != nullptr, current_mode == PipelineMode::ARMOR);

                // 在干净副本上绘制 HUD，避免覆盖层累积到缓存的像素上。
                const bool vis_active = vis && matching_frame && !last_display.empty();
                (vis_active ? last_display : last_raw_frame).copyTo(to_show);
                if (!to_show.empty()) {
                    if (vis_active) {
                        // 构型状态：窗口帧率行/串口信息块按当前构型显示（单 yaw 传 nullptr）
                        bsy::RobotState bsy_st = (yaw_mode == YawMode::BIG_SMALL)
                                                     ? bsyStateSnapshot() : bsy::RobotState{};
                        rgr::RobotState rgr_st = (yaw_mode == YawMode::ROLL_GIMBAL)
                                                     ? rgrStateSnapshot() : rgr::RobotState{};
                        drawOverlay(to_show, active_pipeline->name(), outputNames(),
                                    pipeline_fps.load(std::memory_order_relaxed),
                                    ballistic_fps.load(std::memory_order_relaxed),
                                    gimbal_stage.fps.load(std::memory_order_relaxed),
                                    visualize_stage.fps.load(std::memory_order_relaxed),
                                    robotControllerPtr(),
                                    (yaw_mode == YawMode::BIG_SMALL) ? &bsy_st : nullptr,
                                    (yaw_mode == YawMode::ROLL_GIMBAL) ? &rgr_st : nullptr,
                                    vis ? &vis->tree() : nullptr,
                                    cached.ctx ? &cached.ctx->bsy_sent : nullptr,
                                    cached.ctx ? &cached.ctx->rgr_sent : nullptr,
                                    shared_frame_timestamp.load(std::memory_order_acquire),
                                    last_qs, backlog_delay.extraDelaySeconds(), controls.common);
                    }
                    cv::imshow("Unified Auto-Aim", to_show);
                }
                int key = cv::waitKey(1) & 0xFF;
                if (key == 'q' || key == 'Q' || key == 27) {
                    t1_done.store(true, std::memory_order_release);
                    break;
                } else if (key == '1') {
                    switchPipeline(PipelineMode::ARMOR);
                } else if (key == '2') {
                    switchPipeline(PipelineMode::POWER_RUNE);
                } else if (key == 'n') {
                    // 全部关闭（窗口保留，仅显示原始画面）
                    std::shared_ptr<VisualizeOutput> vis_to_close;
                    {
                        std::lock_guard<std::mutex> lock(output_mtx);
                        for (auto& m : output_modes) {
                            if (m->type() == OutputMode::VISUALIZE) {
                                vis_to_close = std::static_pointer_cast<VisualizeOutput>(m);
                            }
                        }
                        output_modes.clear();
                    }
                    // 可视化全部关闭：同步关闭 Armor XY 平面窗口
                    if (vis_to_close) {
                        vis_to_close->closeArmorXYWindow();
                    }
                    std::cout << "[main] Output modes: " << outputNames() << std::endl;
                } else if (key == 'c') {
                    controls.open();
                } else if (key == 'v') {
                    // 开关可视化：关闭后窗口仅显示原始画面，热键始终可用，可随时恢复
                    toggleOutput(OutputMode::VISUALIZE);
                } else if (key == 'g') {
                    toggleOutput(gimbal_mode);
                }
                if (!got) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            if (render_owner) render_owner->closePowerRuneFitWindow();
            controls.close();
        });
    };

    // ── 启动：云台线程是必建的级联级（可视化级联在其后），先无条件创建 ──
    ensureGimbalThread();
    // ── 创建初始输出模式（首次开启某模式时创建对应循环线程）──
    makeOutputs(opt.output);

    input_thread.join();
    process_thread.join();

    // 停止各阶段循环线程：按数据流上游 → 下游顺序（弹道 → 云台 → 可视化），
    // 先停上游再停下游；stop() 唤醒阻塞的 take() 使线程退出，随后 join。
    // 云台线程在启动时无条件创建（必建级联级），可视化线程仅在可视化模式
    // 开启过时存在。
    ballistic_slot.stop();
    ballistic_thread.join();
    if (gimbal_stage.thread) {
        gimbal_stage.slot.stop();
        gimbal_stage.thread->join();
    }
    if (visualize_stage.thread) {
        visualize_stage.slot.stop();
        visualize_stage.thread->join();
    }
    // 停止电控遥测线程（它只读控制器状态，必须先于控制器析构；空转时也能立即退出）
    telemetry_stop.store(true, std::memory_order_release);
    telemetry_thread.join();
    control_log_stop.store(true, std::memory_order_release);
    control_log_thread.join();
    if (auto* rc = robotControllerPtr()) {
        Log::instance().recordControlData(*rc, true);
        Log::instance().recordMcuData(*rc, true);
        Log::instance().recordImuData(*rc, true);
    }
    // roll_gimbal 控制器：闭环回到接管姿态并确认静止后交还设备（幂等；仿真模式只停止线程）
    if (rgr_adapter) rgr_adapter->stop();

    std::cout << "\nExiting." << std::endl;
    if (recorder) {
        recorder->close();   // 写视频尾并关闭信息文件（幂等）
        if (recorder->spaceExhausted()) {
            std::cout << "[main] 注意：录制因剩余空间不足而提前停止。" << std::endl;
        }
    }
    if (camera) camera->stop();
    // 停止推理进程管理器（幂等）：lazy 模式停止全部由管理器启动的推理进程并等待
    // 后台切换线程结束；非 lazy 模式仅回收本管理器强制重启后持有的进程。
    infer_manager->shutdown();
    // robot_controller 析构时自动停止串口线程与 MPC 后台发送线程
    cv::destroyAllWindows();
    // 停止看门狗上报线程（幂等；未启用时为空操作）
    WatchdogFeed::instance().stop();
    return 0;
}
