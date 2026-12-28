// RobotConfig.h — 全局参数配置（机器配置文件，config/robots/*.yaml）
//
// config 读取规则（v2）：
//   config/selector.yaml          —— 机器配置选择器（仅含 active_config 一个条目）
//   config/robots/<active_config>.yaml —— 当前机器的完整参数（如 Infantry1.yaml）
// RobotConfig::instance() 先读选择器再加载对应机器配置文件；切换机器只需修改
// selector.yaml 的 active_config，无需改代码或重新编译。
//
// ⚠ 重要约定（给后续修改者）：机器配置文件中的所有参数均为必填，本文件及
//   RobotConfig.cpp 中不设任何默认值/回退值——缺段或缺字段时 RobotConfig::load
//   直接抛出异常退出，绝不静默采用默认值。
//   **唯一例外**：common.big_small_yaw 下按 yaw 构型分为 single / big_small / roll_gimbal 三支，
//   只需填写当前 mode 对应的那一支（其他支可整段省略——各构型的参数互不通用，
//   写没用到的那一份纯属冗余）；当前构型那一支内部的字段依旧全部必填。
//   **第二处例外**：common.sentry_controller 下，总开关 enabled 必填，其余字段
//   仅当 enabled = true 时必填（关闭时可整段省略，代码不读取、不校验）。
//   新增配置项时必须同步：
//   1) 在 config/robots/<active_config>.yaml 对应段中添加字段并写明含义；
//   2) 在 RobotConfig.h 对应结构体中添加成员（无默认初始化）；
//   3) 在 src/common/RobotConfig.cpp 中通过 requireScalar 等读取。
//
// 机器配置文件顶层分为四个大类：
//   - common      ：两个流水线共用的参数（tf 偏移 / 相机内参 / 弹道 / MPC / 输入控制器 /
//                    min_delay_seconds 等；其中 common.big_small_yaw 决定云台构型
//                    （single = 单 yaw / big_small = 大/小双 yaw / roll_gimbal = 大/小双 yaw +
//                    锁定 roll）并提供对应控制器参数与大小 yaw 拆分器参数，见 YawMode）
//   - armor     ：Armor 流水线独占参数（推理模型 / 批量 / 观测丢失超时 /
//                   OutpostESEKF 与 SuperPower EKF 滤波参数 / 自适应 ROI）
//   - power_rune  ：PowerRune 流水线独占参数（推理模型 / NMS / 阈值 / 批量）
//   - mcu_telemetry：电控遥测（弹速 / 颜色）的合法初始值 + 是否用控制器实时值覆盖
//                    （main 的遥测线程写入 common/McuTelemetry.h 的 McuTelemetry）
//
// 相机内参与畸变系数两流水线共用，但分为两套按输入模式自动选择
// （common.input_mode 下）：
//   - input_mode.camera_mode ：--input camera（实机相机，含 IP/曝光/增益/extra_info_delay）
//   - input_mode.video_mode  ：--input video / interactive（录制视频 / 交互图片）
#ifndef ROBOT_CONFIG_H
#define ROBOT_CONFIG_H

#include <cstdint>
#include <stdexcept>
#include <string>
#include <array>
#include <vector>

#include <opencv2/opencv.hpp>

// yaw 构型（config: common.big_small_yaw.mode；**初始化时定型，运行中不可切换**）：
//   SINGLE    ：单 yaw（旧，TorqueController 子模组）：chassis -> yaw -> pitch -> ...
//   BIG_SMALL ：大/小双 yaw（TorqueControllerForBigSmallYaw_v2 子模组）：
//               chassis -> yaw_big -> yaw_small -> pitch -> ...
//   ROLL_GIMBAL：大/小双 yaw + 锁定 roll（TorqueControllerForRollGimbal 子模组）：
//               chassis -> yaw_big -> roll(锁定) -> yaw_small -> pitch -> ...
// 构型决定变换树节点结构、ExtraInputInfo 使用哪一包关节角、瞄准解算几何与输出模式，
// 因此两边（树 / 输入信息 / 状态包）都按本构型只填自己那一包，另一包整体置 NaN，
// 越界调用（如单 yaw 下调 setYawBig）直接抛出异常，绝不静默混用。
// BIG_SMALL 与 ROLL_GIMBAL 两种双 yaw 构型共用 ExtraInputInfo 的 big_small 包。
enum class YawMode {
    SINGLE      = 0,
    BIG_SMALL   = 1,
    ROLL_GIMBAL = 2,
};

class RobotConfig {
public:
    // 变换树各节点相对其父节点的固定偏移（单位：米）。
    // ⚠ 两个 yaw 构型的 tf 分支**内容不同**（见 BigSmallYawParams）：
    //   single 分支：只需 yawJointZOffset（yaw 关节）+ 其余公共偏移，
    //                smallYawOffset* 不存在（该构型没有小 yaw 轴）；
    //   big_small 分支：yawJointZOffset 表示**大 yaw**关节沿 z 的偏移，
    //                并额外需要 smallYawOffset*（小 yaw 轴相对大 yaw 轴的偏移，大 yaw 系）。
    struct TfOffsets {
        float yawJointZOffset;  // yaw 关节沿 z 轴偏移（相对 chassis；big_small 下为大 yaw 关节）
        float pitchJointYOffset;  // pitch 关节沿 y 轴偏移（相对 yaw 旋转中心）
        float imuOffsetX, imuOffsetY, imuOffsetZ;          // imu 相对 head
        float cameraOffsetX, cameraOffsetY, cameraOffsetZ;  // camera 相对 head
        float muzzleOffsetX, muzzleOffsetY, muzzleOffsetZ;  // muzzle 相对 head
        // ── 仅 big_small 分支必填：小 yaw 轴相对大 yaw 轴的偏移（**大 yaw 系**，米）──
        // **机械几何**：作为变换树里 yaw_small 节点相对 yaw_big 节点的位置。
        // ⚠ 动力学模型（dm::Params）的 Dx/Dy 是**辨识量**，另有配置，不要用这里的值替换。
        float smallYawOffsetX = 0.0f;
        float smallYawOffsetY = 0.0f;
        float smallYawOffsetZ = 0.0f;
    };

    // 相机参数（分辨率 + 内参 + 畸变；相机模式额外含 IP/曝光/增益/extra_info_delay）
    // ⚠ 给后续修改者：本结构体所有字段均无默认值，必须由机器配置文件提供：
    //   - 相机模式（common.input_mode.camera_mode）必填 device_ip / net_ip /
    //     exposure / gain / rotate_180 / extra_info_delay；
    //   - 视频/交互模式（common.input_mode.video_mode）必填 test_max_fps；
    //   - 两模式均必填 resolution / camera_matrix / dist_coeffs。
    //   缺任一字段 RobotConfig::load 直接抛出异常退出，解析见 src/common/RobotConfig.cpp。
    struct CameraParams {
        std::string deviceIp;   // 相机设备 IP（相机模式必填）
        std::string netIp;      // 本机网口 IP（相机模式必填）
        float exposure;         // 曝光时间（微秒，相机模式必填）
        float gain;             // 增益（相机模式必填）
        bool rotate180;         // 相机图像旋转 180°（相机模式必填，其他模式关闭）
        int width, height;      // 图像分辨率（像素）
        cv::Mat cameraMatrix;       // 3x3 CV_64F 内参矩阵
        cv::Mat distCoeffs;         // Nx1 CV_64F 畸变系数
        // 相机输入模式（CameraInputMode）extra_info 延迟（秒）：
        // 后台线程持续采样 tcs::RobotController::getState()，返回给流水线的 extra_info
        // 为相对当前时刻 extra_info_delay 前的队头数据（0.0 = 最新状态）。
        // 相机模式必填（config: extra_info_delay）。
        double extraInfoDelay;
        // 测试最大帧率（视频/交互模式必填，config: test_max_fps）：开启后
        // VideoInputMode 的 getFrameDelay() 返回 0（不做按视频帧率的节流），
        // 用于测量视频输入 + 流水线的最大帧数/FPS。
        bool testMaxFps;
    };

    // 云台角度解算参数
    // 注：弹速不在此段——其初始值与更新开关见顶层 mcu_telemetry 段
    //     （McuTelemetryParams；运行时由 main 电控遥测最新值覆盖）。
    struct GimbalParams {
        double bulletDiameter;      // 弹丸直径（米）
        double bulletMass;          // 弹丸质量（kg）
        double integrationStep;     // 弹道积分步长（秒）
        double distanceThreshold;   // 弹道最近点距离阈值（米）
        double distanceIterateThreshold;  // 迭代触发阈值（米）
        double stopZ;               // 弹道计算截止高度（world 系，米）
        float  pitchMin;            // pitch 搜索下界（弧度）
        float  pitchMax;            // pitch 搜索上界（弧度）
        float  pitchSearchStep;     // pitch 粗搜索步长（弧度）
    };

    // 预测弹道解算参数
    struct PredictedBallisticParams {
        double extraPredictTime;      // 额外预测时间（秒）
        int    maxIterations;         // 飞行时间迭代上限
        double timeErrorTolerance;    // 迭代提前停止的时间误差容差（秒）
    };

    // tcs::RobotController（TorqueController 子模组）构造参数
    struct RobotControllerParams {
        bool   fixedYaw = false; // 操作手控制 yaw，视觉仅控制 pitch
        double outputTorqueLimit() const { return fixedYaw ? 0.0 : maxTorque; }
        bool   sequenceMode;     // 序列输入模式
        bool   yawTorqueOnlyMode; // 仅力矩控制模式（yaw_torque_only_mode 开关）：
                                  // true 时 MCU 仅接收 yaw 力矩控制（不再发送角度/速度目标），
                                  // false 时正常发送角度/速度目标（见 McuMpcController::set）
        double dtControl;        // 控制周期（秒）
        int    mpcPredN;         // MPC 预测步数
        double J;                // yaw 轴转动惯量
        double tauC;             // 库仑摩擦
        double b;                // 粘滞摩擦系数
        double tauD;             // 常数扰动
        double maxTorque;        // 最大力矩（N·m）
        double maxTorqueRate;    // 最大力矩变化率（N·m/s）
        double Q;                // MPC 状态代价
        double R;                // MPC 控制代价
        double Rd;               // MPC 控制变化率代价
        int    maxIter;          // MPC 迭代上限
        double integralGain;     // yaw 力矩积分补偿比例系数
        double smoothEps;        // 位置跟踪误差平滑绝对值常数 a（代价 = Q*sqrt(err²+a)，
                                 // 很小的正数，子模组默认 1e-6；|err| ≫ √a 时 ≈ |err|，
                                 // err = 0 附近连续可导）
        bool   imuMountFlip;     // IMU 是否绕 Y 轴旋转 180° 反装（true = 反装，启用
                                 // 运行时安装补偿；false = 标准安装）。补偿在 IMU 接收
                                 // 回调内完成，融合与对外数据均为补偿后的坐标系。
        // ── MCU 数据线性映射标定参数（tcs::McuDataPreprocessor::LinearParams，当前标定默认值）──
        double sendPitchScale;   // imu_euler_pitch → pitch_target_angle（发送）
        double sendPitchOffset;  // 发送偏移
        double recvPitchScale;   // mcu_pitch_angle → imu_euler_pitch（接收）
        double recvPitchOffset;  // 接收偏移
        double yawScale;         // mcu yaw_angle 原始值 → rad 的缩放系数
                                 // （子模组默认 2π/8192 ≈ 7.669904e-4；旧子模组为原始值直通）
        bool   yawUnwrapEnabled; // true：把单圈 yaw_angle 解卷绕为连续多圈值；
                                 // false：单圈值直通
        // ── pitch 输出限幅（tcs::McuDataPreprocessor::PitchLimitParams）──
        // processSend 先按 send_pitch_scale/offset 线性映射，enabled = true 时再把
        // 映射后的 pitch_target_angle clamp 到 [min, max]（弧度）。
        bool   pitchLimitEnabled; // 是否启用 pitch 输出限幅
        double pitchLimitMin;    // 限幅下限（弧度，仅 enabled = true 时生效）
        double pitchLimitMax;    // 限幅上限（弧度，仅 enabled = true 时生效）
    };

    // 预测序列参数（序列输入模式：预测序列生成与消费）
    struct PredictSequenceParams {
        int    predictionPoints;    // 预测点数：实际精确弹道解算的点数（M）
        int    interpolationRefine; // 插值细化倍数：相邻实际计算点之间细分的返回点间隔数（K）
                                    // 原划分序列点数 = (M-1)*K + 1，间隔恰为 dt_control
        int    exactLeadPoints;     // 前导精确点数（n）：在序列最前面拼接 n 个逐点精确弹道
                                    // 解算的前导点（不使用插值；0 表示关闭，行为与原版一致）。
                                    // 返回序列 = [前导精确点] + [原划分序列]，
                                    // 总返回点数 = (M-1)*K+1+n，精确解算点共 M+n 个。
                                    // 原划分首段（紧邻窗口 n+1..n+K-1）需要外推时参考点改用
                                    // items[n-1]（须与段左端点同目标，否则复制左端点），
                                    // 其余段仍用原规则。取值范围 n >= 0
        int    pitchSeqLead;        // m：pitch 序列提前数（必须小于总返回点数 (M-1)*K+1+n）
        int    fireSeqLead;         // o：fire 序列提前数
        double pitchBias;           // pitch 轴偏置（弧度）
        double yawBias;             // yaw 轴偏置（弧度）
        double fireAngleLowerLimit; // fire 判定角度阈值下限（弧度）
        double fireAngleLength;     // fire 判定弧长（米）
        double aimStickRatio;       // 瞄准点滞回幅度系数（无单位，>=0）：SequencePredictor
                                    // 在“慢目标”帧启用瞄准点滞回时，滞回量 =
                                    // aim_stick_ratio × (t=0 全部瞄准点到预测车体中心的
                                    // 平均距离)。0 = 关闭瞄准点滞回。
        double minRotationToleranceAngle;  // 旋转容差角下限（弧度，>=0）：fast_target 帧下
                                    // 每个预测瞄准点的旋转容差角 =
                                    // max(本值, fire_angle_length / 该点的旋转半径)
                                    // （旋转半径 = 中心位置−瞄准点 的 xy 投影长度）。
                                    // 半径很小时容差角趋于无穷，用本值兜底（同时给出
                                    // “最小可打角度窗口”）。
    };

    // ══════════════════════════════════════════════════════════════════════
    // yaw 构型与**构型相关参数**（config: common.big_small_yaw）
    //
    // ⚠ 配置约定（本工程唯一的例外，见 config/robots/*.yaml 文件头）：
    //   common.big_small_yaw 下按构型分为 single / big_small **两支**，
    //   **只需填写当前 mode 那一支**（另一支可以整段省略、不必写）；
    //   当前构型那一支内的字段依旧**全部必填**（缺字段直接抛出异常，不设代码默认值）；
    //   另一支若写了则同样严格校验（防止半截残留的自相矛盾配置）。
    //
    //   mode = single    → 只填 single 支：tf（单 yaw 链）+ robot_controller（tcs 子模组）
    //   mode = big_small → 只填 big_small 支：tf（含小 yaw 偏移）+ robot_controller
    //                      （tcbs 子模组：imu_location / dt_control / mpc_loop_period /
    //                        yaw_torque_only_mode_b,s / model / mpc / dual_yaw_mpc /
    //                        mcu_linear）+ joints（小 yaw 行程/回中）+ splitter
    //
    // 参数来源约定（Sentry1.yaml 即按此填写，取值 = 子模组 tools/control_demo.cpp
    // 及其调用链上用到的默认值）：
    //   - big_small.robot_controller.model      ↔ tcbs::dm::Params
    //   - big_small.robot_controller.mpc        ↔ tcbs::mpc::MPCController::Options
    //                                             （dt 取 dt_control）
    //   - big_small.robot_controller.dual_yaw_mpc ↔ tcbs::mpc::DualYawMpcController::Options
    //   - big_small.robot_controller.mcu_linear ↔ tcbs::com::McuDataPreprocessor::LinearParams
    //   - big_small.robot_controller.imu_location ↔
    //       tcbs::com::FullStrictPoseBuilder::ImuLocation（0 = ON_BIG_YAW / 1 = ON_HEAD）
    //   - big_small.robot_controller.dt_control / mpc_loop_period / sequence_mode /
    //     yaw_torque_only_mode_b,s ↔ tcbs::RobotController 构造实参与其 set() 实参
    //     （v2 起两个 yaw 的力矩模式位各自独立；积分开关是 set() 的运行期实参，
    //      由输出模式每帧传入，不在此配置）；
    //   - 小 yaw 轴相对大 yaw 轴的偏移只配置一处（big_small.tf.small_yaw_offset_*，
    //     **机械几何**，供变换树 yaw_small 节点用）；动力学模型里的 Dx/Dy 是辨识量，
    //     单独配置在 model 段（两者口径不同，禁止互相替代）；
    //   - big_small.joints 只保留小 yaw 行程与回中目标：v2 的 MPC 已无关节限位，
    //     它是**拆分器专用**参数；splitter.small_soft_limit_ratio 同为拆分器专用
    //     （软限位 = 硬限位向内收 (1−ratio)·行程）。
    // ══════════════════════════════════════════════════════════════════════
    struct BigSmallYawParams {
        YawMode mode;   // 构型开关（config: mode；single | big_small）

        // ── 单 yaw 构型分支（mode = single 时必填；big_small 下可整段省略）──
        struct SingleBranch {
            TfOffsets tf;                             // 变换树偏移（chassis -> yaw -> pitch -> head）
            RobotControllerParams robotController;    // tcs::RobotController 构造参数
        };
        SingleBranch single;
        bool singlePresent = false;   // 配置文件中是否写了 single 支（写了就严格校验）

        // ── 大小 yaw 构型分支（mode = big_small 时必填；single 下可整段省略）──
        // 对应子模组 TorqueControllerForBigSmallYaw_v2 的 tcbs::RobotController 构造参数
        // （imu_location / model / mpc / dual_yaw_mpc / mpc_loop_period / mcu_linear /
        //   sequence_mode）与其 set() 的整机参数（yaw_torque_only_mode_b,s）。
        struct BigSmallBranch {
            TfOffsets tf;   // 含 smallYawOffsetX/Y/Z（小 yaw 轴相对大 yaw 轴的偏移）

            // tcbs::RobotController 构造参数与整机模式位（**仅本构型使用**）
            struct RobotControllerParamsBS {
                // ── 构造期标量实参 ──
                bool   sequenceMode;   // 必须为 true（大/小 yaw 输出按序列下发）
                int    imuLocation;    // IMU 安装构型：0 = ON_BIG_YAW；1 = ON_HEAD
                                       // （tcbs::com::FullStrictPoseBuilder::ImuLocation）
                double dtControl;      // 控制周期（秒）：预测序列间隔 / MPC 步长
                                       // → MPCController::Options::dt
                double mpcLoopPeriod;  // McuMpcController 后台发送线程周期（秒）→ 构造实参
                // ── set() 的整机模式位（运行期每帧下发；v2 起两个 yaw 各自独立）──
                bool   yawTorqueOnlyModeB;   // 大 yaw：true = 仅力矩（电控不加位置/速度内环）
                bool   yawTorqueOnlyModeS;   // 小 yaw：同上
                // 注：积分补偿开关（integral_enable_b / _s）是 set() 的运行期实参，由云台输出
                //     模式每帧传入（本工程当前两轴传同一个值），**不在此配置**。

                // 双连杆动力学（tcbs::dm::Params；★ 该结构无默认构造，必须逐项显式给定）
                struct ModelParams {
                    // 连杆 b（大 yaw 侧）
                    double mb;      // 质量（kg）
                    double Ib;      // 绕质心转动惯量（kg·m²）
                    double Pbx;     // 质心在连杆 b 局部系的 x（m）
                    double Pby;     // 质心在连杆 b 局部系的 y（m）
                    // 连杆 s（小 yaw 侧）
                    double ms;      // 质量（kg）
                    double Is;      // 绕质心转动惯量（kg·m²）
                    double Psx;     // 质心在连杆 s 局部系的 x（m）
                    double Psy;     // 质心在连杆 s 局部系的 y（m）
                    // 关节偏移与重力场
                    // ⚠ Dx/Dy 是**动力学模型辨识量**（dm::Params 的关节 s 相对关节 b 的
                    //   平面偏移），与机械 tf 的小 yaw 轴偏移（smallYawOffsetX/Y，供变换树
                    //   用）**不是同一口径**——辨识把质量偏心等折算进了这两个量，因此按
                    //   子模组辨识别结果原样填写，不要用 tf 的机械值替换。
                    double Dx, Dy;  // 关节 s 相对关节 b 的平面偏移（m）
                    double gx, gy;  // 旋转平面内重力分量（m/s²）**初值**：运行期由
                                    // FullStrictPoseBuilder 反解出的实测值每步覆盖；
                                    // 底盘水平时二者恒为 0（重力全在 z 轴）。
                    // 摩擦
                    double fbc, fbv;  // 关节 b 库仑 / 粘滞摩擦系数
                    double fsc, fsv;  // 关节 s 库仑 / 粘滞摩擦系数
                    double lambda;    // 摩擦软符号系数（通常 100）
                    // 控制力矩通道增益（"下发指令值 → 实际电机力矩"的比例，N·m/指令单位）
                    double kb, ks;
                };
                ModelParams model;

                // MPC 求解器（tcbs::mpc::MPCController::Options；dt 取本结构的 dtControl）
                struct MpcParams {
                    int    n;          // 预测步数 N（>= 1）
                    // 每控制步的 RK4 子步数（[1, 4096]）：子步长 h = dt/refinement 必须
                    // 小到让 RK4 稳定地线性化库仑摩擦的刚性项，否则解析梯度会数值发散
                    // （表现为恒输出 0 力矩）；子模组 control_demo 的稳定取值为 16。
                    int    refinement;
                    int    maxIter;            // Ceres LBFGS 最大迭代次数
                    double maxTorqueB;         // 大 yaw tanh 软限幅（|τ_b| < 该值，N·m）
                    double maxTorqueS;         // 小 yaw tanh 软限幅（|τ_s| < 该值，N·m）
                    // ── 内层 loss 权重（均为该通道 N 步时间均值形式）──
                    double wPsiB, wPsiS;       // 世界方位角跟踪
                    double wDpsiB, wDpsiS;     // 世界角速度跟踪
                    double wTauB, wTauS;       // 力矩幅值
                    // ── 外层 L2 惩罚权重（作用在**预 tanh 力矩**上）──
                    // w_x_* 建议必须 > 0：把预 tanh 量约束在 tanh 线性区、保住解析梯度；
                    // w_dx_* 只惩罚相邻两步增量（v2 已无 max_torque_rate 硬限速）。
                    double wXB, wXS;
                    double wDxB, wDxS;
                    // 实测 gx/gy 是否真正送进动力学模型（默认 true = 使用重力；
                    // false = 对照模式，求解器内部恒按 (0,0) 处理）。
                    bool   useGravity;
                };
                MpcParams mpc;

                // 双级 yaw MPC 实车封装（tcbs::mpc::DualYawMpcController::Options；
                // 积分补偿两轴各自独立：累积量、增益、开关都分开）
                struct DualYawMpcParams {
                    double integralGainB;   // 大 yaw 积分补偿比例系数（>= 0）
                    double integralGainS;   // 小 yaw 积分补偿比例系数（>= 0）
                };
                DualYawMpcParams dualYawMpc;

                // MCU 数据线性映射（tcbs::com::McuDataPreprocessor::LinearParams）
                struct McuLinearParams {
                    double sendPitchScale, sendPitchOffset;   // 关节角 → 电控 pitch 目标值
                    double recvPitchScale, recvPitchOffset;   // 电控原始 pitch → 关节角
                    double recvBigYawScale, recvBigYawOffset;
                    double recvBigOmegaScale;
                    double sendBigYawScale, sendBigYawOffset;
                    double sendBigVelocityScale, sendBigTorqueScale;
                    double recvSmallYawScale, recvSmallYawOffset;
                    double recvSmallOmegaScale;
                    double sendSmallYawScale, sendSmallYawOffset;
                    double sendSmallVelocityScale, sendSmallTorqueScale;
                };
                McuLinearParams mcuLinear;
            };
            RobotControllerParamsBS robotController;

            // 小 yaw 关节行程与回中目标（rad）：**仅大小 yaw 拆分器使用**
            // （v2 的 MPC 已无关节限位，只对力矩做 tanh 软限幅；拆分器据此判断
            //  “小 yaw 是否已到限位、需要让大 yaw 无限幅跟进”）。
            struct JointParams {
                double smallMinAngle;     // 小 yaw 行程下界（非对称，例：-35°）
                double smallMaxAngle;     // 小 yaw 行程上界（例：+35°）
                double smallCenterAngle;  // 小 yaw 回中目标关节角（0 = 关节零位；
                                          // 非对称行程下 0 不是行程中心）
            };
            JointParams joints;

            // 大小 yaw 拆分器（common/BigSmallYaw/BigSmallYawSplitter）参数：
            // 软限位比例 + 大 yaw 平滑轨迹规划器（同时满足最大速度/加速度/加加速度限制；
            // 移植自子模组 python/scripts/trajectory_planner.py）
            struct SplitterParams {
                double smallSoftLimitRatio;     // 小 yaw 软限位比例，落在 (0, 1]：
                                                // soft = 行程端点向内收 (1−ratio)·总行程
                double plannerMaxVelocity;      // 大 yaw 平滑轨迹最大角速度（rad/s）
                double plannerMaxAcceleration;  // 最大角加速度（rad/s²）
                double plannerMaxJerk;          // 最大角加加速度（rad/s³）
                int    plannerSubsteps;         // 单步细化倍数（>= 1；1 = 与 Python 一致）
            };
            SplitterParams splitter;
        };
        BigSmallBranch bigSmall;
        bool bigSmallPresent = false;   // 配置文件中是否写了 big_small 支（写了就严格校验）

        // ── roll_gimbal 构型分支（mode = roll_gimbal 时必填；其他构型下可整段省略）──
        // 对应子模组 TorqueControllerForRollGimbal（tcrg::control::RobotController）：
        // 关节顺序与动力学链：chassis -> yaw_big(z) -> roll(y，机械锁定) -> yaw_small(z)
        // -> pitch(x) -> head。roll 锁定角在子模组内固定为 kCalibratedRoll。
        // 该分支的 tf 字段与单 yaw / big_small 分支**不同**（完整 3D 关节偏移 + roll 锁定角），
        // 因此独立定义；ExtraInputInfo 仍复用 big_small 包。
        struct RollGimbalBranch {
            struct TfOffsets {
                // 大 yaw 关节相对 chassis 的固定位置（米）
                float bigYawOffsetX, bigYawOffsetY, bigYawOffsetZ;
                // roll 关节相对大 yaw 的固定位置（米，大 yaw 系）
                float rollOffsetX, rollOffsetY, rollOffsetZ;
                // 运动学锁定 roll 角（rad，绕 y 轴；子模组返回底盘/关节与 TF roll 节点共用，须等于 kCalibratedRoll）
                double rollLockedAngle;
                // 小 yaw 关节相对 roll 的固定位置（米，roll 系）
                float smallYawOffsetX, smallYawOffsetY, smallYawOffsetZ;
                // pitch 关节相对小 yaw 的固定位置（米，小 yaw 系）
                float pitchOffsetX, pitchOffsetY, pitchOffsetZ;
                // head 系偏移（米；head = pitch 关节坐标系）
                float imuOffsetX, imuOffsetY, imuOffsetZ;
                float cameraOffsetX, cameraOffsetY, cameraOffsetZ;
                float muzzleOffsetX, muzzleOffsetY, muzzleOffsetZ;
            };
            TfOffsets tf;

            // tcrg::control::RobotController 构造与目标约束
            struct RobotControllerParams {
                std::string deviceName;   // 现场设备共享内存名（子模组 start(device)，如 /bcl_serial_comm）
                double dtControl;         // 目标序列间隔（秒），必须为 0.01（子模组固定 10 ms 点间隔）
                // 目标限位（子模组 field_limits）：小 yaw / pitch 为标定后的关节角目标范围。
                // 大 yaw 目标为世界系方位角（psi_b = base_yaw + 大 yaw 关节角，子模组按底盘
                // yaw 及其导数外推换算为关节目标），不设旋转角限位、可任意有限值。
                struct TargetLimits {
                    double smallYawMin, smallYawMax;
                    double pitchMin, pitchMax;
                };
                TargetLimits targetLimits;
            };
            RobotControllerParams robotController;

            // 小 yaw 关节行程与回中目标（rad）：仅拆分器使用（须落在目标限位内）
            struct JointParams {
                double smallMinAngle;
                double smallMaxAngle;
                double smallCenterAngle;
            };
            JointParams joints;

            // 大小 yaw 拆分器（bsy::BigSmallYawSplitter）参数
            struct SplitterParams {
                double smallSoftLimitRatio;
                double plannerMaxVelocity;
                double plannerMaxAcceleration;
                double plannerMaxJerk;
                int    plannerSubsteps;
            };
            SplitterParams splitter;
        };
        RollGimbalBranch rollGimbal;
        bool rollGimbalPresent = false;   // 配置文件中是否写了 roll_gimbal 支（写了就严格校验）
    };

    // 流水线缓冲队列与批量参数（config 各流水线段的 pipeline 子段）
    // 两条流水线结构相同（5 阶段 / 6 队列），各用各的一份配置。
    struct PipelineParams {
        // 6 个缓冲队列最大长度（[输入, 阶段间×4, 输出]）；队列满时新帧直接丢弃。
        // 须与流水线 NUM_QUEUES（=6）一致。
        std::array<int, 6> queueMaxSizes;
        int preprocessBatch;    // 阶段1 预处理最大批量
        int inferenceBatch;     // 阶段2 推理最大批量（须 ≤ inference.max_batch 与共享内存容量）
        int postprocessBatch;   // 阶段3 后处理最大批量
    };

    // Armor 流水线独占参数
    struct ArmorParams {
        std::string modelName = "0526";     // 0526 / 0726
        std::string modelPath;              // 所选模型的推理路径
        std::string device;                 // 推理设备
        int inputWidth;                     // YOLO 推理输入宽度（像素，须与模型输入一致）
        int inputHeight;                    // YOLO 推理输入高度（像素，须与模型输入一致）
        int maxBatch;                       // 推理最大批量（动态 batch 1..max_batch）
        int shmKey;                         // 共享内存 Key（推理进程通信，见 InferShm.h）

        // ── 类别处理（config: armor.inference.class_handling）──
        // 对模型直接检测出的类别（label 0~8）在解码（后处理）阶段做两步处理，
        // 顺序固定，先忽略后映射：
        //   ignore  —— 忽略列表：直接检测出的类别命中该列表时整条检测框被丢弃，
        //              等价于该类"从未被检测到"（不参与 NMS，也不进入下游
        //              stage4/stage5，不影响下游任何按 label 分类的逻辑）；
        //   mapping —— 映射列表：忽略过滤之后，类别命中键的物体把类别改为对应值。
        //              映射只做一次、不链式传递；映射结果即使落在 ignore 中也不会
        //              被再次忽略（忽略只对"直接检测出"的类别生效）。
        // 两个列表都可以为空（空 = 该步不生效，即当前默认行为）。
        struct ClassHandlingParams {
            std::vector<bool> ignore;   // 忽略类别位图（索引 = label；长度恒为类别数 9）
            std::vector<int>  mapping;  // 类别映射表（索引 = 原 label，值 = 新 label；长度恒为 9）
        };
        ClassHandlingParams classHandling;

        double observationLostTimeoutSec;   // 连续观测丢失多久后重置滤波器（秒）
        // 禁火阈值（秒，config armor.fire_observation_timeout，>= 0；0 = 关闭该保护）：
        // 每一类目标（label 0~5 各类 EKF / 6 前哨站 / 7~8 基地）各自记录**最近一次真正
        // 观测到该类实体**（滤波器收到并接受本类观测；仅惯性外推的帧不计入）的帧时刻；本帧
        // 所选目标距该时刻超过本阈值时，ArmorPerception::fire_forbidden = true，两个
        // 云台输出模式据此把该帧 fire 全置 false（只保持瞄准，不开火）。
        // 与 observation_lost_timeout 的区别：后者决定"何时不再有预测器"（保持模式），
        // 本项更早介入——预测器仍在惯性外推但不允许开火。
        double fireObservationTimeout;      // 距上次真实观测超过该时长即禁止开火（秒）
        PipelineParams pipeline;            // 缓冲队列长度 + 可批处理阶段批量

        // OutpostESEKF 误差状态扩展卡尔曼滤波参数
        struct EsekfParams {
            double positionNoise;           // 位置过程噪声（Q 位置块）
            double rotationNoise;           // 姿态过程噪声（Q 姿态块）
            double measurementNoise;        // 观测噪声（重投影误差 R）
            double orientationZRegNoise;    // 姿态 z 轴正则化观测噪声
            double dzNoise;                 // dz 偏移过程噪声（Q(7,7)/Q(8,8)）
            double dzSearchRange;           // dz 黄金分割搜索范围（米）
            double dzLimit;                 // dz 偏移限幅（米，|dz| 上限）
            double initPositionNoise;       // 初始化位置噪声系数（P 位置块）
            double initOrientationNoise;    // 初始化姿态噪声系数（P 姿态块）
            double initYawRateNoise;        // 初始化旋转速度不确定性（P(6,6)）
            double initDz2Noise;            // 初始化 dz2 不确定性（P(7,7)）
            double initDz3Noise;            // 初始化 dz3 不确定性（P(8,8)）
        };
        EsekfParams esekf;

        // SuperPower EKF（sp_ekf::ClassEKF，label 0~5 每类一个）滤波参数
        // （config: armor.super_power_ekf；字段与 ClassEKF::Params 一一对应，
        //  经 buildConfig 组装成原接口 YAML 配置节点下发）
        struct SuperPowerEkfParams {
            double observationLostTimeoutSec;     // 连续无观测多久后自动销毁内部目标（秒）
            double initialRadiusM;                // SP 普通四装甲初始半径（米）
            bool   jointUpdateEnabled;            // 双板（联合）观测更新开关
            int    minDetectCount;                // 最小识别帧数（DETECTING→TRACKING）
            int    maxTempLostCount;              // 临时失检最大帧数（超过转 LOST 重建）
            double maxDtSec;                      // 最大帧间隔（秒，超过视为时间不连续）
            int    armorNum;                      // 装甲板数量（普通四装甲=4）
            double angularVelocityFitWindowSec;   // 角速度拟合滑窗（秒）
            int    angularVelocityFitMinSamples;  // 角速度拟合最少样本数
            // 双板联合更新门控参数（config: armor.super_power_ekf.joint_update）
            double jointMaxNis;                     // 联合 NIS 门控阈值
            double jointMaxSecondaryPositionErrorM; // 副板最大位置误差门控（米）
            double jointMaxSecondaryAngleErrorRad;  // 副板最大角度误差门控（弧度）
            double jointMeasurementVarianceScale;   // 联合更新位置方差放大系数
            double jointAngleVarianceScale;         // 联合更新角度方差放大系数
        };
        SuperPowerEkfParams superPowerEkf;

        // Armor 目标选取滞回参数（config: armor.target_selection）
        //   stage5 目标级滞回：上一帧选中的目标（filter/label）在再次选取时获得
        //   固定优先度，避免距底盘原点相近的多个候选来回切换（与角速度无关）；
        //   慢目标（施密特触发器）阈值：目标自身角速度 |ω| 低于下阈值视为慢目标
        //   （瞄准点滞回允许），高于上阈值视为快目标，介于两阈值之间保持上一帧
        //   判定（施密特触发器防抖，无连续帧计数）。判定本身由
        //   SequencePredictor::predict 依据预测器下发的目标角速度（带正负）与其
        //   可用标志（Predictor::omega_valid）完成，本段只提供阈值；
        //   角速度不可用的目标（PowerRune / 基地 label 7/8 / EKF 未就绪：
        //   omega_valid = false，角速度填 0）不判定、不启用瞄准点滞回。
        struct TargetSelectionParams {
            double stage5StickPriorityM;      // stage5 目标级滞回固定优先度（米，>=0）
            double slowAngularVelocityLower;  // 慢目标施密特触发下阈值（rad/s，>=0）
            double slowAngularVelocityUpper;  // 慢目标施密特触发上阈值（rad/s，> lower）
            // ── 快目标（fast_target）施密特触发阈值（rad/s，两者均 > slow_angular_velocity_upper）──
            // 目标自身角速度 |ω| 高于 upper 判定为 fast_target（每个精确解算点
            // 改为瞄准各装甲板位于目标中心到 yaw 轴旋转中心连线上的位置，再按
            // 各装甲板实际中心瞄准夹角选择装甲板；火控数组额外做匀速旋转枪线
            // 判定），低于 lower 取消 fast_target，介于两者之间保持上一帧判定
            // （与慢目标同一套施密特防抖逻辑，判定同样在 SequencePredictor::predict
            // 内完成）；角速度不可用的目标（PowerRune / 基地 label 7/8 / EKF 未就绪）
            // 不判定、不进入 fast_target 分支。
            double fastAngularVelocityLower;  // 快目标施密特触发下阈值（rad/s，> slow upper）
            double fastAngularVelocityUpper;  // 快目标施密特触发上阈值（rad/s，> lower）
            // 装甲板选择时间偏置（秒，可正可负，0 = 不偏移）：仅在本帧为非快目标
            // 且慢目标锁存为 false 时生效。候选装甲板的 |中心瞄准夹角| ≤ π/2 筛选与
            // “muzzle 原点到预测瞄准点距离最小”判定，均改用预测函数在
            // c.predict_time + 本值 时刻给出的预测目标（车体中心与该装甲板位置）。
            double plateSelectionTimeBiasS;
        };
        TargetSelectionParams targetSelection;

        // ── 自适应 ROI（config: armor.roi）──
        // 按 stage5 锁定目标的距离截取 ROI（短边下限由 target_min_roi_short_side_px
        // 单独配置，可小于网络输入尺寸以放大目标），以提升远距离目标的 pose 关键点
        // 精度；无目标时全画面识别并每隔 l 帧额外扫描一个分块 ROI；有物体未锁定时
        // 截取包围全部物体的矩形放大 k 倍识别；使用 ROI 时每 n 帧同时识别全画面，
        // 全画面发现 ROI 外/边界上的物体则退回全画面至少 s 秒。所有 ROI 按网络输入
        // 尺寸比例截取并限制在原画面内，任一边长超过原画面时退回全画面。
        // 规划与视图决策见 ArmorRoiPlanner（include/Armor/ArmorRoiPlanner.h）。
        struct RoiParams {
            bool   enabled;             // 功能总开关（config: enabled）；false = 始终全画面
            double targetSpanM;         // 目标 ROI 覆盖的物理边长（米，目标距离处）
            int    targetMinRoiShortSidePx;  // 目标 ROI 短边下限（像素，>= 1）：与
                                            // target_span_m 换算出的需求尺寸取较大者
            int    monitorInterval;     // 使用 ROI 时每隔多少帧同时识别全画面（n，>= 1）
            double fullFrameHoldSec;    // ROI 外/边界识别到物体后全画面保持时长（秒，s，>= 0）
            int    scanInterval;        // 无目标时每隔多少帧额外识别一个分块 ROI（l，>= 1）
            int    tileOverlapPx;       // 分块 ROI 之间至少重叠的像素（m，>= 0 且小于输入短边）
            double bboxExpandFactor;    // 包围全部物体的矩形放大倍数（k，>= 1）
            int    boundaryMarginPx;    // ROI 边界判定的内缩像素（>= 0）
        };
        RoiParams roi;
    };

    // PowerRune 流水线独占参数
    struct PowerRuneParams {
        std::string modelPath;      // 推理模型路径
        std::string device;         // 推理设备
        int         inputWidth;     // YOLO 推理输入宽度（像素，须与模型输入一致）
        int         inputHeight;    // YOLO 推理输入高度（像素，须与模型输入一致）
        bool        manualNms;      // true: 无 NMS 原始输出，需手动 NMS
        float       confThreshold;  // 置信度阈值
        int         maxBatch;       // 推理最大批量
        int         shmKey;         // 共享内存 Key（推理进程通信，见 InferShm.h）
        PipelineParams pipeline;    // 缓冲队列长度 + 可批处理阶段批量

        // ── 第一级滤波 YAxisFilter（config: power_rune.y_axis_filter）──
        // 全部可调参数都由配置提供：类内不保留任何默认值（构造必须传 Params）。
        struct YAxisFilterParams {
            double alphaSlow;  // 轴倾斜（垂直方向）增益，推荐 0.01~0.05
            double alphaFast;  // 绕轴自旋（平行方向）增益，推荐 1.0
            double alphaPos;   // 位置更新增益，推荐 0.01~0.05
            double alphaOmega; // 角速度更新增益，推荐 0.01~0.1
            double alphaReg;   // 正则化增益（0 = 禁用）
            double jumpAngleThresholdRad;            // 跳变判定阈值（弧度）
            int    specialSearchRange;               // 特殊预测偏移搜索半范围（正常预测基准）
            int    specialSearchRangeWithPredictor;  // 以 RollPredictor 预测矩阵为基准时的搜索半范围
            double anomalyAbsLimit;                  // 异常值绝对值上限（NaN/±inf 同理视为异常）
            double posXyRadiusM;                     // 位置限位 xy 圆半径（米，>0 启用）
            double posZHalfRangeM;                   // 位置限位 z 半范围（米，>0 启用）
        };
        YAxisFilterParams yAxisFilter;

        // ── 第二级拟合预测 RollPredictor（config: power_rune.roll_predictor）──
        // 模型：BIG = r(t) = sign·(-a/ω·cos(ω(t+o_t)) + (c_lin - a)(t+o_t))，
        //       SMALL = sign·k(t+o_t)。
        // loose_fit = true 时 SMALL 一并最小二乘拟合斜率（不再固定 small_slope_fixed），
        // BIG 改用 loose 一组参数范围；false 时用 strict 一组。两套范围都写在本段。
        struct BigRangeParams {
            double aMin;      // config: a_min
            double aMax;      // config: a_max
            double omegaMin;  // config: omega_min
            double omegaMax;  // config: omega_max
        };
        struct RollPredictorParams {
            bool   looseFit;            // config: loose_fit
            double maxTimeWindowSec;    // 队列最长保留时间（秒）
            int    minDataPoints;       // 拟合所需最小数据点数
            double queueTimeThresholdSec;  // 队列时间跨度最小阈值（秒）
            int    correctionWindow;    // 修正偏置所用的最新数据点数
            double gridSearchIntervalSec;  // 两次完整网格搜索的最小间隔（秒，≤0 每帧搜索）
            int    visualizationSamples;   // 可视化拟合曲线的采样点数（仅影响绘图）
            int    ceresMaxIterations;     // Ceres 精化最大迭代次数
            double ceresFunctionTolerance; // Ceres 收敛的残差变化容差
            double bigLinearCoefficient;   // BIG 模型线性项系数（旧式中的 2.090）
            double bigOmegaStep;        // BIG 网格搜索 ω 步长
            double bigOtStep;           // BIG 网格搜索 o_t 步长
            double smallSlopeFixed;     // SMALL 固定斜率（不拟合时使用，旧式为 π/3）
            double unwrapThresholdRad;  // 相位连续化跨 ±π 跳变判定的半周期阈值（弧度）
            BigRangeParams strict;      // loose_fit = false 时使用
            BigRangeParams loose;       // loose_fit = true 时使用
        };
        RollPredictorParams rollPredictor;

        // ── 级联阈值（config: power_rune.cascade）──
        // 连接两级滤波/预测与上一级位姿的阈值。
        struct CascadeParams {
            double continuityThresholdSec;  // 帧间 dt 小于该值视为连续帧
            double rollRmseGate;            // RollPredictor 预测矩阵可用于特殊预测的 RMSE 门限
            double resetTimeoutSec;         // 连续无有效观测超过该秒数则重置两级滤波/预测器
        };
        CascadeParams cascade;

        // 预测点选取决策器（PredictedPointSelector，config: power_rune.target_selection）
        // 为每个靶点维护“未被观测 → 观测建立中 → 已观测到 → 临时丢失 → 未被观测”
        // 状态机；两个计时状态的阈值均在此配置。
        struct TargetSelectionParams {
            double establishDurationSec;  // a：ESTABLISHING → OBSERVED 需连续未被 mask 的秒数
            double lostTimeoutSec;        // b：TEMPORARILY_LOST → UNOBSERVED 需连续被 mask 的秒数
        };
        TargetSelectionParams targetSelection;
    };

    // ── 哨兵扫描控制器（可选功能，config: common.sentry_controller）──
    // 用途：哨兵长时间没有瞄准目标时自动进入“扫描模式”，让云台按设定规律运动
    //       （yaw 匀速旋转 + pitch 锯齿波往复），以便重新发现目标。两条流水线、
    //       两种 yaw 构型共用本段配置；是否生效还取决于当前 gimbal 输出模式
    //       （只有云台输出模式调用本功能，可视化/none 模式不产生控制序列）。
    //
    // ⚠ 字段必要性约定（本工程第二处“按开关决定字段是否必填”的例外，第一处是
    //   common.big_small_yaw 的 single / big_small 分支）：
    //   - enabled：**必填**（总开关）；
    //   - 其余字段：**仅当 enabled = true 时必填**（缺字段 / 非法值直接抛出异常）；
    //     enabled = false 时可整段省略这些字段，代码既不读取也不校验，两个云台
    //     输出模式保持原有行为（与未引入本功能时**完全一致**）。
    //   - 保持段 / 扫描段下发给电控的 auto_aim_enable 也由本段配置给出
    //     （hold_auto_aim_enable / scan_auto_aim_enable，见 holdAutoAimEnable /
    //     scanAutoAimEnable）；enabled = false 时该位仍按原行为恒为 0。
    struct SentryControllerParams {
        bool   enabled = false;   // 总开关（config: enabled，必填）
        // ── 以下仅在 enabled = true 时必需 ──
        double idleTimeoutSec = 0.0;          // 无有效预测持续多久后进入扫描模式（秒，>= 0）
        double yawScanAngularVelocity = 0.0;  // 扫描 yaw 角速度（rad/s，!= 0；正值 / 负值
                                              // = 两个相反的扫描方向）
        double yawScanMaxDeviation = 0.0;     // 扫描 yaw 目标相对本帧实测角度的最大偏离
                                              // （rad，> 0）：序列每点都按此限幅，防止
                                              // 下发序列把枪线甩出过远
        double pitchScanMin = 0.0;            // 扫描 pitch 下界（rad）
        double pitchScanMax = 0.0;            // 扫描 pitch 上界（rad，须 > pitch_scan_min）
        double pitchScanRiseTimeSec = 0.0;    // pitch 由下界线性升到上界的时间（秒，> 0）
        double pitchScanFallTimeSec = 0.0;    // pitch 由上界线性回落到下界的时间（秒，> 0）
                                              // （锯齿波周期 = 上升时间 + 回落时间）
        // 下发给电控的 auto_aim_enable（**两段分别配置**）：
        // 进入扫描前的保持段用 holdAutoAimEnable，扫描段用 scanAutoAimEnable。
        // 扫描段枪口按扫描轨迹运动，电控是否进入自瞄分支由本配置决定；保持段通常
        // 期望关闭。均为 bool，无额外取值校验（仅当 enabled = true 时读取与必填）。
        bool   holdAutoAimEnable = false;     // 保持段 auto_aim_enable（config: hold_auto_aim_enable）
        bool   scanAutoAimEnable = false;     // 扫描段 auto_aim_enable（config: scan_auto_aim_enable）
    };

    // ══════════════════════════════════════════════════════════════════
    // 电控遥测（config: mcu_telemetry；**顶层独立大项**）
    //
    // main 维护一个 common/McuTelemetry.h 的 McuTelemetry，由专门的遥测线程周期从
    // 控制器读取弹速与颜色并写入；本段配置这两个值的**合法初始值**，以及是否用
    // 控制器实时值覆盖：
    //   update = true  ：控制器报告有效数据时用实时值覆盖（默认行为）；
    //   update = false ：遥测线程不写该值，始终保持在 initial 配置的初值不变。
    // 所有字段必填（本工程无默认值约定）。
    struct McuTelemetryParams {
        // 弹速（config: mcu_telemetry.bullet_velocity）
        struct BulletVelocityParams {
            double initial;   // 合法初始弹速（m/s，须在 [min, max] 内；无控制器数据 /
                              // 不更新时使用）
            bool   update;    // true = 用控制器实时弹速覆盖；false = 始终保持 initial
            double min;       // 限位下限（m/s）：实测弹速先 clamp 到 [min, max]
            double max;       // 限位上限（m/s，须 > min）
            // 一阶低通滤波系数 α ∈ (0, 1]：v_new = α·v_limited + (1-α)·v_prev。
            // α = 1 等价于不滤波（直接取限位后的实测值）；α 越小越平滑、跟随越慢。
            // 滤波状态就是 McuTelemetry 当前的弹速值（初值 = initial）。
            double lowPassCoefficient;
        };
        BulletVelocityParams bulletVelocity;

        // 电控颜色标志位（config: mcu_telemetry.color）
        struct ColorParams {
            int  initial;     // 合法初始颜色（0~255，写入 McuTelemetry 时转 uint8_t）
            bool update;      // true = 用控制器实时颜色覆盖；false = 始终保持 initial
        };
        ColorParams color;
    };

    // 共用参数（两个流水线共享）
    struct CommonParams {
        // yaw 构型与**构型相关参数**（tf / 控制器参数 / 新构型模型与拆分器参数）。
        // ⚠ config 里只需填写当前 mode 那一支（见 BigSmallYawParams 与 yaml 文件头约定）。
        BigSmallYawParams bigSmallYaw;

        /// 当前构型（bigSmallYaw.mode）对应的 tf 偏移（另一支可能不存在，不读取）。
        /// ROLL_GIMBAL 有独立的 3D 关节偏移结构（RollGimbalBranch::TfOffsets），
        /// 调用方须按模式分支，本函数只服务 SINGLE / BIG_SMALL（越界调用抛出异常）。
        const TfOffsets& tf() const {
            if (bigSmallYaw.mode == YawMode::SINGLE) return bigSmallYaw.single.tf;
            if (bigSmallYaw.mode == YawMode::BIG_SMALL) return bigSmallYaw.bigSmall.tf;
            throw std::logic_error("RobotConfig::tf() 只适用于 single / big_small 构型；"
                                   "roll_gimbal 构型的 tf 在 common.big_small_yaw.roll_gimbal.tf");
        }
        /// 当前构型的控制周期（秒）：三构型语义相同（预测序列间隔 / MPC 步长 /
        /// 后台 loop 周期），取自该构型分支的 robot_controller.dt_control
        double dtControl() const {
            switch (bigSmallYaw.mode) {
                case YawMode::SINGLE:
                    return bigSmallYaw.single.robotController.dtControl;
                case YawMode::BIG_SMALL:
                    return bigSmallYaw.bigSmall.robotController.dtControl;
                case YawMode::ROLL_GIMBAL:
                    return bigSmallYaw.rollGimbal.robotController.dtControl;
            }
            throw std::logic_error("RobotConfig::dtControl(): 未知 YawMode");
        }
        /// 单 yaw 构型（tcs::RobotController）参数；构型不符时内部为空分支（不要读取）
        const RobotControllerParams& singleYawRobotController() const {
            return bigSmallYaw.single.robotController;
        }
        /// roll_gimbal 构型分支（chassis -> yaw_big -> 锁定 roll -> yaw_small -> pitch）
        const BigSmallYawParams::RollGimbalBranch& rollGimbalBranch() const {
            return bigSmallYaw.rollGimbal;
        }

        // 输入模式相机参数（common.input_mode）：两流水线共用，按输入模式自动选择
        struct InputModeParams {
            CameraParams cameraMode;    // 相机输入模式（--input camera，含 IP/曝光/增益/extra_info_delay）
            CameraParams videoMode;     // 视频/互动输入模式（--input video/interactive）
        };
        InputModeParams inputMode;

        // 推理进程启动策略（必填，config: common.infer_process_lazy）：
        // true: 仅启动当前流水线所需推理进程（按需启停，见 InferProcessManager）；
        // false: 启动时启动全部推理进程并后台闲置（launch_all.py 预启动）
        bool inferProcessLazy;

        // 推理卡死强制重启时限（秒，必填，config: common.infer_force_restart_timeout_sec）：
        // 推理客户端（InferShmClient）每次推理响应超时（2s）返回时，检测当前时间
        // 与上一次推理正常返回时间的间隔，超过该时限则判定推理进程卡死，调用
        // InferProcessManager::forceRestart 强制重启对应的推理进程（见 InferShmClient
        // 文件头注释）。0 = 关闭该功能。
        double inferForceRestartTimeoutSec;

        // 哨兵扫描控制器（可选功能，config: common.sentry_controller；见
        // SentryControllerParams 与 common/SentryController.h）。enabled = false 时
        // 两个云台输出模式保持原有行为。
        SentryControllerParams sentryController;

        // 队列积压自适应额外延迟（可选功能，见 BacklogAdaptiveDelay，v6 PID 式 PI）：
        // 开启后处理线程每次 tryPopFrame() 后统计除输出缓冲队列外各缓冲队列
        // 积压总数，以 targetBacklog 为目标做 PI 直接输出
        // （extra_delay = gainP*e + ∫gainI*e·dt，抗饱和，无 EMA、无速率上限），
        // 得到取帧线程的额外延迟。小量级增益下稳态无极限环震荡。
        // ⚠ 给后续修改者：本结构体所有字段均无默认值，必须由机器配置文件的
        //   common.backlog_adaptive_delay 段提供（缺段/缺字段时 RobotConfig::load
        //   直接抛出异常退出），解析见 src/common/RobotConfig.cpp，取值校验也在那里。
        struct BacklogAdaptiveDelayParams {
            bool   enabled;             // 功能总开关（config: enabled）
            double targetBacklog;       // 目标积压（设定点，>= 1，config: target_backlog）
            double maxExtraDelaySeconds; // 额外延迟上限（秒，config: max_extra_delay_seconds）
            double gainP;               // 比例增益，秒/单位积压 >= 0（config: gain_p）
            double gainI;               // 积分增益，秒/单位积压/秒 >= 0（config: gain_i）
        };
        BacklogAdaptiveDelayParams backlogAdaptiveDelay;

        GimbalParams gimbal;                    // 云台解算参数
        PredictedBallisticParams predictedBallistic;  // 预测弹道解算参数
        RobotControllerParams robotController;         // tcs::RobotController 构造参数
        PredictSequenceParams predictSequence;         // 预测序列参数
        double       minDelaySeconds;           // 两个流水线共用的提取帧最小延迟（秒）

        // 录制参数（必填段，config: common.recording；--record 开启录制时生效）
        // ⚠ 无默认值：output_dir / min_free_space_mb 必须由机器配置文件提供。
        struct RecordingParams {
            std::string outputDir;      // 录制输出目录（相对项目根目录或以 / 开头为绝对路径）
            int64_t minFreeSpaceBytes;  // 剩余空间阈值（字节，低于该值停止写入；
                                        // config 中为 MB，加载时换算）
        };
        RecordingParams recording;
    };

    CommonParams    common;      // 共用参数
    ArmorParams   armor;     // Armor 独占参数
    PowerRuneParams powerRune;   // PowerRune 独占参数
    McuTelemetryParams mcuTelemetry;  // 电控遥测初始值 / 更新开关（顶层独立大项）

    // 从指定 yaml 文件加载配置；文件缺失或格式错误抛出 std::runtime_error。
    static RobotConfig load(const std::string& yamlPath);

    // 懒加载单例：首次调用时经机器配置选择器 config/selector.yaml 定位并读取
    // 当前机器配置文件（config/robots/<active_config>.yaml）。
    static RobotConfig& instance();
};

#endif // ROBOT_CONFIG_H
