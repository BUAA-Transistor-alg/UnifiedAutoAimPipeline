#ifndef IINPUTMODE_H
#define IINPUTMODE_H

#include <opencv2/opencv.hpp>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <cstdint>
#include <string>

#include "common/RobotConfig.h"   // YawMode
#include "tcs/communication/McuDiagnostics.h"
#include "tcs/communication/ImuDiagnostics.h"

/**
 * @brief 与一帧图像绑定的额外信息（**按 yaw 构型分两包** + 共用底盘位姿）。
 *
 * ⚠ 给后续修改者（构型分离约定，避免静默错误）：
 *   - 单 yaw 构型（YawMode::SINGLE，config common.big_small_yaw.mode = single）
 *     与双 yaw 构型（YawMode::BIG_SMALL / YawMode::ROLL_GIMBAL）**关节角的物理含义完全不同**：
 *       SINGLE    ：仅一个 yaw 关节角（相对底盘），imu_euler 为“IMU 在头上”语义；
 *       双 yaw    ：大 yaw 关节角 θ_big（相对底盘）+ 小 yaw 关节角 θ_small（相对前一级），
 *                   imu_euler 为 IMU 欧拉角（ROLL_GIMBAL 下为子模组标定后的头部欧拉角）。
 *     BIG_SMALL 与 ROLL_GIMBAL **共用 big_small 包**（关节量语义一致；roll_gimbal 的 roll
 *     锁定角是配置常量，不在包内）。
 *     因此**两套信息分别打包**（single / big_small），**当前构型用哪一包就只填哪一包**，
 *     另一包**整体置 NaN**（默认构造即为 NaN）：下游任何按错包取值的代码都会立刻
 *     因为 NaN 暴露出来，避免用错语义的角度算出看似合理的姿态。
 *   - 底盘位姿（chassis_*）两构型语义相同（底盘在世界系下的位姿），共用，不打包。
 *   - 判断“本帧当前构型包是否可用”用 currentPackValid(mode)；取包用 currentPack(mode)。
 *
 * 各输入模式的填充规则：
 *   - 相机模式（CameraInputMode）：取帧同时刻控制器状态（单 yaw 构型 tcs::RobotController::
 *     State::strict / 大小 yaw 构型 tcbs 状态适配器 / roll_gimbal 构型 tcrg 状态适配器）填充
 *     当前构型包，底盘 xyz 填 0；
 *   - 视频模式（VideoInputMode）：录制文件 txt 解析；v2 记录只有单 yaw 包，
 *     v3 记录两包都有（未使用的一包记录为 NaN）；
 *   - 交互模式（InteractiveInputMode）：当前构型包全 0（无云台数据）。
 */
struct ExtraInputInfo {
    /// 日志模块分配的原始图像编号，随该帧输入信息传递到输出阶段。
    std::optional<std::uint64_t> diagnostic_frame_id;
    /// 与本次状态采样一起保存的原始 MCU 包，随相机延迟队列传递。
    std::optional<tcs::McuReceiveSample> diagnostic_mcu_sample;
    std::optional<tcs::ImuReceiveSample> diagnostic_imu_sample;
    std::optional<std::chrono::steady_clock::time_point> diagnostic_state_sampled_at;
    static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

    // ── 单 yaw 构型包（chassis -> yaw -> pitch -> head）──
    // 语义与 tcs::RobotController::StrictPose 一致（角度 wrap 到 (-π, π]，
    // 缺失数据以 0 参与），保证 R_imu = R_chassis·Rz(yaw_pos)·Rx(pitch_angle) 恒成立。
    struct SingleYawPose {
        double yaw_pos         = kNaN;   // yaw 关节角（相对底盘，wrap 后）
        double pitch_angle     = kNaN;   // pitch 关节角
        double imu_euler_yaw   = kNaN;   // IMU 原始欧拉角（IMU 装在头上）
        double imu_euler_pitch = kNaN;
        double imu_euler_roll  = kNaN;

        bool valid() const {
            return std::isfinite(yaw_pos) && std::isfinite(pitch_angle) &&
                   std::isfinite(imu_euler_yaw) && std::isfinite(imu_euler_pitch) &&
                   std::isfinite(imu_euler_roll);
        }
    };

    // ── 双 yaw 构型包（BIG_SMALL: chassis -> yaw_big -> yaw_small -> pitch -> head；
    //    ROLL_GIMBAL: chassis -> yaw_big -> roll -> yaw_small -> pitch -> head）──
    // BIG_SMALL：yaw_big_pos 为大 yaw 关节角（相对底盘，wrap 后）；chassis 为严格反解的
    // ZXY 底盘姿态。ROLL_GIMBAL：chassis 为子模组 R_G(λ,γ) 的 ZXY 欧拉角，
    // yaw_big_pos 为吸收关节角对应的世界大 yaw ψ_big = base_yaw + θ_big_吸收（TF yaw_big
    // 节点角），yaw_small_pos 为吸收小 yaw 关节角；world yaw 绕坡面法向。imu_euler 为 IMU 欧拉角
    // （BIG_SMALL 为原始包；ROLL_GIMBAL 为子模组标定后的头部欧拉角），不参与变换树/
    // 弹道/云台解算，只用于有效性判据、录制与显示。
    // roll_angle 仅 ROLL_GIMBAL 填写：**控制器运动学锁定 roll 角**（与子模组返回的底盘
    // 姿态、关节角在同一模型下解算；变换树 roll 节点每帧按该值更新）；BIG_SMALL 保持 NaN。
    struct BigSmallYawPose {
        double yaw_big_pos     = kNaN;   // BIG_SMALL：大 yaw 关节角 θ_big；ROLL_GIMBAL：世界大 yaw ψ_big
        double yaw_small_pos   = kNaN;   // 小 yaw 关节角 θ_small（相对前一级，wrap 后）
        double pitch_angle     = kNaN;   // pitch 关节角
        double imu_euler_yaw   = kNaN;   // IMU 欧拉角
        double imu_euler_pitch = kNaN;
        double imu_euler_roll  = kNaN;
        double roll_angle      = kNaN;   // ROLL_GIMBAL：运动学锁定 roll 角；BIG_SMALL 保持 NaN

        bool valid() const {
            return std::isfinite(yaw_big_pos) && std::isfinite(yaw_small_pos) &&
                   std::isfinite(pitch_angle) && std::isfinite(imu_euler_yaw) &&
                   std::isfinite(imu_euler_pitch) && std::isfinite(imu_euler_roll);
        }
    };

    // ── 共用：底盘位姿。BIG_SMALL 为严格反解 ZXY；ROLL_GIMBAL 为 R_G(λ,γ) 的 ZXY 分解 ──
    double chassis_yaw   = 0.0;
    double chassis_pitch = 0.0;
    double chassis_roll  = 0.0;
    // 底盘世界坐标（米）
    double chassis_x = 0.0;
    double chassis_y = 0.0;
    double chassis_z = 0.0;

    // ── 构型相关两包（**未使用的包整体为 NaN**）──
    SingleYawPose   single;
    BigSmallYawPose big_small;

    /// 当前构型包是否可用（无云台数据的输入模式填 0 也算可用；NaN 表示“未填/不适用”）
    bool currentPackValid(YawMode mode) const {
        if (mode == YawMode::SINGLE) return single.valid();
        if (mode == YawMode::ROLL_GIMBAL)
            return big_small.valid() && std::isfinite(big_small.roll_angle);
        return big_small.valid();
    }

    /// 无云台数据时，把**当前构型**的包显式填 0（等价于“关节角全 0”），另一包保持 NaN
    void fillCurrentPackZeros(YawMode mode) {
        if (mode == YawMode::SINGLE) {
            single = SingleYawPose{0.0, 0.0, 0.0, 0.0, 0.0};
        } else if (mode == YawMode::ROLL_GIMBAL) {
            big_small = BigSmallYawPose{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        } else {
            big_small = BigSmallYawPose{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        }
    }
};

/**
 * @brief 输入源抽象接口。
 *
 * 各实现通过 getNextFrame() 逐帧提供数据；输入源耗尽或用户要求退出时返回 false。
 */
class IInputMode {
public:
    virtual ~IInputMode() = default;

    /**
     * @brief 从输入源取出下一帧。
     * @param frame       [out] 采集到的帧（clone 安全）。
     *                    返回空 Mat（frame.empty()）表示输入源当前无新帧：
     *                    调用方应短暂 sleep 后继续轮询（区别于返回 false 表示源已耗尽）。
     * @param timestamp   [out] 与该帧对应的时间戳。
     *                    即使无新帧也会被更新（见下方约定）。
     * @param extra_info [out] 额外输入信息（按构型分包的关节角 + 共用底盘位姿）。
     *                    即使无新帧也会被更新（见下方约定）。
     * @return true       取帧成功（frame 可能为空 = 无新帧）。
     * @return false      输入源已耗尽（源结束或用户退出）。
     *
     * 无新帧（返回空 frame）时的时间戳约定：
     *  - CameraInputMode：时间戳取调用 getNextFrame 的时刻（now），extra_info 取
     *    该时刻对应的延迟状态（有输入源新帧时行为不变）；
     *  - 其余输入方式：若时间戳来自 now（如 InteractiveInputMode），则重新取 now；
     *    否则（时间戳来自累计时间，如 VideoInputMode）沿用上一次成功返回的时间。
     */
    virtual bool getNextFrame(cv::Mat& frame,
                              std::chrono::steady_clock::time_point& timestamp,
                              ExtraInputInfo& extra_info) = 0;

    /**
     * @brief 输入模式的可读名称（如 "Interactive"、"Video"）。
     */
    virtual std::string getName() const = 0;

    /**
     * @brief 返回推荐的帧间延迟（秒；0 表示不额外延迟）。
     */
    virtual float getFrameDelay() const = 0;
};

#endif // IINPUTMODE_H
