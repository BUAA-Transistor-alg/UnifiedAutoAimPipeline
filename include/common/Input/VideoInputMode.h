#ifndef VIDEOINPUTMODE_H
#define VIDEOINPUTMODE_H

#include "common/Input/IInputMode.h"
#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

/**
 * @brief 视频文件输入模式。
 *
 * 从视频文件顺序读取帧；视频播放到结尾后自动回到第一帧循环。
 *
 * 可选读取一个 extra-info 文本文件，提供每帧的相机位置（x, y, z）、
 * 欧拉角（yaw, pitch, roll）以及帧间 dt。
 *
 * 支持四种 extra-info 文件格式（自动探测，表头/注释行以 '#' 开头被忽略）：
 *  - v1（8 列）：frame_index dt x y z yaw pitch roll
 *    （相机位姿 → chassis 欧拉角 + 底盘 xyz；当前构型的关节角包显式填 0：
 *      SINGLE 填 single 包，BIG_SMALL / ROLL_GIMBAL 共用 big_small 包）
 *  - v2（15 列，FrameRecorder 格式）：
 *    frame_index dt timestamp_s accepted
 *    imu_euler_yaw imu_euler_pitch imu_euler_roll yaw_pos pitch_angle
 *    chassis_yaw chassis_pitch chassis_roll chassis_x chassis_y chassis_z
 *    （还原到 **单 yaw 包**；big_small 包为 NaN——v2 录制不含大/小 yaw 关节角，
 *      回放 BIG_SMALL / ROLL_GIMBAL 构型时因缺包立刻报错）
 *  - v3（21 列，在 v2 的 15 列之后追加）：
 *    yaw_big_pos yaw_small_pos bs_imu_euler_yaw bs_imu_euler_pitch bs_imu_euler_roll
 *    bs_pitch_angle（**big_small 包**，BIG_SMALL / ROLL_GIMBAL 两种双 yaw 构型共用；
 *      单 yaw 构型下这 6 列为 NaN）
 *    （两包按原样还原；accepted 表示该帧当时是否成功加入流水线）
 *  - v4（22 列，在 v3 之后追加 1 列）：
 *    roll_angle（ROLL_GIMBAL 控制器反馈的真实 roll 关节角；其他构型为 NaN）
 *    v3 及更早的录制不含 roll 反馈，回放 ROLL_GIMBAL 构型时 TfTreeSync 会因 roll_angle 为
 *    NaN 报错，不静默使用固定值。
 *
 * 当 skip_unaccepted_frames 为 true 时，accepted==0 的帧（录制时未成功加入
 * 流水线的帧）在读取时被跳过（不返回给调用方），时间轴仍按全部帧累计。
 */
class VideoInputMode : public IInputMode {
public:
    /**
     * @param video_path        视频文件路径。
     * @param extra_info_path  可选的 extra-info 文本文件路径。
     * @param skip_unaccepted_frames 为 true 时跳过 accepted==0 的帧（仅 v2 格式有效）
     * @param test_max_fps    为 true 时 getFrameDelay() 返回 0（不做按视频帧率的
     *                        节流），用于测量视频输入 + 流水线的最大帧数/FPS。
     * @throws std::runtime_error 视频无法打开时抛出。
     */
    explicit VideoInputMode(const std::string& video_path,
                            const std::string& extra_info_path = "",
                            bool skip_unaccepted_frames = false,
                            bool test_max_fps = false);

    bool getNextFrame(cv::Mat& frame,
                      std::chrono::steady_clock::time_point& timestamp,
                      ExtraInputInfo& extra_info) override;
    std::string getName() const override { return "Video"; }
    float getFrameDelay() const override;

private:
    struct ExtraFrameEntry {
        float dt = 0.0f;
        // v3 记录：是否含 big_small 包（v2/v1 记录为 false；BIG_SMALL / ROLL_GIMBAL 共用）
        bool has_big_small_info = false;
        // ── v1 格式（8 列）：相机位姿 ──
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float yaw = 0.0f;
        float pitch = 0.0f;
        float roll = 0.0f;
        // ── v2 格式（15 列）：完整 ExtraInputInfo + accepted + 绝对时间戳 ──
        bool has_full_info = false;   // true 表示该条目为 v2 格式
        bool accepted = true;         // 该帧当时是否成功加入流水线（addFrame 返回值）
        double timestamp = 0.0;       // 绝对时间戳（steady_clock 秒）
        ExtraInputInfo full_info;     // 完整额外信息（按原样还原）
    };

    cv::VideoCapture cap_;
    double fps_;
    std::string video_path_;
    bool first_frame_ = true;
    std::chrono::steady_clock::time_point start_time_;
    int64_t loop_frame_index_ = 0;
    int64_t total_frame_index_ = 0;

    // extra-info 文件支持
    std::string extra_info_path_;
    std::unordered_map<int, ExtraFrameEntry> extra_info_map_;
    int extra_info_max_frame_ = -1;  // 文件内最大 frame_index_
    ExtraFrameEntry last_valid_entry_;      // 最近一次有效信息帧
    bool last_valid_entry_initialized_ = false;
    float next_dt_ = 0.0f;                   // 预先取出的下一帧 dt
    double accumulated_time_ = 0.0;          // 时间戳累计的 dt 总和
    bool warned_overflow_ = false;           // 每轮循环只警告一次溢出

    bool skip_unaccepted_frames_ = false;    // 跳过 accepted==0 的帧（v2）
    bool format_v2_ = false;                 // extra-info 文件是否为 v2 格式（首个数据行探测）
    bool format_v3_ = false;                 // extra-info 文件是否为 v3 格式（v2 + big_small 包）
    bool format_v4_ = false;                 // extra-info 文件是否为 v4 格式（v3 + 真实 roll 角）
    bool test_max_fps_ = false;              // 测试最大帧率：开启时 getFrameDelay() 返回 0

    void reOpenVideoFile();
    void parseExtraInputInfoFile();
};

#endif // VIDEOINPUTMODE_H