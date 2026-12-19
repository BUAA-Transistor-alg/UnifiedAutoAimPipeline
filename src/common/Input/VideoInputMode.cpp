#include "common/Input/VideoInputMode.h"
#include <iostream>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <cctype>

using namespace std;

VideoInputMode::VideoInputMode(const string& video_path,
                               const string& extra_info_path,
                               bool skip_unaccepted_frames,
                               bool test_max_fps)
    : video_path_(video_path), extra_info_path_(extra_info_path),
      skip_unaccepted_frames_(skip_unaccepted_frames),
      test_max_fps_(test_max_fps) {
    cap_.open(video_path);
    if (!cap_.isOpened()) {
        throw runtime_error("Failed to open video file: " + video_path);
    }
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    if (fps_ <= 0.0) fps_ = 30.0;
    cout << "[VideoInputMode] Opened: " << video_path
         << " | FPS: " << fps_;
    if (test_max_fps_) {
        cout << " | test_max_fps: ON (no frame-rate throttling)";
    }
    cout << endl;

    // 由帧率初始化默认 dt
    next_dt_ = 1.0f / static_cast<float>(fps_);

    if (!extra_info_path_.empty()) {
        parseExtraInputInfoFile();
    }
}

void VideoInputMode::parseExtraInputInfoFile() {
    ifstream file(extra_info_path_);
    if (!file.is_open()) {
        cerr << "[VideoInputMode] WARNING: Cannot open Extra info file: "
             << extra_info_path_ << endl;
        return;
    }

    int line_no = 0;
    string line;
    bool format_detected = false;   // 首个非注释数据行决定文件格式
    format_v2_ = false;
    format_v3_ = false;
    format_v4_ = false;
    while (getline(file, line)) {
        line_no++;

        // 去掉首尾空白字符
        size_t start = 0;
        while (start < line.size() && isspace(static_cast<unsigned char>(line[start])))
            start++;
        size_t end = line.size();
        while (end > start && isspace(static_cast<unsigned char>(line[end - 1])))
            end--;
        if (start >= end) continue;  // 空行

        string trimmed = line.substr(start, end - start);
        if (trimmed[0] == '#') continue;  // 注释 / 表头

        // 按空白字符（空格或制表符）切分
        istringstream iss(trimmed);
        vector<string> tokens;
        string token;
        while (iss >> token) {
            tokens.push_back(token);
        }

        // 格式探测（按列数，优先取更长的新格式）：
        //   v4 = 22 列（v3 + 真实 roll 角 1 列，ROLL_GIMBAL 用）；
        //   v3 = 21 列（v2 + big_small 包 6 列，BIG_SMALL / ROLL_GIMBAL 共用，后者无 roll 角）；
        //   v2 = 15 列（单 yaw 包 11 列）；v1 = 原 8 列（frame_index dt x y z yaw pitch roll）
        if (!format_detected) {
            format_v4_ = (tokens.size() >= 22);
            format_v3_ = !format_v4_ && (tokens.size() >= 21);
            format_v2_ = !format_v4_ && !format_v3_ && (tokens.size() >= 15);
            format_detected = true;
        }

        if (format_v4_ || format_v3_) {
            const size_t min_cols = format_v4_ ? 22 : 21;
            if (tokens.size() < min_cols) {
                cerr << "[VideoInputMode] WARNING: Extra info line " << line_no
                     << " (v" << (format_v4_ ? 4 : 3) << ") has insufficient fields ("
                     << tokens.size() << " < " << min_cols << "), skipping: " << trimmed << endl;
                continue;
            }
            ExtraFrameEntry entry;
            try {
                int frame_idx = stoi(tokens[0]);
                entry.dt       = stof(tokens[1]);
                entry.timestamp = stod(tokens[2]);
                entry.accepted = (stoi(tokens[3]) != 0);
                entry.has_full_info = true;
                entry.full_info.single.imu_euler_yaw   = stod(tokens[4]);
                entry.full_info.single.imu_euler_pitch = stod(tokens[5]);
                entry.full_info.single.imu_euler_roll  = stod(tokens[6]);
                entry.full_info.single.yaw_pos         = stod(tokens[7]);
                entry.full_info.single.pitch_angle     = stod(tokens[8]);
                entry.full_info.chassis_yaw   = stod(tokens[9]);
                entry.full_info.chassis_pitch = stod(tokens[10]);
                entry.full_info.chassis_roll  = stod(tokens[11]);
                entry.full_info.chassis_x     = stod(tokens[12]);
                entry.full_info.chassis_y     = stod(tokens[13]);
                entry.full_info.chassis_z     = stod(tokens[14]);
                // big_small 包（v3 追加列；BIG_SMALL / ROLL_GIMBAL 共用）
                entry.has_big_small_info = true;
                entry.full_info.big_small.yaw_big_pos     = stod(tokens[15]);
                entry.full_info.big_small.yaw_small_pos   = stod(tokens[16]);
                entry.full_info.big_small.imu_euler_yaw   = stod(tokens[17]);
                entry.full_info.big_small.imu_euler_pitch = stod(tokens[18]);
                entry.full_info.big_small.imu_euler_roll  = stod(tokens[19]);
                entry.full_info.big_small.pitch_angle     = stod(tokens[20]);
                if (format_v4_) {
                    // v4：ROLL_GIMBAL 控制器反馈的真实 roll 关节角（其他构型录制为 nan）
                    entry.full_info.big_small.roll_angle = stod(tokens[21]);
                }

                extra_info_map_[frame_idx] = entry;
                if (frame_idx > extra_info_max_frame_) {
                    extra_info_max_frame_ = frame_idx;
                }
            } catch (const std::exception& e) {
                cerr << "[VideoInputMode] WARNING: Extra info line " << line_no
                     << " parse error: " << e.what() << ", skipping: " << trimmed << endl;
            }
        } else if (format_v2_) {
            if (tokens.size() < 15) {
                cerr << "[VideoInputMode] WARNING: Extra info line " << line_no
                     << " (v2) has insufficient fields (" << tokens.size()
                     << " < 15), skipping: " << trimmed << endl;
                continue;
            }
            ExtraFrameEntry entry;
            try {
                int frame_idx = stoi(tokens[0]);
                entry.dt       = stof(tokens[1]);
                entry.timestamp = stod(tokens[2]);
                entry.accepted = (stoi(tokens[3]) != 0);
                entry.has_full_info = true;
                entry.full_info.single.imu_euler_yaw   = stod(tokens[4]);
                entry.full_info.single.imu_euler_pitch = stod(tokens[5]);
                entry.full_info.single.imu_euler_roll  = stod(tokens[6]);
                entry.full_info.single.yaw_pos         = stod(tokens[7]);
                entry.full_info.single.pitch_angle     = stod(tokens[8]);
                entry.full_info.chassis_yaw     = stod(tokens[9]);
                entry.full_info.chassis_pitch   = stod(tokens[10]);
                entry.full_info.chassis_roll    = stod(tokens[11]);
                entry.full_info.chassis_x       = stod(tokens[12]);
                entry.full_info.chassis_y       = stod(tokens[13]);
                entry.full_info.chassis_z       = stod(tokens[14]);

                extra_info_map_[frame_idx] = entry;
                if (frame_idx > extra_info_max_frame_) {
                    extra_info_max_frame_ = frame_idx;
                }
            } catch (const std::exception& e) {
                cerr << "[VideoInputMode] WARNING: Extra info line " << line_no
                     << " parse error: " << e.what() << ", skipping: " << trimmed << endl;
            }
        } else {
            // v1 格式
            if (tokens.size() < 8) {
                cerr << "[VideoInputMode] WARNING: Extra info line " << line_no
                     << " has insufficient fields (" << tokens.size()
                     << " < 8), skipping: " << trimmed << endl;
                continue;
            }
            ExtraFrameEntry entry;
            try {
                int frame_idx = stoi(tokens[0]);
                entry.dt    = stof(tokens[1]);
                entry.x     = stof(tokens[2]);
                entry.y     = stof(tokens[3]);
                entry.z     = stof(tokens[4]);
                entry.yaw   = stof(tokens[5]);
                entry.pitch = stof(tokens[6]);
                entry.roll  = stof(tokens[7]);

                extra_info_map_[frame_idx] = entry;
                if (frame_idx > extra_info_max_frame_) {
                    extra_info_max_frame_ = frame_idx;
                }
            } catch (const std::exception& e) {
                cerr << "[VideoInputMode] WARNING: Extra info line " << line_no
                     << " parse error: " << e.what() << ", skipping: " << trimmed << endl;
            }
        }
    }

    cout << "[VideoInputMode] Loaded " << extra_info_map_.size()
         << " Extra info entries (format v"
         << (format_v4_ ? "4" : (format_v3_ ? "3" : (format_v2_ ? "2" : "1")))
         << ", max frame index: " << extra_info_max_frame_ << ")";
    if (skip_unaccepted_frames_) {
        cout << " [skip unaccepted frames: ON]";
    }
    cout << endl;
}

float VideoInputMode::getFrameDelay() const {
    // 测试最大帧率：test_max_fps 开启时返回 0（不做按视频帧率的节流），
    // 以测得视频输入 + 流水线的最大帧数/FPS。
    if (test_max_fps_) return 0.0f;
    return next_dt_;
}

bool VideoInputMode::getNextFrame(cv::Mat& frame,
                                  std::chrono::steady_clock::time_point& timestamp,
                                  ExtraInputInfo& extra_info) {
    while (true) {
        // ── 读一帧视频（含到达末尾时的循环重绕）──
        if (!cap_.read(frame) || frame.empty()) {
            // 视频到达末尾，重绕到开头循环播放
            cout << "[VideoInputMode] End of video reached, looping to start." << endl;
            cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
            loop_frame_index_ = 0;
            warned_overflow_ = false;

            // 检查 loop_frame_index_（此时为 0）是否超过 extra_info_max_frame_
            if (!extra_info_map_.empty() && loop_frame_index_ > extra_info_max_frame_) {
                cerr << "[VideoInputMode] WARNING: loop_frame_index_ " << loop_frame_index_
                     << " exceeds Extra info max frame " << extra_info_max_frame_
                     << ", Extra info will fall back to last valid." << endl;
            }

            // 重绕后读取第一帧
            if (!cap_.read(frame) || frame.empty()) {
                cerr << "[VideoInputMode] Failed to read frame after rewind, try reopen." << endl;
                reOpenVideoFile();

                if (!cap_.read(frame) || frame.empty()) {
                    cerr << "[VideoInputMode] Failed" << endl;
                    return false;
                }
            }
        }

        if (first_frame_) {
            start_time_ = std::chrono::steady_clock::now();
            first_frame_ = false;
        }

        // --- 处理循环播放时 extra-info 的重置（第 0 帧无效 → 恢复默认值）---
        // 必须在 extra_info 查找之前完成，保证第 0 帧取到重置后的值。
        if (loop_frame_index_ == 0 && !extra_info_map_.empty()) {
            auto it0 = extra_info_map_.find(0);
            if (it0 == extra_info_map_.end()) {
                float default_dt = 1.0f / static_cast<float>(fps_);
                last_valid_entry_ = ExtraFrameEntry{};
                last_valid_entry_.dt = default_dt;
                last_valid_entry_initialized_ = true;
            }
        }

        // --- 从 map 填充 extra_info ---
        const ExtraFrameEntry* current_entry = nullptr;   // 当前帧索引在 map 中的条目（若有）
        if (!extra_info_map_.empty()) {
            auto it = extra_info_map_.find(static_cast<int>(loop_frame_index_));
            if (it != extra_info_map_.end()) {
                last_valid_entry_ = it->second;
                last_valid_entry_initialized_ = true;
                current_entry = &it->second;
            } else {
                if (last_valid_entry_initialized_) {
                    cerr << "[VideoInputMode] WARNING: No Extra info for frame "
                         << loop_frame_index_ << ", using last valid entry." << endl;
                } else {
                    float default_dt = 1.0f / static_cast<float>(fps_);
                    last_valid_entry_ = ExtraFrameEntry{};
                    last_valid_entry_.dt = default_dt;
                    last_valid_entry_initialized_ = true;
                    cerr << "[VideoInputMode] WARNING: No Extra info for frame "
                         << loop_frame_index_ << ", no prior valid entry, using defaults."
                         << endl;
                }
            }

            if (last_valid_entry_.has_full_info) {
                // v2 / v3 / v4：ExtraInputInfo 按原样还原（未记录的那一包保持 NaN；
                // v2 没有 big_small 包、v3 没有 roll_angle ⇒ 回放 BIG_SMALL / ROLL_GIMBAL
                // 构型时会立刻在 TfTreeSync 报错，不会静默用 NaN 或固定值算姿态）。
                extra_info = last_valid_entry_.full_info;
            } else {
                // v1：解析出的相机欧拉角 → chassis 欧拉角 且 imu_euler 同值，
                // 相机坐标 → 底盘 xyz；**当前构型**的关节角包显式填 0
                // （v1 记录不含任何云台关节角；BIG_SMALL / ROLL_GIMBAL 填 big_small 包），
                // 另一包保持 NaN。
                extra_info = ExtraInputInfo{};
                extra_info.chassis_x     = last_valid_entry_.x;
                extra_info.chassis_y     = last_valid_entry_.y;
                extra_info.chassis_z     = last_valid_entry_.z;
                extra_info.chassis_yaw   = last_valid_entry_.yaw;
                extra_info.chassis_pitch = last_valid_entry_.pitch;
                extra_info.chassis_roll  = last_valid_entry_.roll;
                extra_info.fillCurrentPackZeros(RobotConfig::instance().common.bigSmallYaw.mode);
                if (RobotConfig::instance().common.bigSmallYaw.mode == YawMode::SINGLE) {
                    extra_info.single.imu_euler_yaw   = last_valid_entry_.yaw;
                    extra_info.single.imu_euler_pitch = last_valid_entry_.pitch;
                    extra_info.single.imu_euler_roll  = last_valid_entry_.roll;
                } else {
                    extra_info.big_small.imu_euler_yaw   = last_valid_entry_.yaw;
                    extra_info.big_small.imu_euler_pitch = last_valid_entry_.pitch;
                    extra_info.big_small.imu_euler_roll  = last_valid_entry_.roll;
                }
            }
        } else {
            // 完全没有 extra-info 文件：底盘位姿为 0，当前构型关节角包填 0
            // （BIG_SMALL / ROLL_GIMBAL 填 big_small 包）
            extra_info = ExtraInputInfo{};
            extra_info.fillCurrentPackZeros(RobotConfig::instance().common.bigSmallYaw.mode);
        }

        // --- 检查溢出警告 ---
        if (!extra_info_map_.empty() && !warned_overflow_) {
            if (loop_frame_index_ > extra_info_max_frame_) {
                cerr << "[VideoInputMode] WARNING: loop_frame_index_ " << loop_frame_index_
                     << " exceeds Extra info max frame " << extra_info_max_frame_ << endl;
                warned_overflow_ = true;
            }
        }

        // --- dt 累计（无论该帧是否被跳过都累计，保证全局时间轴一致）---
        float current_dt;
        if (!extra_info_map_.empty()) {
            current_dt = last_valid_entry_.dt;
        } else {
            current_dt = 1.0f / static_cast<float>(fps_);
        }
        accumulated_time_ += current_dt;

        // --- 记录当前帧索引并递增 ---
        const int cur_index = static_cast<int>(loop_frame_index_);
        loop_frame_index_++;
        total_frame_index_++;

        // --- 预先取出下一帧的 dt ---
        if (!extra_info_map_.empty()) {
            auto next_it = extra_info_map_.find(static_cast<int>(loop_frame_index_));
            if (next_it != extra_info_map_.end()) {
                next_dt_ = next_it->second.dt;
            }

            // 循环播放时若第 1 帧信息无效，重置 next_dt_
            if (loop_frame_index_ == 1) {
                auto it1 = extra_info_map_.find(1);
                if (it1 == extra_info_map_.end()) {
                    next_dt_ = 1.0f / static_cast<float>(fps_);
                }
            }
        }

        // --- 可选：跳过录制时未成功加入流水线的帧（v2 且 accepted==0）---
        if (skip_unaccepted_frames_) {
            bool skip = false;
            if (current_entry != nullptr && current_entry->has_full_info &&
                !current_entry->accepted) {
                skip = true;
            }
            if (skip) {
                continue;   // 读取下一视频帧（时间已累计，时间戳保持全局一致）
            }
        }

        // --- 计算时间戳：start_time_ + 累计 dt ---
        auto delta_ns = std::chrono::nanoseconds(
            static_cast<int64_t>(accumulated_time_ * 1e9));
        timestamp = start_time_ + delta_ns;

        return true;
    }
}

void VideoInputMode::reOpenVideoFile() {
    cap_.release();

    cap_.open(video_path_);
    if (!cap_.isOpened()) {
        throw runtime_error("Failed to open video file: " + video_path_);
    }
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    if (fps_ <= 0.0) fps_ = 30.0;
    cout << "[VideoInputMode] Opened: " << video_path_
         << " | FPS: " << fps_ << endl;
}
