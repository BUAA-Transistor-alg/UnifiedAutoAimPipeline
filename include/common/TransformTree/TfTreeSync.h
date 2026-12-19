// TfTreeSync.h — ExtraInputInfo → RobotTfTree 同步（**按 yaw 构型选包**的唯一入口）
//
// 背景：ExtraInputInfo 把关节角按构型分成两包（single / big_small），当前构型只填
// 其中一包、另一包整体为 NaN（见 include/common/Input/IInputMode.h）。各流水线阶段
// （ArmorPipeline stage4/stage5、PowerRunePipeline stage4、VisualizeOutput）每帧都要把
// 该帧信息同步进自己那棵 RobotTfTree，因此**统一走本文件的两个函数**：
//   - 按 RobotConfig 的构型取对应包（不会把单 yaw 的关节角按双 yaw 语义写进树）；
//   - 两种双 yaw 构型（BIG_SMALL / ROLL_GIMBAL）共用 big_small 包。BIG_SMALL：chassis
//     为严格反解 ZXY，yaw_big_pos / yaw_small_pos 为关节角。ROLL_GIMBAL：chassis 为
//     R_G(λ,γ) 的 ZXY 分解，yaw_big_pos 为子模组世界大 yaw ψ_big = base_yaw + θ_big，
//     yaw_small_pos 为小 yaw 关节角；roll_angle 为控制器运动学锁定 roll 角，写入 roll 节点；
//   - 当前构型包为 NaN（未填充/构型不匹配：例如用单 yaw 录制的 v2 视频回放双 yaw
//     构型）时**立刻抛出 std::runtime_error**，避免用 NaN 算出一条看似正常的姿态。
#ifndef TF_TREE_SYNC_H
#define TF_TREE_SYNC_H

#include <stdexcept>
#include <string>

#include "common/Input/IInputMode.h"
#include "common/RobotConfig.h"
#include "common/TransformTree/RobotTfTree.h"

namespace tf_tree_sync_detail {
inline const char* modeName(YawMode mode) {
    switch (mode) {
        case YawMode::SINGLE:      return "single";
        case YawMode::BIG_SMALL:   return "big_small";
        case YawMode::ROLL_GIMBAL: return "roll_gimbal";
    }
    return "unknown";
}
} // namespace tf_tree_sync_detail

// 把 ExtraInputInfo 的底盘位姿 + 当前构型关节角写入树（调用前树需处于 unlock 状态）
inline void applyExtraInputInfoToTree(RobotTfTree& tree, const ExtraInputInfo& info) {
    const YawMode mode = RobotConfig::instance().common.bigSmallYaw.mode;
    if (tree.yawMode() != mode) {
        throw std::logic_error("TfTreeSync: 变换树构型与配置构型不一致（树构造时定型，"
                               "配置运行中不应变化）");
    }
    tree.setChassisPosition((float)info.chassis_x, (float)info.chassis_y,
                            (float)info.chassis_z);
    tree.setChassisEuler((float)info.chassis_yaw, (float)info.chassis_pitch,
                         (float)info.chassis_roll);
    if (mode == YawMode::SINGLE) {
        if (!info.single.valid()) {
            throw std::runtime_error(
                "TfTreeSync: 当前为单 yaw 构型（common.big_small_yaw.mode = single），"
                "但本帧 ExtraInputInfo.single 包未填充（NaN）——输入模式与构型不匹配"
                "（例如用双 yaw 构型录制的数据回放单 yaw 模式）");
        }
        tree.setYaw((float)info.single.yaw_pos);
        tree.setPitch((float)info.single.pitch_angle);
    } else {
        if (!info.big_small.valid()) {
            throw std::runtime_error(
                std::string("TfTreeSync: 当前为双 yaw 构型（common.big_small_yaw.mode = ") +
                tf_tree_sync_detail::modeName(mode) + "），但本帧 ExtraInputInfo.big_small "
                "包未填充（NaN）——输入模式与构型不匹配"
                "（例如用单 yaw 录制的 v1/v2 数据回放双 yaw 模式）");
        }
        if (mode == YawMode::ROLL_GIMBAL) {
            if (!std::isfinite(info.big_small.roll_angle)) {
                throw std::runtime_error(
                    "TfTreeSync: 当前为 ROLL_GIMBAL 构型（common.big_small_yaw.mode = "
                    "roll_gimbal），但本帧 ExtraInputInfo.big_small.roll_angle 未填充（NaN）"
                    "——控制器 roll 角缺失（v3 及更早的录制不含该列）");
            }
            tree.setRoll((float)info.big_small.roll_angle);
        }
        tree.setYawBig((float)info.big_small.yaw_big_pos);
        tree.setYawSmall((float)info.big_small.yaw_small_pos);
        tree.setPitch((float)info.big_small.pitch_angle);
    }
}

// 便捷版：unlock → 写入 → （可选）lockAndComputeCache
inline void syncTreeFromExtraInfo(RobotTfTree& tree, const ExtraInputInfo& info,
                                  bool lock = true) {
    tree.unlock();
    applyExtraInputInfoToTree(tree, info);
    if (lock) tree.lockAndComputeCache();
}

#endif // TF_TREE_SYNC_H
