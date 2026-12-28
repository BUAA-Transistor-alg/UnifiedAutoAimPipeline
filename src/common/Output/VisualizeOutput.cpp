// VisualizeOutput.cpp — 可视化输出模式实现
#include "common/TransformTree/TfTreeSync.h"
#include "common/Output/VisualizeOutput.h"
#include "common/RobotConfig.h"
#include "common/RollGimbal/RollGimbalKinematics.h"
#include "Armor/ArmorModel.h"
#include "PowerRune/TargetPositionCalculator.h"

#include <cstdio>
#include <iostream>
#include <cmath>

namespace {

// 预测瞄准点绘制（品红圆点 + 十字 + 预测时间文字），两种流水线模式统一
void drawAimPointOverlay(cv::Mat& img, const cv::Vec3f& aim_world, double aim_t,
                         const RobotTfTree& tree, const CameraProjection& proj) {
    cv::Vec3f aim_cam = tree.transformPoint(RobotTfTree::WORLD, RobotTfTree::CAMERA, aim_world);
    std::vector<cv::Point2f> pts;
    proj.projectPoints_Cam({cv::Point3f(aim_cam[0], aim_cam[1], aim_cam[2])}, pts);
    if (pts.empty()) return;

    const cv::Point2f pt = pts[0];
    const cv::Scalar color(255, 0, 255);   // 品红
    cv::circle(img, pt, 6, color, -1);
    cv::circle(img, pt, 10, color, 2);
    cv::line(img, cv::Point(pt.x - 14, pt.y), cv::Point(pt.x + 14, pt.y), color, 1);
    cv::line(img, cv::Point(pt.x, pt.y - 14), cv::Point(pt.x, pt.y + 14), color, 1);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "Aim t=%.2fs", aim_t);
    cv::putText(img, buf, cv::Point(pt.x + 12, pt.y - 10),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
}

// 井形叉丝右侧固定三槽：上红 = track 未通过，中蓝 = 第二门控未通过，
// 下橙 = 因"观测太旧"禁止开火（Armor 专用）。
// 只有已计算出的失败门控才画；通过或无判定数据时留空。
void drawFireGateIndicators(cv::Mat& img, const cv::Point2f& p,
                            const OutputContext::FireGateStatus& gates) {
    if (!gates.valid) return;
    const int size = 10;
    const int x = (int)p.x + 28;  // 叉丝半臂长 20，右侧留 8px
    const auto square = [&](int y, const cv::Scalar& color) {
        const cv::Rect box(x, y, size, size);
        cv::rectangle(img, box + cv::Size(2, 2) - cv::Point(1, 1),
                      cv::Scalar(0, 0, 0), cv::FILLED);
        cv::rectangle(img, box, color, cv::FILLED);
    };
    if (!gates.track_ok) square((int)p.y - 20, cv::Scalar(0, 0, 255));
    if (!gates.second_ok) square((int)p.y - 5, cv::Scalar(255, 0, 0));
    // 橙：该火控点因"目标观测太旧"被禁止开火（见 ArmorPerception::fire_forbidden /
    // armor.fire_observation_timeout）
    if (gates.fire_forbidden) square((int)p.y + 10, cv::Scalar(0, 165, 255));
}

// cam 系 (0,1,0) 点（相机 y 轴正方向 1m 处的点）在当前图像上的投影叉丝绘制。
// world_pt 为某云台位姿下该点（= 该位姿相机原点 + 相机 y 轴方向）的 world 系坐标，
// 经当前树（cur_tree，已同步并上锁）投影到当前画面。
// full_cross 为 true 时绘制四角括弧形叉丝（四个 L 形角括弧，中间行/列留空、互不相连），
// 否则绘制普通十字（均无文字）。
void drawCamYAxisCrosshair(cv::Mat& img, const cv::Vec3f& world_pt,
                           const RobotTfTree& cur_tree, const CameraProjection& proj,
                           const cv::Scalar& color, bool full_cross,
                           const OutputContext::FireGateStatus* gates = nullptr) {
    cv::Vec3f cam_pt = cur_tree.transformPoint(RobotTfTree::WORLD, RobotTfTree::CAMERA, world_pt);
    std::vector<cv::Point2f> pts;
    proj.projectPoints_Cam({cv::Point3f(cam_pt[0], cam_pt[1], cam_pt[2])}, pts);
    if (pts.empty()) return;
    const cv::Point2f p = pts[0];
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return;

    const int arm = 20;   // 半臂长（像素）
    if (full_cross) {
        // 四角括弧形叉丝：中间行/列留空，四条臂互不相连（对应字符画黑色部分为线条的样式）
        const int gap = 6;    // 括弧角点到中心的距离（中心空腔半宽，约为总半长的 1/3）
        const int len = arm - gap;   // 每段臂长（从角点向外延伸）
        // 左上角 (cx-gap, cy-gap)：竖臂向上、横臂向左
        cv::line(img, cv::Point((int)p.x - gap, (int)(p.y - gap)), cv::Point((int)p.x - gap, (int)(p.y - gap - len)), color, 2);
        cv::line(img, cv::Point((int)p.x - gap, (int)(p.y - gap)), cv::Point((int)(p.x - gap - len), (int)p.y - gap), color, 2);
        // 右上角 (cx+gap, cy-gap)：竖臂向上、横臂向右
        cv::line(img, cv::Point((int)p.x + gap, (int)(p.y - gap)), cv::Point((int)p.x + gap, (int)(p.y - gap - len)), color, 2);
        cv::line(img, cv::Point((int)p.x + gap, (int)(p.y - gap)), cv::Point((int)(p.x + gap + len), (int)p.y - gap), color, 2);
        // 左下角 (cx-gap, cy+gap)：竖臂向下、横臂向左
        cv::line(img, cv::Point((int)p.x - gap, (int)(p.y + gap)), cv::Point((int)p.x - gap, (int)(p.y + gap + len)), color, 2);
        cv::line(img, cv::Point((int)p.x - gap, (int)(p.y + gap)), cv::Point((int)(p.x - gap - len), (int)p.y + gap), color, 2);
        // 右下角 (cx+gap, cy+gap)：竖臂向下、横臂向右
        cv::line(img, cv::Point((int)p.x + gap, (int)(p.y + gap)), cv::Point((int)p.x + gap, (int)(p.y + gap + len)), color, 2);
        cv::line(img, cv::Point((int)p.x + gap, (int)(p.y + gap)), cv::Point((int)(p.x + gap + len), (int)p.y + gap), color, 2);
        if (gates) drawFireGateIndicators(img, p, *gates);
    } else {
        // 普通十字
        cv::line(img, cv::Point((int)(p.x - arm), (int)p.y), cv::Point((int)(p.x + arm), (int)p.y), color, 2);
        cv::line(img, cv::Point((int)p.x, (int)(p.y - arm)), cv::Point((int)p.x, (int)(p.y + arm)), color, 2);
    }
}

// 与瞄准点对应的云台位姿可视化（两种流水线模式统一）：
//   - 当前位姿：cam 系 (0,1,0) 点在 world 系的坐标在图像上的投影（绿色普通十字，恒为图像中心）；
//   - 需要的位姿：解算出的"需要的云台位姿"下，cam 系 (0,1,0) 点在 world 系的坐标在图像上的
//     投影（井形叉丝，与当前位姿以形状区分；gimbal 模式开启时按 ctx.fire_out 首元素着色：
//     false → 红，true → 绿，未开启时保持绿色）。
// req_tree 为独立复现需要的云台位姿的树（底盘沿用当前，yaw/pitch 用解算原始关节角）。
void drawGimbalYAxisOverlays(cv::Mat& img, const SequencePredictor::Result& seq,
                             const RobotTfTree& cur_tree, RobotTfTree& req_tree,
                             const CameraProjection& proj, const OutputContext& ctx,
                             size_t index, bool fixed) {
    if (seq.items.empty()) return;
    const SequencePredictor::Item& item = seq.items.at(index);

    // 当前位姿：cam 系 (0,1,0) → world → 投影（往返恒为 (0,1,0) → 图像中心）
    const cv::Vec3f cur_world = cur_tree.transformPoint(RobotTfTree::CAMERA, RobotTfTree::WORLD,
                                                       cv::Vec3f(0.0f, 1.0f, 0.0f));
    drawCamYAxisCrosshair(img, cur_world, cur_tree, proj, cv::Scalar(0, 255, 0), false);

    // 需要的云台位姿：底盘沿用当前树状态，yaw/pitch 取自解算原始值
    // （BIG_SMALL：item.gimbal_yaw 是相对底盘的两级关节角之和 θ_big+θ_small，沿用当前树
    //   大 yaw 关节角，小 yaw 取差值；ROLL_GIMBAL：yaw_big 节点是世界大 yaw ψ_big，
    //   item.gimbal_yaw 是世界总 yaw ψ_small，小 yaw 与 pitch 由 virtualAimToJoints 换算）
    req_tree.unlock();
    {
        const RobotTfTree::State st = cur_tree.saveState();
        req_tree.setChassisPosition(st.chassisPosition[0], st.chassisPosition[1], st.chassisPosition[2]);
        req_tree.setChassisEuler(st.chassisEuler[0], st.chassisEuler[1], st.chassisEuler[2]);
        if (req_tree.isDualYaw()) {
            req_tree.setYawBig(st.yawBig);
            if (req_tree.isRollGimbal()) {
                // 复现需要的云台位姿时使用当前树保存的 roll 关节角（控制器运动学锁定 roll，与 TfTreeSync 同一来源）
                req_tree.setRoll(st.roll);
                const rgr::JointAim j = rgr::virtualAimToJoints(
                    item.gimbal_yaw, item.gimbal_pitch, st.yawBig, st.roll);
                req_tree.setYawSmall(j.small_yaw);
                req_tree.setPitch(j.pitch);
            } else {
                req_tree.setYawSmall(item.gimbal_yaw - st.yawBig);
                req_tree.setPitch(item.gimbal_pitch);
            }
        } else {
            req_tree.setYaw(fixed ? st.yaw : item.gimbal_yaw);
            req_tree.setPitch(item.gimbal_pitch);
        }
    }
    req_tree.lockAndComputeCache();
    const cv::Vec3f req_world = req_tree.transformPoint(RobotTfTree::CAMERA, RobotTfTree::WORLD,
                                                       cv::Vec3f(0.0f, 1.0f, 0.0f));
    // 需要的位姿井形叉丝颜色：gimbal 模式开启时取 fire_out 首元素
    // （false → 红，true → 绿）；未开启或 fire_out 为空时保持绿色
    cv::Scalar req_color(0, 255, 0);
    if (ctx.gimbal_enabled && (!ctx.fire_out.empty()) && (!ctx.fire_out.front())) {
        req_color = cv::Scalar(0, 0, 255);
    }
    const auto* gates = ctx.gimbal_enabled && !ctx.fire_out.empty()
                            ? &ctx.fire_gate_front : nullptr;
    drawCamYAxisCrosshair(img, req_world, cur_tree, proj, req_color, true, gates);
}

} // namespace

VisualizeOutput::VisualizeOutput(std::shared_ptr<CameraProjection> camera_proj)
    : camera_proj_(std::move(camera_proj)) {}

void VisualizeOutput::syncTree(const ExtraInputInfo& info)
{
    RobotTfTree& tree = tree_;
    // 同步本阶段独立变换树（ExtraInputInfo = 底盘位姿 + **当前构型**的关节角包；
    // 构型取包与越界检查统一在 TfTreeSync 中完成）
    syncTreeFromExtraInfo(tree, info);
}

void VisualizeOutput::update(const PipelineResult& result, tcs::RobotController* rc,
                             OutputContext& ctx)
{
    if (!result.valid) return;   // 无新帧时不重绘

    syncTree(result.extra_info);
    fps_.tick();

    // 当帧预测结果（main 弹道线程经 SequencePredictor::predict 写入 ctx）
    const SequencePredictor::Result& seq = ctx.predict_result;

    // 渲染当前流水线模式的画面（写入成员缓冲 render_buf_，复用以免每帧分配）
    const PipelineMode mode = mode_.load(std::memory_order_relaxed);
    if (mode == PipelineMode::ARMOR)
        renderArmor(result, rc, seq, ctx);
    else
        renderPowerRune(result, rc);

    const bool fixed = ctx.yaw_mode == YawMode::SINGLE &&
                       RobotConfig::instance().common.singleYawRobotController().fixedYaw;
    // 固定 yaw 时显示本次 pitch 下发的首个预测点，保留实际水平朝向。
    const size_t index = fixed ? RobotConfig::instance().common.predictSequence.pitchSeqLead : 0;
    std::lock_guard<std::mutex> lock(display_mtx_);
    display_ = render_buf_;
    if (!display_.empty()) {
        if (seq.valid && index < seq.items.size()) {
            const auto& point = seq.items[index];
            if (common_options_.aim) drawAimPointOverlay(display_, point.predicted_point, point.predict_time,
                                tree_, *camera_proj_);
            // 与瞄准点对应的云台位姿下 cam 系 (0,1,0) 点投影（紫）/ 当前位姿（绿）
            if (common_options_.gimbal) drawGimbalYAxisOverlays(display_, seq, tree_,
                required_pose_tree_, *camera_proj_, ctx, index, fixed);
        }
    }
}

cv::Mat VisualizeOutput::display() const
{
    std::lock_guard<std::mutex> lock(display_mtx_);
    return display_;   // 浅拷贝：共享像素数据（引用计数原子安全）
}

void VisualizeOutput::renderArmor(const PipelineResult& result, tcs::RobotController* rc,
                                  const SequencePredictor::Result& seq, const OutputContext& ctx)
{
    const ArmorPerception& p = result.armor;

    ArmorVisualizationData vis;
    vis.detection.objects = p.objects;
    vis.roi.views = p.roi_views;

    vis.raw_pose.world_positions   = p.world_positions;
    vis.raw_pose.world_eulers      = p.world_eulers;
    vis.raw_pose.reprojected_points = p.reprojected_points;
    vis.raw_pose.valid = !p.objects.empty();

    vis.filtered_pose.valid = p.target_valid;
    vis.filtered_pose.pos = p.target_pos;
    vis.filtered_pose.R64 = p.target_R64;
    vis.filtered_pose.world_points = p.target_world_points;
    vis.filtered_pose.pred_center_points = p.target_pred_center_points;

    // 瞄准点由 GimbalOutput 计算；本模式不计算，仅绘制目标滤波预测中心
    vis.aim.auto_aim_enable = false;

    // XY 平面窗口数据：自身底盘位置（取帧时刻 ExtraInputInfo 快照）+ 瞄准目标
    // （当帧预测结果瞄准点序列第一个值，与主画面瞄准点绘制同源）
    vis.xy.chassis_position = cv::Vec3f((float)result.extra_info.chassis_x,
                                        (float)result.extra_info.chassis_y,
                                        (float)result.extra_info.chassis_z);
    const auto& cfg = RobotConfig::instance().common;
    const size_t index = ctx.yaw_mode == YawMode::SINGLE && cfg.singleYawRobotController().fixedYaw
                       ? cfg.predictSequence.pitchSeqLead : 0;
    vis.xy.aim_valid = seq.valid && index < seq.items.size();
    if (vis.xy.aim_valid) vis.xy.aim_point = seq.items[index].predicted_point;

    vis.robot_state = rc ? rc->getState() : tcs::RobotController::State{};

    // ── 双 yaw 构型数据（BIG_SMALL / ROLL_GIMBAL 共用 vis.big_small：
    //    控制器状态快照 + 拆分器诊断）──
    if (ctx.yaw_mode == YawMode::BIG_SMALL) {
        const bsy::RobotState& bs = ctx.bsy_state;
        vis.big_small.valid             = true;
        vis.big_small.yaw_big_joint     = bs.yaw_big_joint;
        vis.big_small.yaw_small_joint   = bs.yaw_small_joint;
        vis.big_small.yaw_big_azimuth   = bs.yaw_big_azimuth;
        vis.big_small.yaw_small_azimuth = bs.yaw_small_azimuth;
        // v2 的 MpcData 已无 small_ref_over_limit 字段：越软限位由**拆分器**判定，
        // 取本帧拆分器诊断（见 BigSmallYawSplitter::Output::over_limit）。
        vis.big_small.small_ref_over_limit = ctx.split_diag.over_limit;
        vis.big_small.big_ref_front     = bs.ref_big_azimuth_seq.empty()
                                              ? bs.yaw_big_azimuth : bs.ref_big_azimuth_seq.front();
        vis.big_small.small_ref_front   = bs.ref_small_azimuth_seq.empty()
                                              ? bs.yaw_small_azimuth : bs.ref_small_azimuth_seq.front();
        vis.big_small.split_valid       = ctx.split_diag.valid;
        vis.big_small.split_jump_count  = ctx.split_diag.jump_count;
        vis.big_small.split_unlimited_episodes = ctx.split_diag.unlimited_episodes;
        vis.big_small.split_over_limit  = ctx.split_diag.over_limit;
        vis.big_small.split_theta_small_max_abs = ctx.split_diag.theta_small_max_abs;
        vis.big_small.split_soft_min    = ctx.split_diag.soft_min;
        vis.big_small.split_soft_max    = ctx.split_diag.soft_max;
        const RobotConfig::TfOffsets& tf_bs =
            RobotConfig::instance().common.bigSmallYaw.bigSmall.tf;
        vis.big_small.small_axis_offset = cv::Vec3f(tf_bs.smallYawOffsetX, tf_bs.smallYawOffsetY,
                                                    tf_bs.smallYawOffsetZ);
    } else if (ctx.yaw_mode == YawMode::ROLL_GIMBAL) {
        const rgr::RobotState& rs = ctx.rgr_state;
        const auto& sent = ctx.rgr_sent;
        vis.big_small.valid             = true;
        // ROLL_GIMBAL 的 TF yaw_big 节点角是子模组世界大 yaw ψ_big = base_yaw + θ_big，
        // 小 yaw 节点仍是关节角；与 ArmorVisualizer 的线段旋转使用同一语义。
        vis.big_small.yaw_big_joint     = rs.yaw_big_azimuth;
        vis.big_small.yaw_small_joint   = rs.yaw_small_joint;
        vis.big_small.yaw_big_azimuth   = rs.yaw_big_azimuth;
        vis.big_small.yaw_small_azimuth = rs.yaw_small_azimuth;
        vis.big_small.small_ref_over_limit = ctx.split_diag.over_limit;
        // 参考首元素：下发目标是控制器 raw 关节系（已减吸收偏差）；还原为物理/吸收世界系：
        // ψ_big* = sent.big + absorb_delta_big，θ_small* = sent.small + absorb_delta_small，
        // ψ_small* = ψ_big* + θ_small*。未下发时回退当前（吸收）方位角。
        if (sent.valid) {
            vis.big_small.big_ref_front = sent.big_yaw_front + rs.absorb_delta_big;
            vis.big_small.small_ref_front = vis.big_small.big_ref_front +
                                            sent.small_yaw_front + rs.absorb_delta_small;
        } else {
            vis.big_small.big_ref_front = rs.yaw_big_azimuth;
            vis.big_small.small_ref_front = rs.yaw_small_azimuth;
        }
        vis.big_small.split_valid       = ctx.split_diag.valid;
        vis.big_small.split_jump_count  = ctx.split_diag.jump_count;
        vis.big_small.split_unlimited_episodes = ctx.split_diag.unlimited_episodes;
        vis.big_small.split_over_limit  = ctx.split_diag.over_limit;
        vis.big_small.split_theta_small_max_abs = ctx.split_diag.theta_small_max_abs;
        vis.big_small.split_soft_min    = ctx.split_diag.soft_min;
        vis.big_small.split_soft_max    = ctx.split_diag.soft_max;
        // 小 yaw 轴相对大 yaw 轴的有效偏移（大 yaw 系）：roll 节点位置 +
        // Ry(当前 roll 角)·small yaw 节点位置（取变换树同一实现）
        vis.big_small.small_axis_offset = tree_.effectiveSmallYawAxisOffset();
    }

    vis.fps = fps_.fps();
    vis.frame_timestamp = result.frame_timestamp;

    // 成员缓冲复用：尺寸/类型不变时 create 不重新分配，仅 copyTo 拷贝像素
    render_buf_.create(result.frame.size(), result.frame.type());
    result.frame.copyTo(render_buf_);
    armor_vis_.render(render_buf_, vis, tree_, *camera_proj_, armor_options_,
                      RobotConfig::instance().armor.modelName);

    // XY 平面窗口每帧刷新（窗口未开启时内部直接返回；仅可视化线程调用）
    armor_vis_.renderXY(vis);
}

void VisualizeOutput::renderPowerRune(const PipelineResult& result, tcs::RobotController* rc)
{
    const PowerRunePerception& p = result.power_rune;

    PowerRuneVisualizationData vis;
    vis.detection.detections = p.detections;

    if (p.pose_valid) {
        vis.raw_pose.world_pos     = p.pr_world_posi;
        vis.raw_pose.world_euler   = p.pr_world_euler;
        vis.raw_pose.world_rot_mat = p.pr_world_rot_mat;
    }

    vis.filtered_pose.filtered_omega = p.filtered_omega;
    vis.filtered_pose.jump_a = p.jump_a;
    vis.filtered_pose.flip = p.flip;
    vis.filtered_pose.filtered_pos = p.filtered_pos;
    vis.filtered_pose.filtered_R = p.filtered_R;
    vis.filtered_pose.target_rotation_counts = p.filtered_rotation_counts;

    if (power_rune_options_.filtered_pose && p.pose_valid && !p.filtered_rotation_counts.empty()) {
        vis.filtered_target_points = TargetPositionCalculator::calculate(
            p.filtered_pos, p.filtered_R, p.filtered_rotation_counts);
    }

    vis.roll_predictor.fit_valid = p.fit_valid;
    vis.roll_predictor.big_params = p.big_params;
    vis.roll_predictor.small_params = p.small_params;
    vis.roll_predictor.direction = p.direction;
    vis.roll_predictor.fit_method = p.fit_method;
    vis.roll_predictor.correction_bias = p.correction_bias;
    vis.roll_predictor.fitted_curve = p.fitted_curve;
    vis.roll_predictor.raw_points = p.raw_points;

    if (power_rune_options_.predicted_pose && p.fit_valid && p.predictor_lambda) {
        vis.roll_predictor.predictor_prediction = (*p.predictor_lambda)(0.3f);
    }
    if (power_rune_options_.predicted_pose && result.predictor_valid) {
        // 靶点预测函数由流水线组装进 result.predictor（Predictor::function，
        // 统一签名 (double) -> (预测车体中心, 预测目标点列表)，取 second 为靶点
        // 列表）；可视化数据仍用 Vec3f，逐个转换。
        // 能量机关恒预测全部 5 个靶点，result.predictor.masked_indices 中为本帧
        // 不存在的靶点下标，随可视化数据下发以便只绘制存在的靶点。
        const auto pts = result.predictor.function(0.3).second;
        vis.predictor_target_points.clear();
        vis.predictor_target_points.reserve(pts.size());
        for (const auto& pt : pts) {
            vis.predictor_target_points.emplace_back(pt.x, pt.y, pt.z);
        }
        vis.predictor_masked_indices = result.predictor.masked_indices;
    }

    // 成员缓冲复用：尺寸/类型不变时 create 不重新分配，仅 copyTo 拷贝像素
    render_buf_.create(result.frame.size(), result.frame.type());
    result.frame.copyTo(render_buf_);
    power_rune_vis_.render(render_buf_, vis, tree_, *camera_proj_, power_rune_options_);
    if (power_rune_options_.fit_window) power_rune_vis_.renderFitWindow(vis);
}
