// ArmorPipeline.cpp — 装甲板感知流水线实现（5 阶段，输出 PipelineResult）
#include "common/TransformTree/TfTreeSync.h"
#include "Armor/ArmorPipeline.h"
#include "common/PathResolver.h"
#include "common/RobotConfig.h"

#include <string>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace {

// ── stage4 装甲板轴-方向夹角硬约束的目标余弦（Python 精确计算）──
//   cos75° = (√6−√2)/4 = 0.25881904510252074
//   cos105° = −cos75°  = −0.25881904510252074
constexpr double kArmorCos75  = 0.25881904510252074;   // 本体 y(前)轴与 world 竖直方向夹角 75°
constexpr double kArmorCos105 = -0.25881904510252074;  // 本体 y(前)轴与 world 竖直方向夹角 105°

// 配置文件 armor 段 → OutpostESEKF::Params（字段一一对应）
OutpostESEKF::Params makeEsekfParams(const RobotConfig::ArmorParams& p) {
    OutpostESEKF::Params r;
    r.positionNoise        = p.esekf.positionNoise;
    r.rotationNoise        = p.esekf.rotationNoise;
    r.measurementNoise     = p.esekf.measurementNoise;
    r.orientationZRegNoise = p.esekf.orientationZRegNoise;
    r.dzNoise              = p.esekf.dzNoise;
    r.dzSearchRange        = p.esekf.dzSearchRange;
    r.dzLimit              = p.esekf.dzLimit;
    r.initPositionNoise    = p.esekf.initPositionNoise;
    r.initOrientationNoise = p.esekf.initOrientationNoise;
    r.initYawRateNoise     = p.esekf.initYawRateNoise;
    r.initDz2Noise         = p.esekf.initDz2Noise;
    r.initDz3Noise         = p.esekf.initDz3Noise;
    r.observationLostTimeoutSec = p.observationLostTimeoutSec;
    return r;
}

// 配置 armor.roi + 相机内参 → ArmorRoi::Planner::Params（字段一一对应）
ArmorRoi::Planner::Params makeRoiParams(const RobotConfig& cfg,
                                        const RobotConfig::CameraParams& camera) {
    ArmorRoi::Planner::Params p;
    const RobotConfig::ArmorParams::RoiParams& r = cfg.armor.roi;
    p.enabled          = r.enabled;
    p.targetSpanM      = r.targetSpanM;
    p.targetMinRoiShortSidePx = r.targetMinRoiShortSidePx;
    p.monitorInterval  = r.monitorInterval;
    p.fullFrameHoldSec = r.fullFrameHoldSec;
    p.scanInterval     = r.scanInterval;
    p.tileOverlapPx    = r.tileOverlapPx;
    p.bboxExpandFactor = r.bboxExpandFactor;
    p.boundaryMarginPx = r.boundaryMarginPx;
    p.inputWidth       = cfg.armor.inputWidth;
    p.inputHeight      = cfg.armor.inputHeight;
    p.fx               = camera.cameraMatrix.at<double>(0, 0);
    p.fy               = camera.cameraMatrix.at<double>(1, 1);
    return p;
}

} // namespace

// ==================== 阶段上下文构造 ====================

// 构造本流水线所用的推理器（模型编译 + 预热；由 armor_infer_process 的 main 调用）
std::unique_ptr<ArmorDetect::ArmorInfer> ArmorPipeline::createInfer()
{
    const RobotConfig& cfg = RobotConfig::instance();
    // 模型路径（相对项目根目录，经 PathResolver 解析；以 / 开头为绝对路径）
    std::string model_path = (!cfg.armor.modelPath.empty() && cfg.armor.modelPath[0] == '/')
        ? cfg.armor.modelPath
        : PathResolver::resolvePath(cfg.armor.modelPath);
    // 本进程专属模型缓存目录（ONNX→IR 转换产物存放处，不存在时自动创建）
    std::string cache_dir = PathResolver::resolvePath("cache/armor");
    return std::make_unique<ArmorDetect::ArmorInfer>(
        model_path, cfg.armor.device,
        cfg.armor.inputWidth, cfg.armor.inputHeight, cfg.armor.maxBatch,
        nullptr, cache_dir);
}

ArmorPipeline::Stage4Ctx::Stage4Ctx(const RobotConfig::CameraParams& camera)
    : camera_proj(std::make_shared<CameraProjection>(
          camera.cameraMatrix, camera.distCoeffs,
          ImageResolution{camera.width, camera.height})) {}

ArmorPipeline::Stage5Ctx::Stage5Ctx(const RobotConfig::CameraParams& camera,
                                      const RobotConfig::ArmorParams& armor)
    : tree(std::make_shared<RobotTfTree>()),
      camera_proj(std::make_shared<CameraProjection>(
          camera.cameraMatrix, camera.distCoeffs,
          ImageResolution{camera.width, camera.height})),
      esekf(std::make_unique<OutpostESEKF>(tree, camera_proj,
                                    ArmorModel::OUTPOST_POINTS_3D_LIST,
                                    ArmorModel::OUTPOST_TARGET_CENTER_3D_LIST,
                                    makeEsekfParams(armor))) {
    // label 0~5 每类一个封装 EKF：全部可调参数取自 config armor.super_power_ekf
    // 段（字段与 ClassEKF::Params 一一对应，经 buildConfig 组装成原接口 YAML 节点）
    const RobotConfig::ArmorParams::SuperPowerEkfParams& sp =
        armor.superPowerEkf;
    sp_ekf::ClassEKF::Params class_params;
    class_params.observationLostTimeoutSec   = sp.observationLostTimeoutSec;
    class_params.initialRadiusM              = sp.initialRadiusM;
    class_params.jointUpdateEnabled          = sp.jointUpdateEnabled;
    class_params.minDetectCount              = sp.minDetectCount;
    class_params.maxTempLostCount            = sp.maxTempLostCount;
    class_params.maxDtSec                    = sp.maxDtSec;
    class_params.armorNum                    = sp.armorNum;
    class_params.angularVelocityFitWindowSec = sp.angularVelocityFitWindowSec;
    class_params.angularVelocityFitMinSamples = sp.angularVelocityFitMinSamples;
    class_params.jointMaxNis                 = sp.jointMaxNis;
    class_params.jointMaxSecondaryPositionErrorM = sp.jointMaxSecondaryPositionErrorM;
    class_params.jointMaxSecondaryAngleErrorRad  = sp.jointMaxSecondaryAngleErrorRad;
    class_params.jointMeasurementVarianceScale   = sp.jointMeasurementVarianceScale;
    class_params.jointAngleVarianceScale         = sp.jointAngleVarianceScale;
    for (auto& class_ekf : class_ekfs) {
        class_ekf = sp_ekf::ClassEKF(class_params);
    }
    // label 7~8 各一个最新物体位姿保持：重置时间同样复用 observation_lost_timeout
    sp_ekf::NewestObjectTracker::Params newest_object_params;
    newest_object_params.resetTimeoutSec = armor.observationLostTimeoutSec;
    for (auto& tracker : newest_object_trackers) {
        tracker = sp_ekf::NewestObjectTracker(newest_object_params);
    }
}

// ==================== 构造 ====================

ArmorPipeline::ArmorPipeline(const std::array<int, NUM_QUEUES>& queue_max_sizes,
                                 float min_delay_seconds,
                                 const RobotConfig::CameraParams& camera)
    : queue_max_sizes_(queue_max_sizes)
    , min_delay_seconds_(min_delay_seconds)
    , stage5_stick_priority_m_(RobotConfig::instance().armor.targetSelection.stage5StickPriorityM)
    , fire_observation_timeout_s_(RobotConfig::instance().armor.fireObservationTimeout)
    , s1_(RobotConfig::instance().armor.inputWidth,
          RobotConfig::instance().armor.inputHeight,
          RobotConfig::instance().armor.modelName)
    , s4_(camera)
    , s5_(camera, RobotConfig::instance().armor)
{
    const RobotConfig& cfg = RobotConfig::instance();
    const RobotConfig::PipelineParams& pipe = cfg.armor.pipeline;

    // 自适应 ROI 规划器（参数见 config armor.roi；相机内参提供距离 → 像素换算）
    roi_planner_ = std::make_unique<ArmorRoi::Planner>(makeRoiParams(cfg, camera));

    // 后处理颜色过滤初值：电控遥测颜色的合法初始值（config mcu_telemetry.color.initial）。
    // 运行期由 main 遥测线程按控制器最新颜色调用 setDetectColor() 更新。
    detect_color_.store(static_cast<int>(cfg.mcuTelemetry.color.initial),
                        std::memory_order_relaxed);

    // 推理器在独立进程 armor_infer_process 中（仅推理一步；预处理/后处理在本
    // 进程），本阶段经共享内存通信调用，推理进程未启动时阻塞等待。
    // 推理卡死强制重启时限取自 config common.infer_force_restart_timeout_sec
    s2_.client = std::make_unique<Infer::InferShmClient>(cfg.armor.shmKey,
                                                         cfg.common.inferForceRestartTimeoutSec);
    // ── 类别处理规则（config armor.inference.class_handling）──
    // 由 RobotConfig 的位图/映射表转换为后处理器使用的规则（忽略列表 + 映射列表）：
    // 模型直接检测出的类别先按忽略列表丢弃，再按映射列表做一次类别替换。
    ArmorDetect::ClassHandling class_handling;
    class_handling.ignore  = cfg.armor.classHandling.ignore;
    class_handling.mapping = cfg.armor.classHandling.mapping;
    s3_.postprocessor = std::make_unique<ArmorDetect::ArmorPostprocessor>(
        cfg.armor.inputWidth, cfg.armor.inputHeight, 0, cfg.armor.modelName, class_handling);

    // 模型路径（仅用于打印 banner；推理器构造见 createInfer，由 main 调用）
    std::string model_path = (!cfg.armor.modelPath.empty() && cfg.armor.modelPath[0] == '/')
        ? cfg.armor.modelPath
        : PathResolver::resolvePath(cfg.armor.modelPath);

    std::cout << "========================================" << std::endl;
    std::cout << "Armor Pipeline (5 stages)" << std::endl;
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "    Model name: " << cfg.armor.modelName << std::endl;
    std::cout << "    Model: " << model_path << std::endl;
    std::cout << "    Device: " << cfg.armor.device << std::endl;
    std::cout << "    Input resolution: " << cfg.armor.inputWidth << "x" << cfg.armor.inputHeight << std::endl;
    // 自适应 ROI 参数（便于运行时核对配置是否生效）
    {
        const RobotConfig::ArmorParams::RoiParams& roi = cfg.armor.roi;
        std::cout << "    Adaptive ROI: " << (roi.enabled ? "on" : "off")
                  << " (target_span=" << roi.targetSpanM << "m"
                  << ", target_min_roi=" << roi.targetMinRoiShortSidePx << "px"
                  << ", monitor=" << roi.monitorInterval << "f"
                  << ", hold=" << roi.fullFrameHoldSec << "s"
                  << ", scan=" << roi.scanInterval << "f"
                  << ", overlap=" << roi.tileOverlapPx << "px"
                  << ", bbox_k=" << roi.bboxExpandFactor
                  << ", boundary=" << roi.boundaryMarginPx << "px)" << std::endl;
    }
    std::cout << "    Inference model max batch: " << cfg.armor.maxBatch << std::endl;
    std::cout << "    Stage batch (preprocess/infer/postprocess): "
              << pipe.preprocessBatch << "/" << pipe.inferenceBatch << "/"
              << pipe.postprocessBatch << std::endl;
    std::cout << "    Queue sizes (input/inter0..3/output):";
    for (int q : pipe.queueMaxSizes) std::cout << " " << q;
    std::cout << std::endl;
    std::cout << "    Confidence threshold: " << conf_threshold_ << std::endl;
    std::cout << "    NMS threshold: " << nms_threshold_ << std::endl;
    // 类别处理（忽略列表 + 映射列表）：只打印非空项，便于运行时核对配置是否生效
    {
        std::string ignore_list, mapping_list;
        for (size_t i = 0; i < cfg.armor.classHandling.ignore.size(); ++i) {
            if (!cfg.armor.classHandling.ignore[i]) continue;
            if (!ignore_list.empty()) ignore_list += ", ";
            ignore_list += std::to_string(i);
        }
        for (size_t i = 0; i < cfg.armor.classHandling.mapping.size(); ++i) {
            const int to = cfg.armor.classHandling.mapping[i];
            if (to == (int)i) continue;   // 恒等项（未配置映射）不打印
            if (!mapping_list.empty()) mapping_list += ", ";
            mapping_list += std::to_string(i) + "->" + std::to_string(to);
        }
        std::cout << "    Class handling: ignore=[" << ignore_list << "] mapping={"
                  << mapping_list << "}" << std::endl;
    }
    std::cout << "    Min delay: " << min_delay_seconds_ << "s" << std::endl;
    std::cout << "========================================" << std::endl;

    // ---- 阶段1：预处理 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &input_queue_;
        cfg.output_queue = &inter_queues_[0];
        cfg.input_mtx    = &input_mtx_;
        cfg.input_cv     = &input_cv_;
        cfg.max_batch    = pipe.preprocessBatch;
        cfg.output_max   = queue_max_sizes_[1];
        cfg.process_fn   = [this](DataDeque& data) { processStage1(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };
        stage1_.launch(cfg);
    }

    // ---- 阶段2：推理 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[0];
        cfg.output_queue = &inter_queues_[1];
        cfg.max_batch    = pipe.inferenceBatch;
        cfg.output_max   = queue_max_sizes_[2];
        cfg.process_fn   = [this](DataDeque& data) { processStage2(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };
        stage2_.launch(cfg);
    }

    // ---- 阶段3：后处理 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[1];
        cfg.output_queue = &inter_queues_[2];
        cfg.max_batch    = pipe.postprocessBatch;
        cfg.output_max   = queue_max_sizes_[3];
        cfg.process_fn   = [this](DataDeque& data) { processStage3(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };
        stage3_.launch(cfg);
    }

    // ---- 阶段4：PnP + 坐标转换 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[2];
        cfg.output_queue = &inter_queues_[3];
        cfg.max_batch    = 1;
        cfg.output_max   = queue_max_sizes_[4];
        cfg.process_fn   = [this](DataDeque& data) { processStage4(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };
        stage4_.launch(cfg);
    }

    // ---- 阶段5：OutpostESEKF ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[3];
        cfg.output_queue = &output_queue_;
        cfg.output_mtx   = &output_mtx_;
        cfg.max_batch    = 1;
        cfg.output_max   = queue_max_sizes_[5];
        cfg.process_fn   = [this](DataDeque& data) { processStage5(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };
        stage5_.launch(cfg);
    }

    // 阶段线程启动后再启动调度器
    scheduler_thread_ = std::thread(&ArmorPipeline::schedulerLoop, this);
}

// ==================== 析构 ====================

ArmorPipeline::~ArmorPipeline()
{
    scheduler_exit_.store(true);
    {
        std::lock_guard<std::mutex> lock(scheduler_mtx_);
        scheduler_should_check_ = true;
    }
    scheduler_cv_.notify_one();

    stage1_.shutdown();
    stage2_.shutdown();
    stage3_.shutdown();
    stage4_.shutdown();
    stage5_.shutdown();

    if (scheduler_thread_.joinable()) scheduler_thread_.join();
}

// ==================== 阶段处理函数 ====================

void ArmorPipeline::processStage1(DataDeque& data)
{
    // 展平本批全部识别视图（全画面或 ROI）。ROI 直接引用原画面的子矩阵，
    // 由 resize 读取，不单独复制像素；功能关闭时每帧只有一个全画面视图。
    size_t total_views = 0;
    for (auto& d : data) total_views += d->initial.roi_plan.views.size();

    std::vector<cv::Mat> roi_views;   // ROI 子矩阵（浅引用，生命周期覆盖本次预处理）
    roi_views.reserve(total_views);
    std::vector<const cv::Mat*> frame_ptrs;
    std::vector<cv::Mat*> preprocessed_ptrs;
    frame_ptrs.reserve(total_views);
    preprocessed_ptrs.reserve(total_views);

    for (auto& d : data) {
        const ArmorRoi::Plan& plan = d->initial.roi_plan;
        d->stage1.frames.resize(plan.views.size());
        for (size_t v = 0; v < plan.views.size(); ++v) {
            const ArmorRoi::View& view = plan.views[v];
            if (view.full_frame) {
                frame_ptrs.push_back(&d->initial.frame);
            } else {
                roi_views.emplace_back(d->initial.frame(view.rect));
                frame_ptrs.push_back(&roi_views.back());
            }
            preprocessed_ptrs.push_back(&d->stage1.frames[v]);
        }
    }

    s1_.preprocessor.preprocess(frame_ptrs, preprocessed_ptrs);
}

void ArmorPipeline::processStage2(DataDeque& data)
{
    // 展平本批全部识别视图（全画面与 ROI 交替出现，顺序与各帧 roi_plan.views 一致）
    std::vector<const cv::Mat*> preprocessed_ptrs;
    std::vector<Infer::OutputBuffer*> outs;
    for (auto& d : data) {
        const size_t n = d->initial.roi_plan.views.size();
        d->stage2.outputs.resize(n);
        for (size_t v = 0; v < n; ++v) {
            preprocessed_ptrs.push_back(&d->stage1.frames[v]);
            outs.push_back(&d->stage2.outputs[v]);
        }
    }

    // 推理器在独立进程（armor_infer_process）中：经共享内存通信调用，推理进程未
    // 启动时此处阻塞等待。共享内存协议每次请求最多 InferShm::MAX_IMAGES 张图，
    // 视图总数超过该值时按顺序分块请求（同一帧的多个视图落在同一次或相邻请求内，
    // 由推理进程按已编译 batch 自行拆批，与一次整批请求等价）。
    for (size_t start = 0; start < preprocessed_ptrs.size(); start += InferShm::MAX_IMAGES) {
        const size_t n = std::min<size_t>(InferShm::MAX_IMAGES,
                                          preprocessed_ptrs.size() - start);
        std::vector<const cv::Mat*> sub_imgs(
            preprocessed_ptrs.begin() + start, preprocessed_ptrs.begin() + start + n);
        std::vector<Infer::OutputBuffer*> sub_outs(
            outs.begin() + start, outs.begin() + start + n);
        if (!s2_.client->runInference(sub_imgs, sub_outs)) {
            // 通信失败：丢弃本批全部结果（下游按无检测处理）
            for (auto& d : data) d->stage2.outputs.clear();
            return;
        }
    }
}

void ArmorPipeline::processStage3(DataDeque& data)
{
    // 调试开关：UAP_DEBUG_ROI=1 时打印每个识别视图的原始检测数与合并后检测数
    static const bool roi_debug = []() {
        const char* env = std::getenv("UAP_DEBUG_ROI");
        return env != nullptr && std::string(env) == "1";
    }();

    // 展平本批全部识别视图：每个视图用自己的截取尺寸做模型坐标 → 原图坐标缩放
    struct ViewRef { size_t data_index; size_t view_index; };
    std::vector<ArmorDetect::BatchOutput> outputs;
    std::vector<int> orig_ws, orig_hs;
    std::vector<ViewRef> refs;
    for (size_t i = 0; i < data.size(); ++i) {
        ArmorPipelineData* d = data[i].get();
        const ArmorRoi::Plan& plan = d->initial.roi_plan;
        if (d->stage2.outputs.size() != plan.views.size())
            continue;   // 推理通信失败（阶段2 已清空输出）：本帧按无检测处理
        for (size_t v = 0; v < plan.views.size(); ++v) {
            const Infer::OutputBuffer& out = d->stage2.outputs[v];
            outputs.push_back({out.data.data(), out.rows, out.cols});
            if (plan.views[v].full_frame) {
                orig_ws.push_back(d->initial.frame.cols);
                orig_hs.push_back(d->initial.frame.rows);
            } else {
                orig_ws.push_back(plan.views[v].rect.width);
                orig_hs.push_back(plan.views[v].rect.height);
            }
            refs.push_back({i, v});
        }
    }

    std::vector<std::vector<ArmorDetect::Object>> results;
    // 颜色过滤取最新电控颜色（0=仅红 / 1=仅蓝 / 2=双色 / 其它=都不通过）；
    // 由 main 遥测线程设置，与帧不严格对齐
    s3_.postprocessor->postprocessBatch(outputs, orig_ws, orig_hs,
                                        detect_color_.load(std::memory_order_relaxed),
                                        conf_threshold_, nms_threshold_, results);

    // 检测结果按视图分桶；ROI 视图的检测坐标（ROI 局部）平移回原图坐标系
    std::vector<std::vector<std::vector<ArmorDetect::Object>>> view_objects(data.size());
    for (size_t i = 0; i < data.size(); ++i)
        view_objects[i].resize(data[i]->initial.roi_plan.views.size());
    for (size_t k = 0; k < refs.size(); ++k) {
        const ViewRef& ref = refs[k];
        ArmorPipelineData* d = data[ref.data_index].get();
        const ArmorRoi::View& view = d->initial.roi_plan.views[ref.view_index];
        std::vector<ArmorDetect::Object>& objects = view_objects[ref.data_index][ref.view_index];
        objects = std::move(results[k]);
        if (view.full_frame) continue;
        for (auto& obj : objects) {
            obj.rect.x += (float)view.rect.x;
            obj.rect.y += (float)view.rect.y;
            for (int j = 0; j < 8; j += 2) {
                obj.landmarks[j]     += (float)view.rect.x;
                obj.landmarks[j + 1] += (float)view.rect.y;
            }
        }
    }

    // 规划器合并各视图：丢弃 ROI 边界截断框、丢弃全画面中与 ROI 重复的框、
    // 检测到 ROI 外/边界物体时触发全画面保持；保留下来的检测进入阶段4/5。
    for (size_t i = 0; i < data.size(); ++i) {
        ArmorPipelineData* d = data[i].get();
        const std::vector<std::vector<ArmorDetect::Object>>& view_objs = view_objects[i];
        std::vector<std::vector<ArmorRoi::Detection>> view_dets(view_objs.size());
        for (size_t v = 0; v < view_objs.size(); ++v) {
            view_dets[v].reserve(view_objs[v].size());
            for (const auto& obj : view_objs[v])
                view_dets[v].push_back({obj.rect, obj.label});
        }
        const std::vector<std::vector<char>> keep =
            roi_planner_->filterDetections(d->initial.roi_plan, view_dets);
        std::vector<ArmorDetect::Object> merged;
        for (size_t v = 0; v < view_objs.size(); ++v)
            for (size_t k = 0; k < view_objs[v].size(); ++k)
                if (keep[v][k]) merged.push_back(view_objs[v][k]);
        d->stage3.objects = std::move(merged);

        // 调试（UAP_DEBUG_ROI=1）：每个识别视图的原始检测数与合并后检测数
        if (roi_debug) {
            std::cout << "[ROI检测] " << ArmorRoi::modeName(d->initial.roi_plan.mode) << " 视图:";
            for (size_t v = 0; v < view_objs.size(); ++v) {
                std::cout << " " << view_objs[v].size();
                if (!d->initial.roi_plan.views[v].full_frame)
                    std::cout << "(ROI)";
            }
            std::cout << " 合并: " << d->stage3.objects.size();
            for (const auto& obj : d->stage3.objects) {
                std::cout << " [label=" << obj.label << " (" << obj.rect.x << ","
                          << obj.rect.y << "," << obj.rect.width << "x"
                          << obj.rect.height << ") prob=" << obj.prob << "]";
            }
            std::cout << std::endl;
        }
    }
}

void ArmorPipeline::processStage4(DataDeque& data)
{
    if (data.empty()) return;
    ArmorPipelineData* d = data.front().get();
    const ExtraInputInfo& info = d->initial.extra_info;

    // 同步本阶段独立变换树（ExtraInputInfo = StrictPose + 底盘 xyz）
    RobotTfTree& tree = s4_.tree;
    // 同步本阶段独立变换树（ExtraInputInfo = 底盘位姿 + **当前构型**的关节角包；
    // 构型取包与越界检查统一在 TfTreeSync 中完成）
    syncTreeFromExtraInfo(tree, info);

    // world 系竖直向上 (0,0,1) 经 tf 旋转到 cam 系（仅方向，不带平移；云台
    // yaw/pitch 每帧变化，故每帧重算一次；供 stage4 轴-方向夹角约束用）
    const cv::Vec3f world_up_cam = tree.transformVector(
        RobotTfTree::WORLD, RobotTfTree::CAMERA, cv::Vec3f(0.0f, 0.0f, 1.0f));

    const auto& objects = d->stage3.objects;
    auto& world_positions  = d->stage4.world_positions;
    auto& world_eulers     = d->stage4.world_eulers;
    auto& reprojected      = d->stage4.reprojected_points;

    // 调试（UAP_DEBUG_ROI=1）：本帧进入 PnP 的物体数与成功数
    static const bool roi_debug = []() {
        const char* env = std::getenv("UAP_DEBUG_ROI");
        return env != nullptr && std::string(env) == "1";
    }();
    size_t pnp_ok_count = 0;

    // 按装甲板种类（类别 label 0~8）组织 stage4 数据：外层 vector 索引 = 类别，
    // 每帧重置为 NUM_CLASSES 个槽位（槽内为默认值：空观测、初始化 PnP 未成功）
    d->stage4.categories.clear();
    d->stage4.categories.resize(ArmorDetect::NUM_CLASSES);

    for (size_t i = 0; i < objects.size(); ++i) {
        const auto& obj = objects[i];

        // 提取 4 个关键点作为 2D 图像点（已在原图坐标系）
        std::vector<cv::Point2f> image_points = {
            cv::Point2f(obj.landmarks[0], obj.landmarks[1]),  // 左上
            cv::Point2f(obj.landmarks[2], obj.landmarks[3]),  // 左下
            cv::Point2f(obj.landmarks[4], obj.landmarks[5]),  // 右下
            cv::Point2f(obj.landmarks[6], obj.landmarks[7])   // 右上
        };
        // 按装甲板种类分类：该物体的观测关键点与世界位姿写入对应类别
        // （obj.label 0~8）的槽位，供 OutpostESEKF 等下游阶段按类别使用
        auto& cat = d->stage4.categories[obj.label];
        cat.all_image_points.push_back(image_points);

        auto& loacl_points_3d = 
            ((obj.label == 1) || (obj.label == 8)) ?
            ArmorModel::BIG_ARMOR_POINTS_3D_LOCAL : 
            ArmorModel::SMALL_ARMOR_POINTS_3D_LOCAL;

        // ── label 0~6：带轴-方向夹角硬约束的 Ceres 精化（先 OpenCV 粗解再精化）；
        //    7/8（基地）不约束，保持纯 OpenCV ──
        // 约束（仅一条）：本体 y(前向/法线)轴 与「world 系 (0,0,1) 竖直向上经 tf
        // 变换到 cam 系的方向」的夹角余弦 = cos75°/cos105°（0~5 / 6 前哨站）
        const bool use_constraints = (obj.label >= 0 && obj.label <= ArmorDetect::OUTPOST_CLASS);
        std::vector<AxisCosConstraintParam> constraints;
        std::vector<int> flags = {cv::SOLVEPNP_IPPE, cv::SOLVEPNP_ITERATIVE};
        if (use_constraints) {
            AxisCosConstraintParam c2;
            c2.axis_body_cam = cv::Vec3f(0, 1, 0);
            c2.dir_cam       = world_up_cam;
            c2.target_cos    = (obj.label == ArmorDetect::OUTPOST_CLASS) ? kArmorCos75 : kArmorCos105;
            constraints.push_back(c2);
            flags.push_back(CameraProjection::SOLVEPNP_CERES);
        }

        cv::Vec3f position_cam, euler_cam;
        bool pnp_ok = s4_.camera_proj->solvePnP_Cam(
            loacl_points_3d, image_points,
            flags, position_cam, euler_cam, constraints);
        if (pnp_ok) ++pnp_ok_count;
        d->stage4.pose_valid.push_back(pnp_ok);

        cv::Vec3f world_pos(0, 0, 0);
        cv::Vec3f world_euler(0, 0, 0);
        if (pnp_ok) {
            world_pos = tree.transformPoint(RobotTfTree::CAMERA, RobotTfTree::WORLD, position_cam);
            world_euler = tree.transformEuler(RobotTfTree::CAMERA, RobotTfTree::WORLD, euler_cam);

            // 3D 角点重投影（图像坐标，供可视化绘制序号）
            std::vector<cv::Point2f> reprojected_pts;
            std::vector<cv::Point3f> reprojected_pts_3d_cam =
                CoordinateTransform::transformPoints(position_cam, euler_cam,
                                                     loacl_points_3d);
            s4_.camera_proj->projectPoints_Cam(reprojected_pts_3d_cam, reprojected_pts);
            reprojected.push_back(std::move(reprojected_pts));
        }
        world_positions.push_back(world_pos);
        world_eulers.push_back(world_euler);
        cat.world_pos.push_back(world_pos);      // 按类别存储：与 cat.all_image_points 一一对应
        cat.world_euler.push_back(world_euler);
    }

    // 调试（UAP_DEBUG_ROI=1）：PnP 成功数与各物体类别
    if (roi_debug) {
        std::cout << "[ROI位姿] 物体:" << objects.size() << " PnP成功:" << pnp_ok_count << " 类别:";
        for (const auto& obj : objects) std::cout << " " << obj.label;
        std::cout << std::endl;
    }
}

void ArmorPipeline::processStage5(DataDeque& data)
{
    if (data.empty()) return;
    ArmorPipelineData* d = data.front().get();
    const ExtraInputInfo& info = d->initial.extra_info;
    const auto& ts = d->initial.frame_timestamp;

    // 同步本阶段独立变换树（OutpostESEKF 内部投影依赖）
    RobotTfTree& tree = *s5_.tree;
    // 同步本阶段独立变换树（ExtraInputInfo = 底盘位姿 + **当前构型**的关节角包；
    // 构型取包与越界检查统一在 TfTreeSync 中完成）
    syncTreeFromExtraInfo(tree, info);

    // ── OutpostESEKF 统一帧处理（label 6 装甲板）──
    // 观测超时重置 / 初始化 / 更新（观测截断）/ 无观测仅预测均由
    // OutpostESEKF::processFrame 内部自动分派
    const auto& armor_cat = d->stage4.categories[ArmorDetect::OUTPOST_CLASS];
    const bool esekf_initialized = s5_.esekf->processFrame(armor_cat.all_image_points, ts);

    // ── 移植 SuperPower EKF：label 0~5 每类一个 ──
    // 每类使用其对应的数据（stage4.categories[label]）调用一次其对应的封装实例
    // （s5_.class_ekfs[label]），初始化 / predict+update / 超时自动销毁 均由
    // ClassEKF::processFrame 内部自行判断，此处不再展开任何更新逻辑。
    for (int label = 0; label < NUM_CLASS_EKF; ++label) {
        const auto& cat = d->stage4.categories[label];
        s5_.class_ekfs[label].processFrame(cat.world_pos, cat.world_euler, ts);
    }

    // ── 最新物体位姿保持：label 7~8（基地/基地大装甲）──
    for (int label = ArmorDetect::BASE_CLASS; label <= ArmorDetect::BASE_LARGE_CLASS; ++label) {
        const auto& cat = d->stage4.categories[label];
        s5_.newest_object_trackers[label - ArmorDetect::BASE_CLASS]
            .processFrame(cat.world_pos, cat.world_euler, ts);
    }

    // ── 选择本帧使用的目标滤波结果 ──
    // 有效候选：OutpostESEKF（esekf_initialized）、label 0~5 移植 EKF
    // （state_available_）、label 7~8 最新物体（valid()）。基础指标仍为车体中心
    // 距底盘系原点（world 系，chassis_x/y/z）的距离；在此基础上做 L1 目标级滞回：
    // 上一帧选中的目标（last_chosen_label_）若本帧仍为候选，则其“被比较距离”减去
    // stage5_stick_priority_m_（米，config armor.target_selection）作为优先度——
    // 其它目标须比它明显更近（超过该优先度）才会切换，避免多候选来回抖动。
    // stage5 目标级滞回无条件启用（与目标角速度无关）。
    const cv::Vec3d chassis_origin(info.chassis_x, info.chassis_y, info.chassis_z);
    const int stick_label = last_chosen_label_;
    double best_dist = std::numeric_limits<double>::infinity();
    int best_label = -1;
    // 计算“参与比较的距离”：当前（滞回）目标减去优先度。
    auto consider = [&](int label, double dist) {
        double eff = dist;
        if (label == stick_label) eff -= stage5_stick_priority_m_;
        if (eff < best_dist) {
            best_dist = eff;
            best_label = label;
        }
    };
    if (esekf_initialized) {
        consider(ArmorDetect::OUTPOST_CLASS,   // 6：OutpostESEKF
                 cv::norm(s5_.esekf->getPosition() - chassis_origin));
    }
    for (int label = 0; label < NUM_CLASS_EKF; ++label) {
        if (!s5_.class_ekfs[label].stateAvailable()) continue;
        consider(label, cv::norm(s5_.class_ekfs[label].getPosition() - chassis_origin));
    }
    for (int label = ArmorDetect::BASE_CLASS; label <= ArmorDetect::BASE_LARGE_CLASS; ++label) {
        const sp_ekf::NewestObjectTracker& tracker =
            s5_.newest_object_trackers[label - ArmorDetect::BASE_CLASS];
        if (!tracker.valid()) continue;
        consider(label, cv::norm(tracker.getPosition() - chassis_origin));
    }
    last_chosen_label_ = best_label;   // 记录本帧选中目标（供下一帧滞回）

    // ── L2 目标旋转角速度（随预测器下发，供 SequencePredictor 判定慢目标）──
    // 仅 esekf（前哨站，label 6）与 ClassEKF（label 0~5）有目标自身角速度属性：
    //   esekf → getYawRate()（绕世界系 z，rad/s）；ClassEKF → state_.w（rad/s），
    //   两者均带正负，此时角速度有效标志 = true。
    // 基地（label 7/8）无角速度属性、角速度当前不可用（EKF 未初始化 / 无 state）
    //   → 角速度填 0 且有效标志 = false（下游据此不判定慢目标）。
    // 慢目标判定（施密特触发器）已移入 SequencePredictor::predict：本流水线只
    // 提供角速度原始值与其有效标志，不再自行判定 slow_target。
    double target_omega = 0.0;
    bool   target_omega_valid = false;
    if (best_label == ArmorDetect::OUTPOST_CLASS && esekf_initialized) {
        target_omega = s5_.esekf->getYawRate();
        target_omega_valid = true;
    } else if (best_label >= 0 && best_label < NUM_CLASS_EKF &&
               s5_.class_ekfs[best_label].stateAvailable()) {
        target_omega = s5_.class_ekfs[best_label].getAngularVelocity();
        target_omega_valid = true;
    }
    d->stage5.target_omega = target_omega;
    d->stage5.target_omega_valid = target_omega_valid;

    // ── 禁火判据：所选目标距"最近一次真正观测到该类实体"的时长 ──
    // 每一类各自维护（与滤波器同源，只读本帧选中那一类）：
    //   - label 6  前哨站   ：OutpostESEKF 收到观测帧时刷新（无观测帧只 predict 外推）；
    //   - label 0~5 各类车  ：该类 ClassEKF 收到本类观测并进入更新时刷新
    //                        （无观测帧只 missUpdate 外推）；
    //   - label 7~8 基地    ：该类 NewestObjectTracker 收到本类观测时刷新
    //                        （无观测帧只冻结旧位姿）。
    // 超过 armor.fire_observation_timeout（> 0 时生效）⇒ fire_forbidden = true，
    // 两个云台输出模式据此把 fire 全置 false（瞄准序列照常下发，只禁止开火）。
    // 从未记录过观测时刻（时间戳为 epoch 0）时按"最保守"处理：禁止开火。
    if (best_label >= 0) {
        std::chrono::steady_clock::time_point last_real_obs{};
        if (best_label == ArmorDetect::OUTPOST_CLASS) {
            last_real_obs = s5_.esekf->lastObservationTime();
        } else if (best_label < NUM_CLASS_EKF) {
            last_real_obs = s5_.class_ekfs[best_label].lastObservationTime();
        } else {
            last_real_obs =
                s5_.newest_object_trackers[best_label - ArmorDetect::BASE_CLASS]
                    .lastObservationTime();
        }
        const bool has_last_obs = last_real_obs.time_since_epoch().count() > 0;
        d->stage5.since_observation_s = has_last_obs
            ? std::chrono::duration<double>(ts - last_real_obs).count()
            : 0.0;
        d->stage5.fire_forbidden =
            (fire_observation_timeout_s_ > 0.0) &&
            (!has_last_obs || d->stage5.since_observation_s > fire_observation_timeout_s_);
    }

    d->stage5.target_valid = (best_label >= 0);
    d->stage5.target_label = best_label;
    d->stage5.target_filter_type = TargetFilterType::NONE;
    if (best_label == ArmorDetect::OUTPOST_CLASS) {
        // OutpostESEKF（label 6 装甲板）结果
        d->stage5.target_filter_type = TargetFilterType::OUTPOST_ESEKF;
        d->stage5.target_world_points = s5_.esekf->getWorldPoints();
        d->stage5.target_pos = s5_.esekf->getPosition();
        d->stage5.target_R64 = s5_.esekf->getRotationMatrix();
        d->stage5.target_predictor = s5_.esekf->capturePosePredictor();
        d->stage5.target_predictor_timestamp = ts;   // 快照的 dt 零点 = 本帧时间戳
        d->stage5.target_pred_center_points = (*d->stage5.target_predictor)(0.0).second;
        // 屏蔽目标：自上次 reset 以来从未被观测到的装甲面（对应预测函数返回
        // 列表中这些面的瞄准点索引）不参与目标选择（随 Predictor 输出，
        // 由 SequencePredictor 过滤）
        d->stage5.masked_indices = s5_.esekf->unseenPlateIndices();
    } else if (best_label >= 0 && best_label < NUM_CLASS_EKF) {
        // 移植 EKF（label 0~5）结果：车体中心 / 旋转矩阵 / 4 块装甲位置预测器
        d->stage5.target_filter_type = TargetFilterType::CLASS_EKF;
        const sp_ekf::ClassEKF& class_ekf = s5_.class_ekfs[best_label];
        d->stage5.target_pos = class_ekf.getPosition();
        d->stage5.target_R64 = class_ekf.getRotationMatrix();
        d->stage5.target_predictor = class_ekf.capturePosePredictor();  // state 可用时非空
        d->stage5.target_predictor_timestamp = ts;
        // 屏蔽目标：自上次 reset 以来从未被观测到的装甲板（对应预测函数返回
        // 列表中这些板的瞄准点索引）不参与目标选择（随 Predictor 输出，
        // 由 SequencePredictor 过滤）
        d->stage5.masked_indices = class_ekf.unseenArmorIndices();
        if (d->stage5.target_predictor) {
            const std::vector<cv::Point3f> pts = (*d->stage5.target_predictor)(0.0).second;
            d->stage5.target_pred_center_points = pts;
            d->stage5.target_world_points = pts;   // 4 块装甲位置（world，米）
        }
    } else if (best_label >= ArmorDetect::BASE_CLASS &&
               best_label <= ArmorDetect::BASE_LARGE_CLASS) {
        // 最新物体位姿保持（label 7~8）结果：位置 / 旋转矩阵 / 1 点预测器
        d->stage5.target_filter_type = TargetFilterType::NEWEST_OBJECT;
        const sp_ekf::NewestObjectTracker& tracker =
            s5_.newest_object_trackers[best_label - ArmorDetect::BASE_CLASS];
        d->stage5.target_pos = tracker.getPosition();
        d->stage5.target_R64 = tracker.getRotationMatrix();
        d->stage5.target_predictor = tracker.capturePosePredictor();  // valid() 时非空
        d->stage5.target_predictor_timestamp = ts;
        if (d->stage5.target_predictor) {
            const std::vector<cv::Point3f> pts = (*d->stage5.target_predictor)(0.0).second;
            d->stage5.target_pred_center_points = pts;
            d->stage5.target_world_points = pts;   // 1 个点（world，米）
        }
    }

    // ── 自适应 ROI：把本帧所选目标的相机距离与投影图像点交给规划器 ──
    // 规划器据此决定下一帧目标 ROI 的中心（投影点）与尺寸（距离 → 固定物理边长
    // 对应的像素边长，短边下限 = target_min_roi_short_side_px）。目标无效 / 在相机
    // 后方 / 投影无效时交给规划器的目标状态无效，由规划器退回包围 ROI 或无目标模式。
    bool roi_target_valid = false;
    double roi_target_distance = 0.0;
    cv::Point2f roi_target_point(0.0f, 0.0f);
    if (best_label >= 0) {
        const cv::Vec3f target_cam = tree.transformPoint(
            RobotTfTree::WORLD, RobotTfTree::CAMERA,
            cv::Vec3f((float)d->stage5.target_pos[0],
                      (float)d->stage5.target_pos[1],
                      (float)d->stage5.target_pos[2]));
        roi_target_distance = (double)cv::norm(target_cam);
        // cam 系 y 轴为光轴正方向（见 CameraProjection 约定）：目标必须在相机前方
        if (target_cam[1] > 0.0f) {
            std::vector<cv::Point2f> projected;
            s5_.camera_proj->projectPoints_Cam(
                {cv::Point3f(target_cam[0], target_cam[1], target_cam[2])}, projected);
            if (projected.size() == 1 &&
                std::isfinite(projected[0].x) && std::isfinite(projected[0].y)) {
                roi_target_point = projected[0];
                roi_target_valid = true;
            }
        }
    }
    roi_planner_->observeTarget(best_label >= 0, roi_target_distance,
                                roi_target_point, roi_target_valid);

    // 调试（UAP_DEBUG_ROI=1）：本帧目标选取结果与交给规划器的 ROI 输入
    static const bool roi_debug = []() {
        const char* env = std::getenv("UAP_DEBUG_ROI");
        return env != nullptr && std::string(env) == "1";
    }();
    if (roi_debug) {
        int class_ekf_available = 0;
        for (int label = 0; label < NUM_CLASS_EKF; ++label)
            if (s5_.class_ekfs[label].stateAvailable()) ++class_ekf_available;
        std::cout << "[ROI目标] 选中label=" << best_label
                  << " 目标有效=" << (best_label >= 0 ? 1 : 0)
                  << " 距离=" << roi_target_distance
                  << " 投影有效=" << (roi_target_valid ? 1 : 0)
                  << " esekf=" << (esekf_initialized ? 1 : 0)
                  << " 可用EKF类别数=" << class_ekf_available << std::endl;
    }
}

// ==================== 事件驱动调度器 ====================

void ArmorPipeline::wakeScheduler()
{
    {
        std::lock_guard<std::mutex> lock(scheduler_mtx_);
        scheduler_should_check_ = true;
    }
    scheduler_cv_.notify_one();
}

void ArmorPipeline::tryAdvanceStages()
{
    stage1_.tryAdvance();
    stage2_.tryAdvance();
    stage3_.tryAdvance();
    stage4_.tryAdvance();
    stage5_.tryAdvance();

    {
        std::lock_guard<std::mutex> lk(input_mtx_);
        queue_sizes_[0].store(static_cast<int>(input_queue_.size()));
    }
    queue_sizes_[1].store(static_cast<int>(inter_queues_[0].size()));
    queue_sizes_[2].store(static_cast<int>(inter_queues_[1].size()));
    queue_sizes_[3].store(static_cast<int>(inter_queues_[2].size()));
    queue_sizes_[4].store(static_cast<int>(inter_queues_[3].size()));
    {
        std::lock_guard<std::mutex> lk(output_mtx_);
        queue_sizes_[5].store(static_cast<int>(output_queue_.size()));
    }
}

void ArmorPipeline::schedulerLoop()
{
    while (true) {
        {
            std::unique_lock<std::mutex> lock(scheduler_mtx_);
            scheduler_cv_.wait(lock, [this]() {
                return scheduler_should_check_ || scheduler_exit_.load();
            });
            if (scheduler_exit_.load()) return;
            scheduler_should_check_ = false;
        }
        // 推进阶段与 clear() 互斥：clear() 持 advance_mtx_ 时本循环阻塞，
        // 保证清空期间不会有 tryAdvance 拉新批或动中段队列。
        std::lock_guard<std::mutex> advance_lock(advance_mtx_);
        tryAdvanceStages();
    }
}

// ==================== 外部接口 ====================

bool ArmorPipeline::addFrame(cv::Mat frame,
                               const std::chrono::steady_clock::time_point& frame_timestamp,
                               const ExtraInputInfo& extra_info)
{
    auto data = std::make_unique<ArmorPipelineData>();
    // 自适应 ROI：取帧时决定本帧识别视图（全画面 / ROI，可含全画面监视视图）
    data->initial.roi_plan = roi_planner_->plan(frame.size());
    data->initial.frame = std::move(frame);
    data->initial.frame_timestamp = frame_timestamp;
    data->initial.extra_info = extra_info;

    // 输入缓冲满时直接丢弃新帧（不阻塞），避免输入线程被流水线处理速度拖住
    {
        std::lock_guard<std::mutex> lock(input_mtx_);
        if ((int)input_queue_.size() >= queue_max_sizes_[0]) {
            return false;   // 队列满：抛弃该帧
        }
        input_queue_.push_back(std::move(data));
    }

    wakeScheduler();
    return true;            // 成功加入输入缓冲队列
}

void ArmorPipeline::fillPerception(ArmorPipelineData* d, ArmorPerception& out)
{
    out.objects = d->stage3.objects;
    out.world_positions = d->stage4.world_positions;
    out.pose_valid = d->stage4.pose_valid;
    out.world_eulers = d->stage4.world_eulers;
    out.reprojected_points = d->stage4.reprojected_points;

    out.target_valid = d->stage5.target_valid;
    out.target_label = d->stage5.target_label;
    out.target_filter_type = d->stage5.target_filter_type;
    out.target_pos = d->stage5.target_pos;
    out.target_R64 = d->stage5.target_R64;
    out.target_world_points = d->stage5.target_world_points;
    out.target_pred_center_points = d->stage5.target_pred_center_points;
    // 禁火判据（所选目标距上次"真实观测"的时长 / 是否禁止开火，见 Stage5Data）
    out.since_observation_s = d->stage5.since_observation_s;
    out.fire_forbidden = d->stage5.fire_forbidden;
    // 目标预测函数快照（d->stage5.target_predictor）不再复制到感知结果：由
    // tryPopFrame 组装进 PipelineResult::predictor（Predictor::function）后随
    // 结果输出（见 tryPopFrame）。
    out.detection_count = d->stage3.objects.size();

    // 自适应 ROI：本帧全部识别视图（含全画面标志与 ROI 矩形），供可视化阶段绘制
    out.roi_views = d->initial.roi_plan.views;

    out.valid = true;
}

PipelineResult ArmorPipeline::tryPopFrame(const std::chrono::steady_clock::time_point& timestamp)
{
    PipelineResult result;

    result.queue_sizes.input   = queue_sizes_[0].load();
    result.queue_sizes.inter0  = queue_sizes_[1].load();
    result.queue_sizes.inter1  = queue_sizes_[2].load();
    result.queue_sizes.inter2  = queue_sizes_[3].load();
    result.queue_sizes.inter3  = queue_sizes_[4].load();
    result.queue_sizes.output  = queue_sizes_[5].load();

    std::lock_guard<std::mutex> lock(output_mtx_);
    if (output_queue_.empty()) return result;

    auto& front = output_queue_.front();
    float diff = std::chrono::duration<float>(
        timestamp - front->initial.frame_timestamp).count();
    if (diff >= min_delay_seconds_) {
        result.frame_timestamp = front->initial.frame_timestamp;
        result.extra_info = front->initial.extra_info;
        result.frame = std::move(front->initial.frame);
        fillPerception(front.get(), result.armor);
        // ── 组装弹道解算所需的目标预测器（sequence_predictor.predict 的直接
        //    输入，随 PipelineResult 输出）：预测函数快照（从本帧 stage5 移出，
        //    本流水线内部持有；输入预测时间，返回 (预测车体中心位置, 预测目标
        //    关键点位置列表)）+ 来源标注（每类 label 0~8 各算一种来源：
        //    6=OutpostESEKF、0~5=移植 EKF、7~8=最新物体）+ 快照时间戳（dt 零点
        //    = 快照帧时间戳）+ 屏蔽的瞄准点索引（本帧 stage5.masked_indices）。
        //    无可用预测函数（target_predictor 为空）时 predictor_valid 保持
        //    false，main 弹道线程据此调 sequence_predictor.invalidate()。──
        if (front->stage5.target_predictor) {
            result.predictor_valid = true;
            result.predictor.function =
                std::move(*front->stage5.target_predictor);
            result.predictor.source = SequencePredictor::PredictorSource::armor(
                front->stage5.target_label);
            result.predictor.timestamp = front->stage5.target_predictor_timestamp;
            result.predictor.masked_indices =
                std::move(front->stage5.masked_indices);
            result.predictor.target_omega = front->stage5.target_omega;
            result.predictor.omega_valid = front->stage5.target_omega_valid;
        }
        result.valid = true;
        output_queue_.pop_front();
        // 输出队列腾出空间：唤醒调度器推进各阶段（尤其输出队列满导致阶段5停顿时）
        wakeScheduler();
    }

    return result;
}

void ArmorPipeline::clear()
{
    {
        // 与调度器推进互斥：期间不拉新批、不动中段队列；worker 仍可跑完当前批。
        std::lock_guard<std::mutex> advance_lock(advance_mtx_);

        // 等待全部阶段完成当前批处理（stage2 在途推理最多 2s 超时，其余毫秒级）
        stage1_.waitIdle();
        stage2_.waitIdle();
        stage3_.waitIdle();
        stage4_.waitIdle();
        stage5_.waitIdle();

        // 丢弃各阶段在途批（此刻全部空闲，无并发访问）
        stage1_.discardInFlight();
        stage2_.discardInFlight();
        stage3_.discardInFlight();
        stage4_.discardInFlight();
        stage5_.discardInFlight();

        // 清空全部缓冲队列：输入/输出（持锁），中段队列（仅调度器访问，已互斥）
        {
            std::lock_guard<std::mutex> lk(input_mtx_);
            input_queue_.clear();
        }
        for (auto& q : inter_queues_) q.clear();
        {
            std::lock_guard<std::mutex> lk(output_mtx_);
            output_queue_.clear();
        }

        // 重置 OutpostESEKF 与观测计时状态（stage5 已空闲，无竞争；
        // 初始化标志 / 观测计时状态随 reset() 一并复位）
        s5_.esekf->reset();
        // 一并销毁所有移植 EKF 封装（label 0~5），下次观测重新初始化
        for (auto& class_ekf : s5_.class_ekfs) {
            class_ekf.reset();
        }
        // 一并重置最新物体位姿保持（label 7~8）
        for (auto& tracker : s5_.newest_object_trackers) {
            tracker.reset();
        }
        // 重置 stage5 目标选取滞回跨帧状态（L1 目标粘滞）
        last_chosen_label_ = -1;
        // 重置自适应 ROI 规划器（模式 / 目标观测 / 分块缓存 / 保持计时全部清空）
        roi_planner_->reset();

        // 队列计数归零
        for (auto& qs : queue_sizes_) qs.store(0);
    }

    // 恢复调度（advance_mtx_ 已释放，调度器可立即推进）
    wakeScheduler();
}
