// GimbalOutputForRollGimbal.h — ROLL_GIMBAL 构型（大 yaw + 锁定 roll + 小 yaw + pitch）
// 云台控制输出模式
//
// 控制器为子模组 tcrg::control::RobotController：一次 set() 下发三轴目标序列（点间隔 10 ms，
// 较短轴保持末点）与拍摄控制（fire → shutter_release，auto_aim → lens_heater_enable）。
// 按子模组当前语义：
//   - **大 yaw 目标为世界系方位角** psi_b = base_yaw + 大 yaw 关节角（任意有限值），
//     子模组按底盘 yaw 及其导数外推换算为关节目标，自动补偿底盘旋转；
//   - 小 yaw、pitch 目标为关节角（小 yaw 相对 roll，pitch 为标定后关节角）。
//
// 坐标与目标换算链路（world yaw 全部采用子模组定义：绕坡面法向，ψ_big = base_yaw + θ_big，
// 本工程 TF 的 yaw_big 节点角就是 ψ_big，不存在第二套底盘 yaw）：
//   - 流水线解算给出的 item.yaw 是虚拟世界方位角 ψ_small*，item.pitch 是虚拟 pitch p_v；
//   - 拆分器（bsy::BigSmallYawSplitter，参数取 roll_gimbal 分支）得到世界虚拟方位角序列
//     ψ_big*(t) 与 ψ_small*(t)；
//   - 逐点按 RollGimbalKinematics 精确换算：
//       j = virtualAimToJoints(ψ_small*, p_v, ψ_big*, roll_joint)
//     本项目使用吸收关节角（物理世界系）；子模组控制器大/小 yaw 为 raw 电机角、pitch 为
//     吸收 pitch，故下发 big = ψ_big* − absorb_delta_big（世界系方位角）、
//     small = clamp(j.small_yaw − absorb_delta_small)、
//     pitch = clamp(j.pitch − absorb_delta_pitch)；
//   - 大 yaw / 小 yaw 序列长度 = 预测返回点数；pitch 序列先逐点生成，再按 pitch_seq_lead
//     截取（truncateKeepLast）；fire 序列按 fire_seq_lead 截取。
//
// fire 序列判定与 BIG_SMALL 同构：状态包中 ref_small_azimuth_seq / pred_small_azimuth_seq
// 逐对判 |remainder(ref − pred)| < 动态阈值，Armor 另受 fire_forbidden 门控，PowerRune
// 另受 powerRuneActiveTimeOk 激活窗口门控，fast_target 帧追加 fastGunLineOk 枪线门控。
// 下发快门 = fire_out.front()；auto_aim_enable 在预测段恒 true，哨兵保持/扫描段取
// hold_auto_aim_enable / scan_auto_aim_enable，未开启哨兵且无预测时为 false。
//
// 无有效预测：清空 last_ / split_diag / fire_out；未开启哨兵扫描时保持当前关节并关闭快门；
// 开启哨兵扫描时保持段用 last_valid_*（无则当前关节）；扫描段与 BIG_SMALL 扫描路径一致，
// 大 yaw / 小 yaw 共用哨兵生成的同一条世界虚拟方位角序列，再经运动学换算成关节目标
// （三轴等长），不经过拆分器；两段快门均为 false。
// 无目标持续超过一个规划时域后复位拆分器的跨帧状态。
#ifndef RGR_GIMBAL_OUTPUT_FOR_ROLL_GIMBAL_H
#define RGR_GIMBAL_OUTPUT_FOR_ROLL_GIMBAL_H

#include <chrono>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "common/BigSmallYaw/BigSmallYawSplitter.h"
#include "common/Output/IOutputMode.h"
#include "common/RollGimbal/RobotStateForRollGimbal.h"
#include "common/SentryController.h"

namespace rgr {

class GimbalOutputForRollGimbal : public IOutputMode {
public:
    explicit GimbalOutputForRollGimbal(RobotControllerAdapter& ctrl);

    /// @param rc 参数为 nullptr（本模式构造时已持有适配器引用；tcs 控制器不参与本构型）
    void update(const PipelineResult& result, tcs::RobotController* rc,
                OutputContext& ctx) override;

    OutputMode type() const override { return OutputMode::GIMBAL_ROLL; }
    std::string getName() const override { return "GimbalRoll"; }

    /// 本帧下发的目标序列（大 yaw 世界系方位角 + 小 yaw/pitch 关节角）与拆分器诊断（供测试/诊断使用）
    struct LastOutput {
        cv::Vec3f predicted_point = cv::Vec3f(0, 0, 0);
        double predict_time = 0.0;
        std::vector<double> big_yaw_seq;     // 实际下发的大 yaw 世界目标 ψ_big−Δ_big（控制器 raw 关节系）
        std::vector<double> small_yaw_seq;   // 实际下发的小 yaw 关节目标（物理值−Δ_small，已限幅）
        std::vector<double> pitch_seq;       // 实际下发的 pitch 关节目标（物理值−Δ_pitch，已限幅、按 lead 截取）
        std::vector<bool>   fire_seq;        // 下发的快门序列（已按 lead 截取）
        // 拆分器给出的世界虚拟小 yaw 偏差 θ_small = ψ_small* − ψ_big*（与预测返回点同序，
        // 软限位判据；保持段为空）
        std::vector<double> theta_small_seq;
        bool   mpc_available = false;
        double fire_threshold = 0.0;
        // ── 拆分器诊断 ──
        int    jump_count = 0;               // 本帧被修正的点数
        int    unlimited_episodes = 0;       // 本帧无限幅运动段数（连续修正算一段）
        bool   over_limit = false;           // 本帧是否发生越软限位修正
        double theta_small_max_abs = 0.0;    // 本帧 |θ_small| 最大值（rad）
        double soft_min = 0.0, soft_max = 0.0;
    };
    const LastOutput& lastOutput() const { return last_; }

private:
    // 单对 (ref, pred) 的 fire 判定：角度差解缠绕后小于动态阈值
    static bool computeFire(double ref, double pred, double threshold);

    // 把吸收关节角对应的世界虚拟方位角序列（ψ_big*、ψ_small*）与虚拟 pitch 序列换算成下发目标：
    // big = ψ_big* − absorb_delta_big（控制器世界系方位角）、
    // small = clamp(j.small_yaw − absorb_delta_small)、pitch = clamp(j.pitch − absorb_delta_pitch)，
    // 其中 j = virtualAimToJoints(ψ_small*, p_v, ψ_big*, roll)。三路输出与输入序列等长。
    void convertToJoints(const RobotState& st,
                         const std::vector<double>& big_azimuth,
                         const std::vector<double>& small_azimuth,
                         const std::vector<double>& virtual_pitch,
                         std::vector<double>& big_out,
                         std::vector<double>& small_out,
                         std::vector<double>& pitch_out) const;

    RobotControllerAdapter& ctrl_;
    bsy::BigSmallYawSplitter splitter_;

    // ── 配置（构造时从适配器的 roll_gimbal 分支与 common 读取）──
    int    pitch_seq_lead_;
    int    fire_seq_lead_;
    double fire_angle_lower_limit_;
    double fire_angle_length_;
    double dt_control_;
    // fast_target 枪线判定用的时间轴参数：火控点 index 的开火时刻 =
    // extra_predict_time + (index+1)·dt_control（与返回点索引时间同一时间轴）
    double extra_predict_time_;
    // 下发的目标限位（小 yaw / pitch 关节角；大 yaw 为世界系方位角，不设限位）
    double small_limit_min_;
    double small_limit_max_;
    double pitch_limit_min_;
    double pitch_limit_max_;
    // 无目标保持超过一个规划时域（predictionPoints · dt_control）后复位拆分器
    double hold_horizon_;

    LastOutput last_;

    // 保持模式起点（预测不可用持续超过一个规划时域后复位拆分器跨帧状态）
    bool   holding_ = false;
    std::chrono::steady_clock::time_point hold_start_{};

    // ── 哨兵扫描控制器（可选功能，config common.sentry_controller）──
    // enabled = false 时 sentry_ 所有接口为空操作，下面 else 分支走原有保持逻辑。
    sentry::SentryController sentry_;
    int    scan_seq_points_;   // 扫描/保持段序列长度 = 正常预测序列总点数
                               // (prediction_points-1)*interpolation_refine+1+exact_lead_points
    // 上一个有效输出序列的首元素目标（进入扫描前的保持段用它填充整条序列；
    // 从未有过有效输出时退化为本帧实测姿态）
    bool   have_last_valid_ = false;
    double last_valid_big_   = 0.0;   // 首元素大 yaw 世界系方位角目标（controller 世界系）
    double last_valid_small_ = 0.0;   // 首元素小 yaw 关节目标（已限幅）
    double last_valid_pitch_ = 0.0;   // 首元素 pitch 关节目标（已限幅）
};

} // namespace rgr

#endif // RGR_GIMBAL_OUTPUT_FOR_ROLL_GIMBAL_H
