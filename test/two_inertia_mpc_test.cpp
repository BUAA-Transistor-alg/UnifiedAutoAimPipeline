#if IS_INFANTRY_2
#include "tcs/mpc/two_inertia_mpc.h"
#include "tcs/mpc/yaw_mpc_controller.h"
#include "common/RobotConfig.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <numeric>
#include <algorithm>
#include <boost/numeric/odeint.hpp>

void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}
using Time=std::chrono::steady_clock::time_point;
Time at(std::int64_t value) { return Time(std::chrono::nanoseconds(value)); }
double milliseconds(Time end,Time begin) {return std::chrono::duration<double,std::milli>(end-begin).count();}

int main(int argc,char** argv) {
    require(argc==3,"需要机器人配置和实际报文重放文件");
    const auto config=RobotConfig::load(argv[1]);
    const auto& cfg=config.common.singleYawRobotController();
    const auto& b=cfg.twoInertia;
    const tcs::TwoInertiaParams p{b.motorInertia,b.headInertia,b.stiffness,b.damping,
        b.motorViscous,b.headViscous,b.motorCoulomb,b.headCoulomb,b.constantTorque,b.inputDelay,
        b.initialGyroBias,b.velocityWeight,b.relativeVelocityWeight,b.twistWeight,b.observationTimeout};
    tcs::TwoInertiaMpcController controller(cfg.dtControl,cfg.mpcPredN,cfg.maxTorque,cfg.maxTorqueRate,
        cfg.Q,cfg.R,cfg.Rd,cfg.maxIter,cfg.smoothEps,cfg.integralGain,p);
    tcs::YawChassisFusion fusion;
    std::ifstream stream(argv[2]); require(stream.good(),"无法打开实际报文重放文件");
    const auto rows=nlohmann::json::parse(stream);
    std::vector<double> solve_times,observer_times;
    std::size_t cycles=0,imu_count=0,mcu_count=0;
    double largest_twist=0,largest_bias=0;
    tcs::TwoInertiaMpcController::Estimate last_state;
    for (const auto& row:rows) {
        const auto time=at(row.at("time_ns").get<std::int64_t>());
        const std::string kind=row.at("kind");
        if (kind=="mcu") {
            const auto& m=row.at("packet");
            fusion.onMcuOnTime(m.at("yaw_angle"),m.at("yaw_omega"),m.at("pitch_angle"),
                m.at("chassis_imu_yaw"),m.at("chassis_imu_omega"),time);
            ++mcu_count;
        } else if (kind=="imu") {
            const auto& i=row.at("packet");
            fusion.onImu(i.at("euler_yaw"),i.at("euler_pitch"),i.at("euler_roll"),
                i.at("gx"),i.at("gy"),i.at("gz"),time);
            ++imu_count;
        } else {
            require(kind=="command","重放记录类型错误");
            const auto motor=fusion.mcuPrimaryOutput();
            const auto imu=fusion.strictPose();
            const double actual=row.at("torque");
            controller.commandSent(actual,time);
            if (!motor.valid || !imu.mcu_at_imu) continue;
            auto begin=std::chrono::steady_clock::now();
            const auto state=controller.observe(motor,imu,time,cycles>=1000 && cycles<2000);
            last_state=state;
            observer_times.push_back(milliseconds(std::chrono::steady_clock::now(),begin));
            for (double value:state.motion) require(std::isfinite(value),"实测重放状态出现非有限值");
            require(std::isfinite(state.disturbance) && std::abs(state.disturbance)<=cfg.maxTorque,
                    "附加扰动力矩估计无效或越界");
            largest_twist=std::max(largest_twist,std::abs(state.motion[0]-state.motion[2]));
            largest_bias=std::max(largest_bias,std::abs(state.heading_bias));
            if (++cycles%20) continue;
            const std::vector<double> reference(cfg.mpcPredN,state.motion[2]);
            begin=std::chrono::steady_clock::now();
            const auto result=controller.step(state,reference);
            solve_times.push_back(milliseconds(std::chrono::steady_clock::now(),begin));
            require(std::abs(result.torque)<=cfg.maxTorque+1e-10,"求解力矩超过幅值边界");
            require(std::abs(result.torque-actual)<=cfg.maxTorqueRate*cfg.dtControl+1e-7,"求解力矩超过变化率边界");
            require(result.head_prediction.size()==static_cast<std::size_t>(cfg.mpcPredN),"头部预测长度错误");
            require(result.motor_prediction.size()==result.head_prediction.size(),"电机与头部预测长度不一致");
            for (double angle:result.head_prediction) require(std::isfinite(angle),"头部预测出现非有限值");
        }
    }
    require(cycles>3000 && solve_times.size()>100,"实际重放数据不足");
    for (auto* values:{&solve_times,&observer_times}) std::sort(values->begin(),values->end());
    std::cout<<"实际 IMU="<<imu_count<<" MCU="<<mcu_count<<" 状态周期="<<cycles
        <<" 求解="<<solve_times.size()<<"\n求解耗时 ms median="<<solve_times[solve_times.size()/2]
        <<" p99="<<solve_times[solve_times.size()*99/100]<<" max="<<solve_times.back()
        <<"\n观测耗时 ms median="<<observer_times[observer_times.size()/2]<<" max="<<observer_times.back()
        <<"\n最大扭转 rad="<<largest_twist<<" 最大航向偏差 rad="<<largest_bias<<"\n";

    const auto final_motor=fusion.mcuPrimaryOutput();
    const auto final_imu=fusion.strictPose();
    const auto repeated=controller.observe(final_motor,final_imu,last_state.time,false);
    for (int i=0;i<4;++i)
        require(std::abs(repeated.motion[i]-last_state.motion[i])<1e-10,"重复读取改变了观测权重");
    bool stale_reported=false;
    try {
        controller.observe(final_motor,final_imu,last_state.time+std::chrono::seconds(1),false);
    } catch (const std::runtime_error&) { stale_reported=true; }
    require(stale_reported,"传感器超时未报告错误");
    require(controller.zeroCommand(last_state).torque==0,"停止控制时未输出零力矩");

    // 从实测末尾状态开始进行独立机械方程闭环仿真，验证制动及惯量不确定性。
    for (double amplitude:{.1,M_PI/6})
    for (double inertia_ratio:{1.0,.8,1.2}) {
        auto plant=p;
        plant.motor_inertia*=inertia_ratio;
        tcs::TwoInertiaMpcController closed_loop(cfg.dtControl,cfg.mpcPredN,cfg.maxTorque,cfg.maxTorqueRate,
            cfg.Q,cfg.R,cfg.Rd,cfg.maxIter,cfg.smoothEps,cfg.integralGain,p);
        auto state=last_state;
        state.disturbance=0;
        state.chassis_acceleration=0;
        auto x=state.motion;
        const double origin=x[2];
        const auto start=state.time;
        boost::numeric::odeint::runge_kutta4<std::array<double,4>> stepper;
        double previous_torque=0,largest_error=0,lowest=origin,highest=origin;
        std::vector<std::pair<double,double>> submitted;
        for (int tick=0;tick<250;++tick) {
            state.time=start+std::chrono::duration_cast<Time::duration>(std::chrono::duration<double>(tick*cfg.dtControl));
            state.motion=x;
            const auto target=[&](double time){return origin+(time>=.1 && time<1.2?amplitude:0);};
            std::vector<double> reference;
            for (int k=0;k<cfg.mpcPredN;++k) reference.push_back(target((tick+k+1)*cfg.dtControl));
            const auto solve_started=std::chrono::steady_clock::now();
            const auto result=closed_loop.step(state,reference);
            const auto computation=std::chrono::steady_clock::now()-solve_started;
            const double torque=static_cast<float>(result.torque);
            closed_loop.commandSent(torque,state.time+computation);
            submitted.push_back({tick*cfg.dtControl+std::chrono::duration<double>(computation).count(),torque});
            require(std::abs(torque)<=cfg.maxTorque+1e-6,"闭环仿真力矩越界");
            require(std::abs(torque-previous_torque)<=cfg.maxTorqueRate*cfg.dtControl+1e-6,"闭环仿真力矩变化越界");
            const auto integrate=[&](double duration) {
                const auto equation=[&](const auto& value,auto& dx,double simulation_time) {
                    double input=0;
                    for (auto it=submitted.rbegin();it!=submitted.rend();++it)
                        if (it->first+p.input_delay<=simulation_time) { input=it->second; break; }
                    const double elastic=plant.stiffness*(value[0]-value[2])+plant.damping*(value[1]-value[3]);
                    dx[0]=value[1]; dx[2]=value[3];
                    dx[1]=(input+plant.constant_torque-elastic-plant.motor_viscous*value[1]-
                        plant.motor_coulomb*std::tanh(100*value[1]))/plant.motor_inertia;
                    dx[3]=(elastic-plant.head_viscous*value[3]-plant.head_coulomb*std::tanh(100*value[3]))/plant.head_inertia;
                };
                const int substeps=std::max(1,static_cast<int>(std::ceil(duration/.00005)));
                for (int j=0;j<substeps;++j)
                    stepper.do_step(equation,x,tick*cfg.dtControl+j*duration/substeps,duration/substeps);
            };
            integrate(cfg.dtControl);
            previous_torque=torque;
            for (double value:x) require(std::isfinite(value),"闭环仿真状态出现非有限值");
            largest_error=std::max(largest_error,std::abs(x[2]-target((tick+1)*cfg.dtControl)));
            lowest=std::min(lowest,x[2]); highest=std::max(highest,x[2]);
        }
        std::cout<<"闭环仿真目标幅度="<<amplitude<<" 电机惯量倍率="<<inertia_ratio<<" 末端头部误差 rad="<<x[2]-origin
            <<" 末端头部速度="<<x[3]<<" 最大跟踪误差="<<largest_error<<"\n";
        require(std::abs(x[2]-origin)<.01,"闭环仿真未回到目标附近");
        require(std::abs(x[3])<.05,"闭环仿真制动后头部速度未收敛");
        require(highest-origin<1.2*amplitude+.02 && origin-lowest<.2*amplitude+.02,"闭环仿真发生过大超调");
    }
}
#else
#include "common/RobotConfig.h"
#include <yaml-cpp/yaml.h>
#include <iostream>
int main(int argc,char** argv) {
    if (argc!=2) throw std::runtime_error("需要机器人配置");
    const auto config=RobotConfig::load(argv[1]);
    const auto raw=YAML::LoadFile(argv[1])["common"]["big_small_yaw"]["single"]["robot_controller"];
    const auto& p=config.common.singleYawRobotController();
    if (p.maxTorqueRate!=raw["max_torque_rate"].as<double>() || p.Rd!=raw["Rd"].as<double>())
        throw std::runtime_error("关闭双惯量编译选项后配置选择错误");
    std::cout<<"IS_INFANTRY_2=OFF，单惯量配置解析通过\n";
}
#endif
