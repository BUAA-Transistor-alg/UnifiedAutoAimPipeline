# CMakeLists.txt — 构建统一自瞄主程序与推理进程。
cmake_minimum_required(VERSION 3.10)
project(UnifiedAutoAim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# 将可执行文件输出到项目根目录的 bin/ 文件夹
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)

# ── backward-cpp 堆栈回溯 (需要调试符号 + dynamic 导出) ──
add_compile_options(-g)
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -rdynamic")

# 定义项目根目录（供 PathResolver 使用）
add_definitions(-DPROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

# ── 查找依赖 ──
find_package(OpenCV REQUIRED)
find_package(OpenVINO REQUIRED)
find_package(Threads REQUIRED)
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)

# yaml-cpp（config/robots/*.yaml 机器配置文件解析）
find_package(PkgConfig REQUIRED)
pkg_check_modules(YAMLCPP REQUIRED yaml-cpp)

# FFmpeg（录制：MkvWriter 视频编码）
pkg_check_modules(FFMPEG REQUIRED libavcodec libavformat libavutil libswscale)

# 查找 udev（串口通信需要）
find_library(UDEV_LIBRARY udev)
if(NOT UDEV_LIBRARY)
    message(FATAL_ERROR "libudev not found")
endif()

# 查找海康 MVS SDK
find_library(MVCAMERA_LIB MvCameraControl PATHS /opt/MVS/lib/64 /usr/lib)

# ── backward-cpp: 查找 libdw (更好的 DWARF 堆栈解析) ──
find_library(DW_LIBRARY dw)
if(DW_LIBRARY)
    message(STATUS "found libdw: ${DW_LIBRARY}")
endif()

# 设置包含目录（头文件统一使用 include/ 根目录下的相对路径）
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    /opt/MVS/include
    ${OpenCV_INCLUDE_DIRS}
    ${OpenVINO_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
    ${CERES_INCLUDE_DIRS}
    ${YAMLCPP_INCLUDE_DIRS}
    ${FFMPEG_INCLUDE_DIRS}
)

# ── TorqueController 子模组（单 yaw）：通信 + 融合 + MPC 一体化封装 ──
# 命名隔离约定：本子模组用 tcs_ / tcs:: 前缀（头文件 tcs/...，C++ 命名空间 tcs）。
# 仅链接其 RobotController 动态库（tcs::robot_comm_c），不构建子模组内的演示程序
add_subdirectory(sub_module/TorqueController ${CMAKE_BINARY_DIR}/torque_controller EXCLUDE_FROM_ALL)

# ── TorqueControllerForBigSmallYaw_v2 子模组（双级 yaw）：与上面的单 yaw 子模组共存 ──
# 命名：头文件放在 include/ 顶层（RobotController.hpp + dm/ com/ mpc/ capi/ common/），
# C++ 命名空间 tcbs（其下再分 dm / com / mpc 三个子命名空间），CMake 目标名 **tcbs**
# （动态库 libtcbs.so）；与单 yaw 子模组的 tcs:: 前缀 / tcs_* 目标互不冲突。
# 注：该子模组的 CMakeLists 是**按顶层工程**写的（自行 project()、自行把 tcbs 产物放到
#     其 CMAKE_BINARY_DIR），这里以 EXCLUDE_FROM_ALL 引入：只构建 unified_auto_aim 依赖的
#     tcbs 动态库，不构建其 tools/ 下的 tcbs_test_serial / tcbs_pitch_calibration /
#     tcbs_control_demo（需要时在子模组目录下单独执行 bash build.sh 即可）。
add_subdirectory(sub_module/TorqueControllerForBigSmallYaw_v2
                 ${CMAKE_BINARY_DIR}/torque_controller_bigsmallyaw
                 EXCLUDE_FROM_ALL)

# ── TorqueControllerForRollGimbal 子模组（大/小 yaw + 锁定 roll）：与上面两个控制器共存 ──
# 命名：C++ 命名空间 tcrg（其下 control / device / gimbal_dynamics），CMake 目标
# gimbal_control / device_ipc_c / gimbal_dynamics_c（共享库 libgimbal_control.so 等）。
# 该子模组 CMakeLists 按顶层工程编写（自行 project()、自行决定产物位置），这里以
# EXCLUDE_FROM_ALL 引入并关闭其测试/基准可执行程序：只构建 unified_auto_aim 依赖的
# gimbal_control 及其共享库依赖；需要子模组自带的测试/示例时在子模组目录下单独构建。
set(GIMBAL_DYNAMICS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GIMBAL_DYNAMICS_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(sub_module/TorqueControllerForRollGimbal
                 ${CMAKE_BINARY_DIR}/torque_controller_rollgimbal
                 EXCLUDE_FROM_ALL)

# 子模组构建参数：与子模组 build_with_params.sh 的固定参数一致（仅作用于子模组目标，
# 不影响主工程与其他子模组）。-O3 -DNDEBUG 由根构建的 Release 配置提供；这里补齐
# -mavx2 -mtune=native -ffp-contract=off -fno-math-errno -funroll-loops 与共享库链接选项。
# 目标：gimbal_backend_double / gimbal_backend_float（后端静态库）、gimbal_dynamics_c /
# gimbal_control / device_ipc_c（共享库）、ipc_client（BirdCamLink 静态库）。
set(TCRG_SUBMODULE_TARGETS gimbal_backend_double gimbal_backend_float
    gimbal_dynamics_c gimbal_control device_ipc_c ipc_client)
foreach(tcrg_target IN LISTS TCRG_SUBMODULE_TARGETS)
    target_compile_options(${tcrg_target} PRIVATE
        -mavx2 -mtune=native -ffp-contract=off -fno-math-errno -funroll-loops)
endforeach()
foreach(tcrg_target gimbal_dynamics_c device_ipc_c gimbal_control)
    target_link_options(${tcrg_target} PRIVATE -ffp-contract=off)
endforeach()

# ── 公共源文件（通用类：基础设施 / 输入模式 / tf 树 / 弹道 / 输出模式）──
set(COMMON_SOURCES
    src/common/PathResolver.cpp
    src/common/TaskPool.cpp
    src/common/FrameRateCounter.cpp
    src/common/RobotConfig.cpp
    src/common/BacklogAdaptiveDelay.cpp
    # 自身运动状态（位置/速度/加速度按时间查询；弹道解算未来位置/速度轨迹的来源）
    src/common/SelfMotionState.cpp
    src/common/SentryController.cpp
    # 看门狗喂狗通道（可选功能：仅当设置 WATCHDOG_SOCKET_PATH 时生效，见 auto_launch/）
    src/common/Debug/WatchdogFeed.cpp
    src/common/Debug/Log.cpp
    # 相机投影 + Ceres 位姿优化/精化（common/pose/，二者打包在一起）
    src/common/pose/CameraProjection.cpp
    src/common/pose/CeresPoseEstimator.cpp
    src/common/Infer/InferCore.cpp
    src/common/Infer/InferShmClient.cpp
    src/common/Infer/InferShmServer.cpp
    src/common/Infer/InferProcessManager.cpp
    src/common/Output/VisualizeOutput.cpp
    src/common/Output/GimbalOutput.cpp
    src/common/TransformTree/CoordinateTransform.cpp
    src/common/TransformTree/TransformNode.cpp
    src/common/TransformTree/TransformTreeManager.cpp
    src/common/TransformTree/RobotTfTree.cpp
    # 新构型（大/小双 yaw，TorqueControllerForBigSmallYaw_v2 子模组）适配器：
    # 状态包/转换、大 yaw 平滑轨迹规划器、大小 yaw 拆分器、新构型云台输出模式
    src/common/BigSmallYaw/RobotStateForBigSmallYaw.cpp
    src/common/BigSmallYaw/BigSmallYawTrajectoryPlanner.cpp
    src/common/BigSmallYaw/BigSmallYawSplitter.cpp
    src/common/BigSmallYaw/GimbalOutputForBigSmallYaw.cpp
    # roll 锁定构型（TorqueControllerForRollGimbal 子模组）适配器与云台输出模式
    src/common/RollGimbal/RobotStateForRollGimbal.cpp
    src/common/RollGimbal/GimbalOutputForRollGimbal.cpp
    src/common/Ballistic/BallisticSolver.cpp
    src/common/Ballistic/GimbalSolver.cpp
    src/common/Ballistic/PredictedBallisticSolver.cpp
    src/common/Ballistic/Rk4BallisticIntegrator.cpp
    src/common/Ballistic/NewtonPredictedBallisticSolver.cpp
    src/common/Ballistic/SequencePredictor.cpp
    src/common/camera/Camera.cpp
    src/common/Input/CameraInputMode.cpp
    src/common/Input/VideoInputMode.cpp
    src/common/Input/InteractiveInputMode.cpp
    src/common/Record/MkvWriter.cpp
    src/common/Record/FrameRecorder.cpp
)

# ── Armor 源文件 ──
set(ARMOR_SOURCES
    src/Armor/OutpostESEKF.cpp
    src/Armor/ArmorInfer.cpp
    src/Armor/ArmorVisualizer.cpp
    src/Armor/ArmorPipeline.cpp
    src/Armor/ArmorRoiPlanner.cpp   # 自适应 ROI 规划（config armor.roi）
    # 移植自 transistor_rm2027_algorithm_visual_ws 的 SuperPower EKF 预测系统
    # （SuperPowerEKF/Target/Tracker/Predictor；label 0~5 每类一个封装 ClassEKF）
    src/Armor/EKF/SuperPowerEKF.cpp
    src/Armor/EKF/SuperPowerTarget.cpp
    src/Armor/EKF/SuperPowerTracker.cpp
    src/Armor/EKF/SuperPowerPredictor.cpp
    src/Armor/EKF/SuperPowerClassEKF.cpp
    src/Armor/NewestObjectTracker.cpp
)

# ── PowerRune 源文件 ──
set(POWER_RUNE_SOURCES
    src/PowerRune/YAxisFilter.cpp
    src/PowerRune/RollPredictor.cpp
    src/PowerRune/TargetPositionCalculator.cpp
    src/PowerRune/PredictedPointSelector.cpp
    src/PowerRune/PowerRunePoseSolver.cpp
    src/PowerRune/PowerRuneInfer.cpp
    src/PowerRune/PowerRuneVisualizer.cpp
    src/PowerRune/PowerRunePipeline.cpp
)

# ── 主程序 ──
add_executable(unified_auto_aim
    src/main.cpp
    ${COMMON_SOURCES}
    ${ARMOR_SOURCES}
    ${POWER_RUNE_SOURCES}
)

target_link_libraries(unified_auto_aim PRIVATE
    ${OpenCV_LIBS}
    openvino::runtime
    tcs::robot_comm_c     # TorqueController 子模组（tcs::RobotController 一体化封装，单 yaw 构型）
    tcbs                  # TorqueControllerForBigSmallYaw_v2 子模组（大小 yaw 构型，见 common/BigSmallYaw/）
    gimbal_control        # TorqueControllerForRollGimbal 子模组（roll 锁定三轴构型，见 common/RollGimbal/）
    ${UDEV_LIBRARY}
    Threads::Threads
    ${MVCAMERA_LIB}
    Eigen3::Eigen
    ${CERES_LIBRARIES}
    ${YAMLCPP_LIBRARIES}
    ${FFMPEG_LIBRARIES}
    ${CMAKE_DL_LIBS}       # libdl (backward-cpp 需要 dladdr)
)

target_include_directories(unified_auto_aim PRIVATE ${NLOHMANN_JSON_INCLUDE_DIR})

# ── backward-cpp: 可选 libdw 链接 ──
if(DW_LIBRARY)
    target_link_libraries(unified_auto_aim PRIVATE ${DW_LIBRARY})
    target_compile_definitions(unified_auto_aim PRIVATE BACKWARD_HAS_DW=1)
endif()

# 独立日志检查不连接相机或控制器，输出文件写入调用方指定的目录。
add_executable(diagnostic_log_test EXCLUDE_FROM_ALL
    test/diagnostic_log_test.cpp
    src/common/Debug/Log.cpp
    src/common/RobotConfig.cpp
    src/common/PathResolver.cpp)
target_include_directories(diagnostic_log_test PRIVATE ${NLOHMANN_JSON_INCLUDE_DIR})
target_link_libraries(diagnostic_log_test PRIVATE Threads::Threads ${YAMLCPP_LIBRARIES} ${OpenCV_LIBS}
    tcs::robot_comm_c tcbs)

# 使用实际单 yaw 后台循环检查控制周期及参考关联，不连接通信设备。
add_executable(control_stamp_test EXCLUDE_FROM_ALL test/control_stamp_test.cpp)
target_link_libraries(control_stamp_test PRIVATE tcs::robot_comm_c Threads::Threads)

# 固定 yaw 模式测试，直接使用真实 MPC 求解器，无需连接串口。
add_executable(hero_pitch_test EXCLUDE_FROM_ALL test/hero_pitch_test.cpp
    src/common/RobotConfig.cpp src/common/PathResolver.cpp
    src/common/BigSmallYaw/RobotStateForBigSmallYaw.cpp
    src/common/RollGimbal/RobotStateForRollGimbal.cpp
    src/common/TaskPool.cpp src/common/SelfMotionState.cpp
    src/common/TransformTree/CoordinateTransform.cpp src/common/TransformTree/TransformNode.cpp
    src/common/TransformTree/TransformTreeManager.cpp src/common/TransformTree/RobotTfTree.cpp
    src/common/Ballistic/SequencePredictor.cpp src/common/Ballistic/GimbalSolver.cpp
    src/common/Ballistic/BallisticSolver.cpp src/common/Ballistic/Rk4BallisticIntegrator.cpp
    src/common/Ballistic/PredictedBallisticSolver.cpp src/common/Ballistic/NewtonPredictedBallisticSolver.cpp
    src/PowerRune/PredictedPointSelector.cpp)
target_include_directories(hero_pitch_test PRIVATE ${NLOHMANN_JSON_INCLUDE_DIR})
target_link_libraries(hero_pitch_test PRIVATE tcs::robot_comm_c tcbs gimbal_control
    Threads::Threads ${YAMLCPP_LIBRARIES} ${OpenCV_LIBS})

# ── ROLL_GIMBAL 构型离线测试（EXCLUDE_FROM_ALL；geometry/output 用例需要
#    config/selector.yaml 指向 Sentry2 等 roll_gimbal 机器配置）──
add_executable(roll_gimbal_kinematics_test EXCLUDE_FROM_ALL
    test/roll_gimbal_kinematics_test.cpp)
target_include_directories(roll_gimbal_kinematics_test PRIVATE ${NLOHMANN_JSON_INCLUDE_DIR})
add_executable(roll_gimbal_state_test EXCLUDE_FROM_ALL
    test/roll_gimbal_state_test.cpp
    src/common/RobotConfig.cpp
    src/common/PathResolver.cpp
    src/common/RollGimbal/RobotStateForRollGimbal.cpp)
target_include_directories(roll_gimbal_state_test PRIVATE ${NLOHMANN_JSON_INCLUDE_DIR})
target_link_libraries(roll_gimbal_state_test PRIVATE
    gimbal_control tcs::robot_comm_c ${YAMLCPP_LIBRARIES} ${OpenCV_LIBS} Threads::Threads)
add_executable(roll_gimbal_geometry_test EXCLUDE_FROM_ALL
    test/roll_gimbal_geometry_test.cpp
    ${COMMON_SOURCES} ${ARMOR_SOURCES} ${POWER_RUNE_SOURCES})
target_include_directories(roll_gimbal_geometry_test PRIVATE ${NLOHMANN_JSON_INCLUDE_DIR})
target_link_libraries(roll_gimbal_geometry_test PRIVATE
    ${OpenCV_LIBS} openvino::runtime tcs::robot_comm_c tcbs gimbal_control
    ${UDEV_LIBRARY} Threads::Threads ${MVCAMERA_LIB} Eigen3::Eigen
    ${CERES_LIBRARIES} ${YAMLCPP_LIBRARIES} ${FFMPEG_LIBRARIES} ${CMAKE_DL_LIBS})
if(DW_LIBRARY)
    target_link_libraries(roll_gimbal_geometry_test PRIVATE ${DW_LIBRARY})
    target_compile_definitions(roll_gimbal_geometry_test PRIVATE BACKWARD_HAS_DW=1)
endif()
add_executable(roll_gimbal_output_test EXCLUDE_FROM_ALL
    test/roll_gimbal_output_test.cpp
    ${COMMON_SOURCES} ${ARMOR_SOURCES} ${POWER_RUNE_SOURCES})
target_include_directories(roll_gimbal_output_test PRIVATE ${NLOHMANN_JSON_INCLUDE_DIR})
target_link_libraries(roll_gimbal_output_test PRIVATE
    ${OpenCV_LIBS} openvino::runtime tcs::robot_comm_c tcbs gimbal_control
    ${UDEV_LIBRARY} Threads::Threads ${MVCAMERA_LIB} Eigen3::Eigen
    ${CERES_LIBRARIES} ${YAMLCPP_LIBRARIES} ${FFMPEG_LIBRARIES} ${CMAKE_DL_LIBS})
if(DW_LIBRARY)
    target_link_libraries(roll_gimbal_output_test PRIVATE ${DW_LIBRARY})
    target_compile_definitions(roll_gimbal_output_test PRIVATE BACKWARD_HAS_DW=1)
endif()

# ── 推理进程（共享内存 + 信号量通信；各进程只编译一个模型，见 InferShm.h）──
# 启动方式（先于主程序）：
#   ./bin/armor_infer_process    （读 config armor.inference 段 + shm_key）
#   ./bin/power_rune_infer_process （读 config power_rune.inference 段 + shm_key）
set(INFER_PROCESS_LIBS
    ${OpenCV_LIBS}
    openvino::runtime
    Threads::Threads
    ${YAMLCPP_LIBRARIES}
    ${CMAKE_DL_LIBS}
)

add_executable(armor_infer_process
    src/Infer/armor_infer_process_main.cpp
    src/common/RobotConfig.cpp
    src/common/PathResolver.cpp
    src/common/TaskPool.cpp
    src/common/Infer/InferCore.cpp
    src/common/Infer/InferShmClient.cpp
    src/common/Infer/InferShmServer.cpp
    src/Armor/ArmorInfer.cpp
)
target_link_libraries(armor_infer_process PRIVATE ${INFER_PROCESS_LIBS})

add_executable(power_rune_infer_process
    src/Infer/power_rune_infer_process_main.cpp
    src/common/RobotConfig.cpp
    src/common/PathResolver.cpp
    src/common/TaskPool.cpp
    src/common/Infer/InferCore.cpp
    src/common/Infer/InferShmClient.cpp
    src/common/Infer/InferShmServer.cpp
    src/PowerRune/PowerRuneInfer.cpp
)
target_link_libraries(power_rune_infer_process PRIVATE ${INFER_PROCESS_LIBS})
