# UnifiedAutoAimPipeline

## 本机 Armor 调参页

调参页可以按流水线阶段查看和搜索参数，编辑配置后保存并重启程序。主程序与所需的推理进程确认加载了同一份配置后，页面会显示「已生效」。下面以本地录像为例，检测和跟踪画面在桌面窗口显示。

### 1. 编译

在仓库根目录执行。构建需要 C++17、CMake、两个 Git 子模块，以及 `CMakeLists.txt` 中列出的开发依赖。运行调参页还需要 Python 3 和 PyYAML。

```bash
git submodule update --init --recursive
cmake -S . -B build/armor-tuner-build
cmake --build build/armor-tuner-build --parallel 2 --target \
  check_robot_config unified_auto_aim armor_infer_process power_rune_infer_process
```

如果 CMake 找不到 OpenVINO，配置时加上 `-DOpenVINO_DIR=<OpenVINOConfig.cmake 所在目录>`。可执行文件会生成到 `bin/`。

### 2. 配置录像输入

将 `videos/test.mp4` 换成自己的测试视频路径。配置中的相对路径从仓库根目录解析，桌面窗口需要在图形会话中启动。

```bash
mkdir -p build/armor-tuner
cat > build/armor-tuner/video-watchdog.conf <<EOF
[launch]
project_root = ../..
command = python3 launch_all.py --pipeline armor --input video -v "videos/test.mp4" --output visualize
restart_policy = unexpected

[watchdog]
socket_path = ${XDG_RUNTIME_DIR:-$PWD/build/armor-tuner}/uap-armor-tuner.sock
log_file =
EOF

python3 auto_launch/watchdog.py --config build/armor-tuner/video-watchdog.conf --check
```

### 3. 打开网页并应用配置

```bash
python3 auto_launch/armor_tuner.py \
  --machine-config config/robots/shawnPC.yaml \
  --launch-config build/armor-tuner/video-watchdog.conf
```

用同一台电脑的浏览器打开 [Armor 调参页](http://127.0.0.1:8765/)。上面的命令以 `shawnPC.yaml` 为例，可将它换成要编辑的机型配置。

1. 在左侧选择参数分组，或按参数名、完整配置键、中文说明搜索。
2. 编辑参数后点击「保存并重启」。初次打开也可直接点这个按钮启动录像。
3. 在网页确认「已生效」，并在桌面的 **Unified Auto-Aim** 窗口查看结果。
4. 在「版本记录」中用「重命名」给配置起名，或选择「恢复并重启」加载历史版本。

配置快照和版本名称默认保存在 `build/armor-tuner/<机型>/`。保持调参终端运行，按 `Ctrl+C` 会关闭调参页及它启动的进程。更多看门狗选项见 [auto_launch 使用说明](auto_launch/README.md)。
