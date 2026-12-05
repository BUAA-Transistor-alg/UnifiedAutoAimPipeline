#include "common/RobotConfig.h"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "用法: check_robot_config <配置文件>\n";
        return 2;
    }
    try {
        RobotConfig::load(argv[1]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
