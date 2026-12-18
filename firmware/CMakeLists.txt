cmake_minimum_required(VERSION 3.16.0)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
# On-chip gestures (env rxchip): PSRAM for the packet history, 240 MHz, 8 MB flash
if(SDKCONFIG MATCHES "sdkconfig\\.rxchip$")
    set(SDKCONFIG_DEFAULTS "${CMAKE_CURRENT_LIST_DIR}/sdkconfig.defaults;${CMAKE_CURRENT_LIST_DIR}/sdkconfig.defaults.chip")
endif()
project(csi_capture)
