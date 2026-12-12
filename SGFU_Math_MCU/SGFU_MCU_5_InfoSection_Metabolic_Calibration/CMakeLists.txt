cmake_minimum_required(VERSION 3.16)
project(SGFU_MCU_5_InfoSection_Metabolic_Calibration LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(sgfu_mcu5
    src/main.cpp
    src/math/InfoSectionMath.h
    src/env/ContinualStreamTargets.h
    src/core/InfoSectionSGFU.h
    src/core/CalibrationBaselines.h
)

target_include_directories(sgfu_mcu5 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(sgfu_mcu5 PRIVATE /W4 /utf-8 $<$<NOT:$<CONFIG:Debug>>:/O2>)
else()
    target_compile_options(sgfu_mcu5 PRIVATE -Wall -Wextra -Wpedantic $<$<NOT:$<CONFIG:Debug>>:-O3>)
endif()