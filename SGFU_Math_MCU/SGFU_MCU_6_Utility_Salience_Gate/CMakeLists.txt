cmake_minimum_required(VERSION 3.16)
project(SGFU_MCU_6 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(sgfu_mcu6
    src/main.cpp
)

target_include_directories(sgfu_mcu6 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(sgfu_mcu6 PRIVATE /W4 /utf-8 $<$<CONFIG:Release>:/O2>)
else()
    target_compile_options(sgfu_mcu6 PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O2>)
endif()