cmake_minimum_required(VERSION 3.14)
project(SGFU_MCU_1_Stress_Orthogonal_Growth LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options($<$<NOT:$<CONFIG:Debug>>:/O2> /W4 /utf-8)
else()
    add_compile_options($<$<NOT:$<CONFIG:Debug>>:-O3> -Wall -Wextra)
endif()

add_executable(sgfu_mcu1_verify
    src/main.cpp
)

target_include_directories(sgfu_mcu1_verify PRIVATE src)