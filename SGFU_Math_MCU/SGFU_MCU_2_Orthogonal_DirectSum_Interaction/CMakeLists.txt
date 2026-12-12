cmake_minimum_required(VERSION 3.14)
project(SGFU_MCU_2_Orthogonal_DirectSum_Interaction LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options($<$<NOT:$<CONFIG:Debug>>:/O2> /W4 /utf-8)
else()
    add_compile_options($<$<NOT:$<CONFIG:Debug>>:-O3> -Wall -Wextra)
endif()

add_executable(sgfu_mcu2_verify
    src/main.cpp
)

target_include_directories(sgfu_mcu2_verify PRIVATE src)