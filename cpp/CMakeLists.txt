cmake_minimum_required(VERSION 3.16)
project(rk3588_detect CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_compile_options(-Wall -Wextra)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)
include_directories(SYSTEM ${OpenCV_INCLUDE_DIRS})

# 后端按平台选：aarch64 的板子用 RKNN，电脑用 TensorRT；NONE 只编译测试。
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(BACKEND RKNN CACHE STRING "RKNN / TRT / NONE")
else()
    set(BACKEND TRT CACHE STRING "RKNN / TRT / NONE")
endif()

if(BACKEND STREQUAL "RKNN")
    set(RKNN_INCLUDE /usr/include CACHE PATH "rknn_api.h 所在的文件夹")
    set(RKNN_LIB /usr/lib/librknnrt.so CACHE FILEPATH "RKNN 运行库")
    add_library(backend STATIC rknn_backend.cpp)
    target_include_directories(backend PRIVATE ${RKNN_INCLUDE})
    target_link_libraries(backend PUBLIC ${RKNN_LIB})
elseif(BACKEND STREQUAL "TRT")
    set(TRT_INCLUDE $ENV{HOME}/opt/tensorrt-10.13.3/include CACHE PATH "TensorRT 头文件")
    set(TRT_ENV $ENV{HOME}/miniconda3/envs/trt CACHE PATH "装了 TensorRT 的 conda 环境")
    set(SITE ${TRT_ENV}/lib/python3.10/site-packages)
    add_library(backend STATIC trt_backend.cpp)
    target_include_directories(backend SYSTEM PRIVATE ${TRT_INCLUDE}
        ${SITE}/nvidia/cuda_runtime/include ${TRT_ENV}/targets/x86_64-linux/include)
    target_link_libraries(backend PUBLIC ${SITE}/tensorrt_libs/libnvinfer.so.10
        ${SITE}/nvidia/cuda_runtime/lib/libcudart.so.12)
endif()

if(NOT BACKEND STREQUAL "NONE")
    foreach(name realtime detect_all)
        add_executable(${name} ${name}.cpp)
        target_link_libraries(${name} PRIVATE backend ${OpenCV_LIBS} Threads::Threads)
    endforeach()
endif()

add_executable(test_pipeline tests/test_pipeline.cpp)
target_link_libraries(test_pipeline PRIVATE ${OpenCV_LIBS} Threads::Threads)
add_executable(dfl_check tests/dfl_check.cpp)
