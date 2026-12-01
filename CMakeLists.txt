cmake_minimum_required(VERSION 3.15)
project(ThermalDaemon CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_FOR_SAMSUNG_A2_CORE
    "Build for the Samsung Galaxy A2 Core (32-bit ARM/armeabi-v7a)"
    OFF)

if(ANDROID)
    set(ANDROID_STL "c++_shared" CACHE STRING "Android C++ runtime")
    if(NOT ANDROID_PLATFORM)
        set(ANDROID_PLATFORM "android-24" CACHE STRING "Minimum Android API")
    endif()
endif()

if(ANDROID AND BUILD_FOR_SAMSUNG_A2_CORE AND ANDROID_ABI AND
   NOT ANDROID_ABI STREQUAL "armeabi-v7a")
    message(FATAL_ERROR
        "Samsung A2 Core build requires ANDROID_ABI=armeabi-v7a "
        "(requested '${ANDROID_ABI}')")
endif()

if(ANDROID)
    include(FetchContent)
    set(MNN_BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
    set(MNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(MNN_BUILD_CONVERTER OFF CACHE BOOL "" FORCE)
    set(MNN_BUILD_DEMO OFF CACHE BOOL "" FORCE)
    set(MNN_OPENCL ON CACHE BOOL "" FORCE)
    set(MNN_OPENGL OFF CACHE BOOL "" FORCE)
    set(MNN_VULKAN OFF CACHE BOOL "" FORCE)
    set(MNN_NNAPI OFF CACHE BOOL "" FORCE)
    set(MNN_USE_SYSTEM_LIB OFF CACHE BOOL "" FORCE)
    set(MNN_SEP_BUILD OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(mnn
        GIT_REPOSITORY https://github.com/alibaba/MNN.git
        GIT_TAG 3.2.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(mnn)

    add_executable(thermal_daemon
        src/main.cpp
        src/ThermalMonitor.cpp
        src/InferenceScheduler.cpp
    )
    target_include_directories(thermal_daemon PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${mnn_SOURCE_DIR}/include"
    )
    target_link_libraries(thermal_daemon PRIVATE MNN log android dl)
    add_custom_command(TARGET thermal_daemon POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:MNN>" "$<TARGET_FILE_DIR:thermal_daemon>"
    )
elseif(NOT ANDROID)
    message(STATUS
        "Skipping thermal_daemon: the inference target requires an Android NDK build")
endif()
