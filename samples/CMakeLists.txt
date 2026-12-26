# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.19)

set(PROJECT_NAME "LVK AI Samples")

if(MSVC)
  add_definitions(-D_CONSOLE)
else()
  add_compile_options(-Wno-deprecated-volatile)
endif()

if(WIN32)
  add_definitions("-DVK_USE_PLATFORM_WIN32_KHR=1")
  add_definitions("-DNOMINMAX")
endif()

add_library(LVKVulkanApp STATIC
  ${SAMPLESAI_ROOT_DIR}/third-party/deps/src/lightweightvk/samples/VulkanApp.cpp
  ${SAMPLESAI_ROOT_DIR}/third-party/deps/src/lightweightvk/samples/VulkanApp.h
)
lvk_set_cxxstd(LVKVulkanApp 20)
lvk_set_folder(LVKVulkanApp "LVK")
target_link_libraries(LVKVulkanApp PUBLIC minilog glfw)
target_link_libraries(LVKVulkanApp PUBLIC LVKstb LVKLibrary)
target_include_directories(LVKVulkanApp PUBLIC "${SAMPLESAI_ROOT_DIR}/third-party/deps/src/lightweightvk/samples")

macro(ADD_DEMO app)
  add_executable(${app} "${app}.cpp")
  lvk_set_cxxstd(${app} 20)
  lvk_set_folder(${app} ${PROJECT_NAME})
  target_link_libraries(${app} PRIVATE LVKVulkanApp)
endmacro()

ADD_DEMO("GAME_TerrainRunner")
ADD_DEMO("GAME_DungeonCrawler")
ADD_DEMO("001_GrassField")

# Nsight Perf SDK (optional): -DNVPERF_SDK_ROOT=<the unpacked SDK> adds hardware counter reports to 001_GrassField (--nvperf)
set(NVPERF_SDK_ROOT "" CACHE PATH "The Nsight Perf SDK for 001_GrassField --nvperf (empty: off)")
if(NVPERF_SDK_ROOT)
  target_include_directories(001_GrassField PRIVATE "${NVPERF_SDK_ROOT}/NvPerf/include" "${NVPERF_SDK_ROOT}/NvPerf/include/windows-desktop-x64"
                                                    "${NVPERF_SDK_ROOT}/redist/NvPerfUtility/include")
  target_compile_definitions(001_GrassField PRIVATE GRASS_NVPERF=1)
  add_custom_command(TARGET 001_GrassField POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                     "${NVPERF_SDK_ROOT}/NvPerf/bin/x64/nvperf_grfx_host.dll" "$<TARGET_FILE_DIR:001_GrassField>")
endif()

# Nsight Aftermath SDK (optional): -DAFTERMATH_SDK_ROOT=<the SDK> adds GPU crash dumps to 001_GrassField (--aftermath)
set(AFTERMATH_SDK_ROOT "" CACHE PATH "The Nsight Aftermath SDK for 001_GrassField --aftermath (empty: off)")
if(AFTERMATH_SDK_ROOT)
  target_include_directories(001_GrassField PRIVATE "${AFTERMATH_SDK_ROOT}/include")
  target_link_libraries(001_GrassField PRIVATE "${AFTERMATH_SDK_ROOT}/lib/x64/GFSDK_Aftermath_Lib.x64.lib")
  target_compile_definitions(001_GrassField PRIVATE GRASS_AFTERMATH=1)
  add_custom_command(TARGET 001_GrassField POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                     "${AFTERMATH_SDK_ROOT}/lib/x64/GFSDK_Aftermath_Lib.x64.dll" "$<TARGET_FILE_DIR:001_GrassField>")
endif()
