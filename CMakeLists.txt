cmake_minimum_required(VERSION 3.20)
project(wolf_vs_sheep_ppo LANGUAGES CXX)

option(WVS_BUILD_NATIVE "Build native C++ environment backend" ON)

if(WVS_BUILD_NATIVE)
  add_subdirectory(cpp)
endif()
