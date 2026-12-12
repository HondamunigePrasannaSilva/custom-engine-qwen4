cmake_minimum_required(VERSION 3.28)
project(qwen4_ingine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)

# sm_120a: RTX 5090 / Blackwell consumer. The 'a' suffix enables the
# architecture-specific FP4/FP8 conversion instructions the MoE path wants.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120a)
endif()

option(QWEN4_BUILD_TESTS "Build unit tests" ON)

add_library(qwen4_core STATIC)
target_include_directories(qwen4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(qwen4_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>)

# Sources are added per phase (see ../docs/PLAN.md). Phase 0 has none yet.
file(GLOB_RECURSE QWEN4_SRC CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu)
if(QWEN4_SRC)
  target_sources(qwen4_core PRIVATE ${QWEN4_SRC})
else()
  # Keep the target linkable while the tree is still a skeleton.
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/placeholder.cpp "namespace qwen4 { int engine_placeholder() { return 0; } }\n")
  target_sources(qwen4_core PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/placeholder.cpp)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/apps/serve/main.cpp)
  add_executable(ingine-serve apps/serve/main.cpp)
  target_link_libraries(ingine-serve PRIVATE qwen4_core)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/apps/bench/main.cu)
  add_executable(qwen4-bench apps/bench/main.cu)
  set_target_properties(qwen4-bench PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_link_libraries(qwen4-bench PRIVATE qwen4_core)
endif()
