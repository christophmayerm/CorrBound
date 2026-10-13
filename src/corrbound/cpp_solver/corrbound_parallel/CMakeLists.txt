cmake_minimum_required(VERSION 3.13)
project(corrbound_parallel VERSION 1.0 LANGUAGES CXX)

# C++ HiGHS timing runner for the exported CorrBound/LpBound LPs.
# Normally built by scripts/build_cpp.sh (which also builds HiGHS). Manual build:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHIGHS_ROOT=/path/to/HiGHS && cmake --build build
# HIGHS_ROOT must be a *built* HiGHS source tree: headers in highs/ (HiGHS >= 1.10)
# or src/ (older, e.g. v1.7.2), build/HConfig.h and build/lib/libhighs.so.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# -march=native: the binary is meant to run on the machine that builds it.
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

if(DEFINED ENV{HIGHS_ROOT} AND NOT "$ENV{HIGHS_ROOT}" STREQUAL "")
  set(_highs_default "$ENV{HIGHS_ROOT}")
else()
  set(_highs_default "${REPO_ROOT}/third_party/HiGHS")
endif()
set(HIGHS_ROOT "${_highs_default}" CACHE PATH "Built HiGHS source tree")

if(EXISTS "${HIGHS_ROOT}/highs/Highs.h")
  set(HIGHS_INCLUDE_DIR "${HIGHS_ROOT}/highs")
elseif(EXISTS "${HIGHS_ROOT}/src/Highs.h")
  set(HIGHS_INCLUDE_DIR "${HIGHS_ROOT}/src")
else()
  message(FATAL_ERROR "HiGHS headers not found under HIGHS_ROOT=${HIGHS_ROOT} (need highs/Highs.h or src/Highs.h). Run scripts/build_cpp.sh or pass -DHIGHS_ROOT=...")
endif()
find_library(HIGHS_LIBRARY NAMES highs PATHS "${HIGHS_ROOT}/build/lib" NO_DEFAULT_PATH)
if(NOT HIGHS_LIBRARY)
  message(FATAL_ERROR "libhighs not found in ${HIGHS_ROOT}/build/lib")
endif()

# nlohmann/json v3.12.0, vendored in third_party/nlohmann (include as <nlohmann/json.hpp>)
set(JSON_INCLUDE_DIR "${REPO_ROOT}/third_party")
if(NOT EXISTS "${JSON_INCLUDE_DIR}/nlohmann/json.hpp")
  message(FATAL_ERROR "${JSON_INCLUDE_DIR}/nlohmann/json.hpp missing (run scripts/build_cpp.sh)")
endif()

find_package(OpenMP REQUIRED)

add_executable(corrbound_parallel src/corrbound_parallel.cpp)
target_include_directories(corrbound_parallel PRIVATE
  "${HIGHS_INCLUDE_DIR}" "${HIGHS_ROOT}/build" "${JSON_INCLUDE_DIR}")
target_link_libraries(corrbound_parallel PRIVATE OpenMP::OpenMP_CXX "${HIGHS_LIBRARY}" m)
# Find libhighs.so at run time without LD_LIBRARY_PATH.
set_target_properties(corrbound_parallel PROPERTIES BUILD_RPATH "${HIGHS_ROOT}/build/lib")

message(STATUS "corrbound_parallel: HiGHS headers ${HIGHS_INCLUDE_DIR}, library ${HIGHS_LIBRARY}")
