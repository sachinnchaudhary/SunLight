cmake_minimum_required(VERSION 3.25)
project(SunLight LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)
endif()

option(SUNLIGHT_WITH_CUDA "Build the CUDA transport and CUDA DeviceKv" OFF)
option(SUNLIGHT_WITH_RDMA "Build the RDMA transport if libibverbs is found" ON)
option(SUNLIGHT_ASAN "Build with AddressSanitizer + UBSan" OFF)
set(SUNLIGHT_CUDA_ROOT "" CACHE PATH "dirs with include/ and lib/libcudart.so* (if no CUDA toolkit)")

add_compile_options(-Wall -Wextra -Wpedantic -Werror)
if(SUNLIGHT_ASAN)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

include(FetchContent)
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SYSTEM)
FetchContent_MakeAvailable(nlohmann_json)
find_package(Threads REQUIRED)

# ---- library -----------------------------------------------------------
add_library(sunlight
  src/common/status.cc
  src/metadata/metadata_store.cc
  src/metadata/http.cc
  src/metadata/http_metadata_store.cc
  src/metadata/metadata_server.cc
  src/transfer/segment.cc
  src/transfer/segment_manager.cc
  src/transfer/engine.cc
  src/transfer/topology/topology.cc
  src/transfer/transport/local/local_transport.cc
  src/transfer/transport/tcp/tcp_transport.cc
  src/store/allocator/offset_allocator.cc
  src/store/allocator/allocation_strategy.cc
  src/store/master/master_service.cc
  src/store/master/master_server.cc
  src/store/master/master_client.cc
  src/store/rpc/rpc.cc
  src/store/disk/disk_util.cc
  src/store/disk/disk_backend.cc
  src/store/disk/file_per_key_backend.cc
  src/store/disk/bucket_backend.cc
  src/store/client/store_client.cc
  src/store/client/disk_tier.cc
  src/trajectory/core/policy.cc
  src/trajectory/tier/numa_arena.cc
  src/trajectory/tier/host_tier.cc
  src/trajectory/tier/mover.cc
  src/trajectory/tier/pipeline.cc
  src/trajectory/engine.cc
  src/trajectory/node/segment.cc
  src/trajectory/node/daemon.cc
  src/trajectory/node/client.cc
  src/trajectory/node/pooled_kv.cc
  src/trajectory/node/scheduler.cc
)
target_include_directories(sunlight PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(sunlight PUBLIC Threads::Threads PRIVATE nlohmann_json::nlohmann_json)

# CUDA: runtime API only, so g++ builds it. Uses the CUDA toolkit if installed,
# otherwise headers + libcudart from SUNLIGHT_CUDA_ROOT (e.g. the pip wheels).
if(SUNLIGHT_WITH_CUDA)
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    set(SUNLIGHT_CUDART CUDA::cudart)
  else()
    foreach(root ${SUNLIGHT_CUDA_ROOT})
      list(APPEND cuda_includes ${root}/include)
      list(APPEND cuda_libdirs ${root}/lib)
    endforeach()
    find_library(SUNLIGHT_CUDART_LIB NAMES cudart libcudart.so.12 HINTS ${cuda_libdirs} REQUIRED)
    add_library(sunlight_cudart INTERFACE)
    target_include_directories(sunlight_cudart SYSTEM INTERFACE ${cuda_includes})
    target_link_libraries(sunlight_cudart INTERFACE ${SUNLIGHT_CUDART_LIB})
    set(SUNLIGHT_CUDART sunlight_cudart)
  endif()
  target_sources(sunlight PRIVATE
    src/transfer/transport/cuda/cuda_transport.cc
    src/trajectory/device/cuda_device_kv.cc
    src/trajectory/device/cuda_ipc_kv.cc)
  target_link_libraries(sunlight PUBLIC ${SUNLIGHT_CUDART})
  target_compile_definitions(sunlight PUBLIC SUNLIGHT_WITH_CUDA=1)
  # The C API for engines in other languages (rusglang: Rust): one .so with
  # the daemon and the engine-side client inside.
  set_target_properties(sunlight PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(sunlight_node SHARED src/capi/sunlight_node.cc)
  target_link_libraries(sunlight_node PRIVATE sunlight)
endif()

# RDMA: built when libibverbs is installed (real NIC or Soft-RoCE).
set(SUNLIGHT_HAVE_RDMA OFF)
if(SUNLIGHT_WITH_RDMA)
  find_library(SUNLIGHT_IBVERBS_LIB ibverbs)
  if(SUNLIGHT_IBVERBS_LIB)
    target_sources(sunlight PRIVATE
      src/transfer/transport/rdma/rdma_context.cc
      src/transfer/transport/rdma/rdma_transport.cc)
    target_link_libraries(sunlight PUBLIC ${SUNLIGHT_IBVERBS_LIB})
    target_compile_definitions(sunlight PUBLIC SUNLIGHT_WITH_RDMA=1)
    set(SUNLIGHT_HAVE_RDMA ON)
  endif()
endif()
message(STATUS "SunLight: CUDA=${SUNLIGHT_WITH_CUDA} RDMA=${SUNLIGHT_HAVE_RDMA}")

# ---- benchmarks -------------------------------------------------
foreach(b transfer_bench store_bench)
  add_executable(${b} bench/${b}.cc)
  target_link_libraries(${b} PRIVATE sunlight)
endforeach()
