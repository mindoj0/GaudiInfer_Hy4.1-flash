cmake_minimum_required(VERSION 3.24)
project(gaudiinfer_hy4_flash LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)
find_package(SynapseAI REQUIRED)
find_package(Threads REQUIRED)

# Custom Gaudi2 TPC-C kernels (50 kernels compiled directly to .o for 0-Synapse Direct-SCAL)
add_subdirectory(tpc)

set(G2E_SYSTEM_INCLUDES
    third_party
    /usr/include/habanalabs
    /usr/include/drm
    /usr/include/libpng16
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs)

function(g2e_configure_module TARGET_NAME)
  target_include_directories(${TARGET_NAME} PUBLIC include)
  target_include_directories(${TARGET_NAME} SYSTEM PRIVATE ${G2E_SYSTEM_INCLUDES})
  target_compile_options(${TARGET_NAME} PRIVATE -Wall -Wextra)
  target_compile_definitions(${TARGET_NAME} PRIVATE
      G2E_TPC_OBJ_DIR="${CMAKE_BINARY_DIR}/tpc"
      G2E_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
endfunction()

# ---- Core Direct-SCAL runtime, weight loader, image decode & MME capture base ----
add_library(g2e_base STATIC
    src/runtime.cpp
    src/graph.cpp
    src/weights.cpp
    src/image.cpp
    src/direct_mme.cpp)
g2e_configure_module(g2e_base)
target_link_libraries(g2e_base PUBLIC SynapseAI::SynapseAI Threads::Threads ${CMAKE_DL_LIBS} scal hl-thunk png16)
target_link_directories(g2e_base PUBLIC /usr/lib/habanalabs)

# ---- Tokenizer & Jinja chat template (vendored llama.cpp unicode/json/jinja, MIT) ----
file(GLOB G2E_JINJA_SOURCES third_party/llama/jinja/*.cpp)
add_library(g2e_text STATIC
    src/tokenizer.cpp
    third_party/llama/unicode.cpp
    third_party/llama/unicode-data.cpp
    third_party/llama/json.cpp
    third_party/llama/common_unicode.cpp
    ${G2E_JINJA_SOURCES})
target_include_directories(g2e_text PUBLIC include third_party PRIVATE third_party/llama)

# ---- Tencent Hy4.1-flash (220B-A12B, 2x Gaudi2 PP-2 Direct-SCAL + Host Engram + DFly2.1 + Vision) ----
add_library(g2e_hy4_flash STATIC
    src/hy4_flash.cpp
    src/hy4_flash_plans.cpp
    src/hy4_vision.cpp)
g2e_configure_module(g2e_hy4_flash)
target_link_libraries(g2e_hy4_flash PUBLIC g2e_base)
add_dependencies(g2e_hy4_flash g2e_tpc_hy4_objs)

# ---- OpenAI-compatible HTTP server ----
add_library(g2e_server_frontend STATIC
    apps/server/frontend.cpp
    src/qwen3_parser.cpp
    src/inkling_parser.cpp
    src/mistral_parser.cpp
    src/muse_parser.cpp
    src/hy4_parser.cpp
    third_party/httplib/httplib.cpp)
target_include_directories(g2e_server_frontend PUBLIC apps third_party)
target_link_libraries(g2e_server_frontend PUBLIC g2e_base g2e_text)

add_library(g2e_srv_hy4_flash STATIC apps/server/backend_hy4_flash.cpp)
target_link_libraries(g2e_srv_hy4_flash PUBLIC g2e_hy4_flash g2e_server_frontend)
target_compile_options(g2e_srv_hy4_flash PRIVATE -Wall -Wextra)

add_executable(g2e_hy4_flash_server apps/g2e_hy4_flash_server.cpp)
target_link_libraries(g2e_hy4_flash_server PRIVATE g2e_srv_hy4_flash)
add_dependencies(g2e_hy4_flash_server g2e_tpc_hy4_objs)

# ---- Parity, multi-slot concurrency, vision & microbenchmark test binary ----
add_executable(test_hy4_flash tests/test_hy4_flash.cpp)
target_link_libraries(test_hy4_flash PRIVATE g2e_hy4_flash g2e_text)
target_include_directories(test_hy4_flash PRIVATE third_party)
target_compile_options(test_hy4_flash PRIVATE -Wall -Wextra)

# ---- One-time SynapseAI MME descriptor capture utility (pre-captured templates are bundled) ----
add_executable(hy4_mme_capture apps/hy4_mme_capture.cpp)
target_link_libraries(hy4_mme_capture PRIVATE g2e_base)
target_compile_definitions(hy4_mme_capture PRIVATE G2E_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_compile_options(hy4_mme_capture PRIVATE -Wall -Wextra)
