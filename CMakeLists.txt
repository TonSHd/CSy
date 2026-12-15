cmake_minimum_required(VERSION 3.16)
project(csy CXX)

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" CSY_VERSION)
string(STRIP "${CSY_VERSION}" CSY_VERSION)
set_property(SOURCE src/main.cpp APPEND PROPERTY COMPILE_DEFINITIONS "CSYC_VERSION=\"${CSY_VERSION}\"")

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "/usr" CACHE PATH "Install prefix" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra -Wno-unused-parameter")

include_directories(${CMAKE_SOURCE_DIR}/src)

set(CSY_SOURCES
    src/resource.cpp
    src/ccm.cpp
    src/osinfo.cpp
    src/lexer.cpp
    src/ast_printer.cpp
    src/parser.cpp
    src/project.cpp
    src/object_file.cpp
    src/linker.cpp
    src/explain.cpp
    src/diagnostic.cpp
    src/voice.cpp
    src/suggest.cpp
    src/semantic.cpp
    src/codegen.cpp
    src/ir.cpp
    src/value.cpp
    src/builtins_ext.cpp
    src/builtin_arity.cpp
    src/sha256.cpp
    src/builtins_std.cpp
    src/builtins_general.cpp
    src/builtins_lang.cpp
    src/regex_engine.cpp
    src/builtins_data.cpp
    src/call_args.cpp
    src/process.cpp
    src/compress.cpp
    src/zstd.cpp
    src/json.cpp
    src/parquet.cpp
    src/csv.cpp
    src/dataset.cpp
    src/ai_tensor.cpp
    src/ai_data.cpp
    src/ai_layers.cpp
    src/ai_layers_api.cpp
    src/ai_lm_layers.cpp
    src/ai_fusion.cpp
    src/ai_interop.cpp
    src/media_image.cpp
    src/media_jpeg.cpp
    src/media_audio.cpp
    src/media_video.cpp
    src/ai_media_api.cpp
    src/ai_lm_api.cpp
    src/ai_ml_common.cpp
    src/ai_ml_metrics.cpp
    src/ai_ml_linear.cpp
    src/ai_ml_neighbors.cpp
    src/ai_ml_trees.cpp
    src/ai_ml_cluster.cpp
    src/ai_ml_api.cpp
    src/ai_ops.cpp
    src/ai_gemm.cpp
    src/ai_gen_x64.cpp
    src/ai_vec.cpp
    src/ai_graph.cpp
    src/ai_graph_api.cpp
    src/llm_tensors.cpp
    src/llm_config.cpp
    src/llm_tokenizer.cpp
    src/llm_model.cpp
    src/llm_api.cpp
    src/llm_quant.cpp
    src/llm_qfile.cpp
    src/llm_gpu.cpp
    src/llm_cuda.cpp
    src/llm_gpu_emu.cpp
    src/ai_pool.cpp
    src/ai_tune.cpp
    src/pi.cpp
    src/gpu_nvidia.cpp
    src/native_cache.cpp
    src/native_jit.cpp
    src/native_aot.cpp
    src/tui.cpp
    src/vm.cpp
    src/main.cpp
)

add_executable(csyc ${CSY_SOURCES})
set_source_files_properties(src/vm.cpp PROPERTIES COMPILE_OPTIONS "-O2")
find_package(Threads REQUIRED)
target_link_libraries(csyc PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
target_link_options(csyc PRIVATE -static-libstdc++ -static-libgcc)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME csyc-check
        COMMAND ${CMAKE_COMMAND} -E env "CSYC=$<TARGET_FILE:csyc>"
                bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check.sh")
endif()

find_program(CSY_NVCC nvcc)
if(CSY_NVCC)
    set(CSY_CUDA_PLUGIN_DIR "${CMAKE_SOURCE_DIR}/third_party/csy_ai_cuda")
    set(CSY_CUDA_PLUGIN "${CSY_CUDA_PLUGIN_DIR}/libcsy_ai_cuda.so")
    add_custom_command(
        OUTPUT "${CSY_CUDA_PLUGIN}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CSY_CUDA_PLUGIN_DIR}"
        COMMAND "${CSY_NVCC}" -O3 -std=c++17 -Xcompiler=-fPIC -shared
                "${CMAKE_SOURCE_DIR}/src/ai_cuda_kernels.cu"
                "${CMAKE_SOURCE_DIR}/src/ai_cuda_runtime.cu" -lcublas
                -o "${CSY_CUDA_PLUGIN}"
        DEPENDS "${CMAKE_SOURCE_DIR}/src/ai_cuda_kernels.cu" "${CMAKE_SOURCE_DIR}/src/ai_cuda_runtime.cu" "${CMAKE_SOURCE_DIR}/src/ai_cuda_layers.cuh"
        VERBATIM)
    add_custom_target(csy_ai_cuda DEPENDS "${CSY_CUDA_PLUGIN}")
    add_dependencies(csy_ai_cuda csyc)
else()
    message(STATUS "nvcc not found; CUDA AI training plugin target is unavailable")
endif()

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(GMPXX QUIET IMPORTED_TARGET gmpxx)
endif()
if(GMPXX_FOUND)
    target_compile_definitions(csyc PRIVATE CSY_WITH_GMP=1)
    target_link_libraries(csyc PRIVATE PkgConfig::GMPXX)
else()
    message(STATUS "GMP C++ library not found; bc::pi_digits will report unavailable")
endif()

install(TARGETS csyc DESTINATION bin)
install(FILES ccm_table.bin DESTINATION share/csyc)
install(FILES packaging/csyc.1 DESTINATION share/man/man1)
install(FILES README.md DESTINATION share/doc/csyc)
