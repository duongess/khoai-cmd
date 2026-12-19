cmake_minimum_required(VERSION 3.16)
project(khoai_cmd VERSION 0.1.0 LANGUAGES CXX)
include(GNUInstallDirs)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(KHOAI_ENABLE_AVX2 "Use AVX2/FMA kernels on x86 builds" ON)
option(KHOAI_ENABLE_EMEND "Report C++ engine failures to Emend when libcurl is available" ON)

add_library(khoaillm SHARED
    api/engine.cpp core/src/arena.cpp core/src/model.cpp core/src/tokenizer.cpp
    core/src/rag_retriever.cpp core/src/simd_kernels.cpp core/src/emend_reporter.cpp)
target_include_directories(khoaillm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/core/include)
target_compile_options(khoaillm PRIVATE -O3 -Wall -Wextra)
if(KHOAI_ENABLE_EMEND)
    find_package(CURL QUIET)
    if(CURL_FOUND)
        target_link_libraries(khoaillm PRIVATE CURL::libcurl)
        target_compile_definitions(khoaillm PRIVATE KHOAI_HAS_CURL=1
            KHOAI_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    else()
        message(STATUS "libcurl development files not found; Emend C++ reporting is disabled")
    endif()
endif()
if(KHOAI_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" HAS_AVX2)
    check_cxx_compiler_flag("-mfma" HAS_FMA)
    if(HAS_AVX2 AND HAS_FMA)
        target_compile_options(khoaillm PRIVATE -mavx2 -mfma)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
    # AArch64 defines __ARM_NEON by default.
endif()
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(khoaillm PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(khoaillm PROPERTIES OUTPUT_NAME khoaillm
    VERSION ${PROJECT_VERSION} SOVERSION 0)
install(TARGETS khoaillm
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES include/khoai_llm.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
configure_file(cmake/khoaillm.pc.in ${CMAKE_CURRENT_BINARY_DIR}/khoaillm.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/khoaillm.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
add_executable(khoai_query examples/query.cpp)
target_include_directories(khoai_query PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/core/include)
target_link_libraries(khoai_query PRIVATE khoaillm)
target_compile_options(khoai_query PRIVATE -Wall -Wextra)

enable_testing()
add_executable(test_matmul tests/test_matmul.cpp)
target_include_directories(test_matmul PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/core/include)
target_link_libraries(test_matmul PRIVATE khoaillm)
add_test(NAME test_matmul COMMAND test_matmul)
add_executable(test_rope tests/test_rope.cpp)
target_include_directories(test_rope PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/core/include)
target_link_libraries(test_rope PRIVATE khoaillm)
add_test(NAME test_rope COMMAND test_rope)
add_executable(test_prompt_contract tests/test_prompt_contract.cpp)
target_compile_options(test_prompt_contract PRIVATE -Wall -Wextra)
foreach(case positive none cwd)
    add_test(NAME prompt_contract_cpp_${case} COMMAND test_prompt_contract
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/prompt_contract_${case}.fixture)
endforeach()
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME graph_v3 COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_graph_v3.py $<TARGET_FILE:khoai_query>)
    add_test(NAME prompt_contract_python COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prompt_contract.py
        $<TARGET_FILE:test_prompt_contract>
        $<TARGET_FILE:khoai_query>
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures)
    add_test(NAME compile_graph COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/trainer/data/graph_editor/graph_tool.py compile
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/graph.json ${CMAKE_CURRENT_BINARY_DIR}/test.kgraph)
    add_executable(test_graph tests/test_graph.cpp)
    target_include_directories(test_graph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/core/include)
    target_link_libraries(test_graph PRIVATE khoaillm)
    target_compile_options(test_graph PRIVATE -Wall -Wextra)
    add_test(NAME retrieve_graph COMMAND test_graph ${CMAKE_CURRENT_BINARY_DIR}/test.kgraph)
    set_tests_properties(retrieve_graph PROPERTIES DEPENDS compile_graph)
    add_test(NAME test_graph COMMAND test_graph ${CMAKE_CURRENT_BINARY_DIR}/test.kgraph)
    set_tests_properties(test_graph PROPERTIES DEPENDS compile_graph)
endif()

# BEGIN KHOAI APP TARGET
add_executable(khoai_cmd_app examples/app_integration/cpp/main.cpp)
target_link_libraries(khoai_cmd_app PRIVATE khoaillm)
# END KHOAI APP TARGET
