cmake_minimum_required(VERSION 3.20)

project(chess_engine VERSION 1.0.0 LANGUAGES CXX)

find_package(Threads REQUIRED)

file(GLOB_RECURSE CHESS_ENGINE_RUNTIME_FILES CONFIGURE_DEPENDS
    include/book/*.hpp include/chess/*.hpp include/eval/*.hpp
    include/nnue/*.hpp include/search/*.hpp include/uci/*.hpp
    src/book/*.cpp src/chess/*.cpp src/eval/*.cpp src/nnue/*.cpp
    src/search/*.cpp src/uci/*.cpp
)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${CHESS_ENGINE_RUNTIME_FILES})
set(CHESS_ENGINE_RUNTIME_CONTENTS "")
foreach(runtime_file IN LISTS CHESS_ENGINE_RUNTIME_FILES)
    file(SHA256 "${runtime_file}" runtime_file_hash)
    file(RELATIVE_PATH relative_runtime_file "${CMAKE_CURRENT_SOURCE_DIR}"
        "${runtime_file}")
    string(APPEND CHESS_ENGINE_RUNTIME_CONTENTS
        "${relative_runtime_file}:${runtime_file_hash};")
endforeach()
if(MSVC)
    set(CHESS_ENGINE_WARNING_FLAGS "/W4 /permissive-")
else()
    set(CHESS_ENGINE_WARNING_FLAGS "-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion")
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" CHESS_ENGINE_BUILD_TYPE_UPPER)
set(CHESS_ENGINE_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
if(CHESS_ENGINE_BUILD_TYPE STREQUAL "")
    set(CHESS_ENGINE_BUILD_TYPE "unknown")
endif()
# The network chess_engine loads at startup. It stays outside Git. A file with
# the same name next to the executable takes precedence (release packages);
# when neither exists the engine reports a diagnostic and plays classical.
# An empty value makes classical the default.
set(CHESS_DEFAULT_NNUE_FILE
    "${CMAKE_CURRENT_SOURCE_DIR}/networks/packed-binpack-20261027/H-512-v3-qat.nnue"
    CACHE FILEPATH "NNUE network loaded at startup (empty: classical)")
string(REPLACE "\\" "\\\\" CHESS_DEFAULT_NNUE_LITERAL "${CHESS_DEFAULT_NNUE_FILE}")
string(REPLACE "\"" "\\\"" CHESS_DEFAULT_NNUE_LITERAL "${CHESS_DEFAULT_NNUE_LITERAL}")
# Compile-time A/B switch: staged move generation in negamax (TT move,
# tactical moves, then quiet moves). 0 keeps the full-list search.
set(CHESS_STAGED_MOVEGEN 0 CACHE STRING
    "Staged negamax move generation (0 or 1)")
# SPSA tuning build: every search parameter (include/search/search_params.hpp)
# becomes a UCI spin option. OFF compiles the defaults as constants.
option(CHESS_SEARCH_TUNE "Expose search parameters as UCI options for SPSA" OFF)
if(CHESS_SEARCH_TUNE)
    set(CHESS_SEARCH_TUNE_VALUE 1)
else()
    set(CHESS_SEARCH_TUNE_VALUE 0)
endif()
# Explicit SIMD kernels for integer NNUE inference (include/nnue/simd.hpp):
# NEON on arm64, AVX2 when the compiler targets it (e.g. -mavx2 or
# -march=x86-64-v3 in CMAKE_CXX_FLAGS), else scalar. OFF forces the scalar
# path; results are bit-identical either way.
option(CHESS_NNUE_SIMD "Use NEON/AVX2 kernels for integer NNUE inference" ON)
if(CHESS_NNUE_SIMD)
    set(CHESS_NNUE_SIMD_VALUE 1)
else()
    set(CHESS_NNUE_SIMD_VALUE 0)
endif()
set(CHESS_ENGINE_SWITCHES "")
if(NOT CHESS_NNUE_SIMD)
    string(APPEND CHESS_ENGINE_SWITCHES "|nnue_simd=0")
endif()
if(NOT CHESS_STAGED_MOVEGEN STREQUAL "0")
    set(CHESS_ENGINE_SWITCHES "|staged_movegen=${CHESS_STAGED_MOVEGEN}")
endif()
if(CHESS_SEARCH_TUNE)
    string(APPEND CHESS_ENGINE_SWITCHES "|search_tune=1")
endif()
string(SHA256 CHESS_ENGINE_BUILD_ID
    "${CMAKE_CXX_COMPILER_ID}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CXX_COMPILER_TARGET}|${CMAKE_SYSTEM_NAME}|${CMAKE_OSX_ARCHITECTURES}|cxx_std_20|${CMAKE_CXX_FLAGS}|${CMAKE_CXX_FLAGS_${CHESS_ENGINE_BUILD_TYPE_UPPER}}|${CHESS_ENGINE_WARNING_FLAGS}|${CHESS_ENGINE_BUILD_TYPE}|${CHESS_ENGINE_RUNTIME_CONTENTS}|${CHESS_DEFAULT_NNUE_FILE}${CHESS_ENGINE_SWITCHES}")
set(CHESS_ENGINE_GENERATED_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${CHESS_ENGINE_GENERATED_INCLUDE}/chess")
file(WRITE "${CHESS_ENGINE_GENERATED_INCLUDE}/chess/build_info.hpp"
    "#pragma once\n#include <string_view>\nnamespace chess::build_info {\ninline constexpr std::string_view type = \"${CHESS_ENGINE_BUILD_TYPE}\";\ninline constexpr std::string_view identity = \"${CHESS_ENGINE_BUILD_ID}\";\ninline constexpr std::string_view default_nnue_file = \"${CHESS_DEFAULT_NNUE_LITERAL}\";\n}\n")

add_library(chess_core STATIC
    src/book/opening_book.cpp
    src/eval/classical_evaluator.cpp
    src/eval/nnue_evaluator.cpp
    src/chess/attacks.cpp
    src/chess/fen.cpp
    src/chess/movegen.cpp
    src/chess/position.cpp
    src/nnue/accumulator.cpp
    src/nnue/nnue.cpp
    src/nnue/v3.cpp
    src/nnue/weight_file.cpp
    src/search/move_ordering.cpp
    src/search/search.cpp
    src/search/search_params.cpp
    src/search/transposition_table.cpp
    src/uci/uci.cpp
    src/chess/zobrist.cpp
)

target_compile_features(chess_core PUBLIC cxx_std_20)
target_include_directories(chess_core PUBLIC include "${CHESS_ENGINE_GENERATED_INCLUDE}")
target_link_libraries(chess_core PUBLIC Threads::Threads)
target_compile_definitions(chess_core PRIVATE
    CHESS_STAGED_MOVEGEN=${CHESS_STAGED_MOVEGEN})
# Public: headers read parameters through SEARCH_PARAM, so every target must
# agree on the mode.
target_compile_definitions(chess_core PUBLIC
    CHESS_SEARCH_TUNE=${CHESS_SEARCH_TUNE_VALUE})
# Public so tests that include nnue/simd.hpp see the same kernel selection.
target_compile_definitions(chess_core PUBLIC
    CHESS_NNUE_SIMD=${CHESS_NNUE_SIMD_VALUE})

if(MSVC)
    target_compile_options(chess_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(chess_core PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wsign-conversion
    )
endif()

add_executable(chess_engine
    src/main.cpp
)

target_compile_features(chess_engine PRIVATE cxx_std_20)

if(MSVC)
    target_compile_options(chess_engine PRIVATE /W4 /permissive-)
else()
    target_compile_options(chess_engine PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wsign-conversion
    )
endif()

target_link_libraries(chess_engine PRIVATE chess_core)

# Weight-format v3 parity helper (docs/nnue-v3-format.md section 6): prints
# the exact integer output and runtime value of every FEN in a file.
add_executable(nnue_v3_eval src/nnue_v3_eval.cpp)
target_link_libraries(nnue_v3_eval PRIVATE chess_core)
if(MSVC)
    target_compile_options(nnue_v3_eval PRIVATE /W4 /permissive-)
else()
    target_compile_options(nnue_v3_eval PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
endif()

# Stockfish binpack reader and the converter that training/import_binpack.py
# drives (training data tooling; not part of the engine runtime).
add_library(binpack_reader STATIC tools/binpack/binpack.cpp)
target_include_directories(binpack_reader PUBLIC tools/binpack)
target_link_libraries(binpack_reader PUBLIC chess_core)
add_executable(binpack_convert tools/binpack/binpack_convert.cpp)
target_link_libraries(binpack_convert PRIVATE binpack_reader)
foreach(binpack_target IN ITEMS binpack_reader binpack_convert)
    if(MSVC)
        target_compile_options(${binpack_target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${binpack_target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
endforeach()

include(CTest)

if(BUILD_TESTING)
    # Parity helpers report the runtime sources and their own source hash so
    # parity evidence can reject stale or mismatched helper builds.
    set(CHESS_ENGINE_PARITY_HELPER_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/nnue/export_integration_test.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/nnue/nnue_transition_test.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${CHESS_ENGINE_PARITY_HELPER_SOURCES})
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/tests/nnue/export_integration_test.cpp"
        CHESS_ENGINE_EXPORT_HELPER_SHA256)
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/tests/nnue/nnue_transition_test.cpp"
        CHESS_ENGINE_TRANSITION_HELPER_SHA256)
    file(CONFIGURE OUTPUT "${CHESS_ENGINE_GENERATED_INCLUDE}/chess/parity_build_info.hpp"
        CONTENT "#pragma once\n#include <string_view>\nnamespace chess::parity_build_info {\ninline constexpr std::string_view runtime_sources = \"${CHESS_ENGINE_RUNTIME_CONTENTS}\";\ninline constexpr std::string_view export_integration_source_sha256 = \"${CHESS_ENGINE_EXPORT_HELPER_SHA256}\";\ninline constexpr std::string_view transition_source_sha256 = \"${CHESS_ENGINE_TRANSITION_HELPER_SHA256}\";\n}\n")

    add_executable(chess_bitboard_test
        tests/chess/bitboard_test.cpp
    )
    target_compile_features(chess_bitboard_test PRIVATE cxx_std_20)
    target_include_directories(chess_bitboard_test PRIVATE include)

    add_test(NAME chess_bitboard COMMAND chess_bitboard_test)

    add_executable(opening_book_test tests/book/opening_book_test.cpp)
    target_link_libraries(opening_book_test PRIVATE chess_core)
    add_test(NAME opening_book COMMAND opening_book_test)

    add_executable(chess_fen_test
        tests/chess/fen_test.cpp
    )
    target_compile_features(chess_fen_test PRIVATE cxx_std_20)
    target_include_directories(chess_fen_test PRIVATE include)
    target_link_libraries(chess_fen_test PRIVATE chess_core)

    add_test(NAME chess_fen COMMAND chess_fen_test)

    add_executable(chess_perft_test
        tests/chess/perft_test.cpp
    )
    target_compile_features(chess_perft_test PRIVATE cxx_std_20)
    target_include_directories(chess_perft_test PRIVATE include)
    target_link_libraries(chess_perft_test PRIVATE chess_core)

    add_test(NAME chess_perft COMMAND chess_perft_test)

    add_executable(chess_attack_table_test
        tests/chess/attack_table_test.cpp
    )
    target_compile_features(chess_attack_table_test PRIVATE cxx_std_20)
    target_link_libraries(chess_attack_table_test PRIVATE chess_core)

    add_test(NAME chess_attack_table COMMAND chess_attack_table_test)

    add_executable(chess_legality_equivalence_test
        tests/chess/legality_equivalence_test.cpp
    )
    target_compile_features(chess_legality_equivalence_test PRIVATE cxx_std_20)
    target_include_directories(chess_legality_equivalence_test PRIVATE include)
    target_link_libraries(chess_legality_equivalence_test PRIVATE chess_core)

    add_test(NAME chess_legality_equivalence
             COMMAND chess_legality_equivalence_test)

    add_executable(chess_position_invariant_test
        tests/chess/position_invariant_test.cpp
    )
    target_compile_features(chess_position_invariant_test PRIVATE cxx_std_20)
    target_include_directories(chess_position_invariant_test PRIVATE include)
    target_link_libraries(chess_position_invariant_test PRIVATE chess_core)

    add_test(NAME chess_position_invariant COMMAND chess_position_invariant_test)

    add_executable(chess_search_allocation_test
        tests/chess/search_allocation_test.cpp
    )
    target_compile_features(chess_search_allocation_test PRIVATE cxx_std_20)
    target_include_directories(chess_search_allocation_test PRIVATE include)
    target_link_libraries(chess_search_allocation_test PRIVATE chess_core)

    add_test(NAME chess_search_allocation COMMAND chess_search_allocation_test)

    add_executable(chess_classical_evaluator_test
        tests/eval/classical_evaluator_test.cpp
    )
    target_compile_features(chess_classical_evaluator_test PRIVATE cxx_std_20)
    target_include_directories(chess_classical_evaluator_test PRIVATE include)
    target_link_libraries(chess_classical_evaluator_test PRIVATE chess_core)

    add_test(NAME chess_classical_evaluator
             COMMAND chess_classical_evaluator_test)

    add_executable(chess_search_test
        tests/search/search_test.cpp
    )
    target_compile_features(chess_search_test PRIVATE cxx_std_20)
    target_include_directories(chess_search_test PRIVATE include)
    target_link_libraries(chess_search_test PRIVATE chess_core)

    add_test(NAME chess_search COMMAND chess_search_test)

    add_executable(pruning_regression_test
        tests/search/pruning_regression_test.cpp
    )
    target_compile_features(pruning_regression_test PRIVATE cxx_std_20)
    target_include_directories(pruning_regression_test PRIVATE include)
    target_compile_definitions(pruning_regression_test PRIVATE
        TACTICAL_POSITIONS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/tests/search/tactical_positions.epd"
    )
    target_link_libraries(pruning_regression_test PRIVATE chess_core)

    add_test(NAME pruning_regression COMMAND pruning_regression_test)

    add_executable(search_equivalence_test
        tests/search/search_equivalence_test.cpp
    )
    target_compile_features(search_equivalence_test PRIVATE cxx_std_20)
    target_include_directories(search_equivalence_test PRIVATE include)
    target_compile_definitions(search_equivalence_test PRIVATE
        GOLDEN_POSITIONS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/tests/search/search_golden_positions.epd"
        GOLDEN_RESULTS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/tests/search/search_golden.tsv"
    )
    target_link_libraries(search_equivalence_test PRIVATE chess_core)
    add_test(NAME search_equivalence COMMAND search_equivalence_test)

    add_executable(search_explosion_test
        tests/search/search_explosion_test.cpp
    )
    target_compile_features(search_explosion_test PRIVATE cxx_std_20)
    target_include_directories(search_explosion_test PRIVATE include)
    target_link_libraries(search_explosion_test PRIVATE chess_core)
    add_test(NAME search_explosion COMMAND search_explosion_test)

    add_executable(transposition_table_test
        tests/search/transposition_table_test.cpp
    )
    target_compile_features(transposition_table_test PRIVATE cxx_std_20)
    target_include_directories(transposition_table_test PRIVATE include)
    target_link_libraries(transposition_table_test PRIVATE chess_core)

    add_test(NAME transposition_table COMMAND transposition_table_test)

    add_executable(move_ordering_test tests/search/move_ordering_test.cpp)
    target_link_libraries(move_ordering_test PRIVATE chess_core)
    add_test(NAME move_ordering COMMAND move_ordering_test)

    add_executable(see_test tests/search/see_test.cpp)
    target_link_libraries(see_test PRIVATE chess_core)
    add_test(NAME see COMMAND see_test)

    add_executable(search_controller_test tests/search/search_controller_test.cpp)
    target_link_libraries(search_controller_test PRIVATE chess_core)
    add_test(NAME search_controller COMMAND search_controller_test)
    set_tests_properties(search_controller PROPERTIES TIMEOUT 10)
    # Network for the Lazy SMP NNUE check; a synthetic network is used when
    # the file is missing.
    set(CHESS_SMP_TEST_NNUE_FILE "${CHESS_DEFAULT_NNUE_FILE}"
        CACHE FILEPATH "NNUE network used by the search_smp test")
    add_executable(search_smp_test tests/search/search_smp_test.cpp)
    target_link_libraries(search_smp_test PRIVATE chess_core)
    target_compile_definitions(search_smp_test PRIVATE
        BENCH_POSITIONS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/tools/bench_positions.epd"
        SMP_TEST_NNUE_FILE="${CHESS_SMP_TEST_NNUE_FILE}")
    add_test(NAME search_smp COMMAND search_smp_test)
    # Generous for ThreadSanitizer builds that load the real network.
    set_tests_properties(search_smp PROPERTIES TIMEOUT 600)
    add_executable(uci_options_test tests/uci_options_test.cpp)
    target_link_libraries(uci_options_test PRIVATE chess_core)
    add_test(NAME uci_options COMMAND uci_options_test)

    add_executable(search_params_test tests/search/search_params_test.cpp)
    target_link_libraries(search_params_test PRIVATE chess_core)
    add_test(NAME search_params COMMAND search_params_test)

    add_executable(uci_book_test tests/uci_book_test.cpp)
    target_link_libraries(uci_book_test PRIVATE chess_core)
    add_test(NAME uci_book COMMAND uci_book_test)

    add_executable(nnue_golden_test tests/nnue/nnue_golden_test.cpp)
    target_link_libraries(nnue_golden_test PRIVATE chess_core)
    add_test(NAME nnue_golden COMMAND nnue_golden_test)

    add_executable(weight_file_test tests/nnue/weight_file_test.cpp)
    target_link_libraries(weight_file_test PRIVATE chess_core)
    add_test(NAME weight_file COMMAND weight_file_test)

    add_executable(uci_nnue_test tests/nnue/uci_nnue_test.cpp)
    target_link_libraries(uci_nnue_test PRIVATE chess_core)
    add_test(NAME uci_nnue COMMAND uci_nnue_test)

    add_executable(nnue_export_integration_test
        tests/nnue/export_integration_test.cpp)
    target_link_libraries(nnue_export_integration_test PRIVATE chess_core)
    add_test(NAME nnue_export_integration COMMAND nnue_export_integration_test)

    add_executable(nnue_transition_test
        tests/nnue/nnue_transition_test.cpp)
    target_link_libraries(nnue_transition_test PRIVATE chess_core)
    if(CMAKE_BUILD_TYPE)
        set(nnue_build_type "${CMAKE_BUILD_TYPE}")
    else()
        set(nnue_build_type "unknown")
    endif()
    target_compile_definitions(nnue_transition_test PRIVATE
        NNUE_BUILD_TYPE="${nnue_build_type}"
        CHESS_ENGINE_NNUE_TEST_ACCESS=1)
    add_test(NAME nnue_transition COMMAND nnue_transition_test)

    add_executable(nnue_search_integration_test
        tests/nnue/nnue_search_integration_test.cpp)
    target_link_libraries(nnue_search_integration_test PRIVATE chess_core)
    target_compile_definitions(nnue_search_integration_test PRIVATE
        CHESS_ENGINE_NNUE_TEST_ACCESS=1)
    add_test(NAME nnue_search_integration COMMAND nnue_search_integration_test)

    add_executable(nnue_inference_equivalence_test
        tests/nnue/nnue_inference_equivalence_test.cpp)
    target_link_libraries(nnue_inference_equivalence_test PRIVATE chess_core)
    target_compile_definitions(nnue_inference_equivalence_test PRIVATE
        NNUE_REAL_NETWORK_PATH="${CMAKE_CURRENT_SOURCE_DIR}/networks/packed-20261008/selected.nnue")
    add_test(NAME nnue_inference_equivalence
        COMMAND nnue_inference_equivalence_test)

    add_executable(binpack_test tests/binpack/binpack_test.cpp)
    target_link_libraries(binpack_test PRIVATE binpack_reader)
    add_test(NAME binpack COMMAND binpack_test)

    add_executable(nnue_output_buckets_test
        tests/nnue/output_buckets_test.cpp)
    target_link_libraries(nnue_output_buckets_test PRIVATE chess_core)
    add_test(NAME nnue_output_buckets COMMAND nnue_output_buckets_test)

    # SIMD kernels against exact references, and integer inference of whole
    # networks (synthetic, plus these real ones when present) against
    # independent recomputation. Also `--bench NETWORK` for timing.
    add_executable(nnue_simd_test tests/nnue/nnue_simd_test.cpp)
    target_link_libraries(nnue_simd_test PRIVATE chess_core)
    target_compile_definitions(nnue_simd_test PRIVATE
        NNUE_SIMD_TEST_F256B8="${CMAKE_CURRENT_SOURCE_DIR}/networks/packed-20261020/F-256-b8.nnue"
        NNUE_SIMD_TEST_E256="${CMAKE_CURRENT_SOURCE_DIR}/networks/packed-20261018/E-256.nnue"
        NNUE_SIMD_TEST_D512="${CMAKE_CURRENT_SOURCE_DIR}/networks/packed-20261015/D-512.nnue")
    add_test(NAME nnue_simd COMMAND nnue_simd_test)
    set_tests_properties(nnue_simd PROPERTIES TIMEOUT 600)

    # Weight format v3: loader, features, accumulator exactness, SIMD ==
    # scalar, forward pass against an independent implementation, search
    # and UCI. Also `--bench NETWORK` for timing any network.
    add_executable(nnue_v3_test tests/nnue/nnue_v3_test.cpp)
    target_link_libraries(nnue_v3_test PRIVATE chess_core)
    add_test(NAME nnue_v3 COMMAND nnue_v3_test)
    set_tests_properties(nnue_v3 PROPERTIES TIMEOUT 1200)
    # Test-only: writes a random valid v3 network (NETWORK SEED L N).
    add_executable(nnue_v3_write_random tests/nnue/nnue_v3_write_random.cpp)
    target_link_libraries(nnue_v3_write_random PRIVATE chess_core)
    add_test(NAME nnue_v3_helpers COMMAND /bin/sh
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/nnue_v3_helpers.sh"
        "$<TARGET_FILE:nnue_v3_write_random>" "$<TARGET_FILE:nnue_v3_eval>")

    set(chess_test_targets
        chess_bitboard_test
        opening_book_test
        chess_fen_test
        chess_perft_test
        chess_attack_table_test
        chess_legality_equivalence_test
        chess_position_invariant_test
        chess_search_allocation_test
        chess_classical_evaluator_test
        chess_search_test
        pruning_regression_test
        search_equivalence_test
        search_explosion_test
        transposition_table_test
        move_ordering_test
        see_test
        search_controller_test
        search_smp_test
        uci_options_test
        search_params_test
        uci_book_test
        nnue_golden_test
        weight_file_test
        uci_nnue_test
        nnue_export_integration_test
        nnue_transition_test
        nnue_search_integration_test
        nnue_inference_equivalence_test
        nnue_output_buckets_test
        nnue_simd_test
        nnue_v3_test
        nnue_v3_write_random
        binpack_test
    )
    foreach(chess_test_target IN LISTS chess_test_targets)
        if(MSVC)
            target_compile_options(${chess_test_target} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${chess_test_target} PRIVATE -UNDEBUG)
        endif()
    endforeach()

    add_test(
        NAME uci_smoke
        COMMAND
            /bin/sh
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/uci_smoke.sh"
            "$<TARGET_FILE:chess_engine>"
    )
    add_test(NAME uci_stop COMMAND /bin/sh
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/uci_stop_test.sh"
        "$<TARGET_FILE:chess_engine>")
    # A default network next to the executable wins over the configured path.
    if(NOT CHESS_DEFAULT_NNUE_FILE STREQUAL "")
        get_filename_component(chess_default_nnue_name
            "${CHESS_DEFAULT_NNUE_FILE}" NAME)
        add_test(NAME uci_bundled_nnue COMMAND /bin/sh
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/uci_bundled_nnue_test.sh"
            "$<TARGET_FILE:chess_engine>" "$<TARGET_FILE:nnue_v3_write_random>"
            "${chess_default_nnue_name}")
        set_tests_properties(uci_bundled_nnue PROPERTIES TIMEOUT 30)
    endif()
    # When the configured default network is present, it is active at startup.
    if(NOT CHESS_DEFAULT_NNUE_FILE STREQUAL "" AND EXISTS "${CHESS_DEFAULT_NNUE_FILE}")
        add_test(NAME uci_default_nnue COMMAND /bin/sh -c
            "printf 'uci\\nisready\\nquit\\n' | \"$1\" | grep -qFx \"info string evaluator nnue file $2\""
            sh "$<TARGET_FILE:chess_engine>" "${CHESS_DEFAULT_NNUE_FILE}")
        set_tests_properties(uci_default_nnue PROPERTIES TIMEOUT 30)
    endif()
    set_tests_properties(uci_stop PROPERTIES TIMEOUT 120)
    set_tests_properties(uci_smoke PROPERTIES TIMEOUT 30)
endif()
