cmake_minimum_required(VERSION 3.20)

project(chess_engine VERSION 0.1.0 LANGUAGES CXX)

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

include(CTest)

if(BUILD_TESTING)
    add_test(
        NAME uci_smoke
        COMMAND
            /bin/sh
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/uci_smoke.sh"
            "$<TARGET_FILE:chess_engine>"
    )
endif()
