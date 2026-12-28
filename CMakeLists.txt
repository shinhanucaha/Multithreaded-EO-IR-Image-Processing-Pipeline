cmake_minimum_required(VERSION 3.16)
project(EOIRPipelineMVP VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTS "Build GoogleTest unit tests" ON)

find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui)

add_compile_options(-Wall -Wextra -Wpedantic)

# Shared core library used by both the main executable and unit tests
add_library(pipeline_core STATIC
    src/BoundedQueue.cpp
    src/FrameProcessor.cpp
    src/WorkerPool.cpp
)

target_include_directories(pipeline_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(pipeline_core
    PUBLIC
        ${OpenCV_LIBS}
        Threads::Threads
)

# Main CLI / viewer / benchmark executable
add_executable(eoir_pipeline src/main.cpp)
target_link_libraries(eoir_pipeline PRIVATE pipeline_core)

# Small GoogleTest suite
if(BUILD_TESTS)
    find_package(GTest REQUIRED)
    enable_testing()
    add_executable(pipeline_tests tests/test_pipeline.cpp)
    target_link_libraries(pipeline_tests
        PRIVATE
            pipeline_core
            GTest::gtest
            GTest::gtest_main
    )
    include(GoogleTest)
    gtest_discover_tests(pipeline_tests)
endif()
