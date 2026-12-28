cmake_minimum_required(VERSION 3.14)
project(edgelm C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(edgelm STATIC
    src/tensor.c
    src/ops.c
    src/act/relu.c
    src/act/silu.c
    src/layers/linear.c
    src/layers/batchnorm1d.c
    src/layers/conv1d.c
)
target_include_directories(edgelm PUBLIC include)
target_compile_options(edgelm PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(edgelm PUBLIC m)

add_executable(example_mlp examples/example_mlp.c)
target_link_libraries(example_mlp PRIVATE edgelm)

enable_testing()

set(EDGELM_TESTS
    test_tensor
    test_autograd
    test_act
    test_linear
    test_batchnorm
    test_conv1d
)

foreach(test_name ${EDGELM_TESTS})
    add_executable(${test_name} tests/${test_name}.c)
    target_link_libraries(${test_name} PRIVATE edgelm)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
