
cmake_minimum_required(VERSION 3.14)

project(edgelm VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Shared build configuration
add_library(edgelm_config INTERFACE)

target_include_directories(edgelm_config INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(edgelm_config INTERFACE
    -Wall
    -Wextra
    -Wpedantic
)

# Operations
add_library(edgelm_ops OBJECT
    src/ops/batchnorm1d.c
    src/ops/bin.c
    src/ops/conv1d.c
    src/ops/matmul.c
    src/ops/rsqrt.c
    src/ops/scale.c
    src/ops/sum_axis.c
    src/ops/linear.c
)

# Layers
add_library(edgelm_layers OBJECT
    src/layers/linear.c
    src/layers/batchnorm1d.c
    src/layers/conv1d.c
)

# Activations
add_library(edgelm_acts OBJECT
    src/act/relu.c
    src/act/silu.c
)

# Tensor
add_library(edgelm_tensor OBJECT
    src/tensor/flatten.c
    src/tensor/grad.c
    src/tensor/miscs.c
    src/tensor/new_tensor.c
    src/tensor/reshape.c
    src/tensor/transpose.c
)

# Apply shared configuration
foreach(target
    edgelm_ops
    edgelm_layers
    edgelm_acts
    edgelm_tensor
)
    target_link_libraries(${target} PRIVATE edgelm_config)
endforeach()

# Main static library
add_library(edgelm STATIC
    $<TARGET_OBJECTS:edgelm_ops>
    $<TARGET_OBJECTS:edgelm_layers>
    $<TARGET_OBJECTS:edgelm_acts>
    $<TARGET_OBJECTS:edgelm_tensor>
)

target_link_libraries(edgelm PUBLIC
    edgelm_config
    m
)

# Example
add_executable(example_mlp
    examples/example_mlp.c
)

target_link_libraries(example_mlp PRIVATE edgelm)

# Tests
enable_testing()

set(EDGELM_TESTS
    test_tensor
    test_autograd
    test_act
    test_linear
    test_batchnorm
    test_conv1d
)

foreach(test_name IN LISTS EDGELM_TESTS)
    add_executable(${test_name}
        tests/${test_name}.c
    )

    target_link_libraries(${test_name} PRIVATE edgelm)

    add_test(
        NAME ${test_name}
        COMMAND ${test_name}
    )
endforeach()
