#ifndef EDGELM_OPS_H
#define EDGELM_OPS_H

#include "edgelm/tensor.h"

#define EDGELM_MAX_DIMS 8

/* Elementwise ops with NumPy-style broadcasting. */
Tensor *tensor_add(Tensor *a, Tensor *b);
Tensor *tensor_sub(Tensor *a, Tensor *b);
Tensor *tensor_mul(Tensor *a, Tensor *b);

/* 2D matrix multiply: [M,K] @ [K,N] -> [M,N]. */
Tensor *tensor_matmul(Tensor *a, Tensor *b);

/* Reduce along `axis`; `keepdim` keeps a size-1 dimension (ndim stays >= 1). */
Tensor *tensor_sum_axis(Tensor *x, size_t axis, bool keepdim);

Tensor *tensor_scale(Tensor *x, float s);

/* Unary ops. */
Tensor *tensor_relu(Tensor *x);
Tensor *tensor_sigmoid(Tensor *x);
Tensor *tensor_silu(Tensor *x);
Tensor *tensor_rsqrt(Tensor *x);

// Low-level ops for layers. Higher level APIs from **layers.h** uses this
Tensor *tensor_linear(Tensor *x, Tensor *weight, Tensor *bias);
Tensor *tensor_batchnorm1d(Tensor *x, Tensor *gamma, Tensor *beta,
                           size_t num_features, float eps);
Tensor *tensor_conv1d(Tensor *x, Tensor *weight, Tensor *bias,
                      size_t stride, size_t padding, size_t dilation, size_t groups);

#endif /* EDGELM_OPS_H */
