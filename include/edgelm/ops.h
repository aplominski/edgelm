#ifndef EDGELM_OPS_H
#define EDGELM_OPS_H

#include "edgelm/tensor.h"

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

#endif /* EDGELM_OPS_H */
