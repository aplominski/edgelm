#ifndef EDGELM_TENSOR_H
#define EDGELM_TENSOR_H

#include <stdbool.h>
#include <stddef.h>

typedef struct Tensor Tensor;
typedef void (*tensor_backward_fn)(Tensor *self);

/* Autograd graph node. All tensors are contiguous row-major float arrays. */
struct Tensor {
    float *data;
    float *grad;
    size_t *shape;
    size_t *strides; /* element strides */
    size_t ndim;
    size_t size;
    bool requires_grad;
    bool is_leaf;
    size_t refcount;
    bool visited;
    tensor_backward_fn backward;
    Tensor *parents[4];
    size_t n_parents;
    size_t axis;   /* axis saved by reduction ops for backward */
    bool keepdim;  /* keepdim flag saved by reduction ops */
    float scale;   /* scalar saved by tensor_scale for backward */
    size_t conv_stride;   /* conv params saved by tensor_conv1d for backward */
    size_t conv_padding;
    size_t conv_dilation;
};

/* Create a tensor copying `data` (zeros when data is NULL). */
Tensor *tensor_create(const size_t *shape, size_t ndim, const float *data, bool requires_grad);

/* Allocate an uninitialized-by-contract (zeroed) tensor for op outputs. */
Tensor *tensor_empty(const size_t *shape, size_t ndim, bool requires_grad);

Tensor *tensor_zeros(const size_t *shape, size_t ndim, bool requires_grad);

/* Reference counting: ops retain their parents, free releases recursively. */
Tensor *tensor_retain(Tensor *t);
void tensor_free(Tensor *t);

void tensor_zero_grad(Tensor *t);

/* Attach an input node to an op output and retain it. */
void tensor_attach_parent(Tensor *child, Tensor *parent);

/* Reverse-mode autograd seeded with ones at `out`. */
void tensor_backward(Tensor *out);

#endif /* EDGELM_TENSOR_H */
