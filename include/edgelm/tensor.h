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
    size_t transpose_dim0; /* axes saved by tensor_transpose_copy for backward */
    size_t transpose_dim1;
};

/* Create a tensor copying `data` (zeros when data is NULL). */
Tensor *tensor_create(const size_t *shape, size_t ndim, const float *data, bool requires_grad);

/* Allocate an uninitialized-by-contract (zeroed) tensor for op outputs. */
Tensor *tensor_empty(const size_t *shape, size_t ndim, bool requires_grad);

Tensor *tensor_zeros(const size_t *shape, size_t ndim, bool requires_grad);


int tensor_reshape(Tensor *tensor, const size_t *shape, const size_t ndim);
Tensor *tensor_reshape_copy(const Tensor *tensor, const size_t *shape, const size_t ndim);

int tensor_transpose(Tensor *tensor, const size_t dim0, const size_t dim1);
Tensor *tensor_transpose_copy(const Tensor *tensor, const size_t dim0, const size_t dim1);

int tensor_flatten(Tensor *tensor, const size_t start_dim, const size_t end_dim);
Tensor *tensor_flatten_copy(const Tensor *tensor, const size_t start_dim, const size_t end_dim);

/* Reference counting: ops retain their parents, free releases recursively. */
Tensor *tensor_retain(Tensor *t);
void tensor_free(Tensor *t);

void tensor_zero_grad(Tensor *t);

/* Attach an input node to an op output and retain it. */
void tensor_attach_parent(Tensor *child, Tensor *parent);

/* Reverse-mode autograd seeded with ones at `out`. */
void tensor_backward(Tensor *out);

#endif /* EDGELM_TENSOR_H */
