#include <edgelm/tensor.h>

#include <string.h>
#include <stdlib.h>

static void compute_strides(Tensor *t) {
    t->strides[t->ndim - 1] = 1;
    for (size_t i = t->ndim - 1; i > 0; i--) {
        t->strides[i - 1] = t->strides[i] * t->shape[i];
    }
}

static void reshape_grad_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;
    for (size_t i = 0; i < x->size; i++) {
        x->grad[i] += self->grad[i];
    }
}


int tensor_flatten(Tensor *tensor, const size_t start_dim, const size_t end_dim) {
    if (!tensor || start_dim > end_dim || end_dim >= tensor->ndim) return -1;
    if (start_dim == end_dim) return 0;

    size_t new_ndim = tensor->ndim - (end_dim - start_dim);
    size_t *new_shape = malloc(new_ndim * sizeof(size_t));
    size_t *new_strides = malloc(new_ndim * sizeof(size_t));
    if (!new_shape || !new_strides) {
        free(new_shape);
        free(new_strides);
        return -1;
    }

    size_t out_i = 0;
    for (size_t d = 0; d < start_dim; d++) new_shape[out_i++] = tensor->shape[d];
    size_t merged = 1;
    for (size_t d = start_dim; d <= end_dim; d++) merged *= tensor->shape[d];
    new_shape[out_i++] = merged;
    for (size_t d = end_dim + 1; d < tensor->ndim; d++) new_shape[out_i++] = tensor->shape[d];

    free(tensor->shape);
    free(tensor->strides);
    tensor->shape = new_shape;
    tensor->strides = new_strides;
    tensor->ndim = new_ndim;
    compute_strides(tensor);
    return 0;
}

Tensor *tensor_flatten_copy(const Tensor *tensor, const size_t start_dim, const size_t end_dim) {
    if (!tensor || start_dim > end_dim || end_dim >= tensor->ndim) return NULL;

    size_t new_ndim = tensor->ndim - (end_dim - start_dim);
    size_t *new_shape = malloc(new_ndim * sizeof(size_t));
    if (!new_shape) return NULL;

    size_t out_i = 0;
    for (size_t d = 0; d < start_dim; d++) new_shape[out_i++] = tensor->shape[d];
    size_t merged = 1;
    for (size_t d = start_dim; d <= end_dim; d++) merged *= tensor->shape[d];
    new_shape[out_i++] = merged;
    for (size_t d = end_dim + 1; d < tensor->ndim; d++) new_shape[out_i++] = tensor->shape[d];

    Tensor *out = tensor_create(new_shape, new_ndim, tensor->data, tensor->requires_grad);
    free(new_shape);
    if (!out) return NULL;
    memcpy(out->grad, tensor->grad, tensor->size * sizeof(float));
    if (tensor->requires_grad) {
        out->backward = reshape_grad_backward;
        tensor_attach_parent(out, (Tensor *)tensor);
    }
    return out;
}
