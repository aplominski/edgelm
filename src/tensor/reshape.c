#include <edgelm/tensor.h>

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
/* Validate a shape and return the product of its dimensions. */
static bool shape_total(const size_t *shape, size_t ndim, size_t *out_size) {
    if (!shape || ndim == 0) return false;
    size_t size = 1;
    for (size_t i = 0; i < ndim; i++) {
        if (shape[i] == 0) return false;
        if (shape[i] > SIZE_MAX / size) return false;
        size *= shape[i];
    }
    *out_size = size;
    return true;
}

static void compute_strides(Tensor *t) {
    t->strides[t->ndim - 1] = 1;
    for (size_t i = t->ndim - 1; i > 0; i--) {
        t->strides[i - 1] = t->strides[i] * t->shape[i];
    }
}

/* Flat memory order is kept, so backward just adds gradients elementwise. */
static void reshape_grad_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;
    for (size_t i = 0; i < x->size; i++) {
        x->grad[i] += self->grad[i];
    }
}

int tensor_reshape(Tensor *tensor, const size_t *shape, const size_t ndim) {
    if (!tensor) return -1;
    size_t size = 0;
    if (!shape_total(shape, ndim, &size) || size != tensor->size) return -1;

    size_t *new_shape = malloc(ndim * sizeof(size_t));
    size_t *new_strides = malloc(ndim * sizeof(size_t));
    if (!new_shape || !new_strides) {
        free(new_shape);
        free(new_strides);
        return -1;
    }
    memcpy(new_shape, shape, ndim * sizeof(size_t));

    free(tensor->shape);
    free(tensor->strides);
    tensor->shape = new_shape;
    tensor->strides = new_strides;
    tensor->ndim = ndim;
    compute_strides(tensor);
    return 0;
}

Tensor *tensor_reshape_copy(const Tensor *tensor, const size_t *shape, const size_t ndim) {
    if (!tensor) return NULL;
    size_t size = 0;
    if (!shape_total(shape, ndim, &size) || size != tensor->size) return NULL;

    Tensor *out = tensor_create(shape, ndim, tensor->data, tensor->requires_grad);
    if (!out) return NULL;
    memcpy(out->grad, tensor->grad, tensor->size * sizeof(float));
    if (tensor->requires_grad) {
        out->backward = reshape_grad_backward;
        tensor_attach_parent(out, (Tensor *)tensor);
    }
    return out;
}
