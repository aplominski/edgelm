#include <edgelm/tensor.h>
#include <string.h>
#include <stdlib.h>
static void compute_strides(Tensor *t) {
    t->strides[t->ndim - 1] = 1;
    for (size_t i = t->ndim - 1; i > 0; i--) {
        t->strides[i - 1] = t->strides[i] * t->shape[i];
    }
}

Tensor *tensor_empty(const size_t *shape, size_t ndim, bool requires_grad) {
    if (!shape || ndim == 0) return NULL;

    Tensor *t = calloc(1, sizeof(*t));
    if (!t) return NULL;

    t->ndim = ndim;
    t->shape = malloc(ndim * sizeof(size_t));
    t->strides = malloc(ndim * sizeof(size_t));
    if (!t->shape || !t->strides) {
        free(t->shape);
        free(t->strides);
        free(t);
        return NULL;
    }

    t->size = 1;
    for (size_t i = 0; i < ndim; i++) {
        if (shape[i] == 0) {
            free(t->shape);
            free(t->strides);
            free(t);
            return NULL;
        }
        t->shape[i] = shape[i];
        t->size *= shape[i];
    }
    compute_strides(t);

    t->data = calloc(t->size, sizeof(float));
    t->grad = calloc(t->size, sizeof(float));
    if (!t->data || !t->grad) {
        free(t->shape);
        free(t->strides);
        free(t->data);
        free(t->grad);
        free(t);
        return NULL;
    }

    t->requires_grad = requires_grad;
    t->is_leaf = true;
    t->refcount = 1;
    return t;
}

Tensor *tensor_create(const size_t *shape, size_t ndim, const float *data, bool requires_grad) {
    Tensor *t = tensor_empty(shape, ndim, requires_grad);
    if (t && data) {
        memcpy(t->data, data, t->size * sizeof(float));
    }
    return t;
}

Tensor *tensor_zeros(const size_t *shape, size_t ndim, bool requires_grad) {
    return tensor_empty(shape, ndim, requires_grad);
}
