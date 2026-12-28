#include "edgelm/ops.h"

#include <assert.h>

static void relu_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;
    for (size_t i = 0; i < x->size; i++) {
        if (x->data[i] > 0.0f) {
            x->grad[i] += self->grad[i];
        }
    }
}

Tensor *tensor_relu(Tensor *x) {
    assert(x);
    Tensor *out = tensor_empty(x->shape, x->ndim, x->requires_grad);
    assert(out);
    for (size_t i = 0; i < x->size; i++) {
        out->data[i] = x->data[i] > 0.0f ? x->data[i] : 0.0f;
    }
    if (x->requires_grad) {
        out->backward = relu_backward;
        tensor_attach_parent(out, x);
    }
    return out;
}
