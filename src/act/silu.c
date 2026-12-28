#include "edgelm/ops.h"

#include <assert.h>
#include <math.h>

static void sigmoid_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;
    for (size_t i = 0; i < x->size; i++) {
        float s = self->data[i];
        x->grad[i] += self->grad[i] * s * (1.0f - s);
    }
}

Tensor *tensor_sigmoid(Tensor *x) {
    assert(x);
    Tensor *out = tensor_empty(x->shape, x->ndim, x->requires_grad);
    assert(out);
    for (size_t i = 0; i < x->size; i++) {
        out->data[i] = 1.0f / (1.0f + expf(-x->data[i]));
    }
    if (x->requires_grad) {
        out->backward = sigmoid_backward;
        tensor_attach_parent(out, x);
    }
    return out;
}

/* SiLU(x) = x * sigmoid(x), composed from existing autograd ops. */
Tensor *tensor_silu(Tensor *x) {
    assert(x);
    Tensor *s = tensor_sigmoid(x);
    Tensor *out = tensor_mul(x, s);
    tensor_free(s);
    return out;
}
