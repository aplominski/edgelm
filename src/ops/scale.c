#include <edgelm/tensor.h>
#include <edgelm/ops.h>
#include <assert.h>

static void scale_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;
    for (size_t i = 0; i < x->size; i++) {
        x->grad[i] += self->grad[i] * self->scale;
    }
}

Tensor *tensor_scale(Tensor *x, float s) {
    assert(x);
    Tensor *out = tensor_empty(x->shape, x->ndim, x->requires_grad);
    assert(out);
    for (size_t i = 0; i < x->size; i++) {
        out->data[i] = x->data[i] * s;
    }
    if (x->requires_grad) {
        out->backward = scale_backward;
        out->scale = s;
        tensor_attach_parent(out, x);
    }
    return out;
}
