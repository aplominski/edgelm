#include <edgelm/tensor.h>
#include <edgelm/ops.h>
#include <assert.h>
#include <math.h>
static void rsqrt_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;
    for (size_t i = 0; i < x->size; i++) {
        float y = self->data[i];
        x->grad[i] += self->grad[i] * (-0.5f * y * y * y);
    }
}

Tensor *tensor_rsqrt(Tensor *x) {
    assert(x);
    Tensor *out = tensor_empty(x->shape, x->ndim, x->requires_grad);
    assert(out);
    for (size_t i = 0; i < x->size; i++) {
        out->data[i] = 1.0f / sqrtf(x->data[i]);
    }
    if (x->requires_grad) {
        out->backward = rsqrt_backward;
        tensor_attach_parent(out, x);
    }
    return out;
}
