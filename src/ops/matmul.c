#include <edgelm/tensor.h>
#include <edgelm/ops.h>
#include <assert.h>

static void matmul_backward(Tensor *self) {
    Tensor *a = self->parents[0];
    Tensor *b = self->parents[1];
    size_t m = a->shape[0];
    size_t k = a->shape[1];
    size_t n = b->shape[1];

    if (a->requires_grad) {
        for (size_t i = 0; i < m; i++) {
            for (size_t kk = 0; kk < k; kk++) {
                float sum = 0.0f;
                for (size_t j = 0; j < n; j++) {
                    sum += self->grad[i * n + j] * b->data[kk * n + j];
                }
                a->grad[i * k + kk] += sum;
            }
        }
    }
    if (b->requires_grad) {
        for (size_t kk = 0; kk < k; kk++) {
            for (size_t j = 0; j < n; j++) {
                float sum = 0.0f;
                for (size_t i = 0; i < m; i++) {
                    sum += a->data[i * k + kk] * self->grad[i * n + j];
                }
                b->grad[kk * n + j] += sum;
            }
        }
    }
}

Tensor *tensor_matmul(Tensor *a, Tensor *b) {
    assert(a && b);
    assert(a->ndim == 2 && b->ndim == 2);
    size_t m = a->shape[0];
    size_t k = a->shape[1];
    size_t n = b->shape[1];
    assert(b->shape[0] == k);

    size_t out_shape[2] = {m, n};
    bool requires_grad = a->requires_grad || b->requires_grad;
    Tensor *out = tensor_empty(out_shape, 2, requires_grad);
    assert(out);

    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (size_t kk = 0; kk < k; kk++) {
                sum += a->data[i * k + kk] * b->data[kk * n + j];
            }
            out->data[i * n + j] = sum;
        }
    }

    if (requires_grad) {
        out->backward = matmul_backward;
        tensor_attach_parent(out, a);
        tensor_attach_parent(out, b);
    }
    return out;
}

