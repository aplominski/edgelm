#include <edgelm/tensor.h>
#include <string.h>
#include <stdlib.h>

static void compute_strides(Tensor *t) {
    t->strides[t->ndim - 1] = 1;
    for (size_t i = t->ndim - 1; i > 0; i--) {
        t->strides[i - 1] = t->strides[i] * t->shape[i];
    }
}

/* Copy src into dst with axes dim0 and dim1 swapped. The source has `shape`;
 * dst has the same shape with dim0/dim1 exchanged. */
static int transpose_buffer(const float *src, float *dst, const size_t *shape,
                            size_t ndim, size_t dim0, size_t dim1, bool accumulate) {
    size_t total = 1;
    for (size_t i = 0; i < ndim; i++) total *= shape[i];

    size_t *dst_strides = malloc(ndim * sizeof(size_t));
    if (!dst_strides) return -1;
    dst_strides[ndim - 1] = 1;
    for (size_t t = ndim - 1; t > 0; t--) {
        size_t s = (t == dim0) ? dim1 : (t == dim1) ? dim0 : t;
        dst_strides[t - 1] = dst_strides[t] * shape[s];
    }

    for (size_t i = 0; i < total; i++) {
        size_t rem = i;
        size_t dst_idx = 0;
        for (size_t d = ndim; d-- > 0;) {
            size_t c = rem % shape[d];
            rem /= shape[d];
            size_t t = (d == dim0) ? dim1 : (d == dim1) ? dim0 : d;
            dst_idx += c * dst_strides[t];
        }
        if (accumulate) dst[dst_idx] += src[i];
        else dst[dst_idx] = src[i];
    }
    free(dst_strides);
    return 0;
}

int tensor_transpose(Tensor *tensor, const size_t dim0, const size_t dim1) {
    if (!tensor || dim0 >= tensor->ndim || dim1 >= tensor->ndim) return -1;
    if (dim0 == dim1) return 0;

    float *tmp_data = malloc(tensor->size * sizeof(float));
    float *tmp_grad = malloc(tensor->size * sizeof(float));
    if (!tmp_data || !tmp_grad) {
        free(tmp_data);
        free(tmp_grad);
        return -1;
    }
    int rc = transpose_buffer(tensor->data, tmp_data, tensor->shape, tensor->ndim,
                              dim0, dim1, false);
    if (rc == 0) {
        rc = transpose_buffer(tensor->grad, tmp_grad, tensor->shape, tensor->ndim,
                              dim0, dim1, false);
    }
    if (rc != 0) {
        free(tmp_data);
        free(tmp_grad);
        return -1;
    }
    memcpy(tensor->data, tmp_data, tensor->size * sizeof(float));
    memcpy(tensor->grad, tmp_grad, tensor->size * sizeof(float));
    free(tmp_data);
    free(tmp_grad);

    size_t tmp = tensor->shape[dim0];
    tensor->shape[dim0] = tensor->shape[dim1];
    tensor->shape[dim1] = tmp;
    compute_strides(tensor);
    return 0;
}

static void transpose_grad_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;
    transpose_buffer(self->grad, x->grad, self->shape, self->ndim,
                     self->transpose_dim0, self->transpose_dim1, true);
}

Tensor *tensor_transpose_copy(const Tensor *tensor, const size_t dim0, const size_t dim1) {
    if (!tensor || dim0 >= tensor->ndim || dim1 >= tensor->ndim) return NULL;

    size_t *new_shape = malloc(tensor->ndim * sizeof(size_t));
    if (!new_shape) return NULL;
    memcpy(new_shape, tensor->shape, tensor->ndim * sizeof(size_t));
    size_t tmp = new_shape[dim0];
    new_shape[dim0] = new_shape[dim1];
    new_shape[dim1] = tmp;

    Tensor *out = tensor_empty(new_shape, tensor->ndim, tensor->requires_grad);
    free(new_shape);
    if (!out) return NULL;

    if (dim0 != dim1) {
        if (transpose_buffer(tensor->data, out->data, tensor->shape, tensor->ndim,
                             dim0, dim1, false) != 0 ||
            transpose_buffer(tensor->grad, out->grad, tensor->shape, tensor->ndim,
                             dim0, dim1, false) != 0) {
            tensor_free(out);
            return NULL;
        }
    } else {
        memcpy(out->data, tensor->data, tensor->size * sizeof(float));
        memcpy(out->grad, tensor->grad, tensor->size * sizeof(float));
    }

    if (tensor->requires_grad) {
        out->backward = transpose_grad_backward;
        out->transpose_dim0 = dim0;
        out->transpose_dim1 = dim1;
        tensor_attach_parent(out, (Tensor *)tensor);
    }
    return out;
}
