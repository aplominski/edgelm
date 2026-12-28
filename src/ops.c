#include "edgelm/ops.h"

#include <assert.h>
#include <math.h>

#define EDGELM_MAX_DIMS 8

static bool compute_broadcast_shape(const Tensor *a, const Tensor *b,
                                    size_t *out_shape, size_t *out_ndim) {
    size_t nd = a->ndim > b->ndim ? a->ndim : b->ndim;
    if (nd > EDGELM_MAX_DIMS) return false;
    *out_ndim = nd;

    for (size_t i = 0; i < nd; i++) {
        size_t da = 1;
        size_t db = 1;
        if (i >= nd - a->ndim) da = a->shape[i - (nd - a->ndim)];
        if (i >= nd - b->ndim) db = b->shape[i - (nd - b->ndim)];

        if (da == db) {
            out_shape[i] = da;
        } else if (da == 1) {
            out_shape[i] = db;
        } else if (db == 1) {
            out_shape[i] = da;
        } else {
            return false;
        }
    }
    return true;
}

/* Offset into `t` for a coordinate in the broadcast output shape. */
static size_t broadcast_offset(const Tensor *t, const size_t *out_coords, size_t out_ndim) {
    size_t shift = out_ndim - t->ndim;
    size_t offset = 0;
    for (size_t i = 0; i < t->ndim; i++) {
        if (t->shape[i] != 1) {
            offset += out_coords[shift + i] * t->strides[i];
        }
    }
    return offset;
}

static void coords_increment(size_t *coords, const size_t *shape, size_t ndim) {
    for (size_t i = ndim; i-- > 0;) {
        if (++coords[i] < shape[i]) break;
        coords[i] = 0;
    }
}

typedef enum {
    BIN_ADD,
    BIN_SUB,
    BIN_MUL
} BinOp;

static void accumulate_bcast_add(Tensor *parent, const Tensor *out, float sign) {
    if (!parent->requires_grad) return;
    size_t coords[EDGELM_MAX_DIMS] = {0};
    for (size_t i = 0; i < out->size; i++) {
        size_t po = broadcast_offset(parent, coords, out->ndim);
        parent->grad[po] += sign * out->grad[i];
        coords_increment(coords, out->shape, out->ndim);
    }
}

static void accumulate_bcast_mul(Tensor *parent, const Tensor *out, const Tensor *other) {
    if (!parent->requires_grad) return;
    size_t coords[EDGELM_MAX_DIMS] = {0};
    for (size_t i = 0; i < out->size; i++) {
        size_t oo = broadcast_offset(other, coords, out->ndim);
        size_t po = broadcast_offset(parent, coords, out->ndim);
        parent->grad[po] += out->grad[i] * other->data[oo];
        coords_increment(coords, out->shape, out->ndim);
    }
}

static void add_backward(Tensor *self) {
    accumulate_bcast_add(self->parents[0], self, 1.0f);
    accumulate_bcast_add(self->parents[1], self, 1.0f);
}

static void sub_backward(Tensor *self) {
    accumulate_bcast_add(self->parents[0], self, 1.0f);
    accumulate_bcast_add(self->parents[1], self, -1.0f);
}

static void mul_backward(Tensor *self) {
    accumulate_bcast_mul(self->parents[0], self, self->parents[1]);
    accumulate_bcast_mul(self->parents[1], self, self->parents[0]);
}

static Tensor *binary_op(Tensor *a, Tensor *b, BinOp op) {
    assert(a && b);
    size_t out_shape[EDGELM_MAX_DIMS];
    size_t out_ndim = 0;
    bool ok = compute_broadcast_shape(a, b, out_shape, &out_ndim);
    assert(ok);
    (void)ok;

    bool requires_grad = a->requires_grad || b->requires_grad;
    Tensor *out = tensor_empty(out_shape, out_ndim, requires_grad);
    assert(out);

    size_t coords[EDGELM_MAX_DIMS] = {0};
    for (size_t i = 0; i < out->size; i++) {
        size_t oa = broadcast_offset(a, coords, out_ndim);
        size_t ob = broadcast_offset(b, coords, out_ndim);
        float va = a->data[oa];
        float vb = b->data[ob];
        switch (op) {
            case BIN_ADD: out->data[i] = va + vb; break;
            case BIN_SUB: out->data[i] = va - vb; break;
            case BIN_MUL: out->data[i] = va * vb; break;
        }
        coords_increment(coords, out_shape, out_ndim);
    }

    if (requires_grad) {
        out->backward = op == BIN_ADD ? add_backward
                       : op == BIN_SUB ? sub_backward
                                       : mul_backward;
        tensor_attach_parent(out, a);
        tensor_attach_parent(out, b);
    }
    return out;
}

Tensor *tensor_add(Tensor *a, Tensor *b) {
    return binary_op(a, b, BIN_ADD);
}

Tensor *tensor_sub(Tensor *a, Tensor *b) {
    return binary_op(a, b, BIN_SUB);
}

Tensor *tensor_mul(Tensor *a, Tensor *b) {
    return binary_op(a, b, BIN_MUL);
}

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

/* Flat index in the reduced output for an element of `x` with coords. */
static size_t reduce_index(const Tensor *x, const Tensor *out, size_t axis,
                           bool keepdim, const size_t *coords) {
    size_t idx = 0;
    if (keepdim) {
        for (size_t d = 0; d < x->ndim; d++) {
            size_t c = (d == axis) ? 0 : coords[d];
            idx = idx * out->shape[d] + c;
        }
    } else {
        for (size_t d = 0; d < x->ndim; d++) {
            if (d == axis) continue;
            size_t od = d < axis ? d : d - 1;
            idx = idx * out->shape[od] + coords[d];
        }
    }
    return idx;
}

static void sum_axis_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;

    size_t coords[EDGELM_MAX_DIMS] = {0};
    for (size_t i = 0; i < x->size; i++) {
        size_t idx = reduce_index(x, self, self->axis, self->keepdim, coords);
        x->grad[i] += self->grad[idx];
        coords_increment(coords, x->shape, x->ndim);
    }
}

Tensor *tensor_sum_axis(Tensor *x, size_t axis, bool keepdim) {
    assert(x && axis < x->ndim);
    size_t out_shape[EDGELM_MAX_DIMS];
    size_t out_ndim;

    if (keepdim) {
        out_ndim = x->ndim;
        for (size_t d = 0; d < x->ndim; d++) {
            out_shape[d] = (d == axis) ? 1 : x->shape[d];
        }
    } else if (x->ndim == 1) {
        out_ndim = 1;
        out_shape[0] = 1;
    } else {
        out_ndim = x->ndim - 1;
        for (size_t d = 0; d < x->ndim; d++) {
            if (d == axis) continue;
            out_shape[d < axis ? d : d - 1] = x->shape[d];
        }
    }

    Tensor *out = tensor_empty(out_shape, out_ndim, x->requires_grad);
    assert(out);

    size_t coords[EDGELM_MAX_DIMS] = {0};
    for (size_t i = 0; i < x->size; i++) {
        size_t idx = reduce_index(x, out, axis, keepdim, coords);
        out->data[idx] += x->data[i];
        coords_increment(coords, x->shape, x->ndim);
    }

    if (x->requires_grad) {
        out->backward = sum_axis_backward;
        out->axis = axis;
        out->keepdim = keepdim;
        tensor_attach_parent(out, x);
    }
    return out;
}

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
