#include <edgelm/ops.h>
#include <edgelm/tensor.h>
#include <assert.h>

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



