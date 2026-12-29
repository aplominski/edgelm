#include <edgelm/tensor.h>
#include <edgelm/ops.h>
#include <assert.h>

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

static void coords_increment(size_t *coords, const size_t *shape, size_t ndim) {
    for (size_t i = ndim; i-- > 0;) {
        if (++coords[i] < shape[i]) break;
        coords[i] = 0;
    }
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

