#include "edgelm/ops.h"

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>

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

Tensor *tensor_linear(Tensor *x, Tensor *weight, Tensor *bias ) {
    Tensor *mm = tensor_matmul(x, weight);
    Tensor *out = tensor_add(mm, bias);
    tensor_free(mm);

    return out;
}

Tensor *tensor_batchnorm1d(Tensor *x, Tensor *gamma, Tensor *beta, size_t num_features, float eps) {
    float inv_n = 1.0f / (float)x->shape[0];

    Tensor *sum = tensor_sum_axis(x, 0, true);
    Tensor *mean = tensor_scale(sum, inv_n);
    tensor_free(sum);

    Tensor *centered = tensor_sub(x, mean);
    tensor_free(mean);

    Tensor *sq = tensor_mul(centered, centered);
    Tensor *sq_sum = tensor_sum_axis(sq, 0, true);
    tensor_free(sq);
    Tensor *var = tensor_scale(sq_sum, inv_n);
    tensor_free(sq_sum);

    size_t one = 1;
    Tensor *eps_t = tensor_create(&one, 1, &eps, false);
    Tensor *var_eps = tensor_add(var, eps_t);
    tensor_free(var);
    tensor_free(eps_t);

    Tensor *rstd = tensor_rsqrt(var_eps);
    tensor_free(var_eps);

    Tensor *xhat = tensor_mul(centered, rstd);
    tensor_free(centered);
    tensor_free(rstd);

    Tensor *scaled = tensor_mul(xhat, gamma);
    tensor_free(xhat);

    Tensor *out = tensor_add(scaled, beta);
    tensor_free(scaled);
    return out;

}

static size_t conv1d_out_len(size_t in_len, size_t kernel,
                             size_t stride, size_t padding, size_t dilation) {
    size_t eff_k = dilation * (kernel - 1) + 1;
    size_t padded = in_len + 2 * padding;
    if (padded < eff_k || stride == 0) return 0;
    return (padded - eff_k) / stride + 1;
}

static void tensor_conv1d_backward(Tensor *self) {
    Tensor *x = (self->n_parents > 0) ? self->parents[0] : NULL;
    Tensor *w = (self->n_parents > 1) ? self->parents[1] : NULL;
    Tensor *b = (self->n_parents > 2) ? self->parents[2] : NULL;
    if (!self->grad || !x || !w) return;

    const size_t batch   = self->shape[0];
    const size_t out_ch  = self->shape[1];
    const size_t out_len = self->shape[2];

    const size_t in_ch        = x->shape[1];
    const size_t in_len       = x->shape[2];
    const size_t in_per_group = w->shape[1];
    const size_t kernel       = w->shape[2];
    const size_t groups       = in_ch / in_per_group;
    const size_t out_per_group = out_ch / groups;

    const size_t stride   = self->conv_stride;
    const size_t padding  = self->conv_padding;
    const size_t dilation = self->conv_dilation;

    const size_t x_sb = in_ch * in_len;
    const size_t w_so = in_per_group * kernel;
    const size_t y_sb = out_ch * out_len;

    if (b && b->requires_grad && b->grad) {
        for (size_t oc = 0; oc < out_ch; oc++) {
            float acc = 0.0f;
            for (size_t n = 0; n < batch; n++) {
                const float *gy_nc = self->grad + n * y_sb + oc * out_len;
                for (size_t o = 0; o < out_len; o++) acc += gy_nc[o];
            }
            b->grad[oc] += acc;
        }
    }

    const bool need_dw = w->requires_grad && w->grad;
    const bool need_dx = x->requires_grad && x->grad;
    if (!need_dw && !need_dx) return;

    for (size_t n = 0; n < batch; n++) {
        const float *x_n  = x->data + n * x_sb;
        float *gx_n       = need_dx ? (x->grad + n * x_sb) : NULL;
        const float *gy_n = self->grad + n * y_sb;

        for (size_t g = 0; g < groups; g++) {
            const size_t ic0 = g * in_per_group;
            const size_t oc0 = g * out_per_group;

            for (size_t ocl = 0; ocl < out_per_group; ocl++) {
                const size_t oc = oc0 + ocl;
                const float *w_oc  = w->data + oc * w_so;
                float *gw_oc       = need_dw ? (w->grad + oc * w_so) : NULL;
                const float *gy_no = gy_n + oc * out_len;

                for (size_t o = 0; o < out_len; o++) {
                    const float g_val = gy_no[o];
                    const ptrdiff_t base = (ptrdiff_t)(o * stride) - (ptrdiff_t)padding;

                    for (size_t icl = 0; icl < in_per_group; icl++) {
                        const size_t ic = ic0 + icl;
                        const float *x_nc  = x_n + ic * in_len;
                        float *gx_nc       = need_dx ? (gx_n + ic * in_len) : NULL;
                        const float *w_ock = w_oc + icl * kernel;
                        float *gw_ock      = need_dw ? (gw_oc + icl * kernel) : NULL;

                        for (size_t k = 0; k < kernel; k++) {
                            const ptrdiff_t in_pos = base + (ptrdiff_t)(k * dilation);
                            if (in_pos >= 0 && (size_t)in_pos < in_len) {
                                if (need_dw) gw_ock[k] += x_nc[(size_t)in_pos] * g_val;
                                if (need_dx) gx_nc[(size_t)in_pos] += w_ock[k] * g_val;
                            }
                        }
                    }
                }
            }
        }
    }
}

Tensor *tensor_conv1d(Tensor *x, Tensor *weight, Tensor *bias,
                      size_t stride, size_t padding, size_t dilation, size_t groups) {
    if (!x || !weight || x->ndim != 3 || weight->ndim != 3) return NULL;

    const size_t batch        = x->shape[0];
    const size_t in_ch        = x->shape[1];
    const size_t in_len       = x->shape[2];
    const size_t out_ch       = weight->shape[0];
    const size_t in_per_group = weight->shape[1];
    const size_t kernel       = weight->shape[2];

    if (groups == 0 || in_ch % groups != 0 || out_ch % groups != 0) return NULL;
    if (in_per_group != in_ch / groups) return NULL;
    if (bias && (bias->ndim != 1 || bias->shape[0] != out_ch)) return NULL;

    const size_t out_len = conv1d_out_len(in_len, kernel, stride, padding, dilation);
    if (out_len == 0) return NULL;

    const size_t out_per_group = out_ch / groups;
    const size_t out_shape[3] = {batch, out_ch, out_len};
    const bool req_grad = x->requires_grad || weight->requires_grad ||
    (bias && bias->requires_grad);

    Tensor *out = tensor_empty(out_shape, 3, req_grad);
    if (!out) return NULL;

    const size_t x_sb = in_ch * in_len;
    const size_t w_so = in_per_group * kernel;
    const size_t y_sb = out_ch * out_len;

    for (size_t n = 0; n < batch; n++) {
        const float *x_n = x->data + n * x_sb;
        float *y_n       = out->data + n * y_sb;

        for (size_t g = 0; g < groups; g++) {
            const size_t ic0 = g * in_per_group;
            const size_t oc0 = g * out_per_group;

            for (size_t ocl = 0; ocl < out_per_group; ocl++) {
                const size_t oc = oc0 + ocl;
                const float *w_oc = weight->data + oc * w_so;
                float *y_no       = y_n + oc * out_len;
                const float b_val = bias ? bias->data[oc] : 0.0f;

                for (size_t o = 0; o < out_len; o++) {
                    float acc = b_val;
                    const ptrdiff_t base = (ptrdiff_t)(o * stride) - (ptrdiff_t)padding;

                    for (size_t icl = 0; icl < in_per_group; icl++) {
                        const float *x_nc  = x_n + (ic0 + icl) * in_len;
                        const float *w_ock = w_oc + icl * kernel;

                        for (size_t k = 0; k < kernel; k++) {
                            const ptrdiff_t in_pos = base + (ptrdiff_t)(k * dilation);
                            if (in_pos >= 0 && (size_t)in_pos < in_len) {
                                acc += x_nc[(size_t)in_pos] * w_ock[k];
                            }
                        }
                    }
                    y_no[o] = acc;
                }
            }
        }
    }

    if (req_grad) {
        tensor_attach_parent(out, x);
        tensor_attach_parent(out, weight);
        if (bias) tensor_attach_parent(out, bias);
        out->backward = tensor_conv1d_backward;
        out->conv_stride = stride;
        out->conv_padding = padding;
        out->conv_dilation = dilation;
    }
    return out;
}
