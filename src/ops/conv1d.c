#include <edgelm/tensor.h>
#include <edgelm/ops.h>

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
