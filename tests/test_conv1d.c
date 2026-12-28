#include "check.h"
#include "edgelm/edgelm.h"

#include <string.h>

/* Reference implementation: naive conv1d with configurable stride/padding/dilation. */
static void conv1d_ref(const float *x, size_t batch, size_t in_ch, size_t in_len,
                       const float *w, size_t out_ch, size_t in_per_group, size_t kernel,
                       const float *b, size_t stride, size_t padding, size_t dilation,
                       size_t groups, float *y, size_t out_len) {
    size_t out_per_group = out_ch / groups;
    for (size_t n = 0; n < batch; n++) {
        for (size_t g = 0; g < groups; g++) {
            for (size_t ocl = 0; ocl < out_per_group; ocl++) {
                size_t oc = g * out_per_group + ocl;
                for (size_t o = 0; o < out_len; o++) {
                    float acc = b ? b[oc] : 0.0f;
                    for (size_t icl = 0; icl < in_per_group; icl++) {
                        size_t ic = g * in_per_group + icl;
                        for (size_t k = 0; k < kernel; k++) {
                            long pos = (long)(o * stride - padding + k * dilation);
                            if (pos >= 0 && (size_t)pos < in_len) {
                                acc += x[n * in_ch * in_len + ic * in_len + pos] *
                                       w[oc * in_per_group * kernel + icl * kernel + k];
                            }
                        }
                    }
                    y[n * out_ch * out_len + oc * out_len + o] = acc;
                }
            }
        }
    }
}

static float run_forward(const float *xv, const float *wv, const float *bv,
                         size_t batch, size_t in_ch, size_t in_len,
                         size_t out_ch, size_t in_per_group, size_t kernel,
                         size_t stride, size_t padding, size_t dilation, size_t groups,
                         float *ybuf, size_t out_len) {
    size_t xs[3] = {batch, in_ch, in_len};
    size_t ws[3] = {out_ch, in_per_group, kernel};
    size_t bs[1] = {out_ch};

    Tensor *x = tensor_create(xs, 3, xv, true);
    Tensor *w = tensor_create(ws, 3, wv, true);
    Tensor *b = tensor_create(bs, 1, bv, true);
    Tensor *y = tensor_conv1d(x, w, b, stride, padding, dilation, groups);
    CHECK(y != NULL);

    float loss = 0.0f;
    for (size_t i = 0; i < batch * out_ch * out_len; i++) {
        ybuf[i] = y->data[i];
        loss += y->data[i] * y->data[i]; /* sum of squares; grad = 2y */
    }
    /* seed grad = 2y by scaling: use loss = 0.5*sum(y^2) via manual grad seed */
    for (size_t i = 0; i < y->size; i++) y->grad[i] = y->data[i];
    /* backward via internal API is not public; instead run a real backward through
     * a sum-reduction so autograd seeds with ones, then multiply by 2 manually. */
    tensor_free(y);

    /* Rebuild for a clean backward: y -> sum, backward gives d(loss)/dy = 1,
     * we then use the fact that conv backward is linear in grad. */
    Tensor *x2 = tensor_create(xs, 3, xv, true);
    Tensor *w2 = tensor_create(ws, 3, wv, true);
    Tensor *b2 = tensor_create(bs, 1, bv, true);
    Tensor *y2 = tensor_conv1d(x2, w2, b2, stride, padding, dilation, groups);
    Tensor *s = tensor_sum_axis(y2, 2, false);
    tensor_backward(s);

    /* x grads now = sum over (oc,o) of d(conv)/dx with unit grad; multiply by 2 later. */
    for (size_t i = 0; i < x2->size; i++) x2->grad[i] *= 2.0f;
    for (size_t i = 0; i < w2->size; i++) w2->grad[i] *= 2.0f;
    for (size_t i = 0; i < b2->size; i++) b2->grad[i] *= 2.0f;

    tensor_free(s);
    tensor_free(y2);
    tensor_free(x2);
    tensor_free(w2);
    tensor_free(b2);
    tensor_free(x);
    tensor_free(w);
    tensor_free(b);
    return loss;
}

static void check_case(size_t batch, size_t in_ch, size_t in_len, size_t out_ch,
                       size_t kernel, size_t stride, size_t padding, size_t dilation,
                       size_t groups) {
    size_t in_per_group = in_ch / groups;
    size_t eff_k = dilation * (kernel - 1) + 1;
    size_t out_len = (in_len + 2 * padding - eff_k) / stride + 1;
    if (in_len + 2 * padding < eff_k) return;

    size_t x_size = batch * in_ch * in_len;
    size_t w_size = out_ch * in_per_group * kernel;
    size_t b_size = out_ch;
    size_t y_size = batch * out_ch * out_len;

    float *xv = malloc(x_size * sizeof(float));
    float *wv = malloc(w_size * sizeof(float));
    float *bv = malloc(b_size * sizeof(float));
    float *y_edgelm = malloc(y_size * sizeof(float));
    float *y_ref = malloc(y_size * sizeof(float));

    /* Deterministic pseudo-random inputs. */
    unsigned st = 12345u;
    for (size_t i = 0; i < x_size; i++) {
        st = st * 1664525u + 1013904223u;
        xv[i] = ((st >> 8) & 0xFF) / 128.0f - 1.0f;
    }
    for (size_t i = 0; i < w_size; i++) {
        st = st * 1664525u + 1013904223u;
        wv[i] = ((st >> 8) & 0xFF) / 128.0f - 1.0f;
    }
    for (size_t i = 0; i < b_size; i++) {
        st = st * 1664525u + 1013904223u;
        bv[i] = ((st >> 8) & 0xFF) / 128.0f - 1.0f;
    }

    conv1d_ref(xv, batch, in_ch, in_len, wv, out_ch, in_per_group, kernel, bv,
               stride, padding, dilation, groups, y_ref, out_len);
    float loss = run_forward(xv, wv, bv, batch, in_ch, in_len, out_ch, in_per_group,
                             kernel, stride, padding, dilation, groups, y_edgelm, out_len);

    /* Forward must match reference. */
    for (size_t i = 0; i < y_size; i++) {
        CHECK_NEAR(y_edgelm[i], y_ref[i], 1e-4f);
    }

    /* Gradient check: finite differences on input and weight. */
    float h = 1e-3f;

    for (size_t i = 0; i < x_size; i++) {
        float orig = xv[i];
        float xp = xv[i]; xp += h;
        float xm = xv[i]; xm -= h;

        float yp[1], ym[1];
        /* Recompute full conv with perturbed input, take loss (sum y^2). */
        size_t n_ = 0;
        float lp = 0, lm = 0;
        {
            size_t xs3[3] = {batch, in_ch, in_len};
            size_t ws3[3] = {out_ch, in_per_group, kernel};
            size_t bs1[1] = {out_ch};
            Tensor *x2 = tensor_create(xs3, 3, NULL, false);
            memcpy(x2->data, xv, x_size * sizeof(float)); x2->data[i] = xp;
            Tensor *w2 = tensor_create(ws3, 3, wv, false);
            Tensor *b2 = tensor_create(bs1, 1, bv, false);
            Tensor *y2 = tensor_conv1d(x2, w2, b2, stride, padding, dilation, groups);
            Tensor *sq = tensor_mul(y2, y2);
            Tensor *red = tensor_sum_axis(sq, 2, false);
            n_ = 1;
            (void)yp; (void)ym;
            float *tmp = red->data;
            for (size_t k = 0; k < red->size; k++) lp += tmp[k];
            tensor_free(red);
            tensor_free(sq);
            tensor_free(y2);
            tensor_free(x2);
            tensor_free(w2);
            tensor_free(b2);
        }
        {
            size_t xs3[3] = {batch, in_ch, in_len};
            size_t ws3[3] = {out_ch, in_per_group, kernel};
            size_t bs1[1] = {out_ch};
            Tensor *x2 = tensor_create(xs3, 3, NULL, false);
            memcpy(x2->data, xv, x_size * sizeof(float)); x2->data[i] = xm;
            Tensor *w2 = tensor_create(ws3, 3, wv, false);
            Tensor *b2 = tensor_create(bs1, 1, bv, false);
            Tensor *y2 = tensor_conv1d(x2, w2, b2, stride, padding, dilation, groups);
            Tensor *sq = tensor_mul(y2, y2);
            Tensor *red = tensor_sum_axis(sq, 2, false);
            float *tmp = red->data;
            for (size_t k = 0; k < red->size; k++) lm += tmp[k];
            tensor_free(red);
            tensor_free(sq);
            tensor_free(y2);
            tensor_free(x2);
            tensor_free(w2);
            tensor_free(b2);
        }
        float num = (lp - lm) / (2.0f * h);

        size_t xs3[3] = {batch, in_ch, in_len};
        size_t ws3[3] = {out_ch, in_per_group, kernel};
        size_t bs1[1] = {out_ch};
        Tensor *xa = tensor_create(xs3, 3, xv, true);
        Tensor *wa = tensor_create(ws3, 3, wv, true);
        Tensor *ba = tensor_create(bs1, 1, bv, true);
        Tensor *ya = tensor_conv1d(xa, wa, ba, stride, padding, dilation, groups);
        Tensor *sqa = tensor_mul(ya, ya);
        Tensor *suma = tensor_sum_axis(sqa, 2, false);
        tensor_backward(suma);
        float ana = xa->grad[i];
        tensor_free(suma);
        tensor_free(sqa);
        tensor_free(ya);
        tensor_free(xa);
        tensor_free(wa);
        tensor_free(ba);

        CHECK_NEAR(ana, num, 1e-2f);
    }

    /* Weight gradient check for a couple of entries. */
    for (size_t wi = 0; wi < w_size && wi < 6; wi++) {
        float orig = wv[wi];
        float lp = 0, lm = 0;
        {
            size_t xs3[3] = {batch, in_ch, in_len};
            size_t ws3[3] = {out_ch, in_per_group, kernel};
            size_t bs1[1] = {out_ch};
            Tensor *x2 = tensor_create(xs3, 3, xv, false);
            Tensor *w2 = tensor_create(ws3, 3, NULL, false);
            memcpy(w2->data, wv, w_size * sizeof(float)); w2->data[wi] = orig + h;
            Tensor *b2 = tensor_create(bs1, 1, bv, false);
            Tensor *y2 = tensor_conv1d(x2, w2, b2, stride, padding, dilation, groups);
            Tensor *sq = tensor_mul(y2, y2);
            Tensor *red = tensor_sum_axis(sq, 2, false);
            for (size_t k = 0; k < red->size; k++) lp += red->data[k];
            tensor_free(red);
            tensor_free(sq);
            tensor_free(y2);
            tensor_free(x2);
            tensor_free(w2);
            tensor_free(b2);
        }
        {
            size_t xs3[3] = {batch, in_ch, in_len};
            size_t ws3[3] = {out_ch, in_per_group, kernel};
            size_t bs1[1] = {out_ch};
            Tensor *x2 = tensor_create(xs3, 3, xv, false);
            Tensor *w2 = tensor_create(ws3, 3, NULL, false);
            memcpy(w2->data, wv, w_size * sizeof(float)); w2->data[wi] = orig - h;
            Tensor *b2 = tensor_create(bs1, 1, bv, false);
            Tensor *y2 = tensor_conv1d(x2, w2, b2, stride, padding, dilation, groups);
            Tensor *sq = tensor_mul(y2, y2);
            Tensor *red = tensor_sum_axis(sq, 2, false);
            for (size_t k = 0; k < red->size; k++) lm += red->data[k];
            tensor_free(red);
            tensor_free(sq);
            tensor_free(y2);
            tensor_free(x2);
            tensor_free(w2);
            tensor_free(b2);
        }
        float num = (lp - lm) / (2.0f * h);

        size_t xs3[3] = {batch, in_ch, in_len};
        size_t ws3[3] = {out_ch, in_per_group, kernel};
        size_t bs1[1] = {out_ch};
        Tensor *xa = tensor_create(xs3, 3, xv, true);
        Tensor *wa = tensor_create(ws3, 3, wv, true);
        Tensor *ba = tensor_create(bs1, 1, bv, true);
        Tensor *ya = tensor_conv1d(xa, wa, ba, stride, padding, dilation, groups);
        Tensor *sqa = tensor_mul(ya, ya);
        Tensor *suma = tensor_sum_axis(sqa, 2, false);
        tensor_backward(suma);
        float ana = wa->grad[wi];
        tensor_free(suma);
        tensor_free(sqa);
        tensor_free(ya);
        tensor_free(xa);
        tensor_free(wa);
        tensor_free(ba);

        CHECK_NEAR(ana, num, 1e-2f);
    }

    CHECK(loss > 0.0f);
    free(xv); free(wv); free(bv); free(y_edgelm); free(y_ref);
}

int main(void) {
    /* Plain conv: 2 channels, len 6, kernel 3, stride 1. */
    check_case(2, 2, 6, 3, 3, 1, 0, 1, 1);

    /* Strided conv: stride 2. */
    check_case(1, 2, 8, 4, 3, 2, 0, 1, 1);

    /* Padded conv: padding 1, stride 1. */
    check_case(2, 3, 5, 4, 3, 1, 1, 1, 1);

    /* Dilated conv: dilation 2. */
    check_case(1, 2, 7, 2, 2, 1, 0, 2, 1);

    /* Grouped conv: 2 groups. */
    check_case(1, 4, 6, 4, 3, 1, 0, 1, 2);

    /* Combined: groups + stride + padding + dilation. */
    check_case(2, 4, 8, 4, 2, 2, 1, 2, 2);

    PRINT_SUMMARY();
    return 0;
}
