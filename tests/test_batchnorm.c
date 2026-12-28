#include "check.h"
#include "edgelm/edgelm.h"

/* Weighted sum of normalized output, used for finite-difference gradient checks. */
static float bn_loss(const float *xv, const float *gv, const float *bv,
                     const float *maskv, float eps) {
    size_t sx[2] = {2, 2};
    size_t sc[1] = {2};
    Tensor *x = tensor_create(sx, 2, xv, true);
    BatchNorm1d *bn = batchnorm1d_create(2, eps);
    bn->gamma->data[0] = gv[0];
    bn->gamma->data[1] = gv[1];
    bn->beta->data[0] = bv[0];
    bn->beta->data[1] = bv[1];
    Tensor *mask = tensor_create(sx, 2, maskv, false);

    Tensor *y = batchnorm1d_forward(bn, x);
    Tensor *my = tensor_mul(y, mask);
    Tensor *loss = tensor_sum_axis(tensor_sum_axis(my, 0, false), 0, false);
    float value = loss->data[0];
    tensor_backward(loss);

    /* Stash grads into caller-visible globals through static checks below. */
    extern float g_last_dx[4];
    extern float g_last_dg[2];
    extern float g_last_db[2];
    for (int i = 0; i < 4; i++) g_last_dx[i] = x->grad[i];
    for (int i = 0; i < 2; i++) g_last_dg[i] = bn->gamma->grad[i];
    for (int i = 0; i < 2; i++) g_last_db[i] = bn->beta->grad[i];

    tensor_free(loss);
    tensor_free(my);
    tensor_free(y);
    tensor_free(mask);
    batchnorm1d_free(bn);
    tensor_free(x);
    return value;
}

float g_last_dx[4];
float g_last_dg[2];
float g_last_db[2];

int main(void) {
    float eps = 1e-5f;
    float xv[4] = {1.0f, 2.0f, 3.0f, 4.0f};     /* [N=2, C=2] */
    float gv[2] = {1.0f, 1.5f};
    float bv[2] = {0.2f, -0.3f};
    float maskv[4] = {1.0f, 0.5f, -0.25f, 0.75f};

    /* Forward: per channel mean=2 / 3, var=1; xhat = [-1, 1]. */
    size_t sx[2] = {2, 2};
    size_t sc[1] = {2};
    Tensor *x = tensor_create(sx, 2, xv, true);
    BatchNorm1d *bn = batchnorm1d_create(2, eps);
    bn->gamma->data[0] = gv[0];
    bn->gamma->data[1] = gv[1];
    bn->beta->data[0] = bv[0];
    bn->beta->data[1] = bv[1];
    Tensor *y = batchnorm1d_forward(bn, x);
    CHECK(y->shape[0] == 2 && y->shape[1] == 2);

    float inv = 1.0f / sqrtf(1.0f + eps);
    CHECK_NEAR(y->data[0], gv[0] * (-inv) + bv[0], 1e-5f);
    CHECK_NEAR(y->data[1], gv[1] * (-inv) + bv[1], 1e-5f);
    CHECK_NEAR(y->data[2], gv[0] * (inv) + bv[0], 1e-5f);
    CHECK_NEAR(y->data[3], gv[1] * (inv) + bv[1], 1e-5f);
    tensor_free(y);
    tensor_free(x);
    batchnorm1d_free(bn);

    /* Gradient check: analytic grads from autograd vs central differences. */
    float base = bn_loss(xv, gv, bv, maskv, eps);
    CHECK(!isnan(base));
    float dx[4], dg[2], db[2];
    for (int i = 0; i < 4; i++) dx[i] = g_last_dx[i];
    for (int i = 0; i < 2; i++) dg[i] = g_last_dg[i];
    for (int i = 0; i < 2; i++) db[i] = g_last_db[i];

    float h = 1e-3f;
    for (int i = 0; i < 4; i++) {
        float orig = xv[i];
        xv[i] = orig + h;
        float plus = bn_loss(xv, gv, bv, maskv, eps);
        xv[i] = orig - h;
        float minus = bn_loss(xv, gv, bv, maskv, eps);
        xv[i] = orig;
        float num = (plus - minus) / (2.0f * h);
        CHECK_NEAR(dx[i], num, 5e-3f);
    }
    for (int i = 0; i < 2; i++) {
        float orig = gv[i];
        gv[i] = orig + h;
        float plus = bn_loss(xv, gv, bv, maskv, eps);
        gv[i] = orig - h;
        float minus = bn_loss(xv, gv, bv, maskv, eps);
        gv[i] = orig;
        float num = (plus - minus) / (2.0f * h);
        CHECK_NEAR(dg[i], num, 5e-3f);

        orig = bv[i];
        bv[i] = orig + h;
        plus = bn_loss(xv, gv, bv, maskv, eps);
        bv[i] = orig - h;
        minus = bn_loss(xv, gv, bv, maskv, eps);
        bv[i] = orig;
        num = (plus - minus) / (2.0f * h);
        CHECK_NEAR(db[i], num, 5e-3f);
    }

    /* Sanity: gamma gradient is nonzero for this weighted loss. */
    CHECK(fabsf(dg[0]) > 1e-4f || fabsf(dg[1]) > 1e-4f);
    (void)sc;
    PRINT_SUMMARY();
    return 0;
}
