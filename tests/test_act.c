#include "check.h"
#include "edgelm/edgelm.h"

static float sigmoidf_ref(float x) {
    return 1.0f / (1.0f + expf(-x));
}

int main(void) {
    float vals[4] = {-2.0f, -0.5f, 0.0f, 3.0f};
    size_t shape[1] = {4};

    /* ReLU forward/backward. */
    Tensor *x = tensor_create(shape, 1, vals, true);
    Tensor *y = tensor_relu(x);
    CHECK_NEAR(y->data[0], 0.0f, 1e-6f);
    CHECK_NEAR(y->data[1], 0.0f, 1e-6f);
    CHECK_NEAR(y->data[2], 0.0f, 1e-6f);
    CHECK_NEAR(y->data[3], 3.0f, 1e-6f);
    tensor_backward(y);
    CHECK_NEAR(x->grad[0], 0.0f, 1e-6f);
    CHECK_NEAR(x->grad[1], 0.0f, 1e-6f);
    CHECK_NEAR(x->grad[2], 0.0f, 1e-6f);
    CHECK_NEAR(x->grad[3], 1.0f, 1e-6f);
    tensor_free(y);
    tensor_free(x);

    /* SiLU forward/backward: silu = x * sigmoid(x),
     * d/dx = sigmoid(x) * (1 + x * (1 - sigmoid(x))). */
    x = tensor_create(shape, 1, vals, true);
    y = tensor_silu(x);
    for (int i = 0; i < 4; i++) {
        float s = sigmoidf_ref(vals[i]);
        CHECK_NEAR(y->data[i], vals[i] * s, 1e-5f);
    }
    tensor_backward(y);
    for (int i = 0; i < 4; i++) {
        float s = sigmoidf_ref(vals[i]);
        float expected = s * (1.0f + vals[i] * (1.0f - s));
        CHECK_NEAR(x->grad[i], expected, 1e-5f);
    }
    /* Values should not be NaN. */
    for (int i = 0; i < 4; i++) CHECK(!isnan(x->grad[i]));
    tensor_free(y);
    tensor_free(x);

    /* Sigmoid corner values. */
    float sv[2] = {0.0f, 100.0f};
    size_t s2[1] = {2};
    Tensor *t = tensor_create(s2, 1, sv, false);
    Tensor *sg = tensor_sigmoid(t);
    CHECK_NEAR(sg->data[0], 0.5f, 1e-6f);
    CHECK_NEAR(sg->data[1], 1.0f, 1e-6f);
    tensor_free(sg);
    tensor_free(t);
    PRINT_SUMMARY();
    return 0;
}
