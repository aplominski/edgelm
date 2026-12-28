#include "check.h"
#include "edgelm/edgelm.h"

int main(void) {
    /* y = x @ W + b with known weights.
     * x = [[1,2],[3,4]], W = [[1,0],[0,1]] -> x; b = [10,20]. */
    size_t sx[2] = {2, 2};
    float xv[4] = {1, 2, 3, 4};
    Tensor *x = tensor_create(sx, 2, xv, true);

    Linear *layer = linear_create(2, 2, 42);
    CHECK(layer->weight->ndim == 2);
    CHECK(layer->weight->shape[0] == 2 && layer->weight->shape[1] == 2);
    CHECK(layer->bias->shape[0] == 2);
    CHECK(layer->weight->requires_grad && layer->bias->requires_grad);

    float w[4] = {1, 0, 0, 1};
    float b[2] = {10, 20};
    for (int i = 0; i < 4; i++) layer->weight->data[i] = w[i];
    layer->bias->data[0] = b[0];
    layer->bias->data[1] = b[1];

    Tensor *y = linear_forward(layer, x);
    CHECK(y->shape[0] == 2 && y->shape[1] == 2);
    CHECK_NEAR(y->data[0], 11.0f, 1e-6f);
    CHECK_NEAR(y->data[1], 22.0f, 1e-6f);
    CHECK_NEAR(y->data[2], 13.0f, 1e-6f);
    CHECK_NEAR(y->data[3], 24.0f, 1e-6f);

    /* Sum loss: dL/dW = x^T @ ones = column sums of x, repeated: [4,4] per row? */
    Tensor *loss = tensor_sum_axis(tensor_sum_axis(y, 0, false), 0, false);
    tensor_backward(loss);

    /* ones(2,2): dW[i,j] = sum_n x[n,i] = 1+3=4 for i=0, 2+4=6 for i=1. */
    CHECK_NEAR(layer->weight->grad[0], 4.0f, 1e-5f);
    CHECK_NEAR(layer->weight->grad[1], 4.0f, 1e-5f);
    CHECK_NEAR(layer->weight->grad[2], 6.0f, 1e-5f);
    CHECK_NEAR(layer->weight->grad[3], 6.0f, 1e-5f);
    /* db[j] = batch size = 2. */
    CHECK_NEAR(layer->bias->grad[0], 2.0f, 1e-5f);
    CHECK_NEAR(layer->bias->grad[1], 2.0f, 1e-5f);
    /* dx = ones @ W^T = [[1,0],[1,0]] wait W is identity -> ones. */
    CHECK_NEAR(x->grad[0], 1.0f, 1e-5f);
    CHECK_NEAR(x->grad[3], 1.0f, 1e-5f);

    tensor_free(loss);
    tensor_free(y);
    tensor_free(x);
    linear_free(layer);

    PRINT_SUMMARY();
    return 0;
}
