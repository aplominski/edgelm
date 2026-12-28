/* Tiny 2-layer MLP trained with plain SGD on XOR using edgelm autograd. */
#include "edgelm/edgelm.h"

#include <stdio.h>

int main(void) {
    /* XOR: inputs [N=4, in=2], targets [N=4, out=1]. */
    float x_vals[8] = {0, 0, 0, 1, 1, 0, 1, 1};
    float t_vals[4] = {0, 1, 1, 0};
    size_t x_shape[2] = {4, 2};
    size_t t_shape[2] = {4, 1};

    Tensor *x = tensor_create(x_shape, 2, x_vals, false);
    Tensor *target = tensor_create(t_shape, 2, t_vals, false);

    Linear *l1 = linear_create(2, 8, 1);
    Linear *l2 = linear_create(8, 1, 2);

    float lr = 0.05f;
    float inv_n = 0.25f;

    for (int epoch = 0; epoch < 2000; epoch++) {
        tensor_zero_grad(l1->weight);
        tensor_zero_grad(l1->bias);
        tensor_zero_grad(l2->weight);
        tensor_zero_grad(l2->bias);

        /* Forward: y = linear2(relu(linear1(x))). */
        Tensor *z = linear_forward(l1, x);
        Tensor *h = tensor_relu(z);
        tensor_free(z);
        Tensor *y = linear_forward(l2, h);
        tensor_free(h);

        /* MSE loss: mean((y - target)^2). */
        Tensor *diff = tensor_sub(y, target);
        tensor_free(y);
        Tensor *sq = tensor_mul(diff, diff);
        tensor_free(diff);
        Tensor *sum = tensor_sum_axis(sq, 0, true);
        tensor_free(sq);
        Tensor *loss = tensor_scale(sum, inv_n);
        tensor_free(sum);

        tensor_backward(loss);

        /* SGD step on all parameters. */
        Tensor *params[4] = {l1->weight, l1->bias, l2->weight, l2->bias};
        for (int p = 0; p < 4; p++) {
            for (size_t i = 0; i < params[p]->size; i++) {
                params[p]->data[i] -= lr * params[p]->grad[i];
            }
        }

        if (epoch % 500 == 0 || epoch == 1999) {
            printf("epoch %4d  loss %.6f\n", epoch, (double)loss->data[0]);
        }
        tensor_free(loss);
    }

    /* Final predictions. */
    Tensor *z = linear_forward(l1, x);
    Tensor *h = tensor_relu(z);
    tensor_free(z);
    Tensor *y = linear_forward(l2, h);
    tensor_free(h);
    printf("predictions:");
    for (size_t i = 0; i < 4; i++) printf(" %.3f", (double)y->data[i]);
    printf("  (targets: 0 1 1 0)\n");

    tensor_free(y);
    tensor_free(x);
    tensor_free(target);
    linear_free(l1);
    linear_free(l2);
    return 0;
}
