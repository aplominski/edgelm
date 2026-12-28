#include "check.h"
#include "edgelm/edgelm.h"

int main(void) {
    /* c = a * b + a; loss = sum(c)
     * a=[2,3], b=[4,5] -> c=[10,18]
     * dc/da = b + 1 = [5,6], dc/db = a = [2,3] */
    size_t shape[1] = {2};
    float a_vals[2] = {2.0f, 3.0f};
    float b_vals[2] = {4.0f, 5.0f};
    Tensor *a = tensor_create(shape, 1, a_vals, true);
    Tensor *b = tensor_create(shape, 1, b_vals, true);

    Tensor *prod = tensor_mul(a, b);
    Tensor *c = tensor_add(prod, a);
    Tensor *loss = tensor_sum_axis(c, 0, true);
    CHECK_NEAR(loss->data[0], 28.0f, 1e-6f);
    tensor_backward(loss);

    CHECK_NEAR(a->grad[0], 5.0f, 1e-6f);
    CHECK_NEAR(a->grad[1], 6.0f, 1e-6f);
    CHECK_NEAR(b->grad[0], 2.0f, 1e-6f);
    CHECK_NEAR(b->grad[1], 3.0f, 1e-6f);

    /* Zeroing resets leaf gradients. */
    tensor_zero_grad(a);
    tensor_zero_grad(b);
    CHECK_NEAR(a->grad[0], 0.0f, 1e-6f);
    CHECK_NEAR(b->grad[1], 0.0f, 1e-6f);

    tensor_free(loss);
    tensor_free(c);
    tensor_free(prod);
    tensor_free(a);
    tensor_free(b);

    /* Matmul backward: C = A @ B; loss = sum(C)
     * dA = ones(2,2) @ B^T, dB = A^T @ ones(2,2) */
    float av[4] = {1, 2, 3, 4};
    float bv[4] = {5, 6, 7, 8};
    size_t s2[2] = {2, 2};
    Tensor *A = tensor_create(s2, 2, av, true);
    Tensor *B = tensor_create(s2, 2, bv, true);
    Tensor *C = tensor_matmul(A, B);
    CHECK_NEAR(C->data[0], 19.0f, 1e-6f);
    CHECK_NEAR(C->data[3], 50.0f, 1e-6f);
    Tensor *l2 = tensor_sum_axis(tensor_sum_axis(C, 0, false), 0, false);
    tensor_backward(l2);

    /* ones @ B^T -> rows of B^T summed: [5+6, 7+8] = [11,15]. */
    for (int i = 0; i < 4; i++) CHECK_NEAR(A->grad[i], (i % 2 == 0) ? 11.0f : 15.0f, 1e-5f);
    /* A^T @ ones: column sums of A = [4,6], repeated per column. */
    for (int i = 0; i < 4; i++) CHECK_NEAR(B->grad[i], (i < 2) ? 4.0f : 6.0f, 1e-5f);

    tensor_free(l2);
    tensor_free(C);
    tensor_free(A);
    tensor_free(B);

    /* Broadcast backward: y = x + bias, x [2,2], bias [2]. */
    float xv[4] = {1, 2, 3, 4};
    float bv2[2] = {10, 20};
    size_t sx[2] = {2, 2};
    size_t sb[1] = {2};
    Tensor *x = tensor_create(sx, 2, xv, true);
    Tensor *bias = tensor_create(sb, 1, bv2, true);
    Tensor *y = tensor_add(x, bias);
    Tensor *ly = tensor_sum_axis(y, 0, false); /* sum over rows -> [2] */
    tensor_backward(ly);
    CHECK_NEAR(x->grad[0], 1.0f, 1e-6f);
    CHECK_NEAR(x->grad[3], 1.0f, 1e-6f);
    CHECK_NEAR(bias->grad[0], 2.0f, 1e-6f);
    CHECK_NEAR(bias->grad[1], 2.0f, 1e-6f);

    tensor_free(ly);
    tensor_free(y);
    tensor_free(x);
    tensor_free(bias);

    /* rsqrt backward: y = rsqrt(x), dy/dx = -0.5 * x^(-3/2). */
    float rv = 4.0f;
    size_t one = 1;
    Tensor *r = tensor_create(&one, 1, &rv, true);
    Tensor *rr = tensor_rsqrt(r);
    tensor_backward(rr);
    CHECK_NEAR(r->grad[0], -0.0625f, 1e-6f);
    tensor_free(rr);
    tensor_free(r);
    PRINT_SUMMARY();
    return 0;
}
