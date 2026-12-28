#include "check.h"
#include "edgelm/edgelm.h"

int main(void) {
    /* Shape, strides, creation. */
    size_t shape[2] = {2, 3};
    float vals[6] = {1, 2, 3, 4, 5, 6};
    Tensor *t = tensor_create(shape, 2, vals, false);
    CHECK(t && t->ndim == 2 && t->size == 6);
    CHECK(t->shape[0] == 2 && t->shape[1] == 3);
    CHECK(t->strides[0] == 3 && t->strides[1] == 1);
    CHECK_NEAR(t->data[5], 6.0f, 1e-6f);

    /* Broadcasting add: [2,3] + [3]. */
    float bias_vals[3] = {10, 20, 30};
    size_t bshape[1] = {3};
    Tensor *b = tensor_create(bshape, 1, bias_vals, false);
    Tensor *s = tensor_add(t, b);
    CHECK(s->ndim == 2 && s->shape[0] == 2 && s->shape[1] == 3);
    CHECK_NEAR(s->data[0], 11.0f, 1e-6f);
    CHECK_NEAR(s->data[4], 25.0f, 1e-6f);

    /* Broadcasting multiply: [2,1] * [3]. */
    float col_vals[2] = {2, 3};
    size_t cshape[2] = {2, 1};
    Tensor *c = tensor_create(cshape, 2, col_vals, false);
    Tensor *p = tensor_mul(c, b);
    CHECK(p->ndim == 2 && p->shape[0] == 2 && p->shape[1] == 3);
    CHECK_NEAR(p->data[0], 20.0f, 1e-6f);
    CHECK_NEAR(p->data[5], 90.0f, 1e-6f);

    /* Matmul: [2,3] @ [3,2]. */
    float m2_vals[6] = {1, 0, 0, 1, 0, 0};
    size_t m2_shape[2] = {3, 2};
    Tensor *m2 = tensor_create(m2_shape, 2, m2_vals, false);
    Tensor *mm = tensor_matmul(t, m2);
    CHECK(mm->shape[0] == 2 && mm->shape[1] == 2);
    CHECK_NEAR(mm->data[0], 1.0f, 1e-6f);
    CHECK_NEAR(mm->data[1], 2.0f, 1e-6f);
    CHECK_NEAR(mm->data[2], 4.0f, 1e-6f);
    CHECK_NEAR(mm->data[3], 5.0f, 1e-6f);

    /* Axis reduction and scale. */
    Tensor *col_sum = tensor_sum_axis(t, 0, true); /* [1,3] = {5,7,9} */
    CHECK(col_sum->ndim == 2 && col_sum->shape[0] == 1 && col_sum->shape[1] == 3);
    CHECK_NEAR(col_sum->data[0], 5.0f, 1e-6f);
    CHECK_NEAR(col_sum->data[2], 9.0f, 1e-6f);
    Tensor *scaled = tensor_scale(t, 0.5f);
    CHECK_NEAR(scaled->data[3], 2.0f, 1e-6f);

    /* 1D reduction without keepdim yields a single-element tensor. */
    Tensor *row_sum = tensor_sum_axis(t, 1, false); /* [2] = {6,15} */
    CHECK(row_sum->ndim == 1 && row_sum->size == 2);
    CHECK_NEAR(row_sum->data[1], 15.0f, 1e-6f);

    /* rsqrt. */
    float four = 4.0f;
    size_t one = 1;
    Tensor *f = tensor_create(&one, 1, &four, false);
    Tensor *rs = tensor_rsqrt(f);
    CHECK_NEAR(rs->data[0], 0.5f, 1e-6f);

    /* Reference counting keeps shared input alive until last user frees. */
    Tensor *r = tensor_retain(t);
    CHECK(r == t);
    tensor_free(r);
    CHECK_NEAR(t->data[0], 1.0f, 1e-6f);

    tensor_free(t);
    tensor_free(b);
    tensor_free(c);
    tensor_free(s);
    tensor_free(p);
    tensor_free(m2);
    tensor_free(mm);
    tensor_free(col_sum);
    tensor_free(scaled);
    tensor_free(row_sum);
    tensor_free(f);
    tensor_free(rs);

    PRINT_SUMMARY();
    return 0;
}
