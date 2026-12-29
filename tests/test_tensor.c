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

    /* Reshape: copy makes a new tensor, in-place changes the same tensor. */
    float rvals[6] = {1, 2, 3, 4, 5, 6};
    size_t rshape[2] = {2, 3};
    size_t rnew[2] = {3, 2};
    size_t rflat[1] = {6};
    size_t rbad[2] = {4, 2};
    Tensor *rt = tensor_create(rshape, 2, rvals, false);

    Tensor *rc = tensor_reshape_copy(rt, rnew, 2);
    CHECK(rc && rc != rt);
    CHECK(rc->ndim == 2 && rc->shape[0] == 3 && rc->shape[1] == 2);
    CHECK(rc->strides[0] == 2 && rc->strides[1] == 1);
    CHECK_NEAR(rc->data[5], 6.0f, 1e-6f);
    /* Original is not changed and is still valid. */
    CHECK(rt->ndim == 2 && rt->shape[0] == 2 && rt->shape[1] == 3);
    CHECK(tensor_reshape_copy(rt, rbad, 2) == NULL);

    CHECK(tensor_reshape(rt, rflat, 1) == 0);
    CHECK(rt->ndim == 1 && rt->shape[0] == 6 && rt->strides[0] == 1);
    CHECK_NEAR(rt->data[4], 5.0f, 1e-6f);
    /* Invalid reshape leaves the tensor unchanged. */
    CHECK(tensor_reshape(rt, rbad, 2) == -1);
    CHECK(rt->ndim == 1 && rt->shape[0] == 6);
    tensor_free(rc);
    tensor_free(rt);

    /* Transpose: copy keeps the original, in-place swaps in the same tensor. */
    Tensor *tt = tensor_create(rshape, 2, rvals, false);
    float tvals[6] = {1, 4, 2, 5, 3, 6}; /* [3,2] transposed from [2,3] */
    Tensor *tc = tensor_transpose_copy(tt, 0, 1);
    CHECK(tc && tc != tt);
    CHECK(tc->ndim == 2 && tc->shape[0] == 3 && tc->shape[1] == 2);
    CHECK(tc->strides[0] == 2 && tc->strides[1] == 1);
    for (int i = 0; i < 6; i++) CHECK_NEAR(tc->data[i], tvals[i], 1e-6f);
    CHECK(tt->shape[0] == 2 && tt->shape[1] == 3);
    CHECK_NEAR(tt->data[1], 2.0f, 1e-6f);
    CHECK(tensor_transpose_copy(tt, 0, 2) == NULL);

    CHECK(tensor_transpose(tt, 0, 1) == 0);
    CHECK(tt->shape[0] == 3 && tt->shape[1] == 2);
    CHECK(tt->strides[0] == 2 && tt->strides[1] == 1);
    for (int i = 0; i < 6; i++) CHECK_NEAR(tt->data[i], tvals[i], 1e-6f);
    CHECK(tensor_transpose(tt, 1, 1) == 0); /* same dim is a no-op */
    CHECK(tensor_transpose(tt, 0, 2) == -1);
    tensor_free(tc);
    tensor_free(tt);

    /* 3D transpose: [2,3,4] swap axes 0 and 2 -> [4,3,2]. */
    float dvals[24];
    for (int i = 0; i < 24; i++) dvals[i] = (float)i;
    size_t dshape[3] = {2, 3, 4};
    Tensor *dt = tensor_create(dshape, 3, dvals, false);
    Tensor *dc = tensor_transpose_copy(dt, 0, 2);
    CHECK(dc && dc->ndim == 3);
    CHECK(dc->shape[0] == 4 && dc->shape[1] == 3 && dc->shape[2] == 2);
    /* dc[i2][i1][i0] == dt[i0][i1][i2] */
    CHECK_NEAR(dc->data[0], 0.0f, 1e-6f);
    CHECK_NEAR(dc->data[1], 12.0f, 1e-6f);
    CHECK_NEAR(dc->data[2], 4.0f, 1e-6f);
    CHECK_NEAR(dc->data[23], 23.0f, 1e-6f);
    tensor_free(dc);
    tensor_free(dt);

    /* Flatten: copy and in-place. */
    Tensor *ft = tensor_create(dshape, 3, dvals, false);
    Tensor *fc = tensor_flatten_copy(ft, 0, 1);
    CHECK(fc && fc != ft);
    CHECK(fc->ndim == 2 && fc->shape[0] == 6 && fc->shape[1] == 4);
    CHECK(fc->strides[0] == 4 && fc->strides[1] == 1);
    CHECK_NEAR(fc->data[23], 23.0f, 1e-6f);
    CHECK(ft->ndim == 3 && ft->shape[0] == 2);
    CHECK(tensor_flatten_copy(ft, 2, 1) == NULL);
    CHECK(tensor_flatten_copy(ft, 0, 3) == NULL);

    CHECK(tensor_flatten(ft, 1, 2) == 0);
    CHECK(ft->ndim == 2 && ft->shape[0] == 2 && ft->shape[1] == 12);
    CHECK(ft->strides[0] == 12 && ft->strides[1] == 1);
    CHECK_NEAR(ft->data[23], 23.0f, 1e-6f);
    CHECK(tensor_flatten(ft, 0, 3) == -1);
    CHECK(ft->ndim == 2 && ft->shape[0] == 2 && ft->shape[1] == 12);
    tensor_free(fc);
    tensor_free(ft);

    /* Gradients flow through the copy versions. */
    Tensor *gt = tensor_create(rshape, 2, rvals, true);
    Tensor *gtc = tensor_transpose_copy(gt, 0, 1); /* [3,2] */
    Tensor *gl = tensor_sum_axis(gtc, 0, false);
    tensor_backward(gl);
    for (int i = 0; i < 6; i++) CHECK_NEAR(gt->grad[i], 1.0f, 1e-6f);
    tensor_free(gl);
    tensor_free(gtc);
    tensor_free(gt);

    Tensor *hr = tensor_create(rshape, 2, rvals, true);
    Tensor *hrc = tensor_reshape_copy(hr, rflat, 1);
    Tensor *hs = tensor_scale(hrc, 2.0f);
    tensor_free(hrc);
    Tensor *hl = tensor_sum_axis(hs, 0, false);
    tensor_backward(hl);
    for (int i = 0; i < 6; i++) CHECK_NEAR(hr->grad[i], 2.0f, 1e-6f);
    tensor_free(hl);
    tensor_free(hs);
    tensor_free(hr);

    PRINT_SUMMARY();
    return 0;
}
