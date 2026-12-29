#include <edgelm/tensor.h>
#include <edgelm/ops.h>
#include <assert.h>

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
