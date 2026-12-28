#include "edgelm/layers.h"
#include "edgelm/ops.h"

#include <assert.h>
#include <stdlib.h>

BatchNorm1d *batchnorm1d_create(size_t num_features, float eps) {
    assert(num_features > 0 && eps > 0.0f);

    BatchNorm1d *layer = calloc(1, sizeof(*layer));
    assert(layer);
    layer->num_features = num_features;
    layer->eps = eps;

    size_t shape[1] = {num_features};
    layer->gamma = tensor_zeros(shape, 1, true);
    layer->beta = tensor_zeros(shape, 1, true);
    assert(layer->gamma && layer->beta);
    for (size_t i = 0; i < num_features; i++) {
        layer->gamma->data[i] = 1.0f;
    }
    return layer;
}

void batchnorm1d_free(BatchNorm1d *layer) {
    if (!layer) return;
    tensor_free(layer->gamma);
    tensor_free(layer->beta);
    free(layer);
}

/* Training-mode batch statistics over axis 0 for [batch, features] input.
 * Composed from autograd ops so backward comes for free. */
Tensor *batchnorm1d_forward(BatchNorm1d *layer, Tensor *x) {
    assert(layer && x);
    assert(x->ndim == 2 && x->shape[1] == layer->num_features);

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
    float eps = layer->eps;
    Tensor *eps_t = tensor_create(&one, 1, &eps, false);
    Tensor *var_eps = tensor_add(var, eps_t);
    tensor_free(var);
    tensor_free(eps_t);

    Tensor *rstd = tensor_rsqrt(var_eps);
    tensor_free(var_eps);

    Tensor *xhat = tensor_mul(centered, rstd);
    tensor_free(centered);
    tensor_free(rstd);

    Tensor *scaled = tensor_mul(xhat, layer->gamma);
    tensor_free(xhat);

    Tensor *out = tensor_add(scaled, layer->beta);
    tensor_free(scaled);
    return out;
}
