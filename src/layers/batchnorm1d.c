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

    return tensor_batchnorm1d(x, layer->gamma, layer->beta, layer->num_features, layer->eps);
}
