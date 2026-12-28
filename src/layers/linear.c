#include "edgelm/layers.h"
#include "edgelm/ops.h"

#include <assert.h>
#include <math.h>
#include <stdlib.h>

/* Small deterministic LCG so init does not touch global rand() state. */
static float next_uniform(unsigned *state) {
    *state = *state * 1664525u + 1013904223u;
    return (float)((*state >> 8) & 0xFFFFFFu) / (float)0x1000000u;
}

Linear *linear_create(size_t in_features, size_t out_features, unsigned seed) {
    assert(in_features > 0 && out_features > 0);

    Linear *layer = calloc(1, sizeof(*layer));
    assert(layer);
    layer->in_features = in_features;
    layer->out_features = out_features;

    size_t w_shape[2] = {in_features, out_features};
    size_t b_shape[1] = {out_features};
    layer->weight = tensor_zeros(w_shape, 2, true);
    layer->bias = tensor_zeros(b_shape, 1, true);
    assert(layer->weight && layer->bias);

    float bound = 1.0f / sqrtf((float)in_features);
    unsigned state = seed;
    for (size_t i = 0; i < layer->weight->size; i++) {
        layer->weight->data[i] = (next_uniform(&state) * 2.0f - 1.0f) * bound;
    }
    return layer;
}

void linear_free(Linear *layer) {
    if (!layer) return;
    tensor_free(layer->weight);
    tensor_free(layer->bias);
    free(layer);
}

Tensor *linear_forward(Linear *layer, Tensor *x) {
    assert(layer && x);
    assert(x->ndim == 2 && x->shape[1] == layer->in_features);

    Tensor *mm = tensor_matmul(x, layer->weight);
    Tensor *out = tensor_add(mm, layer->bias);
    tensor_free(mm);
    return out;
}
