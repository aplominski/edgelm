#include "edgelm/layers.h"
#include "edgelm/ops.h"

#include <assert.h>
#include <math.h>
#include <stdlib.h>

/* Same LCG as linear.c for deterministic init. */
static float conv_next_uniform(unsigned *state) {
    *state = *state * 1664525u + 1013904223u;
    return (float)((*state >> 8) & 0xFFFFFFu) / (float)0x1000000u;
}

Conv1d *conv1d_create(size_t in_features, size_t out_features, size_t kernel,
                      size_t stride, size_t padding, size_t dilation,
                      size_t groups, bool has_bias, unsigned seed) {
    assert(in_features > 0 && out_features > 0 && kernel > 0);
    assert(stride > 0 && dilation >= 1 && groups >= 1);
    assert(in_features % groups == 0 && out_features % groups == 0);

    Conv1d *layer = calloc(1, sizeof(*layer));
    if (!layer) return NULL;

    layer->in_features  = in_features;
    layer->out_features = out_features;
    layer->kernel       = kernel;
    layer->stride       = stride;
    layer->padding      = padding;
    layer->dilation     = dilation;
    layer->groups       = groups;

    size_t w_shape[3] = {out_features, in_features / groups, kernel};
    size_t b_shape[1] = {out_features};

    layer->weight = tensor_zeros(w_shape, 3, true);
    layer->bias   = has_bias ? tensor_zeros(b_shape, 1, true) : NULL;
    if (!layer->weight || (has_bias && !layer->bias)) {
        conv1d_free(layer);
        return NULL;
    }

    /* Kaiming init: 1/sqrt(fan_in) */
    size_t fan_in = (in_features / groups) * kernel;
    float bound = 1.0f / sqrtf((float)fan_in);
    unsigned state = seed ? seed : 42u;

    for (size_t i = 0; i < layer->weight->size; i++) {
        float u = conv_next_uniform(&state);
        layer->weight->data[i] = (u * 2.0f - 1.0f) * bound;
    }

    return layer;
}

void conv1d_free(Conv1d *layer) {
    if (!layer) return;
    tensor_free(layer->weight);
    tensor_free(layer->bias);
    free(layer);
}

Tensor *conv1d_forward(Conv1d *layer, Tensor *x) {
    assert(layer && x);
    assert(x->ndim == 3 && x->shape[1] == layer->in_features);

    return tensor_conv1d(x, layer->weight, layer->bias,
                         layer->stride, layer->padding, layer->dilation, layer->groups);
}
