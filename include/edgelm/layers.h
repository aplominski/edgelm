#ifndef EDGELM_LAYERS_H
#define EDGELM_LAYERS_H

#include "edgelm/tensor.h"
#include <stdbool.h>
#include <stddef.h>

/* Dense layer: y = x @ weight + bias, x is [batch, in_features]. */
typedef struct {
    Tensor *weight; /* [in_features, out_features] */
    Tensor *bias;   /* [out_features] */
    size_t in_features;
    size_t out_features;
} Linear;

Linear *linear_create(size_t in_features, size_t out_features, unsigned seed);
void linear_free(Linear *layer);
Tensor *linear_forward(Linear *layer, Tensor *x);

/* BatchNorm1d over [batch, features] in training mode (batch statistics).
 * `gamma` and `beta` are learnable parameters; no running stats are kept. */
typedef struct {
    Tensor *gamma; /* [num_features] */
    Tensor *beta;  /* [num_features] */
    size_t num_features;
    float eps;
} BatchNorm1d;

BatchNorm1d *batchnorm1d_create(size_t num_features, float eps);
void batchnorm1d_free(BatchNorm1d *layer);
Tensor *batchnorm1d_forward(BatchNorm1d *layer, Tensor *x);

/* Conv1D layer */
typedef struct {
    Tensor *weight; /* Depends on kernel, in_features and out_features */
    Tensor *bias; /* [out_features] */
    size_t in_features;
    size_t out_features;
    size_t kernel;
    size_t stride;
    size_t padding;
    size_t dilation;
    size_t groups;
} Conv1d;

Conv1d *conv1d_create(size_t in_features, size_t out_features, size_t kernel, size_t stride,
                      size_t padding, size_t dilation, size_t groups, bool has_bias, unsigned seed);
void conv1d_free(Conv1d *layer);
Tensor *conv1d_forward(Conv1d *layer, Tensor *x);

#endif /* EDGELM_LAYERS_H */
