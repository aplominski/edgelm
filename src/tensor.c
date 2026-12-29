#include "edgelm/tensor.h"

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void compute_strides(Tensor *t) {
    t->strides[t->ndim - 1] = 1;
    for (size_t i = t->ndim - 1; i > 0; i--) {
        t->strides[i - 1] = t->strides[i] * t->shape[i];
    }
}

Tensor *tensor_empty(const size_t *shape, size_t ndim, bool requires_grad) {
    if (!shape || ndim == 0) return NULL;

    Tensor *t = calloc(1, sizeof(*t));
    if (!t) return NULL;

    t->ndim = ndim;
    t->shape = malloc(ndim * sizeof(size_t));
    t->strides = malloc(ndim * sizeof(size_t));
    if (!t->shape || !t->strides) {
        free(t->shape);
        free(t->strides);
        free(t);
        return NULL;
    }

    t->size = 1;
    for (size_t i = 0; i < ndim; i++) {
        if (shape[i] == 0) {
            free(t->shape);
            free(t->strides);
            free(t);
            return NULL;
        }
        t->shape[i] = shape[i];
        t->size *= shape[i];
    }
    compute_strides(t);

    t->data = calloc(t->size, sizeof(float));
    t->grad = calloc(t->size, sizeof(float));
    if (!t->data || !t->grad) {
        free(t->shape);
        free(t->strides);
        free(t->data);
        free(t->grad);
        free(t);
        return NULL;
    }

    t->requires_grad = requires_grad;
    t->is_leaf = true;
    t->refcount = 1;
    return t;
}

Tensor *tensor_create(const size_t *shape, size_t ndim, const float *data, bool requires_grad) {
    Tensor *t = tensor_empty(shape, ndim, requires_grad);
    if (t && data) {
        memcpy(t->data, data, t->size * sizeof(float));
    }
    return t;
}

Tensor *tensor_zeros(const size_t *shape, size_t ndim, bool requires_grad) {
    return tensor_empty(shape, ndim, requires_grad);
}

/* Validate a shape and return the product of its dimensions. */
static bool shape_total(const size_t *shape, size_t ndim, size_t *out_size) {
    if (!shape || ndim == 0) return false;
    size_t size = 1;
    for (size_t i = 0; i < ndim; i++) {
        if (shape[i] == 0) return false;
        if (shape[i] > SIZE_MAX / size) return false;
        size *= shape[i];
    }
    *out_size = size;
    return true;
}

/* Flat memory order is kept, so backward just adds gradients elementwise. */
static void reshape_grad_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;
    for (size_t i = 0; i < x->size; i++) {
        x->grad[i] += self->grad[i];
    }
}

int tensor_reshape(Tensor *tensor, const size_t *shape, const size_t ndim) {
    if (!tensor) return -1;
    size_t size = 0;
    if (!shape_total(shape, ndim, &size) || size != tensor->size) return -1;

    size_t *new_shape = malloc(ndim * sizeof(size_t));
    size_t *new_strides = malloc(ndim * sizeof(size_t));
    if (!new_shape || !new_strides) {
        free(new_shape);
        free(new_strides);
        return -1;
    }
    memcpy(new_shape, shape, ndim * sizeof(size_t));

    free(tensor->shape);
    free(tensor->strides);
    tensor->shape = new_shape;
    tensor->strides = new_strides;
    tensor->ndim = ndim;
    compute_strides(tensor);
    return 0;
}

Tensor *tensor_reshape_copy(const Tensor *tensor, const size_t *shape, const size_t ndim) {
    if (!tensor) return NULL;
    size_t size = 0;
    if (!shape_total(shape, ndim, &size) || size != tensor->size) return NULL;

    Tensor *out = tensor_create(shape, ndim, tensor->data, tensor->requires_grad);
    if (!out) return NULL;
    memcpy(out->grad, tensor->grad, tensor->size * sizeof(float));
    if (tensor->requires_grad) {
        out->backward = reshape_grad_backward;
        tensor_attach_parent(out, (Tensor *)tensor);
    }
    return out;
}

/* Copy src into dst with axes dim0 and dim1 swapped. The source has `shape`;
 * dst has the same shape with dim0/dim1 exchanged. */
static int transpose_buffer(const float *src, float *dst, const size_t *shape,
                            size_t ndim, size_t dim0, size_t dim1, bool accumulate) {
    size_t total = 1;
    for (size_t i = 0; i < ndim; i++) total *= shape[i];

    size_t *dst_strides = malloc(ndim * sizeof(size_t));
    if (!dst_strides) return -1;
    dst_strides[ndim - 1] = 1;
    for (size_t t = ndim - 1; t > 0; t--) {
        size_t s = (t == dim0) ? dim1 : (t == dim1) ? dim0 : t;
        dst_strides[t - 1] = dst_strides[t] * shape[s];
    }

    for (size_t i = 0; i < total; i++) {
        size_t rem = i;
        size_t dst_idx = 0;
        for (size_t d = ndim; d-- > 0;) {
            size_t c = rem % shape[d];
            rem /= shape[d];
            size_t t = (d == dim0) ? dim1 : (d == dim1) ? dim0 : d;
            dst_idx += c * dst_strides[t];
        }
        if (accumulate) dst[dst_idx] += src[i];
        else dst[dst_idx] = src[i];
    }
    free(dst_strides);
    return 0;
}

int tensor_transpose(Tensor *tensor, const size_t dim0, const size_t dim1) {
    if (!tensor || dim0 >= tensor->ndim || dim1 >= tensor->ndim) return -1;
    if (dim0 == dim1) return 0;

    float *tmp_data = malloc(tensor->size * sizeof(float));
    float *tmp_grad = malloc(tensor->size * sizeof(float));
    if (!tmp_data || !tmp_grad) {
        free(tmp_data);
        free(tmp_grad);
        return -1;
    }
    int rc = transpose_buffer(tensor->data, tmp_data, tensor->shape, tensor->ndim,
                              dim0, dim1, false);
    if (rc == 0) {
        rc = transpose_buffer(tensor->grad, tmp_grad, tensor->shape, tensor->ndim,
                              dim0, dim1, false);
    }
    if (rc != 0) {
        free(tmp_data);
        free(tmp_grad);
        return -1;
    }
    memcpy(tensor->data, tmp_data, tensor->size * sizeof(float));
    memcpy(tensor->grad, tmp_grad, tensor->size * sizeof(float));
    free(tmp_data);
    free(tmp_grad);

    size_t tmp = tensor->shape[dim0];
    tensor->shape[dim0] = tensor->shape[dim1];
    tensor->shape[dim1] = tmp;
    compute_strides(tensor);
    return 0;
}

static void transpose_grad_backward(Tensor *self) {
    Tensor *x = self->parents[0];
    if (!x->requires_grad) return;
    transpose_buffer(self->grad, x->grad, self->shape, self->ndim,
                     self->transpose_dim0, self->transpose_dim1, true);
}

Tensor *tensor_transpose_copy(const Tensor *tensor, const size_t dim0, const size_t dim1) {
    if (!tensor || dim0 >= tensor->ndim || dim1 >= tensor->ndim) return NULL;

    size_t *new_shape = malloc(tensor->ndim * sizeof(size_t));
    if (!new_shape) return NULL;
    memcpy(new_shape, tensor->shape, tensor->ndim * sizeof(size_t));
    size_t tmp = new_shape[dim0];
    new_shape[dim0] = new_shape[dim1];
    new_shape[dim1] = tmp;

    Tensor *out = tensor_empty(new_shape, tensor->ndim, tensor->requires_grad);
    free(new_shape);
    if (!out) return NULL;

    if (dim0 != dim1) {
        if (transpose_buffer(tensor->data, out->data, tensor->shape, tensor->ndim,
                             dim0, dim1, false) != 0 ||
            transpose_buffer(tensor->grad, out->grad, tensor->shape, tensor->ndim,
                             dim0, dim1, false) != 0) {
            tensor_free(out);
            return NULL;
        }
    } else {
        memcpy(out->data, tensor->data, tensor->size * sizeof(float));
        memcpy(out->grad, tensor->grad, tensor->size * sizeof(float));
    }

    if (tensor->requires_grad) {
        out->backward = transpose_grad_backward;
        out->transpose_dim0 = dim0;
        out->transpose_dim1 = dim1;
        tensor_attach_parent(out, (Tensor *)tensor);
    }
    return out;
}

int tensor_flatten(Tensor *tensor, const size_t start_dim, const size_t end_dim) {
    if (!tensor || start_dim > end_dim || end_dim >= tensor->ndim) return -1;
    if (start_dim == end_dim) return 0;

    size_t new_ndim = tensor->ndim - (end_dim - start_dim);
    size_t *new_shape = malloc(new_ndim * sizeof(size_t));
    size_t *new_strides = malloc(new_ndim * sizeof(size_t));
    if (!new_shape || !new_strides) {
        free(new_shape);
        free(new_strides);
        return -1;
    }

    size_t out_i = 0;
    for (size_t d = 0; d < start_dim; d++) new_shape[out_i++] = tensor->shape[d];
    size_t merged = 1;
    for (size_t d = start_dim; d <= end_dim; d++) merged *= tensor->shape[d];
    new_shape[out_i++] = merged;
    for (size_t d = end_dim + 1; d < tensor->ndim; d++) new_shape[out_i++] = tensor->shape[d];

    free(tensor->shape);
    free(tensor->strides);
    tensor->shape = new_shape;
    tensor->strides = new_strides;
    tensor->ndim = new_ndim;
    compute_strides(tensor);
    return 0;
}

Tensor *tensor_flatten_copy(const Tensor *tensor, const size_t start_dim, const size_t end_dim) {
    if (!tensor || start_dim > end_dim || end_dim >= tensor->ndim) return NULL;

    size_t new_ndim = tensor->ndim - (end_dim - start_dim);
    size_t *new_shape = malloc(new_ndim * sizeof(size_t));
    if (!new_shape) return NULL;

    size_t out_i = 0;
    for (size_t d = 0; d < start_dim; d++) new_shape[out_i++] = tensor->shape[d];
    size_t merged = 1;
    for (size_t d = start_dim; d <= end_dim; d++) merged *= tensor->shape[d];
    new_shape[out_i++] = merged;
    for (size_t d = end_dim + 1; d < tensor->ndim; d++) new_shape[out_i++] = tensor->shape[d];

    Tensor *out = tensor_create(new_shape, new_ndim, tensor->data, tensor->requires_grad);
    free(new_shape);
    if (!out) return NULL;
    memcpy(out->grad, tensor->grad, tensor->size * sizeof(float));
    if (tensor->requires_grad) {
        out->backward = reshape_grad_backward;
        tensor_attach_parent(out, (Tensor *)tensor);
    }
    return out;
}

Tensor *tensor_retain(Tensor *t) {
    if (t) t->refcount++;
    return t;
}

void tensor_free(Tensor *t) {
    if (!t) return;
    if (--t->refcount > 0) return;

    for (size_t i = 0; i < t->n_parents; i++) {
        tensor_free(t->parents[i]);
    }
    free(t->data);
    free(t->grad);
    free(t->shape);
    free(t->strides);
    free(t);
}

void tensor_zero_grad(Tensor *t) {
    if (t) memset(t->grad, 0, t->size * sizeof(float));
}

void tensor_attach_parent(Tensor *child, Tensor *parent) {
    assert(child && parent);
    assert(child->n_parents < 4);
    child->parents[child->n_parents++] = tensor_retain(parent);
}

typedef struct {
    Tensor **items;
    size_t len;
    size_t cap;
} TensorList;

static void list_push(TensorList *list, Tensor *t) {
    if (list->len == list->cap) {
        size_t cap = list->cap ? list->cap * 2 : 16;
        Tensor **items = realloc(list->items, cap * sizeof(*items));
        assert(items);
        list->items = items;
        list->cap = cap;
    }
    list->items[list->len++] = t;
}

static void dfs_visit(Tensor *t, TensorList *order) {
    if (!t || t->visited) return;
    t->visited = true;
    for (size_t i = 0; i < t->n_parents; i++) {
        dfs_visit(t->parents[i], order);
    }
    list_push(order, t);
}

void tensor_backward(Tensor *out) {
    if (!out || !out->requires_grad) return;

    TensorList order = {0};
    dfs_visit(out, &order);

    for (size_t i = 0; i < out->size; i++) {
        out->grad[i] = 1.0f;
    }

    for (size_t i = order.len; i-- > 0;) {
        Tensor *t = order.items[i];
        if (t->backward) t->backward(t);
    }
    for (size_t i = 0; i < order.len; i++) {
        order.items[i]->visited = false;
    }
    free(order.items);
}
