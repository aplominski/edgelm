#include "edgelm/tensor.h"

#include <assert.h>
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
