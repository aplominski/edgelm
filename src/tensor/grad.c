#include <edgelm/tensor.h>

#include <stdlib.h>
#include <assert.h>
#include <string.h>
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
