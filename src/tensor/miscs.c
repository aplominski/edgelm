#include <edgelm/tensor.h>
#include <stdlib.h>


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
