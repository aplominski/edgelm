#include <edgelm/tensor.h>
#include <edgelm/ops.h>

Tensor *tensor_linear(Tensor *x, Tensor *weight, Tensor *bias ) {
    Tensor *mm = tensor_matmul(x, weight);
    Tensor *out = tensor_add(mm, bias);
    tensor_free(mm);

    return out;
}
