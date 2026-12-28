EdgeLM was created as an open-source library for training and inferring AI/ML systems on edge devices. Currently, I have managed to implement only the linear layer, BatchNorm1D normalizations and ReLU/SiLU/Swish activations. The library is written in C, if you find any errors, please create an issue.

The code is available under the BSD-3-Clause license (see: LICENSE file). The project is built using the CMake tool. To build and run the example, type:
```bash

mkdir build && cd build
cmake .. && make
./example_mlp

```
> The current release is still in the testing/preview phase. Treat this version as pre-alpha!
### FAQ
1. *Will there be GPU support?* No. This library is intended to contain CPU support only.
2. *What is the future of development?* Currently, I am planning convolutional operations (Conv1D and Conv2D) along with pooling layers (MaxPool, AvgPool). In the future, I will probably optimize the current code.
3. *Why is there no checkpoint save!??* Currently, there is no checkpointing implemented because I want to do it right - avoiding vulnerabilities or memory leaks (typical C moment!). Probably, this will be the first update.
4. *Will there be a C++-API available?" Yes, in the next updates I will release an OOP API for C++. I intend to do it as a header-only front-end to the C-API.

### Examples
Currently, I am sharing one example - MLP learning XOR. The code can be found in ```examples/example_mlp.c```.

Have a nice day!
