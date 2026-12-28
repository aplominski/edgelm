#ifndef EDGELM_TEST_CHECK_H
#define EDGELM_TEST_CHECK_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                    \
    do {                                                                         \
        float _a = (a);                                                          \
        float _b = (b);                                                          \
        if (fabsf(_a - _b) > (tol)) {                                            \
            fprintf(stderr, "FAIL %s:%d: %f != %f (tol %f)\n", __FILE__,         \
                    __LINE__, (double)_a, (double)_b, (double)(tol));            \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

#endif /* EDGELM_TEST_CHECK_H */
