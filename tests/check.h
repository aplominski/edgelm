#ifndef EDGELM_TEST_CHECK_H
#define EDGELM_TEST_CHECK_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int GOOD = 0;
static int BAD = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            BAD++; break;                                                    \
        }; GOOD++;   \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                    \
    do {                                                                         \
        float _a = (a);                                                          \
        float _b = (b);                                                          \
        if (fabsf(_a - _b) > (tol)) {                                            \
            fprintf(stderr, "FAIL %s:%d: %f != %f (tol %f)\n", __FILE__,         \
                    __LINE__, (double)_a, (double)_b, (double)(tol));            \
            BAD++; break;                                                               \
        }; GOOD++;                                                                 \
    } while (0)

#define PRINT_SUMMARY() do {                                        \
        printf("Test summary for: %s\n", __FILE__);                     \
        printf("Tests passed: %d/%d\n", GOOD, (GOOD) + (BAD));          \
        if ((BAD) > 0) {                                                  \
        printf("Tests failed: %d/%d\n", (BAD), (GOOD) + (BAD)); exit(1);     \
        }                                                             \
    } while (0)
#endif /* EDGELM_TEST_CHECK_H */
