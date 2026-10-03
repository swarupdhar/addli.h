#ifndef ADDLI_H
#define ADDLI_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>

#define ADDLI_XSTR(a) #a
#define ADDLI_STR(a) ADDLI_XSTR(a)

#define ADDLI_PANIC(str)                                                       \
    do {                                                                       \
        fprintf(stderr,                                                        \
                "[PANIC] "                                                     \
                ADDLI_STR(__FILE__) ":" ADDLI_STR(__LINE__) " "                \
                str "\n");                                                     \
        exit(-1);                                                              \
    } while (0)

#ifndef ADDLI_CALLOC
#   define ADDLI_CALLOC calloc
#endif

#ifndef ADDLI_REALLOC
#   define ADDLI_REALLOC realloc
#endif

#ifndef ADDLI_FREE
#   define ADDLI_FREE free
#endif

#ifdef ADDLI_ENABLE_CHECKS
#   define ADDLI_CHECK_EXPR(...) __VA_ARGS__
#else
#   define ADDLI_CHECK_EXPR(...)
#endif

#endif


#ifdef ADDLI_IMPLEMENTATION
#endif

