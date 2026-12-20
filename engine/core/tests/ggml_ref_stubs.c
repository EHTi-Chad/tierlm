/* Link stubs for gguf_diff --ggml: ggml.c and gguf.cpp refer to these backend calls, which reading a GGUF header
   never reaches. Linking ggml's backend files instead would pull in its device registry. Aborts if ever called. */
#include <stdio.h>
#include <stdlib.h>
static void never(const char* f) { fprintf(stderr, "gguf_diff --ggml: %s called (not expected)\n", f); abort(); }
void ggml_backend_tensor_get(void) { never("ggml_backend_tensor_get"); }
void ggml_backend_tensor_set(void) { never("ggml_backend_tensor_set"); }
void ggml_backend_tensor_memset(void) { never("ggml_backend_tensor_memset"); }
int ggml_backend_buffer_get_usage(void) { never("ggml_backend_buffer_get_usage"); return 0; }
