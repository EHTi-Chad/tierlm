// Where a tensor lives and how big it is, by our own code: sizes and number types, memory in RAM and on a card, reading and writing a tensor, and
// what a device says of itself. The things keep the shapes ggml gives them (ggml_tensor, ggml_backend_buffer...), because the graphs of the models
// not moved yet read them; none of ggml's code runs here. TIERLM_OWN_BUF=0: ggml's functions; =2: ours, every size and type compared with ggml's.
#pragma once
#include "ggml-backend.h"
#include <cstddef>
#include <cstdint>

struct ggml_backend_buffer_i;

namespace tierlm::tmem {

typedef ggml_backend_buffer_type_t Kind;                                 // a kind of memory: RAM, pinned RAM, a card's
typedef ggml_backend_buffer_t Place;                                     // a piece of it

// number types and sizes
int64_t type_block(ggml_type t);                                         // numbers a block
size_t type_bytes(ggml_type t);                                          // bytes a block
bool type_packed(ggml_type t);                                           // a block format
const char* type_name(ggml_type t);
size_t row_bytes(ggml_type t, int64_t n);
size_t bytes(const ggml_tensor* t);
int64_t count(const ggml_tensor* t);
const char* name(const ggml_tensor* t);
bool unpack(ggml_type t, const void* from, float* to, int64_t n);           // n numbers of a row (whole blocks) as floats; false: a type that can't be read

// kinds
Kind ram();
const char* kind_name(Kind k);
size_t kind_align(Kind k);
size_t kind_bytes(Kind k, const ggml_tensor* t);                         // what t takes there, padding included
bool kind_is_host(Kind k);                                               // the processor reads it directly
ggml_backend_dev_t kind_device(Kind k);
Place kind_alloc(Kind k, size_t n);                                      // nullptr: no room

// places
Place place_make(Kind k, const ggml_backend_buffer_i& how, void* context, size_t n);
Place place_over(void* p, size_t n);                                     // RAM that is there already (a mapped file); not freed
void place_free(Place p);
void* place_base(Place p);
size_t place_size(Place p);
Kind place_kind(Place p);
bool place_is_host(Place p);
const char* place_name(Place p);
size_t place_bytes(Place p, const ggml_tensor* t);
void place_usage(Place p, ggml_backend_buffer_usage u);
void place_clear(Place p, uint8_t v);
Place place_all(Kind k, ggml_tensor** ts, int n);                        // the tensors one after another in one new piece; nullptr: no room, or nothing to place
void fill_place(Place p, ggml_tensor** ts, int n);                       // the same in a piece that is there (stops the program if they don't fit)

// a tensor's numbers
ggml_status put(Place p, ggml_tensor* t, void* at);
ggml_status put_view(ggml_tensor* t);
void write(ggml_tensor* t, const void* from, size_t off, size_t n);
void read(const ggml_tensor* t, void* to, size_t off, size_t n);
void fill(ggml_tensor* t, uint8_t v, size_t off, size_t n);
void write_async(ggml_backend_t b, ggml_tensor* t, const void* from, size_t off, size_t n);
void read_async(ggml_backend_t b, const ggml_tensor* t, void* to, size_t off, size_t n);

// the list of devices: ours, then whatever ggml found by itself (Vulkan, several cards, one-program builds)
void dev_add(ggml_backend_reg_t maker);
void dev_add_theirs();                                                   // what ggml's own list has and ours hasn't
size_t dev_count();
ggml_backend_dev_t dev_get(size_t i);
ggml_backend_dev_t dev_by_name(const char* name);                        // capitals don't matter; nullptr: none
ggml_backend_dev_t dev_by_type(enum ggml_backend_dev_type t);            // the first of that type

// devices, and their queues
const char* dev_name(ggml_backend_dev_t d);
const char* dev_about(ggml_backend_dev_t d);
void dev_memory(ggml_backend_dev_t d, size_t* free, size_t* total);
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t d);
Kind dev_kind(ggml_backend_dev_t d);
Kind dev_host_kind(ggml_backend_dev_t d);
ggml_backend_t dev_start(ggml_backend_dev_t d, const char* params);
ggml_backend_reg_t dev_maker(ggml_backend_dev_t d);
const char* maker_name(ggml_backend_reg_t r);
void* maker_function(ggml_backend_reg_t r, const char* name);
const char* queue_name(ggml_backend_t b);
ggml_backend_dev_t queue_device(ggml_backend_t b);
Kind queue_kind(ggml_backend_t b);
void queue_wait(ggml_backend_t b);
void queue_free(ggml_backend_t b);

} // namespace tierlm::tmem
