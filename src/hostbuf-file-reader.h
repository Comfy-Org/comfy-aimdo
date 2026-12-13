#pragma once

#include "plat.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

SHARED_EXPORT
bool hostbuf_file_reader_read(int device, uint64_t file_handle, uint64_t file_offset,
                              uint64_t size, cudaStream_t stream,
                              uint64_t device_ptr, bool mark_cold);

SHARED_EXPORT
bool hostbuf_file_reader_read_batch(int device, uint64_t file_handle,
                                    const uint64_t *file_offsets, const uint64_t *sizes,
                                    const uint64_t *device_ptrs, size_t count,
                                    cudaStream_t stream, bool mark_cold);

SHARED_EXPORT
bool hostbuf_file_writer_write(int device, uint64_t file_handle, uint64_t file_offset,
                               uint64_t size, cudaStream_t stream, uint64_t device_ptr);

SHARED_EXPORT
void hostbuf_file_reader_cleanup(void);

SHARED_EXPORT
bool hostbuf_file_reader_reclaim(int device);
