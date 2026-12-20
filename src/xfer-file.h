#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define XFER_FILE_CHUNK_SIZE (2U * 1024 * 1024)
#define XFER_FILE_APPEND_OFFSET UINT64_MAX

typedef uint64_t XferFileHandle;

bool xfer_file_init(void);
void xfer_file_cleanup(void);
bool xfer_file_read(XferFileHandle file_handle, uint64_t offset, void *destination,
                    size_t size, bool mark_cold);
SHARED_EXPORT
bool xfer_file_write(XferFileHandle file_handle, uint64_t offset, void *source,
                     size_t size);
bool xfer_file_read_at(XferFileHandle file_handle, XferFileHandle original_file_handle,
                       uint64_t offset, void *destination, size_t size, bool mark_cold, bool overlapped);
bool xfer_file_write_at(XferFileHandle file_handle, XferFileHandle original_file_handle,
                        uint64_t offset, void *source, size_t size, bool overlapped);
XferFileHandle xfer_file_dup_handle(XferFileHandle file_handle, bool write, bool *overlapped);
void xfer_file_close_dup_handle(XferFileHandle orig, XferFileHandle dup);
void xfer_file_plat_init(void);
void xfer_file_plat_cleanup(void);
