#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define XFER_FILE_ALIGN_SIZE 4096ULL
#define XFER_FILE_ALIGN_MASK (XFER_FILE_ALIGN_SIZE - 1ULL)
#define XFER_BATCH_MAX 64
#define XFER_RAM_POLL_MS 250ULL

typedef uint64_t XferFileHandle;

typedef struct XferFileBatchItem {
    uint64_t offset;
    void *destination;
    size_t size;
} XferFileBatchItem;

typedef struct XferFileContext {
    XferFileHandle orig_handle;
    XferFileHandle aux_handle;
    XferFileHandle direct_handle;
    bool do_dontneed;
    bool write;
    volatile long direct_unsupported;
} XferFileContext;

bool xfer_file_init(void);
void xfer_file_cleanup(void);
void xfer_file_plat_init(void);
void xfer_file_plat_cleanup(void);

SHARED_EXPORT
void xfer_file_set_cold_policy(int force_cold, uint64_t avail_mib);

void xfer_file_ctx_init(XferFileContext *ctx, XferFileHandle file_handle,
                        bool mark_cold, bool write, bool want_direct_open,
                        bool want_async_open);
void xfer_file_ctx_cleanup(XferFileContext *ctx);

bool xfer_file_read(XferFileHandle file_handle, uint64_t offset, void *destination,
                    size_t size, bool mark_cold);
bool xfer_file_read_batch(XferFileHandle file_handle, const XferFileBatchItem *items,
                          size_t count, bool mark_cold);
SHARED_EXPORT
bool xfer_file_write(XferFileHandle file_handle, uint64_t offset, void *source,
                     size_t size);

bool xfer_file_read_at_ctx(XferFileContext *ctx, uint64_t offset, void *destination,
                           size_t size);
bool xfer_file_write_at_ctx(XferFileContext *ctx, uint64_t offset, void *source,
                            size_t size);
bool xfer_file_read_at(XferFileHandle file_handle, uint64_t offset, void *destination,
                       size_t size, bool mark_cold);
bool xfer_file_write_at(XferFileHandle file_handle, uint64_t offset, void *source,
                        size_t size);
