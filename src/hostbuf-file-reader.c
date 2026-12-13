#include "plat.h"
#include "hostbuf-file-reader.h"
#include "thread-plat.h"
#include "xfer-file.h"

#define HOSTBUF_FILE_READER_WINDOW (64ULL * 1024ULL * 1024ULL)
#define LEAD_IN_THRESHOLD (HOSTBUF_FILE_READER_WINDOW - 16ULL * 1024ULL * 1024ULL)

void hostbuf_file_reader_reclaim_all_devctxs(void);

bool hostbuf_file_reader_init(void) {
    if (!g_devctx) {
        return false;
    }
    g_devctx->_hostbuf_file_reader_active = -1;
    g_devctx->_hostbuf_file_reader_lock = (void *)mutex_create();
    return g_devctx->_hostbuf_file_reader_lock != NULL;
}

static bool hostbuf_file_reader_record_slot(HostbufFileReaderSlot *slot, cudaStream_t stream) {
    if (!slot || !slot->offset) {
        return true;
    }
    if (!slot->event &&
        !CHECK_CU(cuEventCreate(&slot->event, CU_EVENT_DISABLE_TIMING))) {
        slot->event = NULL;
        return false;
    }
    if (!CHECK_CU(cuEventRecord(slot->event, (CUstream)stream))) {
        return false;
    }
    slot->has_event = true;
    return true;
}

static HostbufFileReaderSlot *hostbuf_file_reader_next(cudaStream_t stream) {
    HostbufFileReaderSlot *slot;

    g_devctx->_hostbuf_file_reader_active =
        (g_devctx->_hostbuf_file_reader_active + 1) % HOSTBUF_FILE_READER_SLOTS;
    slot = &g_devctx->_hostbuf_file_reader_slots[g_devctx->_hostbuf_file_reader_active];

    if (slot->buffer && slot->event && slot->has_event) {
        if (!CHECK_CU(cuEventSynchronize(slot->event))) {
            return NULL;
        }
        slot->has_event = false;
    }

    if (!slot->buffer &&
        !CHECK_CU_OOM_ERROR(cuMemAllocHost((void **)&slot->buffer, HOSTBUF_FILE_READER_WINDOW))) {
        return NULL;
    }

    if (!slot->event &&
        !CHECK_CU(cuEventCreate(&slot->event, CU_EVENT_DISABLE_TIMING))) {
        slot->event = NULL;
        return NULL;
    }

    slot->offset = 0;
    slot->stream = (CUstream)stream;
    return slot;
}

static bool hostbuf_file_transfer_locked(int device, uint64_t file_handle, uint64_t file_offset,
                                         uint64_t size, cudaStream_t stream,
                                         uint64_t device_ptr, bool mark_cold, bool write) {
    while (size) {
        HostbufFileReaderSlot *slot = g_devctx->_hostbuf_file_reader_active < 0 ? NULL :
            &g_devctx->_hostbuf_file_reader_slots[g_devctx->_hostbuf_file_reader_active];

        if (!slot || slot->stream != (CUstream)stream ||
            (slot->offset + size >= HOSTBUF_FILE_READER_WINDOW &&
             slot->offset >= LEAD_IN_THRESHOLD)) {
            if (!(slot = hostbuf_file_reader_next(stream))) {
                return false;
            }
        }

        size_t chunk = (size_t)MIN(size, HOSTBUF_FILE_READER_WINDOW - slot->offset);
        void *buffer = slot->buffer + slot->offset;

        if (!write && !xfer_file_read(file_handle, file_offset, buffer, chunk, mark_cold)) {
            log(AIMDO_LOG_ERROR, "%s: xfer_file_read failed handle=0x%llx offset=%llu size=%zu\n",
                __func__, (ull)file_handle, (ull)file_offset, chunk);
            if (slot->offset > 0) {
                g_devctx->_hostbuf_file_reader_active = -1;
            }
            return false;
        }

        CUresult copy_result = write ? cuMemcpyDtoHAsync(buffer, (CUdeviceptr)device_ptr, chunk, (CUstream)stream) :
                                      cuMemcpyHtoDAsync((CUdeviceptr)device_ptr, buffer, chunk, (CUstream)stream);
        if (!CHECK_CU(copy_result)) {
            log(AIMDO_LOG_ERROR, "%s: %s failed result=%d device_ptr=%p device=%d stream=%p size=%zu\n",
                __func__, write ? "cuMemcpyDtoHAsync" : "cuMemcpyHtoDAsync", (int)copy_result,
                (void *)(uintptr_t)device_ptr, device, (void *)stream, chunk);
            if (slot->offset > 0) {
                g_devctx->_hostbuf_file_reader_active = -1;
            }
            return false;
        }

        slot->offset += chunk;
        if (!hostbuf_file_reader_record_slot(slot, stream)) {
            g_devctx->_hostbuf_file_reader_active = -1;
            return false;
        }

        if (write) {
            CUresult sync_result = cuStreamSynchronize((CUstream)stream);
            if (!CHECK_CU(sync_result)) {
                log(AIMDO_LOG_ERROR, "%s: cuStreamSynchronize failed result=%d device_ptr=%p device=%d stream=%p size=%zu\n",
                    __func__, (int)sync_result, (void *)(uintptr_t)device_ptr, device, (void *)stream, chunk);
                return false;
            }
            if (!xfer_file_write(file_handle, file_offset, buffer, chunk)) {
                log(AIMDO_LOG_ERROR, "%s: xfer_file_write failed handle=0x%llx offset=%llu size=%zu\n",
                    __func__, (ull)file_handle, (ull)file_offset, chunk);
                return false;
            }
        }

        file_offset += chunk;
        device_ptr += chunk;
        size -= chunk;
    }

    return true;
}

static bool hostbuf_file_transfer(int device, uint64_t file_handle, uint64_t file_offset,
                                  uint64_t size, cudaStream_t stream,
                                  uint64_t device_ptr, bool mark_cold, bool write) {
    if (size == 0) {
        return true;
    }
    if (!device_ptr || device < 0 || !set_devctx_for_device(device)) {
        log(AIMDO_LOG_ERROR, "%s: input validation failed device_ptr=%p device=%d\n",
            __func__, (void *)(uintptr_t)device_ptr, device);
        return false;
    }

    Mutex lock = (Mutex)g_devctx->_hostbuf_file_reader_lock;
    if (!lock) {
        log(AIMDO_LOG_ERROR, "%s: hostbuf file reader lock not initialized for device=%d\n",
            __func__, device);
        return false;
    }

    mutex_lock(lock);
    bool ok = hostbuf_file_transfer_locked(device, file_handle, file_offset, size,
                                           stream, device_ptr, mark_cold, write);
    mutex_unlock(lock);
    return ok;
}

SHARED_EXPORT
bool hostbuf_file_reader_read(int device, uint64_t file_handle, uint64_t file_offset,
                              uint64_t size, cudaStream_t stream,
                              uint64_t device_ptr, bool mark_cold) {
    return hostbuf_file_transfer(device, file_handle, file_offset, size, stream, device_ptr, mark_cold, false);
}

static uint64_t hostbuf_file_reader_item_offset(uint64_t cur_offset, uint64_t file_offset,
                                                uint64_t size, bool mark_cold) {
    if (mark_cold &&
        (file_offset & XFER_FILE_ALIGN_MASK) == 0 &&
        (size & XFER_FILE_ALIGN_MASK) == 0) {
        return ALIGN_UP(cur_offset, XFER_FILE_ALIGN_SIZE);
    }
    return cur_offset;
}

SHARED_EXPORT
bool hostbuf_file_reader_read_batch(int device, uint64_t file_handle,
                                    const uint64_t *file_offsets, const uint64_t *sizes,
                                    const uint64_t *device_ptrs, size_t count,
                                    cudaStream_t stream, bool mark_cold) {
    if (count == 0) {
        return true;
    }
    if (device < 0 || !file_offsets || !sizes || !device_ptrs || !set_devctx_for_device(device)) {
        log(AIMDO_LOG_ERROR, "%s: input validation failed device=%d count=%zu\n",
            __func__, device, count);
        return false;
    }

    /* Pre-validate every item before reading or enqueueing any GPU work. */
    for (size_t k = 0; k < count; k++) {
        if (sizes[k] == 0) {
            continue;
        }
        if (!device_ptrs[k]) {
            log(AIMDO_LOG_ERROR, "%s: null device_ptr at index=%zu\n", __func__, k);
            return false;
        }
        if (file_offsets[k] > UINT64_MAX - sizes[k]) {
            log(AIMDO_LOG_ERROR, "%s: offset+size overflow at index=%zu offset=%llu size=%llu\n",
                __func__, k, (ull)file_offsets[k], (ull)sizes[k]);
            return false;
        }
    }

    Mutex lock = (Mutex)g_devctx->_hostbuf_file_reader_lock;
    if (!lock) {
        log(AIMDO_LOG_ERROR, "%s: hostbuf file reader lock not initialized for device=%d\n",
            __func__, device);
        return false;
    }

    mutex_lock(lock);
    bool ok = true;
    size_t i = 0;
    while (i < count) {
        if (sizes[i] == 0) {
            i++;
            continue;
        }
        if (sizes[i] > HOSTBUF_FILE_READER_WINDOW) {
            if (!hostbuf_file_transfer_locked(device, file_handle, file_offsets[i], sizes[i],
                                              stream, device_ptrs[i], mark_cold, false)) {
                ok = false;
                break;
            }
            i++;
            continue;
        }

        HostbufFileReaderSlot *slot = g_devctx->_hostbuf_file_reader_active < 0 ? NULL :
            &g_devctx->_hostbuf_file_reader_slots[g_devctx->_hostbuf_file_reader_active];
        uint64_t needed_offset = slot
            ? hostbuf_file_reader_item_offset(slot->offset, file_offsets[i], sizes[i], mark_cold)
            : 0;
        if (!slot || slot->stream != (CUstream)stream ||
            needed_offset > HOSTBUF_FILE_READER_WINDOW ||
            sizes[i] > HOSTBUF_FILE_READER_WINDOW - needed_offset) {
            if (!(slot = hostbuf_file_reader_next(stream))) {
                log(AIMDO_LOG_ERROR, "%s: failed to acquire staging slot stream=%p\n",
                    __func__, (void *)stream);
                ok = false;
                break;
            }
        }

        XferFileBatchItem batch_items[XFER_BATCH_MAX];
        uint64_t batch_dptrs[XFER_BATCH_MAX];
        uint64_t batch_end_offsets[XFER_BATCH_MAX];
        size_t batch_n = 0;
        uint64_t next_offset = slot->offset;

        while (i < count && batch_n < ARRAY_SIZE(batch_items)) {
            if (sizes[i] == 0) {
                i++;
                continue;
            }
            if (sizes[i] > HOSTBUF_FILE_READER_WINDOW) {
                break;
            }
            uint64_t item_offset = hostbuf_file_reader_item_offset(
                next_offset, file_offsets[i], sizes[i], mark_cold);
            if (item_offset > HOSTBUF_FILE_READER_WINDOW ||
                sizes[i] > HOSTBUF_FILE_READER_WINDOW - item_offset) {
                break;
            }
            batch_items[batch_n].offset = file_offsets[i];
            batch_items[batch_n].destination = slot->buffer + item_offset;
            batch_items[batch_n].size = (size_t)sizes[i];
            batch_dptrs[batch_n] = device_ptrs[i];
            next_offset = item_offset + sizes[i];
            batch_end_offsets[batch_n] = next_offset;
            batch_n++;
            i++;
        }

        if (!xfer_file_read_batch(file_handle, batch_items, batch_n, mark_cold)) {
            log(AIMDO_LOG_ERROR, "%s: xfer_file_read_batch failed handle=0x%llx batch_n=%zu\n",
                __func__, (ull)file_handle, batch_n);
            if (slot->offset > 0) {
                g_devctx->_hostbuf_file_reader_active = -1;
            }
            ok = false;
            break;
        }

        bool enqueued_any = false;
        for (size_t j = 0; j < batch_n; j++) {
            CUresult copy_result = cuMemcpyHtoDAsync((CUdeviceptr)batch_dptrs[j],
                                                     batch_items[j].destination,
                                                     batch_items[j].size,
                                                     (CUstream)stream);
            if (!CHECK_CU(copy_result)) {
                log(AIMDO_LOG_ERROR, "%s: cuMemcpyHtoDAsync failed result=%d idx=%zu size=%zu\n",
                    __func__, (int)copy_result, j, batch_items[j].size);
                ok = false;
                break;
            }
            slot->offset = batch_end_offsets[j];
            enqueued_any = true;
        }
        if (enqueued_any && !hostbuf_file_reader_record_slot(slot, stream)) {
            ok = false;
        }
        if (!ok) {
            if (slot->offset > 0) {
                g_devctx->_hostbuf_file_reader_active = -1;
            }
            break;
        }
    }

    mutex_unlock(lock);
    return ok;
}

SHARED_EXPORT
bool hostbuf_file_writer_write(int device, uint64_t file_handle, uint64_t file_offset,
                               uint64_t size, cudaStream_t stream, uint64_t device_ptr) {
    return hostbuf_file_transfer(device, file_handle, file_offset, size, stream, device_ptr, false, true);
}

static void hostbuf_file_reader_cleanup_locked(void) {
    for (unsigned i = 0; i < HOSTBUF_FILE_READER_SLOTS; i++) {
        HostbufFileReaderSlot *slot = &g_devctx->_hostbuf_file_reader_slots[i];

        if (slot->event) {
            if (slot->has_event) {
                CHECK_CU(cuEventSynchronize(slot->event));
            }
            CHECK_CU(cuEventDestroy(slot->event));
        }
        if (slot->buffer) {
            CHECK_CU(cuMemFreeHost(slot->buffer));
        }
    }
    memset(g_devctx->_hostbuf_file_reader_slots, 0,
           sizeof(g_devctx->_hostbuf_file_reader_slots));
    g_devctx->_hostbuf_file_reader_active = -1;
}

SHARED_EXPORT
void hostbuf_file_reader_cleanup(void) {
    if (!g_devctx) {
        return;
    }

    Mutex lock = (Mutex)g_devctx->_hostbuf_file_reader_lock;
    if (lock) {
        mutex_lock(lock);
    }
    hostbuf_file_reader_cleanup_locked();
    if (lock) {
        mutex_unlock(lock);
    }
}

void hostbuf_file_reader_destroy(void) {
    if (!g_devctx) {
        return;
    }

    Mutex lock = (Mutex)g_devctx->_hostbuf_file_reader_lock;
    if (lock) {
        mutex_lock(lock);
        hostbuf_file_reader_cleanup_locked();
        g_devctx->_hostbuf_file_reader_lock = NULL;
        mutex_unlock(lock);
        mutex_destroy(lock);
    } else {
        hostbuf_file_reader_cleanup_locked();
    }
}

SHARED_EXPORT
bool hostbuf_file_reader_reclaim(int device) {
    if (device < 0) {
        hostbuf_file_reader_reclaim_all_devctxs();
        return true;
    }
    if (!set_devctx_for_device(device)) {
        return false;
    }
    hostbuf_file_reader_cleanup();
    return true;
}
