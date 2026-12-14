#include "plat.h"
#include "hostbuf-file-reader.h"
#include "thread-plat.h"
#include "xfer-file.h"

#define HOSTBUF_FILE_READER_WINDOW (64ULL * 1024ULL * 1024ULL)
#define LEAD_IN_THRESHOLD (HOSTBUF_FILE_READER_WINDOW - 16ULL * 1024ULL * 1024ULL)

bool hostbuf_file_reader_reclaim_all_devctxs(void);

bool hostbuf_file_reader_init(void) {
    if (!g_devctx) {
        return false;
    }
    g_devctx->_hostbuf_file_reader_active = -1;
    g_devctx->_hostbuf_file_reader_cursor = 0;
    g_devctx->_hostbuf_file_reader_primary_ctx = NULL;
    g_devctx->_hostbuf_file_reader_lock = (void *)mutex_create();
    return g_devctx->_hostbuf_file_reader_lock != NULL;
}

static bool hostbuf_file_reader_slot_ready(const HostbufFileReaderSlot *slot) {
    return slot && !slot->quarantined && slot->buffer && slot->event;
}

static bool hostbuf_file_reader_record_slot(HostbufFileReaderSlot *slot, cudaStream_t stream) {
    if (!slot || !slot->offset) {
        return true;
    }
    if (!slot->event &&
        !CHECK_CU(cuEventCreate(&slot->event, CU_EVENT_DISABLE_TIMING))) {
        slot->event = NULL;
        goto fail_record;
    }
    if (!CHECK_CU(cuEventRecord(slot->event, (CUstream)stream))) {
        goto fail_record;
    }
    slot->has_event = true;
    return true;

fail_record:
    log(AIMDO_LOG_ERROR,
        "%s: failed to record completion event on stream=%p; synchronizing stream\n",
        __func__, (void *)stream);
    if (CHECK_CU(cuStreamSynchronize((CUstream)stream))) {
        slot->has_event = false;
        slot->offset = 0;
    } else {
        log(AIMDO_LOG_ERROR,
            "%s: cuStreamSynchronize failed on stream=%p; quarantining staging slot\n",
            __func__, (void *)stream);
        slot->quarantined = true;
        slot->has_event = false;
    }
    return false;
}

static HostbufFileReaderSlot *hostbuf_file_reader_next(cudaStream_t stream) {
    int start = g_devctx->_hostbuf_file_reader_cursor % HOSTBUF_FILE_READER_SLOTS;
    if (start < 0) {
        start = 0;
    }

    for (unsigned attempt = 0; attempt < HOSTBUF_FILE_READER_SLOTS; attempt++) {
        int idx = (start + (int)attempt) % HOSTBUF_FILE_READER_SLOTS;
        HostbufFileReaderSlot *slot = &g_devctx->_hostbuf_file_reader_slots[idx];

        if (slot->quarantined) {
            continue;
        }

        if (slot->has_event) {
            if (!slot->event || !CHECK_CU(cuEventSynchronize(slot->event))) {
                log(AIMDO_LOG_ERROR,
                    "%s: cuEventSynchronize failed on slot %d; quarantining staging slot\n",
                    __func__, idx);
                slot->quarantined = true;
                if (g_devctx->_hostbuf_file_reader_active == idx) {
                    g_devctx->_hostbuf_file_reader_active = -1;
                }
                g_devctx->_hostbuf_file_reader_cursor = (idx + 1) % HOSTBUF_FILE_READER_SLOTS;
                return NULL;
            }
            slot->has_event = false;
        }

        uint8_t *buffer = slot->buffer;
        bool allocated_buffer = false;
        if (!buffer) {
            if (!CHECK_CU_OOM_ERROR(cuMemAllocHost((void **)&buffer, HOSTBUF_FILE_READER_WINDOW)) ||
                !buffer) {
                return NULL;
            }
            allocated_buffer = true;
        }

        CUevent event = slot->event;
        if (!event) {
            if (!CHECK_CU(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING)) || !event) {
                if (allocated_buffer) {
                    CHECK_CU(cuMemFreeHost(buffer));
                }
                return NULL;
            }
        }

        slot->buffer = buffer;
        slot->event = event;
        slot->offset = 0;
        slot->stream = (CUstream)stream;
        slot->has_event = false;

        g_devctx->_hostbuf_file_reader_active = idx;
        g_devctx->_hostbuf_file_reader_cursor = (idx + 1) % HOSTBUF_FILE_READER_SLOTS;
        return slot;
    }

    log(AIMDO_LOG_ERROR, "%s: all %d staging slots are quarantined\n",
        __func__, HOSTBUF_FILE_READER_SLOTS);
    return NULL;
}

static bool hostbuf_file_transfer_locked(int device, uint64_t file_handle, uint64_t file_offset,
                                         uint64_t size, cudaStream_t stream,
                                         uint64_t device_ptr, bool mark_cold, bool write) {
    while (size) {
        HostbufFileReaderSlot *slot = g_devctx->_hostbuf_file_reader_active < 0 ? NULL :
            &g_devctx->_hostbuf_file_reader_slots[g_devctx->_hostbuf_file_reader_active];

        if (!hostbuf_file_reader_slot_ready(slot) ||
            slot->stream != (CUstream)stream ||
            (size >= HOSTBUF_FILE_READER_WINDOW - slot->offset &&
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
                g_devctx->_hostbuf_file_reader_active = -1;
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
    if (!device_ptr || device < 0 ||
        file_offset > UINT64_MAX - size ||
        device_ptr > UINT64_MAX - size) {
        log(AIMDO_LOG_ERROR,
            "%s: input validation failed device_ptr=%p device=%d offset=%llu size=%llu\n",
            __func__, (void *)(uintptr_t)device_ptr, device, (ull)file_offset, (ull)size);
        return false;
    }

    AimdoContext *prev_devctx = g_devctx;
    if (!set_devctx_for_device(device)) {
        set_devctx(prev_devctx);
        log(AIMDO_LOG_ERROR, "%s: unknown device=%d\n", __func__, device);
        return false;
    }

    Mutex lock = (Mutex)g_devctx->_hostbuf_file_reader_lock;
    if (!lock) {
        set_devctx(prev_devctx);
        log(AIMDO_LOG_ERROR, "%s: hostbuf file reader lock not initialized for device=%d\n",
            __func__, device);
        return false;
    }

    mutex_lock(lock);
    AimdoDeviceCtxGuard ctx_guard;
    bool ok = false;
    if (aimdo_device_ctx_enter(device, &g_devctx->_hostbuf_file_reader_primary_ctx, &ctx_guard)) {
        ok = hostbuf_file_transfer_locked(device, file_handle, file_offset, size,
                                          stream, device_ptr, mark_cold, write);
        aimdo_device_ctx_leave(&ctx_guard);
    } else {
        log(AIMDO_LOG_ERROR, "%s: failed to establish GPU context for device=%d\n",
            __func__, device);
    }
    mutex_unlock(lock);
    set_devctx(prev_devctx);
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
    if (device < 0 || !file_offsets || !sizes || !device_ptrs) {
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
        if (device_ptrs[k] > UINT64_MAX - sizes[k]) {
            log(AIMDO_LOG_ERROR, "%s: device_ptr+size overflow at index=%zu device_ptr=%p size=%llu\n",
                __func__, k, (void *)(uintptr_t)device_ptrs[k], (ull)sizes[k]);
            return false;
        }
    }

    AimdoContext *prev_devctx = g_devctx;
    if (!set_devctx_for_device(device)) {
        set_devctx(prev_devctx);
        log(AIMDO_LOG_ERROR, "%s: unknown device=%d\n", __func__, device);
        return false;
    }

    Mutex lock = (Mutex)g_devctx->_hostbuf_file_reader_lock;
    if (!lock) {
        set_devctx(prev_devctx);
        log(AIMDO_LOG_ERROR, "%s: hostbuf file reader lock not initialized for device=%d\n",
            __func__, device);
        return false;
    }

    mutex_lock(lock);
    AimdoDeviceCtxGuard ctx_guard;
    if (!aimdo_device_ctx_enter(device, &g_devctx->_hostbuf_file_reader_primary_ctx, &ctx_guard)) {
        log(AIMDO_LOG_ERROR, "%s: failed to establish GPU context for device=%d\n",
            __func__, device);
        mutex_unlock(lock);
        set_devctx(prev_devctx);
        return false;
    }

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
        bool slot_ok = hostbuf_file_reader_slot_ready(slot);
        uint64_t needed_offset = slot_ok
            ? hostbuf_file_reader_item_offset(slot->offset, file_offsets[i], sizes[i], mark_cold)
            : 0;
        if (!slot_ok || slot->stream != (CUstream)stream ||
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
            if (slot->offset > 0 || slot->quarantined) {
                g_devctx->_hostbuf_file_reader_active = -1;
            }
            break;
        }
    }

    aimdo_device_ctx_leave(&ctx_guard);
    mutex_unlock(lock);
    set_devctx(prev_devctx);
    return ok;
}

SHARED_EXPORT
bool hostbuf_file_writer_write(int device, uint64_t file_handle, uint64_t file_offset,
                               uint64_t size, cudaStream_t stream, uint64_t device_ptr) {
    return hostbuf_file_transfer(device, file_handle, file_offset, size, stream, device_ptr, false, true);
}

static bool hostbuf_file_reader_cleanup_locked(void) {
    bool has_live_resources = false;
    bool has_quarantined = false;

    for (unsigned i = 0; i < HOSTBUF_FILE_READER_SLOTS; i++) {
        HostbufFileReaderSlot *slot = &g_devctx->_hostbuf_file_reader_slots[i];
        if (slot->quarantined) {
            has_quarantined = true;
        } else if (slot->buffer || slot->event || slot->has_event) {
            has_live_resources = true;
        }
    }

    if (!has_live_resources) {
        g_devctx->_hostbuf_file_reader_active = -1;
        g_devctx->_hostbuf_file_reader_cursor = 0;
        if (!has_quarantined) {
            aimdo_device_ctx_release_cached(g_devctx->_device_id,
                                            &g_devctx->_hostbuf_file_reader_primary_ctx);
            return true;
        }
        return false;
    }

    AimdoDeviceCtxGuard ctx_guard;
    if (!aimdo_device_ctx_enter(g_devctx->_device_id,
                                &g_devctx->_hostbuf_file_reader_primary_ctx,
                                &ctx_guard)) {
        log(AIMDO_LOG_ERROR,
            "%s: failed to establish GPU context for device=%d during cleanup\n",
            __func__, g_devctx->_device_id);
        return false;
    }

    bool all_clean = !has_quarantined;
    for (unsigned i = 0; i < HOSTBUF_FILE_READER_SLOTS; i++) {
        HostbufFileReaderSlot *slot = &g_devctx->_hostbuf_file_reader_slots[i];

        if (slot->quarantined) {
            all_clean = false;
            continue;
        }

        if (slot->has_event) {
            if (!slot->event || !CHECK_CU(cuEventSynchronize(slot->event))) {
                log(AIMDO_LOG_ERROR,
                    "%s: cuEventSynchronize failed on slot %u; quarantining in-flight staging buffer\n",
                    __func__, i);
                slot->quarantined = true;
                all_clean = false;
                continue;
            }
            slot->has_event = false;
        }

        if (slot->event) {
            if (!CHECK_CU(cuEventDestroy(slot->event))) {
                all_clean = false;
            }
            slot->event = NULL;
        }
        if (slot->buffer) {
            if (!CHECK_CU(cuMemFreeHost(slot->buffer))) {
                all_clean = false;
            }
            slot->buffer = NULL;
        }
        slot->offset = 0;
        slot->stream = NULL;
    }

    g_devctx->_hostbuf_file_reader_active = -1;
    g_devctx->_hostbuf_file_reader_cursor = 0;

    aimdo_device_ctx_leave(&ctx_guard);

    if (all_clean) {
        aimdo_device_ctx_release_cached(g_devctx->_device_id,
                                        &g_devctx->_hostbuf_file_reader_primary_ctx);
    }
    return all_clean;
}

bool hostbuf_file_reader_cleanup_current(void) {
    if (!g_devctx) {
        return false;
    }

    Mutex lock = (Mutex)g_devctx->_hostbuf_file_reader_lock;
    if (lock) {
        mutex_lock(lock);
    }
    bool ok = hostbuf_file_reader_cleanup_locked();
    if (lock) {
        mutex_unlock(lock);
    }
    return ok;
}

SHARED_EXPORT
void hostbuf_file_reader_cleanup(void) {
    (void)hostbuf_file_reader_cleanup_current();
}

void hostbuf_file_reader_destroy(void) {
    if (!g_devctx) {
        return;
    }

    Mutex lock = (Mutex)g_devctx->_hostbuf_file_reader_lock;
    if (lock) {
        mutex_lock(lock);
        (void)hostbuf_file_reader_cleanup_locked();
        g_devctx->_hostbuf_file_reader_lock = NULL;
        mutex_unlock(lock);
        mutex_destroy(lock);
    } else {
        (void)hostbuf_file_reader_cleanup_locked();
    }
}

SHARED_EXPORT
bool hostbuf_file_reader_reclaim(int device) {
    if (device < 0) {
        return hostbuf_file_reader_reclaim_all_devctxs();
    }
    AimdoContext *prev_devctx = g_devctx;
    if (!set_devctx_for_device(device)) {
        set_devctx(prev_devctx);
        return false;
    }
    bool ok = hostbuf_file_reader_cleanup_current();
    set_devctx(prev_devctx);
    return ok;
}
