#include "plat.h"

#define VBAR_PAGE_SIZE (32 << 20)

#define VBAR_GET_PAGE_NR(x) ((x) / VBAR_PAGE_SIZE)
#define VBAR_GET_PAGE_NR_UP(x) VBAR_GET_PAGE_NR((x) + VBAR_PAGE_SIZE - 1)

typedef struct ResidentPage {
    CUmemGenericAllocationHandle handle;
    uint32_t pin_count;
    size_t serial;
} ResidentPage;

typedef struct ModelVBAR {
    CUdeviceptr vbar;
    size_t nr_pages;
    size_t watermark;
    size_t watermark_cap;
    size_t watermark_limit;

    int device;

    void *higher;
    void *lower;

    size_t resident_count;
    uint64_t pageout_size;
    bool (*pageout_callback)(uint64_t offset, uint64_t size);

    ResidentPage residency_map[1]; /* Must be last! */
} ModelVBAR;

static inline void one_time_setup() {
    if (!highest_priority_p) {
        highest_priority_p = calloc(2, sizeof(*highest_priority_p));
        if (!highest_priority_p) {
            log(CRITICAL, "Host OOM\n");
            return;
        }
        lowest_priority_p = highest_priority_p + 1;
    }
    if (!highest_priority.lower) {
        assert(!lowest_priority.higher);
        highest_priority.lower = &lowest_priority;
        lowest_priority.higher = &highest_priority;
    }
}

SHARED_EXPORT
uint64_t vbars_analyze(void *devctx, bool only_dirty) {
    size_t calculated_total_vram = 0;

    set_devctx((AimdoContext *)devctx);

    one_time_setup();
    if (only_dirty && !vbars_dirty) {
        return 0;
    }
    vbars_dirty = false;
    log(DEBUG, "---------------- VBAR Usage ---------------\n")

    for (ModelVBAR *i = lowest_priority.higher; i && i != &highest_priority; i = i->higher) {
        size_t actual_resident_count = 0;

        for (size_t p = 0; p < i->nr_pages; p++) {
            ResidentPage *rp = &i->residency_map[p];

            if (rp->handle) {
                actual_resident_count++;

                if (p >= i->watermark) {
                    log(WARNING, "VBAR %p: Resident page %zu is ABOVE watermark %zu\n",
                        (void*)i, p, i->watermark);
                }

                if (rp->pin_count) {
                    log(WARNING, "VBAR %p: Page %zu pin_count=%u\n", (void*)i, p, rp->pin_count);
                }
            }
        }

        if (actual_resident_count != i->resident_count) {
            log(WARNING, "VBAR %p: resident_count sync error! Struct: %zu, Actual: %zu\n",
                (void*)i, i->resident_count, actual_resident_count);
        }

        calculated_total_vram += (actual_resident_count * VBAR_PAGE_SIZE);

        log(DEBUG, "VBAR %p: Actual Resident VRAM = %zu MB\n",
            (void*)i, (actual_resident_count * VBAR_PAGE_SIZE) / M);
    }

    log(DEBUG, "Total VRAM for VBARs: %zu MB\n", calculated_total_vram / M);
    return (uint64_t)calculated_total_vram;
}

/* -1: writeback failed, 0: retained, 1: freed. */
static inline int mod1(ModelVBAR *mv, size_t page_nr, bool do_free, bool do_unpin) {
    ResidentPage *rp = &mv->residency_map[page_nr];
    CUdeviceptr vaddr = mv->vbar + page_nr * VBAR_PAGE_SIZE;

    do_free = do_free && rp->handle && (do_unpin || rp->pin_count == 0);
    if (do_free) {
        if (mv->pageout_callback) {
            uint64_t offset = page_nr * VBAR_PAGE_SIZE;
            size_t size = MIN(VBAR_PAGE_SIZE, mv->pageout_size - offset);
            /* Also cover eviction while malloc-graph synchronization is paused. */
            if (!CHECK_CU(cuCtxSynchronize())) {
                return -1;
            }
            /* The owner saves complete tensors intersecting this range before unmapping. */
            if (!mv->pageout_callback(offset, size)) {
                return -1;
            }
        }
        CHECK_CU(cuMemUnmap(vaddr, VBAR_PAGE_SIZE));
        unmap_workaround(vaddr, VBAR_PAGE_SIZE);
        CHECK_CU(cuMemRelease(rp->handle));
        total_vram_usage -= VBAR_PAGE_SIZE;
        rp->handle = 0;
        mv->resident_count--;
    }
    if (do_unpin) {
        rp->pin_count = 0;
    }
    return do_free;
}

bool vbars_free(ssize_t size) {
    size_t pages_needed;
    bool dirty = false;
    bool sync = !malloc_graph_sync_paused();

    one_time_setup();
    vbars_dirty = true;

    if (size <= 0) {
        return true;
    }

    pages_needed = VBAR_GET_PAGE_NR_UP((size_t)size);

    for (ModelVBAR *i = lowest_priority.higher; pages_needed && i != &highest_priority;
         i = i->higher) {
        for (;pages_needed && i->watermark > i->watermark_limit; i->watermark--) {
            if (!dirty) {
                /* CUDA graph callers must pre-synchronize and pin every VBAR page
                 * referenced by the graph before allowing unsynchronized eviction.
                 */
                if (sync) {
                    CHECK_CU(cuCtxSynchronize());
                }
                dirty = true;
            }
            int freed = mod1(i, i->watermark - 1, true, false);
            if (freed < 0) {
                return false;
            }
            pages_needed -= freed;
        }
    }

    if (dirty && sync) {
        CHECK_CU(cuCtxSynchronize());
    }

    return true;
}

static inline size_t move_cursor_to_absent(ModelVBAR *mv, size_t cursor) {
    while (cursor < mv->watermark && mv->residency_map[cursor].handle) {
        cursor++;
    }
    return cursor;
}

static inline size_t spend_surplus_on_cursor(ModelVBAR *mv, size_t target, size_t cursor,
                                             ssize_t *surplus) {
    while (*surplus >= (ssize_t)VBAR_PAGE_SIZE && cursor < target && cursor < mv->watermark) {
        *surplus -= (ssize_t)VBAR_PAGE_SIZE;
        cursor = move_cursor_to_absent(mv, cursor + 1);
    }
    return cursor;
}

static bool vbars_free_for_vbar(ModelVBAR *mv, size_t target, ssize_t surplus) {
    size_t cursor = move_cursor_to_absent(mv, 0);
    bool synced = false;

    cursor = spend_surplus_on_cursor(mv, target, cursor, &surplus);

    for (ModelVBAR *i = lowest_priority.higher;
         ((cursor < target && cursor < mv->watermark) || surplus < 0) && i != &highest_priority;
         i = i->higher) {
        for (; ((cursor < target && cursor < mv->watermark) || surplus < 0) &&
               i->watermark > i->watermark_limit;
             i->watermark--) {
            ResidentPage *rp = &i->residency_map[i->watermark - 1];

            if (!synced && rp->handle && rp->pin_count == 0) {
                CHECK_CU(cuCtxSynchronize());
                synced = true;
            }
            int freed = mod1(i, i->watermark - 1, true, false);
            if (freed < 0) {
                return false;
            }
            if (freed) {
                surplus += (ssize_t)VBAR_PAGE_SIZE;
                cursor = spend_surplus_on_cursor(mv, target, cursor, &surplus);
            }
        }
    }

    if (synced) {
        CHECK_CU(cuCtxSynchronize());
    }
    return true;
}

static inline void remove_vbar(ModelVBAR *mv) {
    ((ModelVBAR *)mv->lower)->higher = mv->higher;
    ((ModelVBAR *)mv->higher)->lower = mv->lower;
}

static inline void insert_vbar(ModelVBAR *mv) {
    mv->lower = highest_priority.lower;
    ((ModelVBAR *)highest_priority.lower)->higher = mv;
    mv->higher = &highest_priority;
    highest_priority.lower = mv;
}

static inline void insert_vbar_last(ModelVBAR *mv) {
    mv->higher = lowest_priority.higher;
    ((ModelVBAR *)lowest_priority.higher)->lower = mv;
    mv->lower = &lowest_priority;
    lowest_priority.higher = mv;
}

/* The optional callback completes writeback before returning. No VBAR reentry. */
SHARED_EXPORT
void *vbar_allocate(void *devctx, uint64_t size, int device,
                    bool (*pageout_callback)(uint64_t, uint64_t)) {
    ModelVBAR *mv;

    set_devctx((AimdoContext *)devctx);

    one_time_setup();
    log_reset_shots();
    log(DEBUG, "%s (start): size=%zuM, device=%d\n", __func__, size / M, device);
    vbars_dirty = true;

    size_t nr_pages = VBAR_GET_PAGE_NR_UP(size);
    size_t nr_pages_max = VBAR_GET_PAGE_NR(vram_capacity);
    if (nr_pages_max < nr_pages) {
        nr_pages = nr_pages_max;
    }

    if (!(mv = calloc(1, sizeof(*mv) + nr_pages * sizeof(mv->residency_map[0])))) {
        log(CRITICAL, "Host OOM\n");
        return NULL;
    }

    mv->pageout_size = size;
    mv->pageout_callback = pageout_callback;
    size = (uint64_t)nr_pages * VBAR_PAGE_SIZE;

    /* FIXME: Do I care about alignment? Does Cuda just look after itself? */
    if (!CHECK_CU(cuMemAddressReserve(&mv->vbar, size, 0, 0, 0))) {
        log(AIMDO_LOG_ERROR, "Could not reseve Virtual Address space for VBAR\n");
        free(mv);
        return NULL;
    }

    mv->device = device;
    mv->nr_pages = mv->watermark = mv->watermark_cap = nr_pages;
    
    insert_vbar(mv);

    log(DEBUG, "%s (return): vbar=%p\n", __func__, (void *)mv);
    return mv;
}

SHARED_EXPORT
void vbar_set_watermark_limit(void *devctx, void *vbar, uint64_t size) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    set_devctx((AimdoContext *)devctx);

    log(DEBUG, "%s: size=%zu\n", __func__, size);
    mv->watermark_limit = VBAR_GET_PAGE_NR_UP(size);
}

SHARED_EXPORT
bool vbar_set_watermark(void *devctx, void *vbar, uint64_t size) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    size_t watermark = VBAR_GET_PAGE_NR_UP(size);

    set_devctx((AimdoContext *)devctx);

    log(DEBUG, "%s: size=%zu\n", __func__, size);
    vbars_dirty = true;

    if (watermark > mv->nr_pages) {
        watermark = mv->nr_pages;
    }

    if (watermark < mv->watermark) {
        CHECK_CU(cuCtxSynchronize());
        for (size_t page_nr = watermark; page_nr < mv->watermark; page_nr++) {
            if (mod1(mv, page_nr, true, false) < 0) {
                return false;
            }
        }
    }

    mv->watermark = mv->watermark_cap = watermark;
    return true;
}

SHARED_EXPORT
void vbars_reset_watermark_limits(void *devctx) {
    set_devctx((AimdoContext *)devctx);
    one_time_setup();
    log(VERBOSE, "%s\n", __func__);

    for (ModelVBAR *i = lowest_priority.higher; i && i != &highest_priority; i = i->higher) {
        i->watermark_limit = 0;
    }
}

SHARED_EXPORT
void vbar_prioritize(void *devctx, void *vbar, uint64_t clamp) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    set_devctx((AimdoContext *)devctx);
    malloc_async_clamp = clamp;

    log(DEBUG, "%s vbar=%p\n", __func__, vbar);
    vbars_dirty = true;

    log_reset_shots();

    remove_vbar(mv);
    insert_vbar(mv);

    mv->watermark = mv->watermark_cap = mv->nr_pages;
}

SHARED_EXPORT
void vbar_deprioritize(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    set_devctx((AimdoContext *)devctx);

    log(DEBUG, "%s vbar=%p\n", __func__, vbar);
    vbars_dirty = true;

    log_reset_shots();

    remove_vbar(mv);
    insert_vbar_last(mv);
}

SHARED_EXPORT
uint64_t vbar_get(void *devctx, void *vbar) {
    set_devctx((AimdoContext *)devctx);
    log(DEBUG, "%s vbar=%p\n", __func__, vbar);
    return (uint64_t)((ModelVBAR *)vbar)->vbar;
}

#define VBAR_FAULT_SUCCESS           0
#define VBAR_FAULT_OOM               1
#define VBAR_FAULT_ERROR             2

SHARED_EXPORT
int vbar_fault(void *devctx, void *vbar, uint64_t offset, uint64_t size, uint32_t *signature) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    int ret = VBAR_FAULT_SUCCESS;
    size_t signature_index = 0;
    bool miss_alloc_checked = false;
    bool deficit_polled = false;

    set_devctx((AimdoContext *)devctx);

    size_t page_end = VBAR_GET_PAGE_NR_UP(offset + size);

    log(VVERBOSE, "%s (start): offset=%lldk, size=%lldk\n", __func__, (ull)(offset / K), (ull)(size / K));
    vbars_dirty = true;

    /* Stopgap. If the we get a bad shared memory spike, collect it here on the next layer
     * as the allocator is unreliable as it may not actually be called reliably when you
     * really need to know you have spilled.
     */
    ssize_t spike_deficit = budget_deficit(0);
    if (spike_deficit > 0) {
        spike_deficit = budget_deficit_fresh(0);
        deficit_polled = true;
    }
    if (!vbars_free(spike_deficit)) {
        return VBAR_FAULT_ERROR;
    }

    if (page_end > mv->watermark) {
        if (page_end <= mv->watermark_cap) {
            size_t fault_start = VBAR_GET_PAGE_NR(offset);
            size_t fault_bytes = 0;
            for (size_t page_nr = fault_start; page_nr < page_end; page_nr++) {
                if (!mv->residency_map[page_nr].handle) {
                    fault_bytes += VBAR_PAGE_SIZE;
                }
            }
            ssize_t recover_deficit = deficit_polled ? budget_deficit(fault_bytes) : budget_deficit_fresh(fault_bytes);
            deficit_polled = true;
            if (recover_deficit <= 0) {
                log(DEBUG, "VBAR raising watermark from %zu to %zu pages\n", mv->watermark, page_end);
                mv->watermark = page_end;
            }
        }
        if (page_end > mv->watermark) {
            log(VVERBOSE, "VBAR Allocation is above watermark\n");
            return VBAR_FAULT_OOM;
        }
    }

    for (uint64_t page_nr = VBAR_GET_PAGE_NR(offset); page_nr < page_end; page_nr++) {
        CUresult err = CUDA_ERROR_OUT_OF_MEMORY;
        CUdeviceptr vaddr = mv->vbar + page_nr * VBAR_PAGE_SIZE;
        ResidentPage *rp = &mv->residency_map[page_nr];

        if (rp->handle) {
            signature[signature_index++] = rp->serial;
            continue;
        }

        if (!miss_alloc_checked) {
            if (!vbars_free_for_vbar(mv, page_end,
                                (ssize_t)vram_capacity -
                                ((ssize_t)(total_vram_usage +
                                           (page_end - page_nr) * VBAR_PAGE_SIZE) +
                                 (ssize_t)simple_vram_headroom))) {
                return VBAR_FAULT_ERROR;
            }
            miss_alloc_checked = true;

            if (page_end > mv->watermark) {
                log(DEBUG, "VBAR allocation cancelled due to allocation-check watermark reduction\n");
                return VBAR_FAULT_OOM;
            }
        }

        log(VERBOSE, "VBAR needs to allocate VRAM for page %d\n", (int)page_nr);

        ssize_t page_deficit = budget_deficit(VBAR_PAGE_SIZE);
        if (page_deficit > 0 && !deficit_polled) {
            page_deficit = budget_deficit_fresh(VBAR_PAGE_SIZE);
            deficit_polled = true;
        }
        if (page_deficit > 0 ||
            (err = three_stooges(vaddr, VBAR_PAGE_SIZE, mv->device, &rp->handle)) != CUDA_SUCCESS) {
            if (err != CUDA_ERROR_OUT_OF_MEMORY) {
                log(AIMDO_LOG_ERROR, "VRAM Allocation failed (non OOM)\n");
                return VBAR_FAULT_ERROR;
            }
            log(DEBUG, "VBAR allocator attempt exceeds available VRAM ...\n");
            if (!vbars_free(VBAR_PAGE_SIZE)) {
                return VBAR_FAULT_ERROR;
            }
            if (page_end > mv->watermark) {
                log(DEBUG, "VBAR allocation cancelled due to backup-free watermark reduction\n");
                return VBAR_FAULT_OOM;
            }
            if ((err = three_stooges(vaddr, VBAR_PAGE_SIZE, mv->device, &rp->handle)) != CUDA_SUCCESS) {
                log(AIMDO_LOG_ERROR, "VRAM Allocation failed\n");
                return VBAR_FAULT_ERROR;
            }
        }
        rp->serial++;
        signature[signature_index++] = rp->serial;
        mv->resident_count++;
    }

    /* We got our allocation */

    for (uint64_t page_nr = VBAR_GET_PAGE_NR(offset); page_nr < page_end; page_nr++) {
        ResidentPage *rp = &mv->residency_map[page_nr];
        rp->pin_count++;
    }

    log(VVERBOSE, "%s (return) %d\n", __func__, ret);
    return ret;
}

SHARED_EXPORT
bool vbar_unpin(void *devctx, void *vbar, uint64_t offset, uint64_t size) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    set_devctx((AimdoContext *)devctx);

    log(VVERBOSE, "%s (start): offset=%lldk, size=%lldk\n", __func__, (ull)(offset / K), (ull)(size / K));
    vbars_dirty = true;
    size_t page_end = VBAR_GET_PAGE_NR_UP(offset + size);

    if (page_end > mv->watermark) {
        CHECK_CU(cuCtxSynchronize());
    }

    for (uint64_t page_nr = VBAR_GET_PAGE_NR(offset); page_nr < page_end && page_nr < mv->nr_pages; page_nr++) {
        ResidentPage *rp = &mv->residency_map[page_nr];
        if (rp->pin_count) {
            rp->pin_count--;
        }
    }
    /* Release every consumer pin even if a subsequent writeback fails. */
    for (uint64_t page_nr = VBAR_GET_PAGE_NR(offset); page_nr < page_end && page_nr < mv->nr_pages; page_nr++) {
        if (mod1(mv, page_nr, page_nr >= mv->watermark, false) < 0) {
            return false;
        }
    }

    if (page_end > mv->watermark) {
        CHECK_CU(cuCtxSynchronize());
    }
    return true;
}

SHARED_EXPORT
void vbar_free(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    set_devctx((AimdoContext *)devctx);

    log(DEBUG, "%s: vbar=%p\n", __func__, vbar);
    vbars_dirty = true;

    CHECK_CU(cuCtxSynchronize());

    mv->pageout_callback = NULL; /* Destruction discards rather than pages out. */
    for (uint64_t page_nr = 0; page_nr < mv->nr_pages; page_nr++) {
        mod1(mv, page_nr, true, true);
    }
    remove_vbar(mv);
    CHECK_CU(cuMemAddressFree(mv->vbar, (size_t)mv->nr_pages * VBAR_PAGE_SIZE));
    CHECK_CU(cuCtxSynchronize());
    free(mv);
}

SHARED_EXPORT
size_t vbar_loaded_size(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    set_devctx((AimdoContext *)devctx);

    return mv->resident_count * VBAR_PAGE_SIZE;
}

SHARED_EXPORT
size_t vbar_get_nr_pages(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    set_devctx((AimdoContext *)devctx);
    return mv->nr_pages;
}

SHARED_EXPORT
size_t vbar_get_watermark(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    set_devctx((AimdoContext *)devctx);
    return mv->watermark;
}

SHARED_EXPORT
void vbar_get_residency(void *devctx, void *vbar, uint8_t *out, size_t max_pages) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    size_t n = mv->nr_pages < max_pages ? mv->nr_pages : max_pages;

    set_devctx((AimdoContext *)devctx);
    for (size_t i = 0; i < n; i++) {
        ResidentPage *rp = &mv->residency_map[i];
        /* bit 0: resident, bit 1: pinned */
        out[i] = (rp->handle ? 1 : 0) | (rp->pin_count ? 2 : 0);
    }
}

SHARED_EXPORT
int64_t vbar_free_memory(void *devctx, void *vbar, uint64_t size) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    size_t pages_to_free = VBAR_GET_PAGE_NR_UP(size);
    size_t pages_freed = 0;

    set_devctx((AimdoContext *)devctx);

    log(DEBUG, "%s (start): size=%lldk\n", __func__, (ull)size);
    vbars_dirty = true;

    CHECK_CU(cuCtxSynchronize());

    for (;pages_to_free && mv->watermark > mv->watermark_limit; mv->watermark--) {
        /* In theory we should never have pins here, but
         * respect pins if it really comes up.
         */
        int freed = mod1(mv, mv->watermark - 1, true, false);
        if (freed < 0) {
            return -1;
        }
        pages_to_free -= freed;
        pages_freed += freed;
    }

    CHECK_CU(cuCtxSynchronize());

    return (int64_t)pages_freed * VBAR_PAGE_SIZE;
}
