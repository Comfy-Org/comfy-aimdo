#include "plat.h"
#include "thread-plat.h"
#include "xfer-file.h"

#define XFER_FILE_THREADS 8
#define XFER_FILE_CHUNK_SIZE (2U * M)
#define XFER_FILE_QUEUE_CAP 256

typedef struct XferFileWait {
    Mutex mutex;
    CondVar condvar;
    size_t pending;
    bool failed;
} XferFileWait;

typedef struct {
    XferFileContext *ctx;
    uint64_t offset;
    uint8_t *destination;
    size_t size;
    XferFileWait *wait;
} XferFileTask;

typedef struct {
    Mutex mutex;
    CondVar has_items;
    CondVar has_space;

    Thread threads[XFER_FILE_THREADS];
    XferFileTask tasks[XFER_FILE_QUEUE_CAP];

    unsigned head;
    unsigned tail;
    unsigned count;

    bool stop;
} XferFileReader;

static XferFileReader g_xfer_file_reader;

#if defined(_WIN32) || defined(_WIN64)
static DWORD g_wait_fls = FLS_OUT_OF_INDEXES;
#endif

static void xfer_file_wait_destroy(void *ptr) {
    XferFileWait *w = (XferFileWait *)ptr;

    if (!w) {
        return;
    }
    condvar_destroy(w->condvar);
    mutex_destroy(w->mutex);
    free(w);
}

#if defined(_WIN32) || defined(_WIN64)
static VOID WINAPI xfer_file_wait_fls_dtor(PVOID ptr) {
    xfer_file_wait_destroy(ptr);
}
#endif

static XferFileWait *xfer_file_get_wait(size_t pending, bool *owned_wait) {
    XferFileWait *w = NULL;
#if defined(_WIN32) || defined(_WIN64)
    bool use_tls = false;
#endif

    *owned_wait = false;
#if defined(_WIN32) || defined(_WIN64)
    if (g_wait_fls != FLS_OUT_OF_INDEXES) {
        use_tls = true;
        w = (XferFileWait *)FlsGetValue(g_wait_fls);
    }
#endif
    if (!w) {
        w = (XferFileWait *)calloc(1, sizeof(*w));
        if (!w) {
            return NULL;
        }
        w->mutex = mutex_create();
        w->condvar = condvar_create();
        if (!w->mutex || !w->condvar) {
            xfer_file_wait_destroy(w);
            return NULL;
        }
#if defined(_WIN32) || defined(_WIN64)
        if (use_tls) {
            if (!FlsSetValue(g_wait_fls, w)) {
                xfer_file_wait_destroy(w);
                return NULL;
            }
        } else {
            *owned_wait = true;
        }
#else
        *owned_wait = true;
#endif
    }
    w->pending = pending;
    w->failed = false;
    return w;
}

static bool xfer_file_task_pop(XferFileReader *reader, XferFileTask *task) {
    mutex_lock(reader->mutex);
    while (reader->count == 0 && !reader->stop) {
        condvar_wait(reader->has_items, reader->mutex);
    }
    if (reader->count == 0) {
        mutex_unlock(reader->mutex);
        return false;
    }
    *task = reader->tasks[reader->head];
    reader->head = (reader->head + 1) % XFER_FILE_QUEUE_CAP;
    reader->count--;
    condvar_signal(reader->has_space);
    mutex_unlock(reader->mutex);
    return true;
}

static THREAD_FUNC xfer_file_worker(void *arg) {
    XferFileTask task;
    bool ok;

    (void)arg;
    while (xfer_file_task_pop(&g_xfer_file_reader, &task)) {
        ok = task.ctx->write
            ? xfer_file_write_at_ctx(task.ctx, task.offset, task.destination, task.size)
            : xfer_file_read_at_ctx(task.ctx, task.offset, task.destination, task.size);
        mutex_lock(task.wait->mutex);
        task.wait->failed = !ok || task.wait->failed;
        if (--task.wait->pending == 0) {
            condvar_signal(task.wait->condvar);
        }
        mutex_unlock(task.wait->mutex);
    }
    return 0;
}

static void xfer_file_enqueue_batch(const XferFileTask *tasks, size_t n) {
    size_t pushed = 0;

    mutex_lock(g_xfer_file_reader.mutex);
    while (pushed < n) {
        while (g_xfer_file_reader.count == XFER_FILE_QUEUE_CAP) {
            condvar_wait(g_xfer_file_reader.has_space, g_xfer_file_reader.mutex);
        }
        size_t batch = 0;
        while (pushed < n && g_xfer_file_reader.count < XFER_FILE_QUEUE_CAP) {
            g_xfer_file_reader.tasks[g_xfer_file_reader.tail] = tasks[pushed++];
            g_xfer_file_reader.tail = (g_xfer_file_reader.tail + 1) % XFER_FILE_QUEUE_CAP;
            g_xfer_file_reader.count++;
            batch++;
        }
        if (batch == 1) {
            condvar_signal(g_xfer_file_reader.has_items);
        } else if (batch > 1) {
            condvar_broadcast(g_xfer_file_reader.has_items);
        }
    }
    mutex_unlock(g_xfer_file_reader.mutex);
}

static bool xfer_file_wait_complete(XferFileWait *wait) {
    mutex_lock(wait->mutex);
    while (wait->pending != 0) {
        condvar_wait(wait->condvar, wait->mutex);
    }
    mutex_unlock(wait->mutex);
    return !wait->failed;
}

static bool xfer_file_transfer_batch(XferFileHandle file_handle, const XferFileBatchItem *items,
                                     size_t count, bool mark_cold, bool write) {
    size_t total_chunks = 0;
    size_t single_idx = 0;
    bool any_aligned = false;

    if (count == 0) {
        return true;
    }
    if (!items) {
        log(AIMDO_LOG_ERROR, "%s: null items pointer count=%zu\n", __func__, count);
        return false;
    }

    for (size_t i = 0; i < count; i++) {
        size_t sz = items[i].size;
        if (sz == 0) {
            continue;
        }
        if (!items[i].destination) {
            log(AIMDO_LOG_ERROR, "%s: null destination at index=%zu size=%zu\n", __func__, i, sz);
            return false;
        }
        if (items[i].offset > UINT64_MAX - (uint64_t)sz) {
            log(AIMDO_LOG_ERROR, "%s: offset+size overflow at index=%zu offset=%llu size=%zu\n",
                __func__, i, (ull)items[i].offset, sz);
            return false;
        }
        size_t item_chunks = 1 + (sz - 1) / XFER_FILE_CHUNK_SIZE;
        if (item_chunks > SIZE_MAX - total_chunks) {
            log(AIMDO_LOG_ERROR, "%s: chunk count overflow count=%zu\n", __func__, count);
            return false;
        }
        total_chunks += item_chunks;
        single_idx = i;
        if (!write && mark_cold &&
            (items[i].offset & XFER_FILE_ALIGN_MASK) == 0 &&
            ((uint64_t)sz & XFER_FILE_ALIGN_MASK) == 0 &&
            (((uintptr_t)items[i].destination) & XFER_FILE_ALIGN_MASK) == 0) {
            any_aligned = true;
        }
    }
    if (total_chunks == 0) {
        return true;
    }

    XferFileContext ctx;
    xfer_file_ctx_init(&ctx, file_handle, mark_cold, write, any_aligned, total_chunks > 1);

    if (total_chunks == 1) {
        bool ok = write
            ? xfer_file_write_at_ctx(&ctx, items[single_idx].offset,
                                     items[single_idx].destination, items[single_idx].size)
            : xfer_file_read_at_ctx(&ctx, items[single_idx].offset,
                                    items[single_idx].destination, items[single_idx].size);
        xfer_file_ctx_cleanup(&ctx);
        return ok;
    }

    bool owned_wait = false;
    XferFileWait *wait = xfer_file_get_wait(total_chunks, &owned_wait);
    if (!wait) {
        log(AIMDO_LOG_ERROR, "%s: failed to allocate wait resources count=%zu\n", __func__, count);
        xfer_file_ctx_cleanup(&ctx);
        return false;
    }

    XferFileTask batch_tasks[XFER_BATCH_MAX];
    size_t batch_n = 0;
    for (size_t i = 0; i < count; i++) {
        size_t sz = items[i].size;
        for (size_t done = 0; done < sz; ) {
            size_t chunk = MIN((size_t)XFER_FILE_CHUNK_SIZE, sz - done);
            batch_tasks[batch_n++] = (XferFileTask){
                .ctx = &ctx,
                .offset = items[i].offset + (uint64_t)done,
                .destination = (uint8_t *)items[i].destination + done,
                .size = chunk,
                .wait = wait,
            };
            if (batch_n == ARRAY_SIZE(batch_tasks)) {
                xfer_file_enqueue_batch(batch_tasks, batch_n);
                batch_n = 0;
            }
            done += chunk;
        }
    }
    if (batch_n > 0) {
        xfer_file_enqueue_batch(batch_tasks, batch_n);
    }

    bool ok = xfer_file_wait_complete(wait);
    if (owned_wait) {
        xfer_file_wait_destroy(wait);
    }
    xfer_file_ctx_cleanup(&ctx);

    if (!ok) {
        log(AIMDO_LOG_ERROR, "%s: %s worker failed handle=0x%llx count=%zu\n",
            __func__, write ? "write" : "read", (ull)file_handle, count);
    }
    return ok;
}

bool xfer_file_read_batch(XferFileHandle file_handle, const XferFileBatchItem *items,
                          size_t count, bool mark_cold) {
    return xfer_file_transfer_batch(file_handle, items, count, mark_cold, false);
}

bool xfer_file_read(XferFileHandle file_handle, uint64_t offset, void *destination,
                    size_t size, bool mark_cold) {
    XferFileBatchItem item = {
        .offset = offset,
        .destination = destination,
        .size = size,
    };
    return xfer_file_transfer_batch(file_handle, &item, 1, mark_cold, false);
}

SHARED_EXPORT
bool xfer_file_write(XferFileHandle file_handle, uint64_t offset, void *source, size_t size) {
    XferFileBatchItem item = {
        .offset = offset,
        .destination = source,
        .size = size,
    };
    return xfer_file_transfer_batch(file_handle, &item, 1, false, true);
}

bool xfer_file_init(void) {
    memset(&g_xfer_file_reader, 0, sizeof(g_xfer_file_reader));
    xfer_file_plat_init();

#if defined(_WIN32) || defined(_WIN64)
    if (g_wait_fls == FLS_OUT_OF_INDEXES) {
        g_wait_fls = FlsAlloc(xfer_file_wait_fls_dtor);
        if (g_wait_fls == FLS_OUT_OF_INDEXES) {
            xfer_file_cleanup();
            return false;
        }
    }
#endif

    g_xfer_file_reader.mutex = mutex_create();
    g_xfer_file_reader.has_items = condvar_create();
    g_xfer_file_reader.has_space = condvar_create();
    if (!g_xfer_file_reader.mutex || !g_xfer_file_reader.has_items || !g_xfer_file_reader.has_space) {
        xfer_file_cleanup();
        return false;
    }
    for (size_t i = 0; i < XFER_FILE_THREADS; i++) {
        if (!thread_create(&g_xfer_file_reader.threads[i], xfer_file_worker, NULL)) {
            xfer_file_cleanup();
            return false;
        }
    }

    return true;
}

void xfer_file_cleanup(void) {
    if (g_xfer_file_reader.mutex) {
        mutex_lock(g_xfer_file_reader.mutex);
        g_xfer_file_reader.stop = true;
        if (g_xfer_file_reader.has_items) {
            condvar_broadcast(g_xfer_file_reader.has_items);
        }
        mutex_unlock(g_xfer_file_reader.mutex);
    }
    for (size_t i = 0; i < XFER_FILE_THREADS; i++) {
        if (g_xfer_file_reader.threads[i]) {
            thread_join(g_xfer_file_reader.threads[i]);
        }
    }
#if defined(_WIN32) || defined(_WIN64)
    if (g_wait_fls != FLS_OUT_OF_INDEXES) {
        FlsFree(g_wait_fls);
        g_wait_fls = FLS_OUT_OF_INDEXES;
    }
#endif
    xfer_file_plat_cleanup();
    condvar_destroy(g_xfer_file_reader.has_space);
    condvar_destroy(g_xfer_file_reader.has_items);
    mutex_destroy(g_xfer_file_reader.mutex);
    memset(&g_xfer_file_reader, 0, sizeof(g_xfer_file_reader));
}
