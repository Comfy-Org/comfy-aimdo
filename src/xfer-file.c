#include "plat.h"
#include "thread-plat.h"
#include "xfer-file.h"

#if defined(_WIN32) || defined(_WIN64)
#define XFER_FILE_THREADS 16
#else
#define XFER_FILE_THREADS 8
#endif
#define XFER_FILE_QUEUE_CAP 256

typedef struct XferFileWait {
    Mutex mutex;
    CondVar condvar;
    size_t pending;
    bool failed;
} XferFileWait;

typedef struct {
    XferFileHandle file_handle;
    XferFileHandle original_file_handle;
    uint64_t offset;
    uint8_t *destination;
    size_t size;
    bool mark_cold;
    bool write;
    bool overlapped;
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
    (void)arg;
    XferFileTask task;
    bool ok;

    while (xfer_file_task_pop(&g_xfer_file_reader, &task)) {
        ok = task.write ? xfer_file_write_at(task.file_handle, task.original_file_handle,
                                              task.offset, task.destination,
                                             task.size, task.overlapped) :
                          xfer_file_read_at(task.file_handle, task.original_file_handle,
                                            task.offset, task.destination,
                                            task.size, task.mark_cold, task.overlapped);
        mutex_lock(task.wait->mutex);
        task.wait->failed = !ok || task.wait->failed;
        if (--task.wait->pending == 0) {
            condvar_signal(task.wait->condvar);
        }
        mutex_unlock(task.wait->mutex);
    }
    return 0;
}

static bool xfer_file_transfer(XferFileHandle file_handle, uint64_t offset, void *destination,
                               size_t size, bool mark_cold, bool write) {
    if (size <= XFER_FILE_CHUNK_SIZE) {
        return write ? xfer_file_write_at(file_handle, file_handle, offset, destination, size, false) :
                       xfer_file_read_at(file_handle, file_handle, offset, destination, size, mark_cold, false);
    }

    size_t num_tasks = (size + XFER_FILE_CHUNK_SIZE - 1) / XFER_FILE_CHUNK_SIZE;
    XferFileHandle transfer_handle;
    bool overlapped = false;
    transfer_handle = xfer_file_dup_handle(file_handle, write, &overlapped);
#if defined(_WIN32) || defined(_WIN64)
    if (write && (transfer_handle == file_handle || offset == XFER_FILE_APPEND_OFFSET)) {
        bool ok = xfer_file_write_at(transfer_handle, file_handle, offset, destination, size, overlapped);

        xfer_file_close_dup_handle(file_handle, transfer_handle);
        return ok;
    }
#endif
    XferFileWait wait = {
        .mutex = mutex_create(),
        .condvar = condvar_create(),
        .pending = num_tasks,
    };
    bool ok = false;

    if (!wait.mutex || !wait.condvar) {
        log(AIMDO_LOG_ERROR, "%s: failed to allocate wait resources size=%zu\n", __func__, size);
        goto cleanup;
    }
    for (size_t done = 0; done < size; done += XFER_FILE_CHUNK_SIZE) {
        XferFileTask task = {
            .file_handle = transfer_handle,
            .original_file_handle = file_handle,
            .offset = offset + done,
            .destination = (uint8_t *)destination + done,
            .size = MIN(XFER_FILE_CHUNK_SIZE, size - done),
            .mark_cold = mark_cold,
            .write = write,
            .overlapped = overlapped,
            .wait = &wait,
        };

        mutex_lock(g_xfer_file_reader.mutex);
        while (g_xfer_file_reader.count == XFER_FILE_QUEUE_CAP) {
            condvar_wait(g_xfer_file_reader.has_space, g_xfer_file_reader.mutex);
        }
        g_xfer_file_reader.tasks[g_xfer_file_reader.tail] = task;
        g_xfer_file_reader.tail = (g_xfer_file_reader.tail + 1) % XFER_FILE_QUEUE_CAP;
        g_xfer_file_reader.count++;
        condvar_signal(g_xfer_file_reader.has_items);
        mutex_unlock(g_xfer_file_reader.mutex);
    }
    mutex_lock(wait.mutex);
    while (wait.pending != 0) {
        condvar_wait(wait.condvar, wait.mutex);
    }
    mutex_unlock(wait.mutex);
    ok = !wait.failed;
    if (!ok) {
        log(AIMDO_LOG_ERROR, "%s: worker failed handle=0x%llx offset=%llu size=%zu\n",
            __func__, (ull)file_handle, (ull)offset, size);
    }
cleanup:
    xfer_file_close_dup_handle(file_handle, transfer_handle);
    condvar_destroy(wait.condvar);
    mutex_destroy(wait.mutex);
    return ok;
}

bool xfer_file_read(XferFileHandle file_handle, uint64_t offset, void *destination,
                    size_t size, bool mark_cold) {
    return xfer_file_transfer(file_handle, offset, destination, size, mark_cold, false);
}

SHARED_EXPORT
bool xfer_file_write(XferFileHandle file_handle, uint64_t offset, void *source, size_t size) {
    return xfer_file_transfer(file_handle, offset, source, size, false, true);
}

bool xfer_file_init(void) {
    memset(&g_xfer_file_reader, 0, sizeof(g_xfer_file_reader));
    xfer_file_plat_init();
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
    condvar_destroy(g_xfer_file_reader.has_space);
    condvar_destroy(g_xfer_file_reader.has_items);
    mutex_destroy(g_xfer_file_reader.mutex);
    memset(&g_xfer_file_reader, 0, sizeof(g_xfer_file_reader));
    xfer_file_plat_cleanup();
}
