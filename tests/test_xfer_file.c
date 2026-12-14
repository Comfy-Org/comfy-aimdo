#define _GNU_SOURCE

#include "plat.h"
#include "hostbuf-file-reader.h"
#include "xfer-file.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994
#endif

static bool is_tmpfs_fd(int fd) {
    struct statfs sfs;
    return fstatfs(fd, &sfs) == 0 && (unsigned long)sfs.f_type == (unsigned long)TMPFS_MAGIC;
}

/* ---- Minimal mock CUDA/devctx harness for CPU-only hostbuf tests ---- */
AimdoCudaDispatch g_cuda;
static AimdoContext g_mock_devctxs[2];
_Thread_local AimdoContext *g_devctx = &g_mock_devctxs[0];

static int g_mock_htod_calls = 0;
static int g_mock_dtoh_calls = 0;
static int g_mock_stream_sync_calls = 0;
static int g_mock_ctx_sync_calls = 0;
static int g_mock_alloc_host_calls = 0;
static int g_mock_free_host_calls = 0;
static int g_mock_event_create_calls = 0;
static int g_mock_event_destroy_calls = 0;
static int g_mock_event_record_calls = 0;
static int g_mock_event_sync_calls = 0;
static int g_mock_ctx_push_calls = 0;
static int g_mock_ctx_pop_calls = 0;
static int g_mock_primary_retain_calls = 0;
static int g_mock_primary_release_calls = 0;
static int g_mock_hip_set_device_calls = 0;

static int g_mock_fail_alloc_host = 0;
static int g_mock_fail_event_create = 0;
static int g_mock_fail_event_record = 0;
static int g_mock_fail_event_sync = 0;
static int g_mock_fail_stream_sync = 0;
static CUevent g_mock_fail_sync_event = NULL;

static uintptr_t g_mock_next_event_id = 0x1000;
static int g_mock_ctx_stack[16];
static int g_mock_ctx_depth = 0; /* 0 = no current context */
static int g_mock_primary_refcount[2] = {0, 0};
static int g_mock_last_alloc_dev = -1;
static int g_mock_last_event_create_dev = -1;
static int g_mock_last_event_record_dev = -1;
static int g_mock_last_event_sync_dev = -1;
static int g_mock_last_htod_dev = -1;
static int g_mock_last_free_dev = -1;

static const void *g_mock_last_htod_src = NULL;
static uintptr_t g_mock_htod_srcs[256];
static size_t g_mock_htod_src_count = 0;

static int mock_current_device(void) {
    return g_mock_ctx_depth > 0 ? g_mock_ctx_stack[g_mock_ctx_depth - 1] : -1;
}

static void mock_set_current_device_stack(int dev) {
    if (dev < 0) {
        g_mock_ctx_depth = 0;
    } else {
        g_mock_ctx_depth = 1;
        g_mock_ctx_stack[0] = dev;
    }
}

bool set_devctx_for_device(int device) {
    if (device < 0 || device >= 2) {
        set_devctx(NULL);
        return false;
    }
    set_devctx(&g_mock_devctxs[device]);
    return true;
}

bool hostbuf_file_reader_init(void);
bool hostbuf_file_reader_cleanup_current(void);
void hostbuf_file_reader_destroy(void);

bool hostbuf_file_reader_reclaim_all_devctxs(void) {
    AimdoContext *prev = g_devctx;
    bool all_ok = true;
    for (int i = 0; i < 2; i++) {
        set_devctx(&g_mock_devctxs[i]);
        if (!hostbuf_file_reader_cleanup_current()) {
            all_ok = false;
        }
    }
    set_devctx(prev);
    return all_ok;
}

static CUresult CUDAAPI mock_cuGetErrorString(CUresult error, const char **pStr) {
    (void)error;
    *pStr = "mock_error";
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuDeviceGet(CUdevice *device, int ordinal) {
    if (!device || ordinal < 0 || ordinal >= 2) {
        return CUDA_ERROR_UNKNOWN;
    }
    *device = (CUdevice)ordinal;
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuCtxGetDevice(CUdevice *device) {
    if (!device || g_mock_ctx_depth <= 0) {
        return CUDA_ERROR_UNKNOWN;
    }
    *device = (CUdevice)g_mock_ctx_stack[g_mock_ctx_depth - 1];
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    if (!pctx || dev < 0 || dev >= 2) {
        return CUDA_ERROR_UNKNOWN;
    }
    g_mock_primary_retain_calls++;
    g_mock_primary_refcount[dev]++;
    *pctx = (CUcontext)(uintptr_t)(0xC000 + (uintptr_t)dev);
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuDevicePrimaryCtxRelease(CUdevice dev) {
    if (dev < 0 || dev >= 2 || g_mock_primary_refcount[dev] <= 0) {
        return CUDA_ERROR_UNKNOWN;
    }
    g_mock_primary_release_calls++;
    g_mock_primary_refcount[dev]--;
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuCtxPushCurrent(CUcontext ctx) {
    uintptr_t raw = (uintptr_t)ctx;
    if (raw < 0xC000 || raw >= 0xC002 || g_mock_ctx_depth >= (int)ARRAY_SIZE(g_mock_ctx_stack)) {
        return CUDA_ERROR_UNKNOWN;
    }
    g_mock_ctx_push_calls++;
    g_mock_ctx_stack[g_mock_ctx_depth++] = (int)(raw - 0xC000);
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuCtxPopCurrent(CUcontext *pctx) {
    if (g_mock_ctx_depth <= 0) {
        return CUDA_ERROR_UNKNOWN;
    }
    g_mock_ctx_pop_calls++;
    int dev = g_mock_ctx_stack[--g_mock_ctx_depth];
    if (pctx) {
        *pctx = (CUcontext)(uintptr_t)(0xC000 + (uintptr_t)dev);
    }
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_hipSetDevice(int deviceId) {
    if (deviceId < 0 || deviceId >= 2) {
        return CUDA_ERROR_UNKNOWN;
    }
    g_mock_hip_set_device_calls++;
    mock_set_current_device_stack(deviceId);
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuMemAllocHost(void **pp, size_t bytesize) {
    g_mock_alloc_host_calls++;
    g_mock_last_alloc_dev = mock_current_device();
    if (g_mock_fail_alloc_host > 0) {
        g_mock_fail_alloc_host--;
        *pp = NULL;
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (posix_memalign(pp, 4096, bytesize) != 0) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    memset(*pp, 0, bytesize);
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuMemFreeHost(void *p) {
    g_mock_free_host_calls++;
    g_mock_last_free_dev = mock_current_device();
    free(p);
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuEventCreate(CUevent *phEvent, unsigned int flags) {
    (void)flags;
    g_mock_event_create_calls++;
    g_mock_last_event_create_dev = mock_current_device();
    if (g_mock_fail_event_create > 0) {
        g_mock_fail_event_create--;
        *phEvent = NULL;
        return CUDA_ERROR_UNKNOWN;
    }
    *phEvent = (CUevent)(g_mock_next_event_id++);
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuEventDestroy(CUevent hEvent) {
    (void)hEvent;
    g_mock_event_destroy_calls++;
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuEventRecord(CUevent hEvent, CUstream hStream) {
    (void)hEvent;
    (void)hStream;
    g_mock_event_record_calls++;
    g_mock_last_event_record_dev = mock_current_device();
    if (g_mock_fail_event_record > 0) {
        g_mock_fail_event_record--;
        return CUDA_ERROR_UNKNOWN;
    }
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuEventSynchronize(CUevent hEvent) {
    g_mock_event_sync_calls++;
    g_mock_last_event_sync_dev = mock_current_device();
    if (g_mock_fail_sync_event && hEvent == g_mock_fail_sync_event) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (g_mock_fail_event_sync > 0) {
        g_mock_fail_event_sync--;
        return CUDA_ERROR_UNKNOWN;
    }
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuMemcpyHtoDAsync(CUdeviceptr dst, const void *src,
                                               size_t bytes, CUstream hStream) {
    (void)hStream;
    g_mock_last_htod_dev = mock_current_device();
    memcpy((void *)(uintptr_t)dst, src, bytes);
    g_mock_htod_calls++;
    g_mock_last_htod_src = src;
    if (g_mock_htod_src_count < ARRAY_SIZE(g_mock_htod_srcs)) {
        g_mock_htod_srcs[g_mock_htod_src_count++] = (uintptr_t)src;
    }
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuMemcpyDtoHAsync(void *dst, CUdeviceptr src,
                                               size_t bytes, CUstream hStream) {
    (void)hStream;
    memcpy(dst, (const void *)(uintptr_t)src, bytes);
    g_mock_dtoh_calls++;
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuStreamSynchronize(CUstream hStream) {
    (void)hStream;
    g_mock_stream_sync_calls++;
    if (g_mock_fail_stream_sync > 0) {
        g_mock_fail_stream_sync--;
        return CUDA_ERROR_UNKNOWN;
    }
    return CUDA_SUCCESS;
}

static CUresult CUDAAPI mock_cuCtxSynchronize(void) {
    g_mock_ctx_sync_calls++;
    return CUDA_SUCCESS;
}

static void reset_mock_faults_and_counters(void) {
    g_mock_htod_calls = 0;
    g_mock_dtoh_calls = 0;
    g_mock_stream_sync_calls = 0;
    g_mock_ctx_sync_calls = 0;
    g_mock_alloc_host_calls = 0;
    g_mock_free_host_calls = 0;
    g_mock_event_create_calls = 0;
    g_mock_event_destroy_calls = 0;
    g_mock_event_record_calls = 0;
    g_mock_event_sync_calls = 0;
    g_mock_ctx_push_calls = 0;
    g_mock_ctx_pop_calls = 0;
    g_mock_primary_retain_calls = 0;
    g_mock_primary_release_calls = 0;
    g_mock_hip_set_device_calls = 0;
    g_mock_fail_alloc_host = 0;
    g_mock_fail_event_create = 0;
    g_mock_fail_event_record = 0;
    g_mock_fail_event_sync = 0;
    g_mock_fail_stream_sync = 0;
    g_mock_fail_sync_event = NULL;
    g_mock_htod_src_count = 0;
    g_mock_last_alloc_dev = -1;
    g_mock_last_event_create_dev = -1;
    g_mock_last_event_record_dev = -1;
    g_mock_last_event_sync_dev = -1;
    g_mock_last_htod_dev = -1;
    g_mock_last_free_dev = -1;
}

static void init_mock_cuda(void) {
    for (int i = 0; i < 2; i++) {
        if (g_mock_devctxs[i]._hostbuf_file_reader_lock) {
            set_devctx(&g_mock_devctxs[i]);
            hostbuf_file_reader_destroy();
        }
    }
    memset(&g_cuda, 0, sizeof(g_cuda));
    memset(g_mock_devctxs, 0, sizeof(g_mock_devctxs));
    g_mock_primary_refcount[0] = 0;
    g_mock_primary_refcount[1] = 0;
    g_mock_next_event_id = 0x1000;
    reset_mock_faults_and_counters();
    mock_set_current_device_stack(0);

    for (int i = 0; i < 2; i++) {
        g_mock_devctxs[i]._device_id = i;
        set_devctx(&g_mock_devctxs[i]);
        assert(hostbuf_file_reader_init());
    }
    set_devctx(&g_mock_devctxs[0]);

    g_cuda.p_cuGetErrorString = mock_cuGetErrorString;
    g_cuda.p_cuDeviceGet = mock_cuDeviceGet;
    g_cuda.p_cuCtxGetDevice = mock_cuCtxGetDevice;
    g_cuda.p_cuDevicePrimaryCtxRetain = mock_cuDevicePrimaryCtxRetain;
    g_cuda.p_cuDevicePrimaryCtxRelease = mock_cuDevicePrimaryCtxRelease;
    g_cuda.p_cuCtxPushCurrent = mock_cuCtxPushCurrent;
    g_cuda.p_cuCtxPopCurrent = mock_cuCtxPopCurrent;
    g_cuda.p_cuMemAllocHost = mock_cuMemAllocHost;
    g_cuda.p_cuMemFreeHost = mock_cuMemFreeHost;
    g_cuda.p_cuEventCreate = mock_cuEventCreate;
    g_cuda.p_cuEventDestroy = mock_cuEventDestroy;
    g_cuda.p_cuEventRecord = mock_cuEventRecord;
    g_cuda.p_cuEventSynchronize = mock_cuEventSynchronize;
    g_cuda.p_cuMemcpyHtoDAsync = mock_cuMemcpyHtoDAsync;
    g_cuda.p_cuMemcpyDtoHAsync = mock_cuMemcpyDtoHAsync;
    g_cuda.p_cuStreamSynchronize = mock_cuStreamSynchronize;
    g_cuda.p_cuCtxSynchronize = mock_cuCtxSynchronize;
}

/* ---- Helpers ---- */
#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

static int count_open_fds(void) {
    DIR *d = opendir("/proc/self/fd");
    if (!d) {
        return -1;
    }
    int count = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] != '.') {
            count++;
        }
    }
    closedir(d);
    return count;
}

static int create_pattern_file(char *tmpl, size_t size, uint8_t seed) {
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    uint8_t *buf = malloc(size);
    CHECK(buf != NULL);
    for (size_t i = 0; i < size; i++) {
        buf[i] = (uint8_t)((i * 31 + seed) & 0xff);
    }
    size_t written = 0;
    while (written < size) {
        ssize_t n = write(fd, buf + written, size - written);
        CHECK(n > 0);
        written += (size_t)n;
    }
    free(buf);
    CHECK(fsync(fd) == 0);
    return fd;
}

/* ---- Test 1: Guards & overflow checks ---- */
static void test_guards_and_overflow(int fd) {
    uint8_t buf[64];
    CHECK(xfer_file_read_batch((XferFileHandle)fd, NULL, 0, false));
    CHECK(!xfer_file_read_batch((XferFileHandle)fd, NULL, 1, false));

    XferFileBatchItem zero_item = { .offset = 0, .destination = NULL, .size = 0 };
    CHECK(xfer_file_read_batch((XferFileHandle)fd, &zero_item, 1, false));

    XferFileBatchItem null_dst = { .offset = 0, .destination = NULL, .size = 16 };
    CHECK(!xfer_file_read_batch((XferFileHandle)fd, &null_dst, 1, false));

    XferFileBatchItem overflow_item = { .offset = UINT64_MAX - 8, .destination = buf, .size = 16 };
    CHECK(!xfer_file_read_batch((XferFileHandle)fd, &overflow_item, 1, false));

    CHECK(!xfer_file_read((XferFileHandle)fd, 0, NULL, 16, false));
    CHECK(!xfer_file_write((XferFileHandle)fd, 0, NULL, 16));
    printf("PASS test_guards_and_overflow\n");
}

/* ---- Test 2: Handle reuse across files A/B & zero FD leak ---- */
static void test_handle_reuse_and_no_pinning(void) {
    const size_t sz = 5 * 1024 * 1024; /* > 2 MiB chunk size -> exercises worker pool */
    char path_a[] = "/tmp/aimdo_test_a_XXXXXX";
    char path_b[] = "/tmp/aimdo_test_b_XXXXXX";
    int fd_before = count_open_fds();

    int fd_a = create_pattern_file(path_a, sz, 0x11);
    void *dst = NULL;
    CHECK(posix_memalign(&dst, 4096, sz) == 0);
    memset(dst, 0, sz);

    /* Multi-chunk aligned cold read (exercises O_DIRECT per-transfer ctx) */
    CHECK(xfer_file_read((XferFileHandle)fd_a, 0, dst, sz, true));
    for (size_t i = 0; i < sz; i += 4093) {
        CHECK(((uint8_t *)dst)[i] == (uint8_t)((i * 31 + 0x11) & 0xff));
    }

    int fd_after_a_read = count_open_fds();
    CHECK(fd_after_a_read == fd_before + 1); /* Only fd_a open; direct fd already closed! */

    close(fd_a);
    unlink(path_a);
    CHECK(count_open_fds() == fd_before); /* Zero pinned fds! */

    /* Open file B -> reuses exact same fd number as fd_a */
    int fd_b = create_pattern_file(path_b, sz, 0x77);
    CHECK(fd_b == fd_a);
    memset(dst, 0, sz);
    CHECK(xfer_file_read((XferFileHandle)fd_b, 0, dst, sz, true));
    for (size_t i = 0; i < sz; i += 4093) {
        CHECK(((uint8_t *)dst)[i] == (uint8_t)((i * 31 + 0x77) & 0xff));
    }

    close(fd_b);
    unlink(path_b);
    free(dst);
    CHECK(count_open_fds() == fd_before);
    printf("PASS test_handle_reuse_and_no_pinning\n");
}

/* ---- Test 3: Transient caller threads ---- */
typedef struct {
    int fd;
    size_t sz;
} TransientArg;

static void *transient_worker(void *arg) {
    TransientArg *ta = (TransientArg *)arg;
    void *dst = NULL;
    CHECK(posix_memalign(&dst, 4096, ta->sz) == 0);
    /* Single-chunk read (inline) */
    CHECK(xfer_file_read((XferFileHandle)ta->fd, 4096, dst, 4096, true));
    /* Multi-chunk read (exercises worker pool and per-call wait lifecycle) */
    CHECK(xfer_file_read((XferFileHandle)ta->fd, 0, dst, ta->sz, true));
    free(dst);
    return NULL;
}

static void test_transient_threads(int fd, size_t sz) {
    int fd_before = count_open_fds();
    pthread_t tids[16];
    TransientArg ta = { .fd = fd, .sz = sz };
    for (int i = 0; i < 16; i++) {
        CHECK(pthread_create(&tids[i], NULL, transient_worker, &ta) == 0);
    }
    for (int i = 0; i < 16; i++) {
        CHECK(pthread_join(tids[i], NULL) == 0);
    }
    CHECK(count_open_fds() == fd_before);
    printf("PASS test_transient_threads\n");
}

/* ---- Test 3b: Repeated cleanup/init with surviving caller thread ---- */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int fd;
    size_t sz;
    int cmd;  /* 0=idle, 1=read, 2=exit */
    int done;
} SurvivorSync;

static void *surviving_caller_worker(void *arg) {
    SurvivorSync *s = (SurvivorSync *)arg;
    void *dst = NULL;
    CHECK(posix_memalign(&dst, 4096, s->sz) == 0);

    for (;;) {
        pthread_mutex_lock(&s->mu);
        while (s->cmd == 0) {
            pthread_cond_wait(&s->cv, &s->mu);
        }
        int cmd = s->cmd;
        s->cmd = 0;
        pthread_mutex_unlock(&s->mu);

        if (cmd == 2) {
            break;
        }
        CHECK(xfer_file_read((XferFileHandle)s->fd, 0, dst, s->sz, false));

        pthread_mutex_lock(&s->mu);
        s->done = 1;
        pthread_cond_signal(&s->cv);
        pthread_mutex_unlock(&s->mu);
    }

    free(dst);
    return NULL;
}

static void test_surviving_thread_reinit_cycles(int fd, size_t sz) {
    SurvivorSync s;
    CHECK(pthread_mutex_init(&s.mu, NULL) == 0);
    CHECK(pthread_cond_init(&s.cv, NULL) == 0);
    s.fd = fd;
    s.sz = sz;
    s.cmd = 0;
    s.done = 0;

    pthread_t tid;
    CHECK(pthread_create(&tid, NULL, surviving_caller_worker, &s) == 0);

    for (int cycle = 0; cycle < 4; cycle++) {
        pthread_mutex_lock(&s.mu);
        s.done = 0;
        s.cmd = 1;
        pthread_cond_signal(&s.cv);
        while (!s.done) {
            pthread_cond_wait(&s.cv, &s.mu);
        }
        pthread_mutex_unlock(&s.mu);

        /* Cleanup and re-init while caller thread remains alive */
        xfer_file_cleanup();
        CHECK(xfer_file_init());
    }

    pthread_mutex_lock(&s.mu);
    s.cmd = 2;
    pthread_cond_signal(&s.cv);
    pthread_mutex_unlock(&s.mu);

    CHECK(pthread_join(tid, NULL) == 0);
    CHECK(pthread_cond_destroy(&s.cv) == 0);
    CHECK(pthread_mutex_destroy(&s.mu) == 0);
    printf("PASS test_surviving_thread_reinit_cycles\n");
}

static void fault_pages_into_cache(int fd, size_t sz) {
    void *mapped = mmap(NULL, sz, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(mapped != MAP_FAILED);
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < sz; i += 4096) {
        sink ^= ((const uint8_t *)mapped)[i];
    }
    (void)sink;
    CHECK(munmap(mapped, sz) == 0);
}

static size_t count_resident_pages(int fd, size_t sz) {
    void *mapped = mmap(NULL, sz, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(mapped != MAP_FAILED);
    size_t n_pages = sz / 4096;
    unsigned char *vec = malloc(n_pages);
    CHECK(vec != NULL);
    CHECK(mincore(mapped, sz, vec) == 0);
    size_t res = 0;
    for (size_t p = 0; p < n_pages; p++) {
        res += (vec[p] & 1);
    }
    free(vec);
    CHECK(munmap(mapped, sz) == 0);
    return res;
}

/* ---- Test 4: Cold policy & upstream mark_cold semantics ---- */
static void test_cold_policy_semantics(void) {
    const size_t sz = 256 * 1024;
    const size_t n_pages = sz / 4096;
    char path[] = "/tmp/aimdo_test_cold_XXXXXX";
    int fd = create_pattern_file(path, sz, 0x33);
    void *dst = NULL;
    CHECK(posix_memalign(&dst, 4096, sz) == 0);

    bool on_tmpfs = is_tmpfs_fd(fd);

    /* 1) Default policy (force=0, avail_mib=0): preserves upstream buffered + DONTNEED
     * without opening an O_DIRECT handle. */
    xfer_file_set_cold_policy(0, 0);
    {
        XferFileContext ctx;
        xfer_file_ctx_init(&ctx, (XferFileHandle)fd, true, false, true, false);
        CHECK((int)(int64_t)ctx.direct_handle < 0);
        xfer_file_ctx_cleanup(&ctx);
    }
    fault_pages_into_cache(fd, sz);
    CHECK(count_resident_pages(fd, sz) == n_pages);
    CHECK(xfer_file_read((XferFileHandle)fd, 0, dst, sz, true));
    if (!on_tmpfs) {
        CHECK(count_resident_pages(fd, sz) == 0);
    }

    /* 2) RAM-gated with tiny threshold (1 MiB << system RAM): mark_cold=true keeps cached */
    xfer_file_set_cold_policy(0, 1);
    fault_pages_into_cache(fd, sz);
    CHECK(xfer_file_read((XferFileHandle)fd, 0, dst, sz, true));
    CHECK(count_resident_pages(fd, sz) == n_pages);

    /* 3) RAM-gated with huge threshold (999 TiB >> system RAM): mark_cold=true evicts */
    xfer_file_set_cold_policy(0, 999999999ULL);
    CHECK(xfer_file_read((XferFileHandle)fd, 0, dst, sz, true));
    if (!on_tmpfs) {
        CHECK(count_resident_pages(fd, sz) == 0);
    }

    /* 4) Force cold overrides tiny threshold */
    xfer_file_set_cold_policy(1, 1);
    fault_pages_into_cache(fd, sz);
    CHECK(xfer_file_read((XferFileHandle)fd, 0, dst, sz, true));
    if (!on_tmpfs) {
        CHECK(count_resident_pages(fd, sz) == 0);
    }

    /* Reset to default */
    xfer_file_set_cold_policy(0, 0);
    free(dst);
    close(fd);
    unlink(path);
    printf("PASS test_cold_policy_semantics\n");
}

/* ---- Test 5: hostbuf_file_reader_read_batch & writer ---- */
static void test_hostbuf_batch_and_writer(void) {
    const size_t file_sz = 5 * 1024 * 1024;
    char path[] = "/tmp/aimdo_test_hb_XXXXXX";
    int fd = create_pattern_file(path, file_sz, 0x55);

    /* 5a) Empty batch */
    CHECK(hostbuf_file_reader_read_batch(0, (uint64_t)fd, NULL, NULL, NULL, 0, NULL, true));

    /* 5b) Atomic validation: NULL device_ptrs[65] must fail BEFORE reading items 0..63 */
    uint64_t offs[70], sizes[70], dptrs[70];
    uint8_t *dev_buf = calloc(70, 4096);
    CHECK(dev_buf != NULL);
    for (size_t i = 0; i < 70; i++) {
        offs[i] = i * 4096;
        sizes[i] = 4096;
        dptrs[i] = (uint64_t)(uintptr_t)(dev_buf + i * 4096);
    }
    dptrs[65] = 0; /* Invalid item past batch boundary 64 */
    g_mock_htod_calls = 0;
    CHECK(!hostbuf_file_reader_read_batch(0, (uint64_t)fd, offs, sizes, dptrs, 70, NULL, true));
    CHECK(g_mock_htod_calls == 0);

    /* 5c) >64 items (70 items) with mixed zero-size + unaligned + 4K-aligned */
    dptrs[65] = (uint64_t)(uintptr_t)(dev_buf + 65 * 4096);
    offs[0] = 17;     sizes[0] = 137;   /* unaligned sub-4K item */
    offs[1] = 0;      sizes[1] = 0;     /* zero-size item */
    offs[2] = 4096;   sizes[2] = 8192;  /* 4K-aligned mark_cold item -> must get 4K-aligned slot dst! */
    g_mock_htod_calls = 0;
    g_mock_htod_src_count = 0;
    CHECK(hostbuf_file_reader_read_batch(0, (uint64_t)fd, offs, sizes, dptrs, 70, NULL, true));
    CHECK(g_mock_htod_calls == 69); /* 70 minus 1 zero-size item */
    /* Item 2 (second non-zero HtoD copy, index 1 in g_mock_htod_srcs) must be 4096-aligned! */
    CHECK((g_mock_htod_srcs[1] & 4095ULL) == 0);
    /* Verify bytes of item 0 (unaligned) and item 2 (aligned) and item 69 */
    for (size_t b = 0; b < 137; b++) {
        CHECK(dev_buf[b] == (uint8_t)(((17 + b) * 31 + 0x55) & 0xff));
    }
    for (size_t b = 0; b < 8192; b++) {
        CHECK(dev_buf[2 * 4096 + b] == (uint8_t)(((4096 + b) * 31 + 0x55) & 0xff));
    }
    for (size_t b = 0; b < 4096; b++) {
        CHECK(dev_buf[69 * 4096 + b] == (uint8_t)(((69 * 4096 + b) * 31 + 0x55) & 0xff));
    }

    /* 5d) hostbuf_file_writer_write uses cuStreamSynchronize, not cuCtxSynchronize */
    char wpath[] = "/tmp/aimdo_test_wr_XXXXXX";
    int wfd = mkstemp(wpath);
    CHECK(wfd >= 0);
    size_t wsz = 128 * 1024;
    uint8_t *wsrc = malloc(wsz);
    uint8_t *wchk = malloc(wsz);
    CHECK(wsrc && wchk);
    for (size_t i = 0; i < wsz; i++) wsrc[i] = (uint8_t)((i * 13 + 0xAB) & 0xff);
    g_mock_dtoh_calls = 0;
    g_mock_stream_sync_calls = 0;
    g_mock_ctx_sync_calls = 0;
    CHECK(hostbuf_file_writer_write(0, (uint64_t)wfd, 0, wsz, (cudaStream_t)(uintptr_t)0x99,
                                    (uint64_t)(uintptr_t)wsrc));
    CHECK(g_mock_dtoh_calls == 1);
    CHECK(g_mock_stream_sync_calls == 1);
    CHECK(g_mock_ctx_sync_calls == 0);
    CHECK(pread(wfd, wchk, wsz, 0) == (ssize_t)wsz);
    CHECK(memcmp(wsrc, wchk, wsz) == 0);

    hostbuf_file_reader_cleanup();
    free(wsrc);
    free(wchk);
    free(dev_buf);
    close(wfd);
    unlink(wpath);
    close(fd);
    unlink(path);
    printf("PASS test_hostbuf_batch_and_writer\n");
}

/* ---- Test 6: Invalid env var parsing rejected cleanly ---- */
static void test_env_parsing_validation(void) {
    const size_t sz = 64 * 1024;
    const size_t n_pages = sz / 4096;
    char path[] = "/tmp/aimdo_test_env_XXXXXX";
    int fd = create_pattern_file(path, sz, 0x44);
    void *dst = NULL;
    CHECK(posix_memalign(&dst, 4096, sz) == 0);

    bool on_tmpfs = is_tmpfs_fd(fd);

    /* "10" must NOT be treated as AIMDO_FORCE_COLD=1; with avail_mib=1, pages stay cached */
    setenv("AIMDO_FORCE_COLD", "10", 1);
    setenv("AIMDO_DONTNEED_AVAIL_MIB", "1", 1);
    xfer_file_plat_init();
    fault_pages_into_cache(fd, sz);
    CHECK(xfer_file_read((XferFileHandle)fd, 0, dst, sz, true));
    CHECK(count_resident_pages(fd, sz) == n_pages);

    /* Negative threshold "-1" and garbage "123abc" must NOT wrap to UINT64_MAX */
    setenv("AIMDO_FORCE_COLD", "0", 1);
    setenv("AIMDO_DONTNEED_AVAIL_MIB", "-1", 1);
    xfer_file_plat_init();
    /* Rejected to 0 -> upstream mark_cold=true default evicts */
    CHECK(xfer_file_read((XferFileHandle)fd, 0, dst, sz, true));
    if (!on_tmpfs) {
        CHECK(count_resident_pages(fd, sz) == 0);
    }

    setenv("AIMDO_DONTNEED_AVAIL_MIB", "123abc", 1);
    xfer_file_plat_init();
    fault_pages_into_cache(fd, sz);
    CHECK(xfer_file_read((XferFileHandle)fd, 0, dst, sz, true));
    if (!on_tmpfs) {
        CHECK(count_resident_pages(fd, sz) == 0);
    }

    /* Clean env */
    unsetenv("AIMDO_FORCE_COLD");
    unsetenv("AIMDO_DONTNEED_AVAIL_MIB");
    xfer_file_plat_init();

    free(dst);
    close(fd);
    unlink(path);
    printf("PASS test_env_parsing_validation\n");
}

/* ---- Test 7: Staging fault injection (OOM, event failures, quarantine, context guard) ---- */
static void test_hostbuf_fault_injection_and_ctx_guard(void) {
    const size_t file_sz = 256 * 1024;
    char path[] = "/tmp/aimdo_test_fi_XXXXXX";
    int fd = create_pattern_file(path, file_sz, 0x66);
    uint8_t *dst = calloc(1, 64 * 1024);
    CHECK(dst != NULL);

    /* 7a) Pinned-memory OOM on default stream (NULL) must NOT publish a null-buffer active slot */
    init_mock_cuda();
    g_mock_fail_alloc_host = 1;
    CHECK(!hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096, NULL, (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_active == -1);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer == NULL);
    /* Retry on default stream (NULL) must succeed cleanly without NULL deref */
    CHECK(hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096, NULL, (uint64_t)(uintptr_t)dst, false));
    CHECK(dst[0] == (uint8_t)0x66);
    CHECK(hostbuf_file_reader_reclaim(0));

    /* 7b) cuEventCreate failure after cuMemAllocHost must free newly allocated buffer and not publish slot */
    init_mock_cuda();
    g_mock_fail_event_create = 1;
    CHECK(!hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096, NULL, (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_alloc_host_calls == 1);
    CHECK(g_mock_free_host_calls == 1);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_active == -1);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer == NULL);
    /* Subsequent retry succeeds */
    CHECK(hostbuf_file_reader_read(0, (uint64_t)fd, 4096, 4096, NULL, (uint64_t)(uintptr_t)dst, false));
    CHECK(dst[0] == (uint8_t)((4096 * 31 + 0x66) & 0xff));
    CHECK(hostbuf_file_reader_reclaim(0));

    /* 7c) cuEventRecord failure after async HtoD: synchronizes stream; when sync succeeds, slot is drained and reusable */
    init_mock_cuda();
    g_mock_fail_event_record = 1;
    CHECK(!hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096, (cudaStream_t)(uintptr_t)0x11,
                                    (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_htod_calls == 1);
    CHECK(g_mock_stream_sync_calls == 1);
    CHECK(!g_mock_devctxs[0]._hostbuf_file_reader_slots[0].quarantined);
    CHECK(!g_mock_devctxs[0]._hostbuf_file_reader_slots[0].has_event);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_active == -1);
    /* Reclaim succeeds cleanly because stream sync confirmed completion */
    CHECK(hostbuf_file_reader_reclaim(0));
    CHECK(g_mock_free_host_calls == 1);

    /* 7d) cuEventRecord failure + cuStreamSynchronize failure -> slot quarantined, skipped on reuse, never freed by cleanup */
    init_mock_cuda();
    g_mock_fail_event_record = 1;
    g_mock_fail_stream_sync = 1;
    CHECK(!hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096, (cudaStream_t)(uintptr_t)0x11,
                                    (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_stream_sync_calls == 1);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].quarantined);
    uint8_t *quarantined_buf = g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer;
    CHECK(quarantined_buf != NULL);

    /* Subsequent read must skip quarantined slot 0 and use slot 1 */
    CHECK(hostbuf_file_reader_read(0, (uint64_t)fd, 8192, 4096, (cudaStream_t)(uintptr_t)0x22,
                                   (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_active == 1);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[1].buffer != NULL);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[1].buffer != quarantined_buf);

    /* Reclaim must free healthy slot 1, MUST NOT free quarantined slot 0, and return false */
    g_mock_free_host_calls = 0;
    CHECK(!hostbuf_file_reader_reclaim(0));
    CHECK(g_mock_free_host_calls == 1); /* Only slot 1 freed */
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].quarantined);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer == quarantined_buf);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[1].buffer == NULL);
    /* Manually release the intentionally-quarantined test buffer to keep valgrind/ASAN happy */
    free(quarantined_buf);
    g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer = NULL;

    /* 7e) cuEventSynchronize failure during cleanup must quarantine and NOT free the in-flight buffer */
    init_mock_cuda();
    CHECK(hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096, (cudaStream_t)(uintptr_t)0x11,
                                   (uint64_t)(uintptr_t)dst, false));
    CHECK(hostbuf_file_reader_read(0, (uint64_t)fd, 4096, 4096, (cudaStream_t)(uintptr_t)0x22,
                                   (uint64_t)(uintptr_t)dst, false));
    uint8_t *slot0_buf = g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer;
    CUevent slot0_ev = g_mock_devctxs[0]._hostbuf_file_reader_slots[0].event;
    CHECK(slot0_buf != NULL && slot0_ev != NULL);
    g_mock_fail_sync_event = slot0_ev;
    g_mock_free_host_calls = 0;
    g_mock_event_destroy_calls = 0;
    CHECK(!hostbuf_file_reader_reclaim(0));
    /* Slot 0 must remain quarantined and unfreed; slot 1 must be freed */
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].quarantined);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer == slot0_buf);
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[1].buffer == NULL);
    CHECK(g_mock_free_host_calls == 1);
    CHECK(g_mock_event_destroy_calls == 1);
    free(slot0_buf);
    g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer = NULL;

    /* 7f) Single-read and batch uint64 overflow guards (both offset+size and device_ptr+size) */
    init_mock_cuda();
    CHECK(!hostbuf_file_reader_read(0, (uint64_t)fd, UINT64_MAX - 8, 16, NULL,
                                    (uint64_t)(uintptr_t)dst, false));
    CHECK(!hostbuf_file_reader_read(0, (uint64_t)fd, 0, 16, NULL,
                                    UINT64_MAX - 8, false));
    {
        uint64_t bo[2] = {0, 0};
        uint64_t bs[2] = {16, 16};
        uint64_t bd[2] = {(uint64_t)(uintptr_t)dst, UINT64_MAX - 8};
        g_mock_htod_calls = 0;
        CHECK(!hostbuf_file_reader_read_batch(0, (uint64_t)fd, bo, bs, bd, 2, NULL, false));
        CHECK(g_mock_htod_calls == 0);
    }

    /* 7g) Cross-device CUDA primary-context push/pop: thread on GPU 0 doing GPU 1 transfer & reclaim */
    init_mock_cuda();
    mock_set_current_device_stack(0);
    set_devctx(&g_mock_devctxs[0]);
    CHECK(hostbuf_file_reader_read(1, (uint64_t)fd, 0, 4096, (cudaStream_t)(uintptr_t)0x33,
                                   (uint64_t)(uintptr_t)dst, false));
    /* Every CUDA call must have executed under GPU 1's context */
    CHECK(g_mock_last_alloc_dev == 1);
    CHECK(g_mock_last_event_create_dev == 1);
    CHECK(g_mock_last_htod_dev == 1);
    CHECK(g_mock_last_event_record_dev == 1);
    /* Caller thread's context and aimdo TLS devctx must be restored to GPU 0 */
    CHECK(mock_current_device() == 0);
    CHECK(g_devctx == &g_mock_devctxs[0]);
    CHECK(g_mock_ctx_push_calls == 1 && g_mock_ctx_pop_calls == 1);
    CHECK(g_mock_primary_retain_calls == 1 && g_mock_primary_refcount[1] == 1);

    /* Reclaim GPU 1 from thread on GPU 0: switches to GPU 1 for sync/free, restores GPU 0, releases primary ctx */
    CHECK(hostbuf_file_reader_reclaim(1));
    CHECK(g_mock_last_event_sync_dev == 1);
    CHECK(g_mock_last_free_dev == 1);
    CHECK(mock_current_device() == 0);
    CHECK(g_devctx == &g_mock_devctxs[0]);
    CHECK(g_mock_primary_release_calls == 1 && g_mock_primary_refcount[1] == 0);

    /* 7h) Cross-device without any context-switch API must fail safely instead of running on wrong GPU */
    init_mock_cuda();
    mock_set_current_device_stack(0);
    g_cuda.p_cuDevicePrimaryCtxRetain = NULL;
    g_cuda.p_cuDevicePrimaryCtxRelease = NULL;
    g_cuda.p_cuCtxPushCurrent = NULL;
    g_cuda.p_cuCtxPopCurrent = NULL;
    g_cuda.p_hipSetDevice = NULL;
    CHECK(!hostbuf_file_reader_read(1, (uint64_t)fd, 0, 4096, NULL, (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_alloc_host_calls == 0);
    CHECK(g_mock_event_create_calls == 0);
    CHECK(g_mock_htod_calls == 0);

    /* 7i) HIP hipSetDevice fallback path: switches GPU 0 -> GPU 1 and restores GPU 0 */
    g_cuda.p_hipSetDevice = mock_hipSetDevice;
    CHECK(hostbuf_file_reader_read(1, (uint64_t)fd, 0, 4096, NULL, (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_last_alloc_dev == 1);
    CHECK(g_mock_last_event_create_dev == 1);
    CHECK(g_mock_last_htod_dev == 1);
    CHECK(mock_current_device() == 0);
    CHECK(g_mock_hip_set_device_calls == 2); /* set(1) + restore(0) */
    CHECK(hostbuf_file_reader_reclaim(-1));
    CHECK(mock_current_device() == 0);

    /* 7j) All slots quarantined -> subsequent read fails cleanly without reusing any slot */
    init_mock_cuda();
    uint8_t *qbufs[HOSTBUF_FILE_READER_SLOTS] = {0};
    for (int s = 0; s < HOSTBUF_FILE_READER_SLOTS; s++) {
        g_mock_fail_event_record = 1;
        g_mock_fail_stream_sync = 1;
        CHECK(!hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096,
                                        (cudaStream_t)(uintptr_t)(0x100 + s),
                                        (uint64_t)(uintptr_t)dst, false));
        CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[s].quarantined);
        qbufs[s] = g_mock_devctxs[0]._hostbuf_file_reader_slots[s].buffer;
        CHECK(qbufs[s] != NULL);
    }
    g_mock_htod_calls = 0;
    CHECK(!hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096,
                                    (cudaStream_t)(uintptr_t)0x200,
                                    (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_htod_calls == 0);
    g_mock_free_host_calls = 0;
    CHECK(!hostbuf_file_reader_reclaim(0));
    CHECK(g_mock_free_host_calls == 0);
    for (int s = 0; s < HOSTBUF_FILE_READER_SLOTS; s++) {
        free(qbufs[s]);
        g_mock_devctxs[0]._hostbuf_file_reader_slots[s].buffer = NULL;
    }

    /* 7k) Event sync failure during slot reuse in hostbuf_file_reader_next quarantines bad slot */
    init_mock_cuda();
    for (int s = 0; s < HOSTBUF_FILE_READER_SLOTS; s++) {
        CHECK(hostbuf_file_reader_read(0, (uint64_t)fd, (uint64_t)s * 4096, 4096,
                                       (cudaStream_t)(uintptr_t)(0x300 + s),
                                       (uint64_t)(uintptr_t)dst, false));
    }
    /* Next slot in ring is slot 0; fail its cuEventSynchronize */
    CUevent reuse_ev0 = g_mock_devctxs[0]._hostbuf_file_reader_slots[0].event;
    uint8_t *reuse_buf0 = g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer;
    g_mock_fail_sync_event = reuse_ev0;
    CHECK(!hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096,
                                    (cudaStream_t)(uintptr_t)0x400,
                                    (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].quarantined);
    /* Subsequent read must skip quarantined slot 0 and succeed on slot 1 */
    CHECK(hostbuf_file_reader_read(0, (uint64_t)fd, 0, 4096,
                                   (cudaStream_t)(uintptr_t)0x401,
                                   (uint64_t)(uintptr_t)dst, false));
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_active == 1);
    CHECK(!hostbuf_file_reader_reclaim(0));
    CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer == reuse_buf0);
    free(reuse_buf0);
    g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer = NULL;

    /* 7l) Batch read where cuEventRecord + cuStreamSynchronize fail quarantines slot */
    init_mock_cuda();
    {
        uint64_t bo[2] = {0, 4096};
        uint64_t bs[2] = {4096, 4096};
        uint64_t bd[2] = {(uint64_t)(uintptr_t)dst, (uint64_t)(uintptr_t)(dst + 4096)};
        g_mock_fail_event_record = 1;
        g_mock_fail_stream_sync = 1;
        CHECK(!hostbuf_file_reader_read_batch(0, (uint64_t)fd, bo, bs, bd, 2,
                                              (cudaStream_t)(uintptr_t)0x500, false));
        CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].quarantined);
        CHECK(g_mock_devctxs[0]._hostbuf_file_reader_active == -1);
        uint8_t *qb = g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer;
        CHECK(qb != NULL);
        CHECK(!hostbuf_file_reader_reclaim(0));
        CHECK(g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer == qb);
        free(qb);
        g_mock_devctxs[0]._hostbuf_file_reader_slots[0].buffer = NULL;
    }

    free(dst);
    close(fd);
    unlink(path);
    init_mock_cuda();
    printf("PASS test_hostbuf_fault_injection_and_ctx_guard\n");
}

int main(void) {
    init_mock_cuda();
    CHECK(xfer_file_init());

    char path[] = "/tmp/aimdo_test_main_XXXXXX";
    const size_t sz = 5 * 1024 * 1024;
    int fd = create_pattern_file(path, sz, 0x22);

    test_guards_and_overflow(fd);

    /* Run multi-chunk handle-reuse and transient-thread tests under both default
     * buffered policy (0, 0) and explicit cold policy (1, 0) for O_DIRECT coverage. */
    xfer_file_set_cold_policy(0, 0);
    test_handle_reuse_and_no_pinning();
    test_transient_threads(fd, sz);

    xfer_file_set_cold_policy(1, 0);
    test_handle_reuse_and_no_pinning();
    test_transient_threads(fd, sz);
    xfer_file_set_cold_policy(0, 0);

    test_cold_policy_semantics();
    test_hostbuf_batch_and_writer();
    test_env_parsing_validation();
    test_surviving_thread_reinit_cycles(fd, sz);
    test_hostbuf_fault_injection_and_ctx_guard();

    close(fd);
    unlink(path);
    xfer_file_cleanup();
    printf("ALL_XFER_FILE_TESTS_PASS\n");
    return 0;
}
