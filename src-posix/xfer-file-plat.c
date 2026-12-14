#define _GNU_SOURCE

#include "plat.h"
#include "aimdo-time.h"
#include "xfer-file.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static volatile int g_cold_force = 0;
static volatile uint64_t g_cold_avail_mib = 0;

static uint64_t xfer_file_parse_u64_env(const char *val) {
    if (!val || !val[0] || val[0] < '0' || val[0] > '9') {
        return 0;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long parsed = strtoull(val, &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        return 0;
    }
    return (uint64_t)parsed;
}

void xfer_file_plat_init(void) {
    const char *force_env = getenv("AIMDO_FORCE_COLD");
    const char *thresh_env = getenv("AIMDO_DONTNEED_AVAIL_MIB");
    int force = (force_env && strcmp(force_env, "1") == 0) ? 1 : 0;
    uint64_t thresh = xfer_file_parse_u64_env(thresh_env);

    __atomic_store_n(&g_cold_force, force, __ATOMIC_RELAXED);
    __atomic_store_n(&g_cold_avail_mib, thresh, __ATOMIC_RELAXED);
}

void xfer_file_plat_cleanup(void) {
}

SHARED_EXPORT
void xfer_file_set_cold_policy(int force_cold, uint64_t avail_mib) {
    __atomic_store_n(&g_cold_force, force_cold > 0 ? 1 : 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_cold_avail_mib, avail_mib, __ATOMIC_RELAXED);
}

#if defined(__linux__)
static bool xfer_file_read_avail_mib(uint64_t *out_mib) {
    int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    char buf[2048];
    ssize_t n = 0;
    do {
        n = read(fd, buf, sizeof(buf) - 1);
    } while (n < 0 && errno == EINTR);
    close(fd);
    if (n <= 0) {
        return false;
    }
    buf[n] = '\0';

    const char *p = strstr(buf, "MemAvailable:");
    if (!p) {
        return false;
    }
    unsigned long long kb = 0;
    if (sscanf(p, "MemAvailable: %llu kB", &kb) != 1) {
        return false;
    }
    *out_mib = kb / 1024ULL;
    return true;
}
#endif

static bool xfer_file_cold_policy_configured(void) {
    return __atomic_load_n(&g_cold_force, __ATOMIC_RELAXED) != 0 ||
           __atomic_load_n(&g_cold_avail_mib, __ATOMIC_RELAXED) > 0;
}

static bool xfer_file_should_evict(void) {
    if (__atomic_load_n(&g_cold_force, __ATOMIC_RELAXED) != 0) {
        return true;
    }
    uint64_t thresh_mib = __atomic_load_n(&g_cold_avail_mib, __ATOMIC_RELAXED);
    if (thresh_mib == 0) {
        /* Preserve upstream mark_cold=true semantics when RAM-gating is unset. */
        return true;
    }

#if defined(__linux__)
    static _Thread_local uint64_t last_tick = 0;
    static _Thread_local uint64_t cached_avail_mib = 0;
    uint64_t now = GET_TICK();
    if (last_tick == 0 || now - last_tick >= XFER_RAM_POLL_MS) {
        uint64_t avail = 0;
        if (xfer_file_read_avail_mib(&avail)) {
            cached_avail_mib = avail;
        } else {
            /* Fail safe to upstream eviction semantics if /proc/meminfo is unreadable. */
            cached_avail_mib = 0;
        }
        last_tick = now;
    }
    return cached_avail_mib < thresh_mib;
#else
    return true;
#endif
}

void xfer_file_ctx_init(XferFileContext *ctx, XferFileHandle file_handle,
                        bool mark_cold, bool write, bool want_direct_open,
                        bool want_async_open) {
    (void)want_async_open;
    memset(ctx, 0, sizeof(*ctx));
    ctx->orig_handle = file_handle;
    ctx->aux_handle = (XferFileHandle)(int64_t)-1;
    ctx->direct_handle = (XferFileHandle)(int64_t)-1;
    ctx->write = write;
    ctx->do_dontneed = !write && mark_cold && xfer_file_should_evict();
    ctx->direct_unsupported = 0;

#if defined(__linux__) && defined(O_DIRECT)
    /* Only open an O_DIRECT fd when cold-bypass policy is explicitly configured;
     * when unset, preserve upstream buffered pread + posix_fadvise(DONTNEED). */
    if (ctx->do_dontneed && want_direct_open && xfer_file_cold_policy_configured()) {
        int fd = (int)file_handle;
        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            char path[64];
            snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
            int dfd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (dfd >= 0) {
                ctx->direct_handle = (XferFileHandle)(int64_t)dfd;
            }
        }
    }
#else
    (void)want_direct_open;
#endif
}

void xfer_file_ctx_cleanup(XferFileContext *ctx) {
    int dfd = (int)(int64_t)ctx->direct_handle;
    if (dfd >= 0) {
        close(dfd);
        ctx->direct_handle = (XferFileHandle)(int64_t)-1;
    }
}

static bool xfer_file_transfer_at_ctx(XferFileContext *ctx, uint64_t offset, void *buffer,
                                      size_t size) {
    int orig_fd = (int)ctx->orig_handle;
    int use_fd = orig_fd;
    bool used_direct = false;
    size_t done = 0;

#if defined(__linux__) && defined(O_DIRECT)
    int direct_fd = (int)(int64_t)ctx->direct_handle;
    if (!ctx->write && ctx->do_dontneed && direct_fd >= 0 &&
        __atomic_load_n(&ctx->direct_unsupported, __ATOMIC_RELAXED) == 0 &&
        (offset & XFER_FILE_ALIGN_MASK) == 0 &&
        ((uint64_t)size & XFER_FILE_ALIGN_MASK) == 0 &&
        (((uintptr_t)buffer) & XFER_FILE_ALIGN_MASK) == 0) {
        use_fd = direct_fd;
        used_direct = true;
    }
#endif

    while (done < size) {
        ssize_t n = ctx->write
            ? pwrite(use_fd, (char *)buffer + done, size - done, (off_t)(offset + done))
            : pread(use_fd, (char *)buffer + done, size - done, (off_t)(offset + done));

        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && used_direct) {
            /* Fall back to buffered orig_fd on any O_DIRECT error (e.g. EFAULT on
             * VM_IO pinned host memory, EINVAL, EOPNOTSUPP). */
            int err = errno;
            log_shot(WARNING, "%s: O_DIRECT pread failed (errno=%d); falling back to buffered I/O\n",
                     __func__, err);
            __atomic_store_n(&ctx->direct_unsupported, 1, __ATOMIC_RELAXED);
            use_fd = orig_fd;
            used_direct = false;
            continue;
        }
        if (n <= 0) {
            log(AIMDO_LOG_ERROR, "%s: %s failed at %llu (errno=%d)\n", __func__,
                ctx->write ? "pwrite" : "pread", (ull)(offset + done), errno);
            return false;
        }
#ifdef POSIX_FADV_DONTNEED
        if (ctx->do_dontneed) {
            int err = posix_fadvise(orig_fd, (off_t)(offset + done), (off_t)n, POSIX_FADV_DONTNEED);
            if (err) {
                log_shot(WARNING, "%s: posix_fadvise failed at %llu size=%zd errno=%d\n",
                         __func__, (ull)(offset + done), n, err);
            }
        }
#endif
        done += (size_t)n;
    }

    return true;
}

bool xfer_file_read_at_ctx(XferFileContext *ctx, uint64_t offset, void *destination,
                           size_t size) {
    return xfer_file_transfer_at_ctx(ctx, offset, destination, size);
}

bool xfer_file_write_at_ctx(XferFileContext *ctx, uint64_t offset, void *source, size_t size) {
    return xfer_file_transfer_at_ctx(ctx, offset, source, size);
}

bool xfer_file_read_at(XferFileHandle file_handle, uint64_t offset, void *destination,
                       size_t size, bool mark_cold) {
    XferFileContext ctx;
    bool aligned = mark_cold &&
        (offset & XFER_FILE_ALIGN_MASK) == 0 &&
        ((uint64_t)size & XFER_FILE_ALIGN_MASK) == 0 &&
        (((uintptr_t)destination) & XFER_FILE_ALIGN_MASK) == 0;
    xfer_file_ctx_init(&ctx, file_handle, mark_cold, false, aligned, false);
    bool ok = xfer_file_read_at_ctx(&ctx, offset, destination, size);
    xfer_file_ctx_cleanup(&ctx);
    return ok;
}

bool xfer_file_write_at(XferFileHandle file_handle, uint64_t offset, void *source, size_t size) {
    XferFileContext ctx;
    xfer_file_ctx_init(&ctx, file_handle, false, true, false, false);
    bool ok = xfer_file_write_at_ctx(&ctx, offset, source, size);
    xfer_file_ctx_cleanup(&ctx);
    return ok;
}
