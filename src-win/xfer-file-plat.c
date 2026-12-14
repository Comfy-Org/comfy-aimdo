#include "plat.h"
#include "aimdo-time.h"
#include "xfer-file.h"

#include <errno.h>
#include <windows.h>

static volatile LONG g_cold_force = 0;
static volatile LONG64 g_cold_avail_mib = 0;
static DWORD g_event_fls = FLS_OUT_OF_INDEXES;

static VOID WINAPI xfer_file_event_fls_dtor(PVOID ptr) {
    if (ptr) {
        CloseHandle((HANDLE)ptr);
    }
}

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
    char env_buf[64];
    LONG force = 0;
    LONG64 thresh = 0;

    DWORD n = GetEnvironmentVariableA("AIMDO_FORCE_COLD", env_buf, sizeof(env_buf));
    if (n > 0 && n < sizeof(env_buf) && strcmp(env_buf, "1") == 0) {
        force = 1;
    }
    n = GetEnvironmentVariableA("AIMDO_DONTNEED_AVAIL_MIB", env_buf, sizeof(env_buf));
    if (n > 0 && n < sizeof(env_buf)) {
        thresh = (LONG64)xfer_file_parse_u64_env(env_buf);
    }

    InterlockedExchange(&g_cold_force, force);
    InterlockedExchange64(&g_cold_avail_mib, thresh);

    if (g_event_fls == FLS_OUT_OF_INDEXES) {
        g_event_fls = FlsAlloc(xfer_file_event_fls_dtor);
    }
}

void xfer_file_plat_cleanup(void) {
    if (g_event_fls != FLS_OUT_OF_INDEXES) {
        FlsFree(g_event_fls);
        g_event_fls = FLS_OUT_OF_INDEXES;
    }
}

SHARED_EXPORT
void xfer_file_set_cold_policy(int force_cold, uint64_t avail_mib) {
    InterlockedExchange(&g_cold_force, force_cold > 0 ? 1 : 0);
    InterlockedExchange64(&g_cold_avail_mib, (LONG64)avail_mib);
}

static HANDLE xfer_file_get_event(bool *owned_event) {
    *owned_event = false;
    if (g_event_fls != FLS_OUT_OF_INDEXES) {
        HANDLE ev = (HANDLE)FlsGetValue(g_event_fls);
        if (!ev) {
            ev = CreateEventW(NULL, TRUE, FALSE, NULL);
            if (!ev) {
                return NULL;
            }
            if (!FlsSetValue(g_event_fls, ev)) {
                CloseHandle(ev);
                return NULL;
            }
        } else if (!ResetEvent(ev)) {
            return NULL;
        }
        return ev;
    }

    HANDLE ev = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (ev) {
        *owned_event = true;
    }
    return ev;
}

static bool xfer_file_cold_policy_configured(void) {
    return InterlockedCompareExchange(&g_cold_force, 0, 0) != 0 ||
           InterlockedCompareExchange64(&g_cold_avail_mib, 0, 0) != 0;
}

static bool xfer_file_should_bypass_cache(void) {
    if (InterlockedCompareExchange(&g_cold_force, 0, 0) != 0) {
        return true;
    }
    uint64_t thresh_mib = (uint64_t)InterlockedCompareExchange64(&g_cold_avail_mib, 0, 0);
    if (thresh_mib == 0) {
        /* Preserve upstream Windows buffered default ((void)mark_cold) unless
         * AIMDO_FORCE_COLD=1 or AIMDO_DONTNEED_AVAIL_MIB>0 is explicitly set. */
        return false;
    }

    static _Thread_local uint64_t last_tick = 0;
    static _Thread_local uint64_t cached_avail_mib = UINT64_MAX;
    uint64_t now = GET_TICK();
    if (last_tick == 0 || now - last_tick >= XFER_RAM_POLL_MS) {
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            cached_avail_mib = (uint64_t)(ms.ullAvailPhys / (1024ULL * 1024ULL));
        }
        last_tick = now;
    }
    return cached_avail_mib < thresh_mib;
}

void xfer_file_ctx_init(XferFileContext *ctx, XferFileHandle file_handle,
                        bool mark_cold, bool write, bool want_direct_open,
                        bool want_async_open) {
    HANDLE orig = (HANDLE)(uintptr_t)file_handle;

    memset(ctx, 0, sizeof(*ctx));
    ctx->orig_handle = file_handle;
    ctx->aux_handle = (XferFileHandle)(uintptr_t)INVALID_HANDLE_VALUE;
    ctx->direct_handle = (XferFileHandle)(uintptr_t)INVALID_HANDLE_VALUE;
    ctx->write = write;
    ctx->do_dontneed = !write && mark_cold && xfer_file_should_bypass_cache();
    ctx->direct_unsupported = 0;

    if (!write) {
        bool cold_configured = xfer_file_cold_policy_configured();
        if (ctx->do_dontneed && want_direct_open && cold_configured) {
            HANDLE dh = ReOpenFile(
                orig, FILE_GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (dh != INVALID_HANDLE_VALUE) {
                ctx->direct_handle = (XferFileHandle)(uintptr_t)dh;
            }
        }
        /* Only open an overlapped aux handle when cold-bypass policy is explicitly
         * configured; when unset, preserve default upstream buffered I/O. */
        if (want_async_open && cold_configured) {
            HANDLE ah = ReOpenFile(
                orig, FILE_GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_FLAG_OVERLAPPED);
            if (ah != INVALID_HANDLE_VALUE) {
                ctx->aux_handle = (XferFileHandle)(uintptr_t)ah;
            }
        }
    }
}

void xfer_file_ctx_cleanup(XferFileContext *ctx) {
    HANDLE dh = (HANDLE)(uintptr_t)ctx->direct_handle;
    if (dh != INVALID_HANDLE_VALUE) {
        CloseHandle(dh);
        ctx->direct_handle = (XferFileHandle)(uintptr_t)INVALID_HANDLE_VALUE;
    }
    HANDLE ah = (HANDLE)(uintptr_t)ctx->aux_handle;
    if (ah != INVALID_HANDLE_VALUE) {
        CloseHandle(ah);
        ctx->aux_handle = (XferFileHandle)(uintptr_t)INVALID_HANDLE_VALUE;
    }
}

static bool xfer_file_transfer_at_ctx(XferFileContext *ctx, uint64_t offset, void *buffer,
                                      size_t size) {
    HANDLE orig_handle = (HANDLE)(uintptr_t)ctx->orig_handle;
    HANDLE aux_handle = (HANDLE)(uintptr_t)ctx->aux_handle;
    HANDLE direct_handle = (HANDLE)(uintptr_t)ctx->direct_handle;
    HANDLE handle = orig_handle;
    bool used_direct = false;
    size_t done = 0;

    if (!ctx->write) {
        bool want_direct = ctx->do_dontneed &&
            direct_handle != INVALID_HANDLE_VALUE &&
            InterlockedCompareExchange(&ctx->direct_unsupported, 0, 0) == 0 &&
            (offset & XFER_FILE_ALIGN_MASK) == 0 &&
            ((uint64_t)size & XFER_FILE_ALIGN_MASK) == 0 &&
            (((uintptr_t)buffer) & XFER_FILE_ALIGN_MASK) == 0;
        if (want_direct) {
            handle = direct_handle;
            used_direct = true;
        } else if (aux_handle != INVALID_HANDLE_VALUE) {
            handle = aux_handle;
        }
    }

    while (done < size) {
        DWORD got = 0;
        DWORD requested = (DWORD)MIN((uint64_t)0x7ffff000,
                                     (uint64_t)(size - done));
        bool owned_event = false;
        HANDLE event = xfer_file_get_event(&owned_event);
        if (!event) {
            DWORD err = GetLastError();
            log(AIMDO_LOG_ERROR, "%s: event acquire/reset failed error=%lu offset=%llu size=%lu\n",
                __func__, err, (ull)(offset + done), requested);
            return false;
        }
        OVERLAPPED overlapped = {
            .Offset = (DWORD)((offset + done) & 0xffffffffu),
            .OffsetHigh = (DWORD)((offset + done) >> 32),
            .hEvent = event,
        };
        BOOL ok = ctx->write
            ? WriteFile(handle, (char *)buffer + done, requested, &got, &overlapped)
            : ReadFile(handle, (char *)buffer + done, requested, &got, &overlapped);
        if (!ok) {
            DWORD err = GetLastError();

            if (used_direct && err != ERROR_IO_PENDING) {
                if (owned_event) {
                    CloseHandle(event);
                }
                log_shot(WARNING, "%s: direct ReadFile failed (error=%lu); falling back to buffered I/O\n",
                         __func__, err);
                InterlockedExchange(&ctx->direct_unsupported, 1);
                handle = (aux_handle != INVALID_HANDLE_VALUE) ? aux_handle : orig_handle;
                used_direct = false;
                continue;
            }
            if (err != ERROR_IO_PENDING) {
                if (owned_event) {
                    CloseHandle(event);
                }
                log(AIMDO_LOG_ERROR, "%s: %s failed error=%lu handle=%p offset=%llu size=%lu\n",
                    __func__, ctx->write ? "WriteFile" : "ReadFile", err, (void *)handle,
                    (ull)(offset + done), requested);
                return false;
            }
            if (!GetOverlappedResult(handle, &overlapped, &got, TRUE)) {
                err = GetLastError();
                if (CancelIoEx(handle, &overlapped)) {
                    DWORD drain_got = 0;
                    GetOverlappedResult(handle, &overlapped, &drain_got, TRUE);
                }
                if (owned_event) {
                    CloseHandle(event);
                }
                if (used_direct) {
                    log_shot(WARNING, "%s: direct GetOverlappedResult failed (error=%lu); falling back to buffered I/O\n",
                             __func__, err);
                    InterlockedExchange(&ctx->direct_unsupported, 1);
                    handle = (aux_handle != INVALID_HANDLE_VALUE) ? aux_handle : orig_handle;
                    used_direct = false;
                    continue;
                }
                log(AIMDO_LOG_ERROR, "%s: GetOverlappedResult failed error=%lu handle=%p offset=%llu size=%lu\n",
                    __func__, err, (void *)handle, (ull)(offset + done), requested);
                return false;
            }
        }
        if (owned_event) {
            CloseHandle(event);
        }
        if (got == 0) {
            log(AIMDO_LOG_ERROR, "%s: zero-byte transfer handle=%p offset=%llu size=%lu\n",
                __func__, (void *)handle, (ull)(offset + done), requested);
            return false;
        }
        done += got;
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
