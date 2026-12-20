#include "plat.h"
#include "xfer-file.h"

#include <windows.h>

static DWORD g_io_event_fls = FLS_OUT_OF_INDEXES;

static VOID WINAPI xfer_file_fls_cleanup(PVOID data) {
    if (data) {
        CloseHandle((HANDLE)data);
    }
}

void xfer_file_plat_init(void) {
    if (g_io_event_fls == FLS_OUT_OF_INDEXES) {
        g_io_event_fls = FlsAlloc(xfer_file_fls_cleanup);
    }
}

void xfer_file_plat_cleanup(void) {
    if (g_io_event_fls != FLS_OUT_OF_INDEXES) {
        DWORD slot = g_io_event_fls;

        g_io_event_fls = FLS_OUT_OF_INDEXES;
        FlsFree(slot);
    }
}

static HANDLE xfer_file_acquire_event(bool *owned) {
    DWORD slot = g_io_event_fls;
    HANDLE event;

    *owned = false;
    if (slot != FLS_OUT_OF_INDEXES) {
        event = (HANDLE)FlsGetValue(slot);
        if (event) {
            return event;
        }
        event = CreateEventW(NULL, TRUE, FALSE, NULL);
        if (!event) {
            return NULL;
        }
        if (FlsSetValue(slot, event)) {
            return event;
        }
        *owned = true;
        return event;
    }

    event = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (event) {
        *owned = true;
    }
    return event;
}

/* Windows serializes concurrent ReadFile/WriteFile calls on a synchronous HANDLE
 * inside the file-object lock. A separate overlapped handle lets workers use
 * independent offsets without that lock.
 */
XferFileHandle xfer_file_dup_handle(XferFileHandle file_handle, bool write) {
    HANDLE orig = (HANDLE)(uintptr_t)file_handle;
    DWORD access = write ? GENERIC_WRITE : GENERIC_READ;
    DWORD flags = FILE_FLAG_OVERLAPPED;
    HANDLE reopened = ReOpenFile(orig, access,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, flags);
    if (reopened == INVALID_HANDLE_VALUE) {
        reopened = ReOpenFile(orig, access, FILE_SHARE_READ | FILE_SHARE_WRITE, flags);
    }
    if (reopened == INVALID_HANDLE_VALUE && !write) {
        reopened = ReOpenFile(orig, access, FILE_SHARE_READ, flags);
    }
    return reopened != INVALID_HANDLE_VALUE ? (XferFileHandle)(uintptr_t)reopened : file_handle;
}

void xfer_file_close_dup_handle(XferFileHandle orig, XferFileHandle dup) {
    if (dup && dup != orig) {
        CloseHandle((HANDLE)(uintptr_t)dup);
    }
}

static bool xfer_file_transfer_at(XferFileHandle file_handle, uint64_t offset, void *buffer,
                                  size_t size, bool write, bool async_handle) {
    HANDLE handle = (HANDLE)(uintptr_t)file_handle;
    bool owned_event = false;
    HANDLE event = xfer_file_acquire_event(&owned_event);
    size_t done = 0;
    bool result = true;

    if (!event) {
        DWORD err = GetLastError();

        log(AIMDO_LOG_ERROR, "%s: CreateEventW failed error=%lu offset=%llu size=%zu\n",
            __func__, err, (ull)offset, size);
        return false;
    }

    while (done < size) {
        DWORD got = 0;
        DWORD requested = (DWORD)MIN((uint64_t)0x7ffff000,
                                     (uint64_t)(size - done));
        OVERLAPPED overlapped = {
            .Offset = (DWORD)((offset + done) & 0xffffffffu),
            .OffsetHigh = (DWORD)((offset + done) >> 32),
            .hEvent = event,
        };

        BOOL ok = write ? WriteFile(handle, (char *)buffer + done, requested,
                                    async_handle ? NULL : &got, &overlapped) :
                          ReadFile(handle, (char *)buffer + done, requested,
                                   async_handle ? NULL : &got, &overlapped);
        if (!ok) {
            DWORD err = GetLastError();

            if (err != ERROR_IO_PENDING) {
                log(AIMDO_LOG_ERROR, "%s: %s failed error=%lu handle=%p offset=%llu size=%lu\n",
                    __func__, write ? "WriteFile" : "ReadFile", err, (void *)handle, (ull)(offset + done), requested);
                result = false;
                break;
            }
        }
        if ((!ok || async_handle) && !GetOverlappedResult(handle, &overlapped, &got, !ok)) {
            DWORD err = GetLastError();

            log(AIMDO_LOG_ERROR, "%s: GetOverlappedResult failed error=%lu handle=%p offset=%llu size=%lu\n",
                __func__, err, (void *)handle, (ull)(offset + done), requested);
            result = false;
            break;
        }
        if (got == 0) {
            log(AIMDO_LOG_ERROR, "%s: zero-byte transfer handle=%p offset=%llu size=%lu\n",
                __func__, (void *)handle, (ull)(offset + done), requested);
            result = false;
            break;
        }
        done += got;
    }

    if (owned_event) {
        CloseHandle(event);
    }
    return result;
}

bool xfer_file_read_at(XferFileHandle file_handle, uint64_t offset, void *destination,
                       size_t size, bool mark_cold, bool overlapped) {
    (void)mark_cold;
    return xfer_file_transfer_at(file_handle, offset, destination, size, false, overlapped);
}

bool xfer_file_write_at(XferFileHandle file_handle, uint64_t offset, void *source, size_t size,
                        bool overlapped) {
    return xfer_file_transfer_at(file_handle, offset, source, size, true, overlapped);
}
