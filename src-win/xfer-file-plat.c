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

/* Windows serializes concurrent ReadFile/WriteFile calls on a single synchronous
 * HANDLE (such as msvcrt.get_osfhandle from Python open()) inside the kernel's
 * file-object lock. Reopening gives each worker an independent file object while
 * keeping ownership bounded to the duration of a single transfer call.
 */
XferFileHandle xfer_file_dup_handle(XferFileHandle file_handle, bool write) {
    HANDLE orig = (HANDLE)(uintptr_t)file_handle;
    DWORD access = write ? GENERIC_WRITE : GENERIC_READ;
    HANDLE reopened = ReOpenFile(orig, access,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0);
    if (reopened == INVALID_HANDLE_VALUE) {
        reopened = ReOpenFile(orig, access, FILE_SHARE_READ | FILE_SHARE_WRITE, 0);
    }
    if (reopened == INVALID_HANDLE_VALUE && !write) {
        reopened = ReOpenFile(orig, access, FILE_SHARE_READ, 0);
    }
    return reopened != INVALID_HANDLE_VALUE ? (XferFileHandle)(uintptr_t)reopened : file_handle;
}

void xfer_file_close_dup_handle(XferFileHandle orig, XferFileHandle dup) {
    if (dup && dup != orig) {
        CloseHandle((HANDLE)(uintptr_t)dup);
    }
}

static bool xfer_file_transfer_at(XferFileHandle file_handle, uint64_t offset, void *buffer,
                                  size_t size, bool write) {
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

        BOOL ok = write ? WriteFile(handle, (char *)buffer + done, requested, &got, &overlapped) :
                          ReadFile(handle, (char *)buffer + done, requested, &got, &overlapped);
        if (!ok) {
            DWORD err = GetLastError();

            if (err != ERROR_IO_PENDING) {
                log(AIMDO_LOG_ERROR, "%s: %s failed error=%lu handle=%p offset=%llu size=%lu\n",
                    __func__, write ? "WriteFile" : "ReadFile", err, (void *)handle, (ull)(offset + done), requested);
                result = false;
                break;
            }
            if (!GetOverlappedResult(handle, &overlapped, &got, TRUE)) {
                err = GetLastError();

                log(AIMDO_LOG_ERROR, "%s: GetOverlappedResult failed error=%lu handle=%p offset=%llu size=%lu\n",
                    __func__, err, (void *)handle, (ull)(offset + done), requested);
                result = false;
                break;
            }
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
                       size_t size, bool mark_cold) {
    (void)mark_cold;
    return xfer_file_transfer_at(file_handle, offset, destination, size, false);
}

bool xfer_file_write_at(XferFileHandle file_handle, uint64_t offset, void *source, size_t size) {
    return xfer_file_transfer_at(file_handle, offset, source, size, true);
}
