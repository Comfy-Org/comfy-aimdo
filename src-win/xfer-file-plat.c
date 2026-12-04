#include "plat.h"
#include "xfer-file.h"

#include <windows.h>

static bool xfer_file_transfer_at(XferFileHandle file_handle, uint64_t offset, void *buffer,
                                  size_t size, bool write) {
    HANDLE handle = (HANDLE)(uintptr_t)file_handle;
    size_t done = 0;
    bool retried_read = false;

    while (done < size) {
        DWORD got = 0;
        DWORD requested = (DWORD)MIN((uint64_t)0x7ffff000,
                                     (uint64_t)(size - done));
        HANDLE event = CreateEventW(NULL, TRUE, FALSE, NULL);
        OVERLAPPED overlapped = {
            .Offset = (DWORD)((offset + done) & 0xffffffffu),
            .OffsetHigh = (DWORD)((offset + done) >> 32),
            .hEvent = event,
        };

        if (!event) {
            DWORD err = GetLastError();

            log(AIMDO_LOG_ERROR, "%s: CreateEventW failed error=%lu offset=%llu size=%lu\n",
                __func__, err, (ull)(offset + done), requested);
            return false;
        }
        BOOL ok = write ? WriteFile(handle, (char *)buffer + done, requested, &got, &overlapped) :
                          ReadFile(handle, (char *)buffer + done, requested, &got, &overlapped);
        DWORD err = ok ? ERROR_SUCCESS : GetLastError();
        const char *operation = write ? "WriteFile" : "ReadFile";
        bool can_retry = true;
        if (err == ERROR_IO_PENDING) {
            operation = "GetOverlappedResult";
            ok = GetOverlappedResult(handle, &overlapped, &got, TRUE);
            err = ok ? ERROR_SUCCESS : GetLastError();
            if (!ok && !HasOverlappedIoCompleted(&overlapped)) {
                /* A failed wait can leave the request and its buffer in use. */
                can_retry = false;
                ULONGLONG cancel_start = GetTickCount64();
                if (!CancelIoEx(handle, &overlapped)) {
                    DWORD cancel_err = GetLastError();
                    if (cancel_err != ERROR_NOT_FOUND) {
                        log(WARNING, "%s: CancelIoEx failed error=%lu wait_error=%lu offset=%llu size=%lu\n",
                            __func__, cancel_err, err, (ull)(offset + done), requested);
                    }
                }
                bool reported_pending = false;
                while (!HasOverlappedIoCompleted(&overlapped)) {
                    if (!reported_pending && GetTickCount64() - cancel_start >= 5000) {
                        log(WARNING, "%s: I/O still pending after cancellation request wait_error=%lu offset=%llu size=%lu\n",
                            __func__, err, (ull)(offset + done), requested);
                        reported_pending = true;
                    }
                    Sleep(1);
                }
            }
        }
        CloseHandle(event);

        if (!ok) {
            if (!write && !retried_read && can_retry && err == ERROR_NO_SYSTEM_RESOURCES) {
                /* The failed request has completed. Retry at the same offset. */
                retried_read = true;
                Sleep(1);
                continue;
            }
            log(AIMDO_LOG_ERROR, "%s: %s failed error=%lu handle=%p offset=%llu size=%lu\n",
                __func__, operation, err, (void *)handle, (ull)(offset + done), requested);
            return false;
        }
        if (got == 0) {
            log(AIMDO_LOG_ERROR, "%s: zero-byte transfer handle=%p offset=%llu size=%lu\n",
                __func__, (void *)handle, (ull)(offset + done), requested);
            return false;
        }
        if (retried_read) {
            log(INFO, "%s: read retry recovered error=%lu offset=%llu size=%lu bytes_read=%lu\n",
                __func__, (DWORD)ERROR_NO_SYSTEM_RESOURCES, (ull)(offset + done), requested, got);
        }
        done += got;
        retried_read = false;
    }

    return true;
}

bool xfer_file_read_at(XferFileHandle file_handle, uint64_t offset, void *destination,
                       size_t size, bool mark_cold) {
    (void)mark_cold;
    return xfer_file_transfer_at(file_handle, offset, destination, size, false);
}

bool xfer_file_write_at(XferFileHandle file_handle, uint64_t offset, void *source, size_t size) {
    return xfer_file_transfer_at(file_handle, offset, source, size, true);
}
