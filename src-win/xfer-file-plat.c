#include "plat.h"
#include "xfer-file.h"

#include <windows.h>
#include <winternl.h>

enum {
    /* FileInformationClass values from the Windows FILE_INFORMATION_CLASS enum. */
    XFER_FILE_ACCESS_INFORMATION = 8,
    XFER_FILE_MODE_INFORMATION = 16,
    /* FILE_MODE_INFORMATION flags from the Windows file mode definitions. */
    XFER_FILE_MODE_SYNCHRONOUS_IO_ALERT = 0x10,
    XFER_FILE_MODE_SYNCHRONOUS_IO_NONALERT = 0x20,
};

typedef NTSTATUS (NTAPI *NtQueryInformationFileFn)(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG, ULONG);

static DWORD g_io_event_fls = FLS_OUT_OF_INDEXES;
static NtQueryInformationFileFn g_query_information_file;

static VOID WINAPI xfer_file_fls_cleanup(PVOID data) {
    if (data) {
        CloseHandle((HANDLE)data);
    }
}

void xfer_file_plat_init(void) {
    if (!g_query_information_file) {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");

        if (ntdll) {
            g_query_information_file = (NtQueryInformationFileFn)GetProcAddress(ntdll, "NtQueryInformationFile");
        }
    }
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

static bool xfer_file_query_information(HANDLE handle, ULONG information_class, void *information,
                                        ULONG information_size) {
    IO_STATUS_BLOCK status_block = { 0 };
    NTSTATUS status;

    if (!g_query_information_file) {
        return false;
    }
    status = g_query_information_file(handle, &status_block, information, information_size, information_class);
    return status == 0 && status_block.Information == information_size;
}

/* Windows serializes concurrent ReadFile/WriteFile calls on a synchronous HANDLE
 * inside the file-object lock. A separate overlapped handle lets workers use
 * independent offsets without that lock.
 */
XferFileHandle xfer_file_dup_handle(XferFileHandle file_handle, bool write, bool *overlapped) {
    HANDLE orig = (HANDLE)(uintptr_t)file_handle;
    DWORD access = write ? FILE_WRITE_DATA : FILE_READ_DATA;
    ACCESS_MASK original_access;
    FILE_STANDARD_INFO standard_info;
    ULONG mode;
    HANDLE reopened;

    *overlapped = false;
    if (GetFileType(orig) != FILE_TYPE_DISK) {
        return file_handle;
    }
    if (!xfer_file_query_information(orig, XFER_FILE_MODE_INFORMATION, &mode, sizeof(mode))) {
        return file_handle;
    }
    *overlapped = !(mode & (XFER_FILE_MODE_SYNCHRONOUS_IO_ALERT | XFER_FILE_MODE_SYNCHRONOUS_IO_NONALERT));
    if (mode != XFER_FILE_MODE_SYNCHRONOUS_IO_NONALERT ||
        !GetFileInformationByHandleEx(orig, FileStandardInfo, &standard_info, sizeof(standard_info)) ||
        standard_info.Directory || standard_info.DeletePending ||
        !xfer_file_query_information(orig, XFER_FILE_ACCESS_INFORMATION,
                                     &original_access, sizeof(original_access)) ||
        !(original_access & access) || (original_access & DELETE)) {
        return file_handle;
    }
    reopened = ReOpenFile(orig, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          FILE_FLAG_OVERLAPPED);
    if (reopened == INVALID_HANDLE_VALUE) {
        *overlapped = false;
        return file_handle;
    }
    *overlapped = true;
    return (XferFileHandle)(uintptr_t)reopened;
}

void xfer_file_close_dup_handle(XferFileHandle orig, XferFileHandle dup) {
    if (dup && dup != orig) {
        CloseHandle((HANDLE)(uintptr_t)dup);
    }
}

static bool xfer_file_transfer_at(XferFileHandle file_handle, XferFileHandle original_file_handle,
                                  uint64_t offset, void *buffer, size_t size, bool write, bool async_handle) {
    HANDLE handle = (HANDLE)(uintptr_t)file_handle;
    HANDLE original = (HANDLE)(uintptr_t)original_file_handle;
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
        bool overlapped_error = false;
        uint64_t request_offset = write && offset == XFER_FILE_APPEND_OFFSET ?
                                 XFER_FILE_APPEND_OFFSET : offset + done;
        DWORD requested = (DWORD)MIN((size_t)XFER_FILE_CHUNK_SIZE, size - done);
        OVERLAPPED overlapped = {
            .Offset = (DWORD)(request_offset & 0xffffffffu),
            .OffsetHigh = (DWORD)(request_offset >> 32),
            .hEvent = event,
        };

        BOOL ok = write ? WriteFile(handle, (char *)buffer + done, requested,
                                    async_handle ? NULL : &got, &overlapped) :
                          ReadFile(handle, (char *)buffer + done, requested,
                                   async_handle ? NULL : &got, &overlapped);
        DWORD err = ok ? ERROR_SUCCESS : GetLastError();

        if (err == ERROR_IO_PENDING || (ok && async_handle)) {
            ok = GetOverlappedResult(handle, &overlapped, &got, !ok);
            if (!ok) {
                overlapped_error = true;
                err = GetLastError();
            }
        }
        if (!ok) {
            if (err == ERROR_LOCK_VIOLATION && handle != original) {
                handle = original;
                async_handle = false;
                continue;
            }
            log(AIMDO_LOG_ERROR, "%s: %s failed error=%lu handle=%p offset=%llu size=%lu\n",
                __func__, overlapped_error ? "GetOverlappedResult" : (write ? "WriteFile" : "ReadFile"),
                err, (void *)handle, (ull)request_offset, requested);
            result = false;
            break;
        }
        if (got == 0) {
            log(AIMDO_LOG_ERROR, "%s: zero-byte transfer handle=%p offset=%llu size=%lu\n",
                __func__, (void *)handle, (ull)request_offset, requested);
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

bool xfer_file_read_at(XferFileHandle file_handle, XferFileHandle original_file_handle,
                       uint64_t offset, void *destination, size_t size, bool mark_cold, bool overlapped) {
    (void)mark_cold;
    return xfer_file_transfer_at(file_handle, original_file_handle, offset, destination,
                                 size, false, overlapped);
}

bool xfer_file_write_at(XferFileHandle file_handle, XferFileHandle original_file_handle,
                        uint64_t offset, void *source, size_t size, bool overlapped) {
    return xfer_file_transfer_at(file_handle, original_file_handle, offset, source,
                                 size, true, overlapped);
}
