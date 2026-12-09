import ctypes
import operator
import os

from . import control

lib = control.lib

if os.name == "nt":
    import msvcrt

if lib is not None:
    lib.hostbuf_allocate.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_bool]
    lib.hostbuf_allocate.restype = ctypes.c_void_p

    lib.hostbuf_free.argtypes = [ctypes.c_void_p]

    lib.hostbuf_get_raw_address.argtypes = [ctypes.c_void_p]
    lib.hostbuf_get_raw_address.restype = ctypes.c_void_p

    lib.hostbuf_extend.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_bool,
                                   ctypes.c_bool, ctypes.POINTER(ctypes.c_int64)]
    lib.hostbuf_extend.restype = ctypes.c_void_p

    lib.hostbuf_read_file_slice.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,     # device
        ctypes.c_uint64,  # handle / fd
        ctypes.c_uint64,  # file_offset
        ctypes.c_uint64,  # size
        ctypes.c_uint64,  # offset
        ctypes.c_void_p,  # cuda stream (NULL = default stream)
        ctypes.c_uint64,  # device dest ptr (0 = blocking host-only)
    ]
    lib.hostbuf_read_file_slice.restype = ctypes.c_bool

    lib.hostbuf_file_reader_read.argtypes = [
        ctypes.c_int,     # device
        ctypes.c_uint64,  # handle / fd
        ctypes.c_uint64,  # file_offset
        ctypes.c_uint64,  # size
        ctypes.c_void_p,  # cuda stream
        ctypes.c_uint64,  # device dest ptr
        ctypes.c_bool,    # mark_cold
    ]
    lib.hostbuf_file_reader_read.restype = ctypes.c_bool

    lib.hostbuf_file_reader_read_batch.argtypes = [
        ctypes.c_int,                    # device
        ctypes.c_uint64,                 # handle / fd
        ctypes.POINTER(ctypes.c_uint64), # file_offsets
        ctypes.POINTER(ctypes.c_uint64), # sizes
        ctypes.POINTER(ctypes.c_uint64), # device_ptrs
        ctypes.c_size_t,                 # count
        ctypes.c_void_p,                 # cuda stream
        ctypes.c_bool,                   # mark_cold
    ]
    lib.hostbuf_file_reader_read_batch.restype = ctypes.c_bool

    lib.xfer_file_set_cold_policy.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.xfer_file_set_cold_policy.restype = None

    lib.hostbuf_file_writer_write.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
                                             ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
    lib.hostbuf_file_writer_write.restype = ctypes.c_bool

    lib.xfer_file_write.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    lib.xfer_file_write.restype = ctypes.c_bool

    lib.hostbuf_file_reader_cleanup.argtypes = []

    lib.hostbuf_register.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.hostbuf_register.restype = ctypes.c_bool

    lib.hostbuf_unregister.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.hostbuf_unregister.restype = ctypes.c_bool

    lib.hostbuf_truncate.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_bool]
    lib.hostbuf_truncate.restype = ctypes.c_bool


_UINT64_MAX = (1 << 64) - 1


def _validate_u64(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int")
    try:
        iv = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an int") from exc
    if iv < 0 or iv > _UINT64_MAX:
        raise ValueError(f"{name} must be in [0, {_UINT64_MAX}]")
    return iv


def _file_handle(file_obj):
    if isinstance(file_obj, int):
        return file_obj

    fd = file_obj.fileno()
    return msvcrt.get_osfhandle(fd) if os.name == "nt" else fd


def read_file_to_device(file_obj, file_offset, size, stream, device_ptr, device, mark_cold=True):
    if lib is None:
        raise RuntimeError("aimdo library is not loaded")
    file_offset = _validate_u64(file_offset, "file_offset")
    size = _validate_u64(size, "size")
    device_ptr = _validate_u64(device_ptr, "device_ptr")
    if not lib.hostbuf_file_reader_read(int(device), _file_handle(file_obj),
                                        file_offset, size, int(stream) or None,
                                        device_ptr, bool(mark_cold)):
        raise RuntimeError("hostbuf_file_reader_read failed")


def read_file_batch_to_device(file_obj, file_offsets, sizes, device_ptrs, stream, device, mark_cold=True):
    """Read multiple file spans into device memory asynchronously on ``stream``.

    Arguments are validated before starting transfers; HtoD copies are enqueued
    on ``stream`` and callers must synchronize ``stream`` before consuming the
    destination buffers on another stream or host.
    """
    if lib is None:
        raise RuntimeError("aimdo library is not loaded")
    count = len(file_offsets)
    if count != len(sizes) or count != len(device_ptrs):
        raise ValueError("file_offsets, sizes, and device_ptrs must have equal length")
    if count == 0:
        return
    offsets = [_validate_u64(x, "file_offsets element") for x in file_offsets]
    size_vals = [_validate_u64(x, "sizes element") for x in sizes]
    dptrs = [_validate_u64(x, "device_ptrs element") for x in device_ptrs]
    arr_t = ctypes.c_uint64 * count
    c_offsets = arr_t(*offsets)
    c_sizes = arr_t(*size_vals)
    c_dptrs = arr_t(*dptrs)
    if not lib.hostbuf_file_reader_read_batch(int(device), _file_handle(file_obj),
                                              c_offsets, c_sizes, c_dptrs, count,
                                              int(stream) or None, bool(mark_cold)):
        raise RuntimeError("hostbuf_file_reader_read_batch failed")


def set_cold_policy(force_cold=False, avail_mib=0):
    """Configure runtime cold-read cache-bypass policy for mark_cold=True reads.

    Args:
        force_cold: If True, always bypass the OS page cache when mark_cold=True.
        avail_mib: Available-RAM threshold in MiB below which cold bypass activates
            (0 disables RAM-gated bypass; when both are unset, default buffered I/O
            semantics are preserved).

    Note:
        O_DIRECT / FILE_FLAG_NO_BUFFERING bypass applies only to 4 KiB-aligned
        offsets, sizes, and staging buffers; unaligned spans and unsupported files
        fall back to buffered I/O.
    """
    if lib is None:
        raise RuntimeError("aimdo library is not loaded")
    avail_mib_int = _validate_u64(avail_mib, "avail_mib")
    lib.xfer_file_set_cold_policy(1 if force_cold else 0, avail_mib_int)


def write_device_to_file(file_obj, file_offset, size, stream, device_ptr, device):
    """Write through the bounded staging ring; the source stream and file writes finish before return."""
    if not lib.hostbuf_file_writer_write(int(device), _file_handle(file_obj),
                                         int(file_offset), int(size), int(stream) or None, int(device_ptr)):
        raise RuntimeError("hostbuf_file_writer_write failed")


def write_host_to_file(file_obj, file_offset, size, host_ptr):
    if not lib.xfer_file_write(_file_handle(file_obj), int(file_offset), int(host_ptr), int(size)):
        raise RuntimeError("xfer_file_write failed")


def cleanup_file_reader():
    lib.hostbuf_file_reader_cleanup()


class HostBuffer:
    def __init__(self, size, prewarm=0, max_grow_size=0, mark_cold=True):
        size = int(size)
        max_mmap_size = max(size, int(max_grow_size))
        self.size = 0
        self.prewarm = max(0, int(prewarm))
        self._ptr = lib.hostbuf_allocate(self.prewarm, max_mmap_size, bool(mark_cold))
        if not self._ptr:
            raise RuntimeError("HostBuffer allocation failed")
        if size:
            self.extend(size)

    def get_raw_address(self):
        ptr = lib.hostbuf_get_raw_address(self._ptr)
        return int(ptr) if ptr else 0

    def extend(self, size, reallocate=False, register=True):
        size = int(size)
        size_delta = ctypes.c_int64(0)
        ptr = lib.hostbuf_extend(self._ptr, size, bool(reallocate), bool(register),
                                 ctypes.byref(size_delta))
        self.size += size_delta.value
        if not ptr and size:
            raise RuntimeError("HostBuffer.extend failed")
        return int(ptr) if ptr else 0

    def read_file_slice(self, file_obj, file_offset, size, offset=0, stream=0, device_ptr=0, device=-1):
        device = -1 if device is None else int(device)
        if not lib.hostbuf_read_file_slice(self._ptr, device, _file_handle(file_obj),
                                           int(file_offset), int(size), int(offset),
                                           int(stream) or None, int(device_ptr)):
            raise RuntimeError("HostBuffer.read_file_slice failed")
        self.size = max(self.size, int(offset) + int(size))

    def register(self, offset, size):
        if not lib.hostbuf_register(self._ptr, int(offset), int(size)):
            raise RuntimeError("HostBuffer.register failed")

    def unregister(self, offset):
        if not lib.hostbuf_unregister(self._ptr, int(offset)):
            raise RuntimeError("HostBuffer.unregister failed")

    def truncate(self, size, do_unregister=True):
        if not lib.hostbuf_truncate(self._ptr, int(size), bool(do_unregister)):
            raise RuntimeError("HostBuffer.truncate failed")
        self.size = int(size)

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            if lib is not None:
                lib.hostbuf_free(ptr)
            self._ptr = None
