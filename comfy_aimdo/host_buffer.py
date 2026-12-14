import ctypes
import operator
import os

from . import control

lib = None
_lib_configured = None
_has_read_batch = False
_has_cold_policy = False
_has_reclaim = False

if os.name == "nt":
    import msvcrt


def _get_optional_symbol(cur_lib, name):
    try:
        return getattr(cur_lib, name)
    except AttributeError:
        return None


def _configure_lib(cur_lib):
    global lib, _lib_configured, _has_read_batch, _has_cold_policy, _has_reclaim
    if cur_lib is None or _lib_configured is cur_lib:
        return cur_lib
    cur_lib.hostbuf_allocate.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_bool]
    cur_lib.hostbuf_allocate.restype = ctypes.c_void_p

    cur_lib.hostbuf_free.argtypes = [ctypes.c_void_p]

    cur_lib.hostbuf_get_raw_address.argtypes = [ctypes.c_void_p]
    cur_lib.hostbuf_get_raw_address.restype = ctypes.c_void_p

    cur_lib.hostbuf_extend.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_bool,
                                       ctypes.c_bool, ctypes.POINTER(ctypes.c_int64)]
    cur_lib.hostbuf_extend.restype = ctypes.c_void_p

    cur_lib.hostbuf_read_file_slice.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,     # device
        ctypes.c_uint64,  # handle / fd
        ctypes.c_uint64,  # file_offset
        ctypes.c_uint64,  # size
        ctypes.c_uint64,  # offset
        ctypes.c_void_p,  # cuda stream (NULL = default stream)
        ctypes.c_uint64,  # device dest ptr (0 = blocking host-only)
    ]
    cur_lib.hostbuf_read_file_slice.restype = ctypes.c_bool

    cur_lib.hostbuf_file_reader_read.argtypes = [
        ctypes.c_int,     # device
        ctypes.c_uint64,  # handle / fd
        ctypes.c_uint64,  # file_offset
        ctypes.c_uint64,  # size
        ctypes.c_void_p,  # cuda stream
        ctypes.c_uint64,  # device dest ptr
        ctypes.c_bool,    # mark_cold
    ]
    cur_lib.hostbuf_file_reader_read.restype = ctypes.c_bool

    read_batch_sym = _get_optional_symbol(cur_lib, "hostbuf_file_reader_read_batch")
    _has_read_batch = read_batch_sym is not None
    if read_batch_sym is not None:
        read_batch_sym.argtypes = [
            ctypes.c_int,                    # device
            ctypes.c_uint64,                 # handle / fd
            ctypes.POINTER(ctypes.c_uint64), # file_offsets
            ctypes.POINTER(ctypes.c_uint64), # sizes
            ctypes.POINTER(ctypes.c_uint64), # device_ptrs
            ctypes.c_size_t,                 # count
            ctypes.c_void_p,                 # cuda stream
            ctypes.c_bool,                   # mark_cold
        ]
        read_batch_sym.restype = ctypes.c_bool

    cold_policy_sym = _get_optional_symbol(cur_lib, "xfer_file_set_cold_policy")
    _has_cold_policy = cold_policy_sym is not None
    if cold_policy_sym is not None:
        cold_policy_sym.argtypes = [ctypes.c_int, ctypes.c_uint64]
        cold_policy_sym.restype = None

    cur_lib.hostbuf_file_writer_write.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
                                                  ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
    cur_lib.hostbuf_file_writer_write.restype = ctypes.c_bool

    cur_lib.xfer_file_write.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    cur_lib.xfer_file_write.restype = ctypes.c_bool

    cleanup_sym = _get_optional_symbol(cur_lib, "hostbuf_file_reader_cleanup")
    if cleanup_sym is not None:
        cleanup_sym.argtypes = []

    reclaim_sym = _get_optional_symbol(cur_lib, "hostbuf_file_reader_reclaim")
    _has_reclaim = reclaim_sym is not None
    if reclaim_sym is not None:
        reclaim_sym.argtypes = [ctypes.c_int]
        reclaim_sym.restype = ctypes.c_bool

    cur_lib.hostbuf_register.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    cur_lib.hostbuf_register.restype = ctypes.c_bool

    cur_lib.hostbuf_unregister.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    cur_lib.hostbuf_unregister.restype = ctypes.c_bool

    cur_lib.hostbuf_truncate.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_bool]
    cur_lib.hostbuf_truncate.restype = ctypes.c_bool

    lib = cur_lib
    _lib_configured = cur_lib
    return cur_lib


def _get_lib():
    cur_lib = lib if lib is not None else control.lib
    if cur_lib is None:
        raise RuntimeError("aimdo library is not loaded")
    return _configure_lib(cur_lib)


def has_read_batch():
    """Return True if the loaded aimdo library exports hostbuf_file_reader_read_batch."""
    cur_lib = lib if lib is not None else control.lib
    if cur_lib is None:
        return False
    _configure_lib(cur_lib)
    return _has_read_batch


def has_cold_policy():
    """Return True if the loaded aimdo library exports xfer_file_set_cold_policy."""
    cur_lib = lib if lib is not None else control.lib
    if cur_lib is None:
        return False
    _configure_lib(cur_lib)
    return _has_cold_policy


def has_reclaim():
    """Return True if the loaded aimdo library exports hostbuf_file_reader_reclaim."""
    cur_lib = lib if lib is not None else control.lib
    if cur_lib is None:
        return False
    _configure_lib(cur_lib)
    return _has_reclaim


if control.lib is not None:
    _configure_lib(control.lib)


_UINT64_MAX = (1 << 64) - 1


def _validate_int(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an int") from exc


def _validate_u64(value, name):
    iv = _validate_int(value, name)
    if iv < 0 or iv > _UINT64_MAX:
        raise ValueError(f"{name} must be in [0, {_UINT64_MAX}]")
    return iv


def _validate_transfer_span(file_offset, size, device_ptr, index=None):
    prefix = "" if index is None else f"item {index}: "
    off = _validate_u64(file_offset, f"{prefix}file_offset")
    sz = _validate_u64(size, f"{prefix}size")
    dptr = _validate_u64(device_ptr, f"{prefix}device_ptr")
    if sz > 0:
        if dptr == 0:
            raise ValueError(f"{prefix}device_ptr must be non-zero for non-empty transfer")
        if off > _UINT64_MAX - sz:
            raise ValueError(f"{prefix}file_offset + size overflows uint64")
        if dptr > _UINT64_MAX - sz:
            raise ValueError(f"{prefix}device_ptr + size overflows uint64")
    return off, sz, dptr


def _file_handle(file_obj):
    if isinstance(file_obj, int):
        return file_obj

    fd = file_obj.fileno()
    return msvcrt.get_osfhandle(fd) if os.name == "nt" else fd


def read_file_to_device(file_obj, file_offset, size, stream, device_ptr, device, mark_cold=True):
    cur_lib = _get_lib()
    file_offset, size, device_ptr = _validate_transfer_span(file_offset, size, device_ptr)
    dev = _validate_int(device, "device")
    if dev < 0:
        raise ValueError("device must be non-negative")
    stream_val = _validate_u64(0 if stream is None else stream, "stream")
    if size == 0:
        return
    if not cur_lib.hostbuf_file_reader_read(dev, _file_handle(file_obj),
                                            file_offset, size, stream_val or None,
                                            device_ptr, bool(mark_cold)):
        raise RuntimeError("hostbuf_file_reader_read failed")


def read_file_batch_to_device(file_obj, file_offsets, sizes, device_ptrs, stream, device, mark_cold=True):
    """Read multiple file spans into device memory asynchronously on ``stream``.

    All spans are validated up front (non-negative uint64 bounds, non-zero
    destination pointers for non-empty spans, and no uint64 addition overflow)
    before either native batch or single-read fallback dispatch. HtoD copies are
    enqueued on ``stream`` and callers must synchronize ``stream`` before
    consuming the destination buffers on another stream or host.
    """
    cur_lib = _get_lib()
    count = len(file_offsets)
    if count != len(sizes) or count != len(device_ptrs):
        raise ValueError("file_offsets, sizes, and device_ptrs must have equal length")
    dev = _validate_int(device, "device")
    if dev < 0:
        raise ValueError("device must be non-negative")
    stream_val = _validate_u64(0 if stream is None else stream, "stream")
    if count == 0:
        return

    offsets = []
    size_vals = []
    dptrs = []
    for idx, (raw_off, raw_sz, raw_dptr) in enumerate(zip(file_offsets, sizes, device_ptrs)):
        off_i, sz_i, dptr_i = _validate_transfer_span(raw_off, raw_sz, raw_dptr, index=idx)
        offsets.append(off_i)
        size_vals.append(sz_i)
        dptrs.append(dptr_i)

    handle = _file_handle(file_obj)
    stream_arg = stream_val or None
    cold = bool(mark_cold)
    if _has_read_batch:
        arr_t = ctypes.c_uint64 * count
        c_offsets = arr_t(*offsets)
        c_sizes = arr_t(*size_vals)
        c_dptrs = arr_t(*dptrs)
        if not cur_lib.hostbuf_file_reader_read_batch(dev, handle,
                                                      c_offsets, c_sizes, c_dptrs, count,
                                                      stream_arg, cold):
            raise RuntimeError("hostbuf_file_reader_read_batch failed")
        return

    # Single-read fallback for older binaries without hostbuf_file_reader_read_batch
    for off_i, sz_i, dptr_i in zip(offsets, size_vals, dptrs):
        if sz_i == 0:
            continue
        if not cur_lib.hostbuf_file_reader_read(dev, handle, off_i, sz_i,
                                                stream_arg, dptr_i, cold):
            raise RuntimeError("hostbuf_file_reader_read fallback failed")


def set_cold_policy(force_cold=False, avail_mib=0):
    """Configure runtime cold-read cache-bypass policy for mark_cold=True reads.

    Args:
        force_cold: If True, always bypass the OS page cache when mark_cold=True.
        avail_mib: Available-RAM threshold in MiB below which cold bypass activates
            (0 disables RAM-gated bypass; when both are unset, default buffered I/O
            semantics are preserved).

    Returns:
        True if the native binary supports cold policy configuration, False on
        older binaries without ``xfer_file_set_cold_policy``.

    Note:
        O_DIRECT / FILE_FLAG_NO_BUFFERING bypass applies only to 4 KiB-aligned
        offsets, sizes, and staging buffers; unaligned spans and unsupported files
        fall back to buffered I/O.
    """
    cur_lib = _get_lib()
    avail_mib_int = _validate_u64(avail_mib, "avail_mib")
    if not _has_cold_policy:
        return False
    cur_lib.xfer_file_set_cold_policy(1 if force_cold else 0, avail_mib_int)
    return True


def write_device_to_file(file_obj, file_offset, size, stream, device_ptr, device):
    """Write through the bounded staging ring; the source stream and file writes finish before return."""
    cur_lib = _get_lib()
    file_offset, size, device_ptr = _validate_transfer_span(file_offset, size, device_ptr)
    dev = _validate_int(device, "device")
    if dev < 0:
        raise ValueError("device must be non-negative")
    stream_val = _validate_u64(0 if stream is None else stream, "stream")
    if size == 0:
        return
    if not cur_lib.hostbuf_file_writer_write(dev, _file_handle(file_obj),
                                             file_offset, size, stream_val or None, device_ptr):
        raise RuntimeError("hostbuf_file_writer_write failed")


def write_host_to_file(file_obj, file_offset, size, host_ptr):
    cur_lib = _get_lib()
    if not cur_lib.xfer_file_write(_file_handle(file_obj), int(file_offset), int(host_ptr), int(size)):
        raise RuntimeError("xfer_file_write failed")


def cleanup_file_reader():
    cur_lib = _get_lib()
    cleanup_sym = _get_optional_symbol(cur_lib, "hostbuf_file_reader_cleanup")
    if cleanup_sym is not None:
        cleanup_sym()


def reclaim_file_reader(device=-1):
    """Synchronize and release idle pinned staging buffers (up to 192 MiB/device).

    Pass ``device >= 0`` to reclaim a specific CUDA device or ``device = -1`` to
    reclaim across all initialized devices. Returns True when targeted/all-device
    reclamation is supported and succeeds, or False when unsupported (older
    binaries lacking ``hostbuf_file_reader_reclaim``) or reclamation cannot
    complete cleanly.
    """
    cur_lib = _get_lib()
    dev = _validate_int(device, "device")
    if not _has_reclaim:
        return False
    return bool(cur_lib.hostbuf_file_reader_reclaim(dev))


class HostBuffer:
    def __init__(self, size, prewarm=0, max_grow_size=0, mark_cold=True):
        cur_lib = _get_lib()
        size = int(size)
        max_mmap_size = max(size, int(max_grow_size))
        self.size = 0
        self.prewarm = max(0, int(prewarm))
        self._ptr = cur_lib.hostbuf_allocate(self.prewarm, max_mmap_size, bool(mark_cold))
        if not self._ptr:
            raise RuntimeError("HostBuffer allocation failed")
        if size:
            self.extend(size)

    def get_raw_address(self):
        ptr = _get_lib().hostbuf_get_raw_address(self._ptr)
        return int(ptr) if ptr else 0

    def extend(self, size, reallocate=False, register=True):
        size = int(size)
        size_delta = ctypes.c_int64(0)
        ptr = _get_lib().hostbuf_extend(self._ptr, size, bool(reallocate), bool(register),
                                        ctypes.byref(size_delta))
        self.size += size_delta.value
        if not ptr and size:
            raise RuntimeError("HostBuffer.extend failed")
        return int(ptr) if ptr else 0

    def read_file_slice(self, file_obj, file_offset, size, offset=0, stream=0, device_ptr=0, device=-1):
        device = -1 if device is None else int(device)
        if not _get_lib().hostbuf_read_file_slice(self._ptr, device, _file_handle(file_obj),
                                                  int(file_offset), int(size), int(offset),
                                                  int(stream) or None, int(device_ptr)):
            raise RuntimeError("HostBuffer.read_file_slice failed")
        self.size = max(self.size, int(offset) + int(size))

    def register(self, offset, size):
        if not _get_lib().hostbuf_register(self._ptr, int(offset), int(size)):
            raise RuntimeError("HostBuffer.register failed")

    def unregister(self, offset):
        if not _get_lib().hostbuf_unregister(self._ptr, int(offset)):
            raise RuntimeError("HostBuffer.unregister failed")

    def truncate(self, size, do_unregister=True):
        if not _get_lib().hostbuf_truncate(self._ptr, int(size), bool(do_unregister)):
            raise RuntimeError("HostBuffer.truncate failed")
        self.size = int(size)

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            cur_lib = lib if lib is not None else getattr(control, "lib", None)
            if cur_lib is not None:
                _configure_lib(cur_lib).hostbuf_free(ptr)
            self._ptr = None
