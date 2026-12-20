import ctypes
import os
import tempfile
from pathlib import Path

if os.name == "nt":
    import msvcrt

import comfy_aimdo.control as aimdo
import torch

assert aimdo.init()
try:
    torch.cuda.init()
    assert aimdo.init_device(torch.cuda.current_device())
    from comfy_aimdo.host_buffer import write_host_to_file

    def assert_write_fails(file, offset, size, pointer, message):
        try:
            write_host_to_file(file, offset, size, pointer)
        except RuntimeError:
            return
        raise AssertionError(message)

    chunk = 2 * 1024 * 1024
    payload = ctypes.create_string_buffer(chunk + 1)
    ctypes.memset(ctypes.addressof(payload), 0x31, chunk)
    ctypes.memset(ctypes.addressof(payload) + chunk, 0x32, 1)
    prefix = bytes([0x55]) * (3 * chunk)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "transfer.bin"
        path.write_bytes(prefix)
        with path.open("rb", buffering=0) as file:
            assert_write_fails(file, 0, chunk + 1, ctypes.addressof(payload),
                               "read-only file write unexpectedly succeeded")
        assert path.read_bytes() == prefix

        offset = 2 * chunk + 7
        with path.open("r+b", buffering=0) as file:
            write_host_to_file(file, offset, chunk + 1, ctypes.addressof(payload))
        actual = path.read_bytes()
        assert actual[:offset] == prefix[:offset]
        assert actual[offset:] == payload.raw[:chunk + 1]
        assert len(actual) == offset + chunk + 1

        if os.name == "nt":
            lock_offset = chunk - 1
            lock_length = 2
            path.write_bytes(prefix)
            with path.open("r+b", buffering=0) as owner:
                owner.seek(lock_offset)
                msvcrt.locking(owner.fileno(), msvcrt.LK_NBLCK, lock_length)
                try:
                    with path.open("r+b", buffering=0) as other:
                        assert_write_fails(other, 0, chunk + 1, ctypes.addressof(payload),
                                           "write through another handle bypassed its byte-range lock")
                    owner.seek(lock_offset)
                    assert owner.read(lock_length) == prefix[lock_offset:lock_offset + lock_length]
                    owner.seek(0)
                    write_host_to_file(owner, 0, chunk + 1, ctypes.addressof(payload))
                    owner.seek(lock_offset)
                    assert owner.read(lock_length) == payload.raw[lock_offset:lock_offset + lock_length]
                finally:
                    owner.seek(lock_offset)
                    msvcrt.locking(owner.fileno(), msvcrt.LK_UNLCK, lock_length)
            actual = path.read_bytes()
            assert actual[:chunk + 1] == payload.raw[:chunk + 1]
            assert actual[chunk + 1:] == prefix[chunk + 1:]
finally:
    aimdo.deinit()

print("file handle modes test passed")
