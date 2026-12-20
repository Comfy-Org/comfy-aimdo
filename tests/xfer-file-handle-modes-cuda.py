import ctypes
import tempfile
from pathlib import Path

import comfy_aimdo.control as aimdo
import torch

assert aimdo.init()
try:
    torch.cuda.init()
    assert aimdo.init_device(torch.cuda.current_device())
    from comfy_aimdo.host_buffer import write_host_to_file

    chunk = 2 * 1024 * 1024
    payload = ctypes.create_string_buffer(chunk + 1)
    ctypes.memset(ctypes.addressof(payload), 0x31, chunk)
    ctypes.memset(ctypes.addressof(payload) + chunk, 0x32, 1)
    prefix = bytes([0x55]) * (3 * chunk)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "transfer.bin"
        path.write_bytes(prefix)
        with path.open("rb", buffering=0) as file:
            try:
                write_host_to_file(file, 0, chunk + 1, ctypes.addressof(payload))
            except RuntimeError:
                pass
            else:
                raise AssertionError("read-only file write unexpectedly succeeded")
        assert path.read_bytes() == prefix

        offset = 2 * chunk + 7
        with path.open("r+b", buffering=0) as file:
            write_host_to_file(file, offset, chunk + 1, ctypes.addressof(payload))
        actual = path.read_bytes()
        assert actual[:offset] == prefix[:offset]
        assert actual[offset:] == payload.raw[:chunk + 1]
        assert len(actual) == offset + chunk + 1
finally:
    aimdo.deinit()

print("file handle modes test passed")
