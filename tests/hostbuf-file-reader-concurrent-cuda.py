import ctypes
import os
import tempfile
import threading

import torch

import comfy_aimdo.control as control
import comfy_aimdo.host_buffer as host_buffer


def _test_feature_detection_on_legacy_lib():
    """Verify optional symbols do not fail configuration on older aimdo binaries."""
    calls = []

    class FakeLegacyLib:
        def __init__(self):
            for name in (
                "hostbuf_allocate",
                "hostbuf_free",
                "hostbuf_get_raw_address",
                "hostbuf_extend",
                "hostbuf_read_file_slice",
                "hostbuf_file_reader_read",
                "hostbuf_file_writer_write",
                "xfer_file_write",
                "hostbuf_file_reader_cleanup",
                "hostbuf_register",
                "hostbuf_unregister",
                "hostbuf_truncate",
            ):
                setattr(self, name, self._make_fn(name))

        def _make_fn(self, name):
            def _fn(*args):
                calls.append((name, args))
                return True
            return _fn

    saved_lib = host_buffer.lib
    saved_cfg = host_buffer._lib_configured
    saved_flags = (
        host_buffer._has_read_batch,
        host_buffer._has_cold_policy,
        host_buffer._has_reclaim,
    )
    try:
        fake = FakeLegacyLib()
        host_buffer.lib = fake
        host_buffer._lib_configured = None
        assert host_buffer.has_read_batch() is False
        assert host_buffer.has_cold_policy() is False
        assert host_buffer.has_reclaim() is False
        assert host_buffer.set_cold_policy(force_cold=True, avail_mib=256) is False

        host_buffer.read_file_batch_to_device(
            file_obj=7,
            file_offsets=[0, 4096, 8192],
            sizes=[4096, 0, 2048],
            device_ptrs=[0x1000, 0x2000, 0x3000],
            stream=0,
            device=0,
            mark_cold=True,
        )
        single_calls = [c for c in calls if c[0] == "hostbuf_file_reader_read"]
        assert len(single_calls) == 2, f"Expected 2 single-read fallback calls, got {len(single_calls)}"
        assert single_calls[0][1][2] == 0 and single_calls[0][1][3] == 4096
        assert single_calls[1][1][2] == 8192 and single_calls[1][1][3] == 2048

        assert host_buffer.reclaim_file_reader(0) is True
        assert any(c[0] == "hostbuf_file_reader_cleanup" for c in calls)
    finally:
        host_buffer.lib = saved_lib
        host_buffer._lib_configured = saved_cfg
        (
            host_buffer._has_read_batch,
            host_buffer._has_cold_policy,
            host_buffer._has_reclaim,
        ) = saved_flags


def _test_concurrent_and_aborted_cuda_reads():
    assert torch.cuda.is_available(), "CUDA device required"
    control.init()
    control.init_device(0)
    assert host_buffer.has_read_batch() is True
    assert host_buffer.has_cold_policy() is True
    assert host_buffer.has_reclaim() is True

    # Create a 32 MiB test file with deterministic per-4KiB-page patterns.
    page_size = 4096
    num_pages = 8192  # 32 MiB
    expected_cpu = torch.arange(num_pages * (page_size // 4), dtype=torch.int32)
    raw_bytes = expected_cpu.numpy().tobytes()

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(raw_bytes)
        tf.flush()
        path = tf.name

    try:
        # 1) Concurrent multi-thread, multi-stream batch and single reads sharing device 0 ring
        num_threads = 4
        rounds = 6
        spans_per_round = 12
        errors = []
        barrier = threading.Barrier(num_threads)

        def worker(tid):
            try:
                torch.cuda.set_device(0)
                stream = torch.cuda.Stream(device=0)
                with open(path, "rb") as fh:
                    barrier.wait()
                    for r in range(rounds):
                        offsets = []
                        sizes = []
                        dests = []
                        dptrs = []
                        for s in range(spans_per_round):
                            page_idx = ((tid * 97 + r * 31 + s * 13) % (num_pages - 16))
                            n_pages = 1 + ((tid + r + s) % 8)  # 4 KiB .. 32 KiB
                            off = page_idx * page_size
                            sz = n_pages * page_size
                            buf = torch.empty(sz, dtype=torch.uint8, device="cuda:0")
                            offsets.append(off)
                            sizes.append(sz)
                            dests.append(buf)
                            dptrs.append(buf.data_ptr())

                        if (tid + r) % 3 == 0:
                            # Exercise single-read path concurrently with batch readers
                            for off, sz, dptr in zip(offsets, sizes, dptrs):
                                host_buffer.read_file_to_device(
                                    fh, off, sz, stream.cuda_stream, dptr, 0, mark_cold=False
                                )
                        else:
                            host_buffer.read_file_batch_to_device(
                                fh, offsets, sizes, dptrs, stream.cuda_stream, 0, mark_cold=False
                            )
                        stream.synchronize()

                        for off, sz, buf in zip(offsets, sizes, dests):
                            got = buf.cpu().numpy().tobytes()
                            want = raw_bytes[off:off + sz]
                            if got != want:
                                raise AssertionError(
                                    f"Data corruption tid={tid} round={r} off={off} sz={sz}"
                                )
            except BaseException as exc:
                errors.append((tid, exc))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"Concurrent reader errors: {errors}"

        # 2) Aborted/failed reads (past EOF and invalid fd) must not deadlock or corrupt subsequent reads
        stream = torch.cuda.Stream(device=0)
        with open(path, "rb") as fh:
            good_buf = torch.empty(page_size * 4, dtype=torch.uint8, device="cuda:0")
            host_buffer.read_file_to_device(
                fh, 0, good_buf.numel(), stream.cuda_stream, good_buf.data_ptr(), 0, mark_cold=False
            )

            # Force a mid-flight failure: read past EOF
            bad_buf = torch.empty(page_size * 4, dtype=torch.uint8, device="cuda:0")
            failed_eof = False
            try:
                host_buffer.read_file_batch_to_device(
                    fh,
                    [len(raw_bytes) + 65536],
                    [bad_buf.numel()],
                    [bad_buf.data_ptr()],
                    stream.cuda_stream,
                    0,
                    mark_cold=False,
                )
            except RuntimeError:
                failed_eof = True
            assert failed_eof, "Expected RuntimeError for past-EOF batch read"

            # Verify earlier in-flight transfer stayed intact
            stream.synchronize()
            assert good_buf.cpu().numpy().tobytes() == raw_bytes[:good_buf.numel()]

            # Verify invalid fd fails cleanly
            failed_fd = False
            try:
                host_buffer.read_file_to_device(
                    999999, 0, page_size, stream.cuda_stream, bad_buf.data_ptr(), 0, mark_cold=False
                )
            except RuntimeError:
                failed_fd = True
            assert failed_fd, "Expected RuntimeError for invalid fd"

            # Subsequent valid read must succeed with exact bytes
            after_buf = torch.empty(page_size * 8, dtype=torch.uint8, device="cuda:0")
            off = 123 * page_size
            host_buffer.read_file_batch_to_device(
                fh,
                [off, off + page_size * 4],
                [page_size * 4, page_size * 4],
                [after_buf.data_ptr(), after_buf.data_ptr() + page_size * 4],
                stream.cuda_stream,
                0,
                mark_cold=False,
            )
            stream.synchronize()
            assert after_buf.cpu().numpy().tobytes() == raw_bytes[off:off + after_buf.numel()]

            # 3) Idle staging reclamation must succeed and keep subsequent reads working
            assert host_buffer.reclaim_file_reader(0) is True
            assert host_buffer.reclaim_file_reader(-1) is True

            post_reclaim_buf = torch.empty(page_size * 4, dtype=torch.uint8, device="cuda:0")
            host_buffer.read_file_batch_to_device(
                fh,
                [page_size * 10],
                [post_reclaim_buf.numel()],
                [post_reclaim_buf.data_ptr()],
                stream.cuda_stream,
                0,
                mark_cold=False,
            )
            stream.synchronize()
            assert (
                post_reclaim_buf.cpu().numpy().tobytes()
                == raw_bytes[page_size * 10 : page_size * 14]
            )
    finally:
        os.unlink(path)


if __name__ == "__main__":
    _test_feature_detection_on_legacy_lib()
    _test_concurrent_and_aborted_cuda_reads()
    print("PASS: hostbuf-file-reader-concurrent-cuda")
