# Emptying the cache frees the memory of every device with only one of them
# current. Each free must come off the usage of the device that owned it.
import comfy_aimdo.control as aimdo
import torch


M = 1024 * 1024
SIZE = 256 * M

if torch.cuda.device_count() < 2:
    print("free on other device test skipped, it needs 2 GPUs")
    raise SystemExit

# Device 0 is current when the cache is emptied, whether aimdo manages it or not.
for devices in ([0, 1], [1]):
    assert aimdo.init()
    assert aimdo.init_devices(devices)
    try:
        torch.cuda.set_device(0)
        for device in ("cuda:0", "cuda:1"):
            torch.empty(1, device=device)
        torch.cuda.empty_cache()
        before = aimdo.get_total_vram_usage()

        for _ in range(3):
            x = torch.empty(SIZE, dtype=torch.uint8, device="cuda:1")
            assert aimdo.get_total_vram_usage() >= before + SIZE
            del x
            assert torch.cuda.current_device() == 0
            torch.cuda.empty_cache()
            used = aimdo.get_total_vram_usage()
            assert used <= before, f"{(used - before) // M} MB still counted after the free with {devices=}"
    finally:
        aimdo.deinit()

print("free on other device test passed")
