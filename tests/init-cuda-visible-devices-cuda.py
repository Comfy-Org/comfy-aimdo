# ComfyUI calls init() before it imports torch, and sets CUDA_VISIBLE_DEVICES
# for --cuda-device after it. On Windows, init() maps the CUDA driver, so there
# is room near it for the hooks, but it must not initialise CUDA: the driver
# reads the variable once, at cuInit().
import ctypes
import os

import comfy_aimdo.control as aimdo


driver = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvcuda.dll")
check_mapping = os.name == "nt" and os.path.isfile(driver)
if check_mapping:
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    assert not kernel32.GetModuleHandleW("nvcuda64.dll")

assert aimdo.init("cuda")
if check_mapping:
    assert kernel32.GetModuleHandleW("nvcuda64.dll")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch  # noqa: E402

# Not device_count(): torch applies CUDA_VISIBLE_DEVICES itself there.
assert not torch.cuda.is_available()
aimdo.deinit()
print("init CUDA_VISIBLE_DEVICES test passed")
