import gc

import comfy_aimdo.control as aimdo
import torch
import torch.nn.functional as F


M = 1024 * 1024
G = 1024 * M
ERROR = "aimdo memory compile error"

assert aimdo.init("cuda")
assert aimdo.init_device(torch.cuda.current_device())
torch.empty(1, device="cuda")
torch.cuda.synchronize()
assert torch.cuda.get_allocator_backend() == "cudaMallocAsync"
baseline = aimdo.get_total_vram_usage()

# 1. OOM inside an ATen op unwinds and frees graph-owned temporaries before Python resumes.
graph = aimdo.record(torch.cuda.current_stream())
graph.push("block")
budget = min(torch.cuda.mem_get_info()[0], 64 * G)
n = (int(budget * 0.15) // 2) // 6144 * 6144
x = torch.empty(n, dtype=torch.bfloat16, device="cuda")
filler = torch.empty(int(budget * 0.15), dtype=torch.uint8, device="cuda")
q = x.view(-1, 48, 128).transpose(0, 1).float()
try:
    F.rms_norm(q, (128,), eps=1e-5)
except torch.OutOfMemoryError:
    pass
else:
    raise AssertionError("expected torch.OutOfMemoryError from rms_norm")
del q, filler, x, graph
gc.collect()
torch.cuda.synchronize()
assert aimdo.get_total_vram_usage() == baseline

# 2. Freeing large and small graph allocations after OOM while keeping a survivor alive.
graph = aimdo.record(torch.cuda.current_stream())
outer_freed = torch.empty(8 * M, dtype=torch.uint8, device="cuda")
graph.push("block")
inner_large = torch.empty(8 * M, dtype=torch.uint8, device="cuda")
inner_small = torch.empty(M, dtype=torch.uint8, device="cuda")
survivor = torch.empty(8 * M, dtype=torch.uint8, device="cuda")
survivor.fill_(42)
try:
    torch.empty(65 * G, dtype=torch.uint8, device="cuda")
except torch.OutOfMemoryError:
    pass
else:
    raise AssertionError("expected torch.OutOfMemoryError from oversized allocation")
del outer_freed, inner_large, inner_small
gc.collect()
graph.abort()
assert graph.rogue_count == 1
del graph
gc.collect()
assert survivor[0].item() == 42
del survivor
gc.collect()
torch.cuda.synchronize()
assert aimdo.get_total_vram_usage() == baseline

# 3. Freeing a graph allocation while paused fails the graph cleanly without aborting the process.
graph = aimdo.record(torch.cuda.current_stream())
graph.push("block")
paused_alloc = torch.empty(8 * M, dtype=torch.uint8, device="cuda")
graph.pause()
del paused_alloc
gc.collect()
try:
    graph.resume()
except RuntimeError as error:
    assert ERROR in str(error)
else:
    raise AssertionError(f"resuming after freeing while paused did not raise {ERROR}")
graph.abort()
assert graph.rogue_count == 0
del graph
gc.collect()
torch.cuda.synchronize()
assert aimdo.get_total_vram_usage() == baseline

aimdo.deinit()
print("CUDA malloc graph OOM/failed free test passed")
