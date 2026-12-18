import comfy_aimdo.control as aimdo
import torch


M = 1024 * 1024

assert aimdo.init("cuda")
assert aimdo.init_device(torch.cuda.current_device())
torch.empty(1, device="cuda")
torch.cuda.synchronize()
baseline = aimdo.get_total_vram_usage()

old = aimdo.record(torch.cuda.current_stream())
value = torch.empty(8 * M, dtype=torch.uint8, device="cuda")
del value
assert not old.pop()
assert aimdo.get_total_vram_usage() == baseline + 8 * M

counter = torch.ones(1024, device="cuda")
capture_stream = torch.cuda.Stream()
cuda_graph = torch.cuda.CUDAGraph()

graph = aimdo.record(torch.cuda.current_stream())
torch.cuda.synchronize()
capture_stream.wait_stream(torch.cuda.current_stream())
graph.pause(sync=True)
with graph.use_stream(capture_stream):
    with torch.cuda.graph(cuda_graph, stream=capture_stream, capture_error_mode="thread_local"):
        counter.mul_(2)
        before = aimdo.get_total_vram_usage()
        # Teardown of a completed graph during another graph's capture must not
        # synchronize the context, or CUDA invalidates the capture.
        del old
        assert aimdo.get_total_vram_usage() == before
graph.resume(sync=True)
assert aimdo.get_total_vram_usage() == before - 8 * M

torch.cuda.current_stream().wait_stream(capture_stream)
cuda_graph.replay()
torch.cuda.synchronize()
assert counter.eq(2).all().item()
assert not graph.pop()

del cuda_graph, graph
aimdo.deinit()
print("CUDA malloc graph destroy during capture test passed")
