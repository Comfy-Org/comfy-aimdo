import comfy_aimdo.control as aimdo
import torch


M = 1024 * 1024


def start():
    assert aimdo.init("cuda")
    assert aimdo.init_device(torch.cuda.current_device())
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()


start()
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
graph.pause()
with graph.use_stream(capture_stream):
    with torch.cuda.graph(cuda_graph, stream=capture_stream, capture_error_mode="thread_local"):
        counter.mul_(2)
        # Without pause(sync=True) the capture is seen on the active graph's stream.
        # The teardown is queued, and nothing drains the queue before deinit().
        del old
graph.resume()
torch.cuda.current_stream().wait_stream(capture_stream)
cuda_graph.replay()
torch.cuda.synchronize()
assert counter.eq(2).all().item()
assert not graph.pop()
assert aimdo.get_total_vram_usage() >= baseline + 8 * M

# deinit() must release the queued graph while aimdo's device state still exists,
# not leave it to be released against the next init's state.
aimdo.deinit()
start()
baseline = aimdo.get_total_vram_usage()

fresh = aimdo.record(torch.cuda.current_stream())
value = torch.empty(8 * M, dtype=torch.uint8, device="cuda")
del value
assert not fresh.pop()
assert aimdo.get_total_vram_usage() == baseline + 8 * M
del fresh
assert aimdo.get_total_vram_usage() == baseline

# A graph from before deinit() is abandoned, not released against the new state.
del cuda_graph, graph
assert aimdo.get_total_vram_usage() == baseline

aimdo.deinit()
print("CUDA malloc graph deinit with deferred teardown test passed")
