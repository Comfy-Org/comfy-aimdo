#include "plat.h"
#include "aimdo-time.h"

#include <windows.h>
#include <dxgi1_4.h>
#include "dxcore_c.h"

#if defined(__HIP_PLATFORM_AMD__)
#include <winternl.h>
#include <d3dkmthk.h>
#pragma comment(lib, "gdi32.lib")

/* Dedicated memory in use on the adapter by all processes: the figure Task Manager
 * and the "GPU Adapter Memory \ Dedicated Usage" performance counter show.
 */
static bool adapter_dedicated_usage(uint64_t *bytes)
{
    D3DKMT_QUERYSTATISTICS qs = {0};
    ULONG nr_segments, i;
    uint64_t total = 0;
    LUID luid;

    if (!adapter_luid_valid) {
        return false;
    }
    memcpy(&luid, &adapter_luid, sizeof(luid));
    qs.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
    qs.AdapterLuid = luid;
    if (D3DKMTQueryStatistics(&qs) < 0) {
        return false;
    }
    nr_segments = qs.QueryResult.AdapterInformation.NbSegments;

    for (i = 0; i < nr_segments; i++) {
        memset(&qs, 0, sizeof(qs));
        qs.Type = D3DKMT_QUERYSTATISTICS_SEGMENT;
        qs.AdapterLuid = luid;
        qs.QuerySegment.SegmentId = i;
        if (D3DKMTQueryStatistics(&qs) < 0) {
            return false;
        }
        if (!qs.QueryResult.SegmentInformation.Aperture) {
            total += qs.QueryResult.SegmentInformation.BytesResident;
        }
    }
    *bytes = total;
    return true;
}
#endif

#if defined(__HIP_PLATFORM_AMD__)
typedef union {
    struct {
        char name[256];
        char uuid[16];
        char luid[8];
    };
    void *ptr;
    unsigned long long ull;
    unsigned char bytes[4096];
} AimdoHipDeviceProp;
#endif

bool aimdo_wddm_init(CUdevice dev)
{
    int fail_code = 1;
    LUID cuda_luid;
    char adapter_name[256];
    IDXGIFactory4 *factory;
    IDXGIAdapter1 *adapter;
    UINT i;

    factory = NULL;
    adapter = NULL;
    adapter_name[0] = '\0';
    if (g_wddm_adapter) {
        g_wddm_adapter->lpVtbl->Release(g_wddm_adapter);
        g_wddm_adapter = NULL;
    }
    if (g_dxcore_adapter) {
        g_dxcore_adapter->lpVtbl->Release(g_dxcore_adapter);
        g_dxcore_adapter = NULL;
    }

#if defined(__HIP_PLATFORM_AMD__)
    AimdoHipDeviceProp hip_props = {0};

    if (!g_device_get_properties ||
        !CHECK_CU(g_device_get_properties(hip_props.bytes, dev))) {
        goto fail;
    }
    memcpy(&cuda_luid, hip_props.luid, sizeof(cuda_luid));
    memcpy(&adapter_luid, &cuda_luid, sizeof(cuda_luid));
    adapter_luid_valid = true;
#else
    unsigned int node_mask;
    if (!CHECK_CU(cuDeviceGetLuid((char *)&cuda_luid, &node_mask, dev))) {
        goto fail;
    }
#endif

    fail_code++;

    {
        IDXCoreAdapterFactory *dxcore_factory = NULL;
        if (SUCCEEDED(DXCoreCreateAdapterFactory(&IID_IDXCoreAdapterFactory, (void **)&dxcore_factory))) {
            IDXCoreAdapter *d_adapter = NULL;
            if (SUCCEEDED(dxcore_factory->lpVtbl->GetAdapterByLuid(dxcore_factory, &cuda_luid, &IID_IDXCoreAdapter, (void **)&d_adapter))) {
                DXCoreAdapterMemoryBudgetNodeSegmentGroup nodeSegmentGroup = {0};
                DXCoreAdapterMemoryBudget test_budget = {0};
                nodeSegmentGroup.segmentGroup = DXCoreSegmentGroup_Local;

                if (SUCCEEDED(d_adapter->lpVtbl->QueryState(d_adapter, DXCoreAdapterState_AdapterMemoryBudget, sizeof(nodeSegmentGroup), &nodeSegmentGroup, sizeof(test_budget), &test_budget))) {
                    g_dxcore_adapter = d_adapter;
                    d_adapter->lpVtbl->GetProperty(d_adapter, DXCoreAdapterProperty_DriverDescription, sizeof(adapter_name), adapter_name);
                    adapter_name[sizeof(adapter_name) - 1] = '\0';
                    log(INFO,
                        "comfy-aimdo DXCore adapter match: %s runtime_luid=%08lx:%08lx\n",
                        adapter_name,
                        (unsigned long)(unsigned int)cuda_luid.HighPart,
                        (unsigned long)cuda_luid.LowPart);
                } else {
                    d_adapter->lpVtbl->Release(d_adapter);
                }
            }
            dxcore_factory->lpVtbl->Release(dxcore_factory);
        }
    }

    if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory4, (void **)&factory))) {
        if (g_dxcore_adapter) return true;
        goto fail;
    }

    for (i = 0; factory->lpVtbl->EnumAdapters1(factory, i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        adapter->lpVtbl->GetDesc1(adapter, &desc);

        if (desc.AdapterLuid.LowPart == cuda_luid.LowPart &&
            desc.AdapterLuid.HighPart == cuda_luid.HighPart) {
            if (!WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, adapter_name,
                                     sizeof(adapter_name), NULL, NULL)) {
                strcpy(adapter_name, "<unknown>");
            }

            if (FAILED(adapter->lpVtbl->QueryInterface(adapter, &IID_IDXGIAdapter3, (void **)&g_wddm_adapter))) {
                adapter->lpVtbl->Release(adapter);
                break;
            }

            log(INFO,
                "comfy-aimdo WDDM adapter match: %s runtime_luid=%08lx:%08lx dxgi_luid=%08lx:%08lx\n",
                adapter_name,
                (unsigned long)(unsigned int)cuda_luid.HighPart,
                (unsigned long)cuda_luid.LowPart,
                (unsigned long)(unsigned int)desc.AdapterLuid.HighPart,
                (unsigned long)desc.AdapterLuid.LowPart);

            adapter->lpVtbl->Release(adapter);
            factory->lpVtbl->Release(factory);
            return true;
        }
        adapter->lpVtbl->Release(adapter);
    }

    if (factory) {
        factory->lpVtbl->Release(factory);
    }

    if (g_dxcore_adapter) {
        return true;
    }

fail:
    g_wddm_adapter = NULL;
    if (g_dxcore_adapter) {
        g_dxcore_adapter->lpVtbl->Release(g_dxcore_adapter);
        g_dxcore_adapter = NULL;
    }
    log(WARNING, "comfy-aimdo WDDM init failed (%d). aimdo is blind to the driver sysmem fallback policy\n", fail_code);
    return false;
}

/* Apparently this is still too small for all common graphics VRAM spikes.
 * However we can't pad too much on the smaller cards, and its not the end
 * of the world if we page out a little bit because it will adapt and correct
 * quickly.
 */

/* FIXME: This should be 0 if sysmem fallback is disabled by the user */
#if defined(__HIP_PLATFORM_AMD__)
/* On AMD, Windows puts large allocations in shared memory well before the
 * budget is reached: in a direct test, requests of 1-2 GiB were demoted with
 * a third of the card free when the freed space was in gaps smaller than the
 * request. With other processes counted (below), a quarter of the card kept
 * our test decodes on the card. One 32 GB card; scaling it is an assumption.
 */
#define WDDM_BUDGET_HEADROOM MAX(512 * 1024 * 1024, (int64_t)(vram_capacity / 4))
#else
#define WDDM_BUDGET_HEADROOM (512 * 1024 * 1024)
#endif

/* A model load can allocate several GB per second, so a stale budget is
 * overshot long before the next poll if this is in the order of seconds.
 */
#define WDDM_POLL_INTERVAL_MS 100

#define CUDA_BUDGET_HEADROOM (192 * 1024 * 1024)
#define NVML_BUDGET_HEADROOM (512 * 1024 * 1024)

bool poll_budget_deficit(const char **prevailing_deficit_method)
{
    DXGI_QUERY_VIDEO_MEMORY_INFO info;
    uint64_t effective_budget = vram_capacity;
    size_t free_vram = 0, total_vram = 0;
    bool budget_queried = false;
    bool used_nvml = false;
    uint64_t process_usage = 0;
    ssize_t deficit, limit;

    uint64_t now = GET_TICK();

    if (now - wddm_timestamp_last_check < WDDM_POLL_INTERVAL_MS) {
        return true;
    }
    wddm_timestamp_last_check = now;
    total_vram_last_check = total_vram_usage;

    *prevailing_deficit_method = "Physical Capacity (Fallback)";

    if (g_dxcore_adapter) {
        DXCoreAdapterMemoryBudgetNodeSegmentGroup nodeSegmentGroup = {0};
        DXCoreAdapterMemoryBudget budget = {0};
        nodeSegmentGroup.segmentGroup = DXCoreSegmentGroup_Local;

        if (SUCCEEDED(g_dxcore_adapter->lpVtbl->QueryState(g_dxcore_adapter, DXCoreAdapterState_AdapterMemoryBudget, sizeof(nodeSegmentGroup), &nodeSegmentGroup, sizeof(budget), &budget))) {
            effective_budget = budget.budget;
            *prevailing_deficit_method = "DXCore budget";
            budget_queried = true;
            process_usage = budget.currentUsage;
            log(DEBUG,
                "%s: DXCore budget=%zu MB usage=%zu MB reservation=%zu MB available=%zu MB\n",
                __func__, (size_t)(budget.budget / M), (size_t)(budget.currentUsage / M),
                (size_t)(budget.currentReservation / M),
                (size_t)(budget.availableForReservation / M));
        } else {
            log(WARNING, "comfy-aimdo DXCore VRAM query failed. Falling back to WDDM...\n");
        }
    }

    if (!budget_queried && g_wddm_adapter) {
        if (SUCCEEDED(g_wddm_adapter->lpVtbl->QueryVideoMemoryInfo(g_wddm_adapter, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            effective_budget = info.Budget;
            *prevailing_deficit_method = "WDDM budget";
            budget_queried = true;
            process_usage = info.CurrentUsage;
            log(DEBUG,
                "%s: WDDM budget=%zu MB usage=%zu MB reservation=%zu MB available=%zu MB\n",
                __func__, (size_t)(info.Budget / M), (size_t)(info.CurrentUsage / M),
                (size_t)(info.CurrentReservation / M),
                (size_t)(info.AvailableForReservation / M));
        } else {
            log(WARNING, "comfy-aimdo WDDM VRAM query failed. Using physical capacity as fallback\n");
        }
    }

    limit = (ssize_t)effective_budget;

#if defined(__HIP_PLATFORM_AMD__)
    if (budget_queried) {
        /* Windows reports the budget of the whole card, whatever other
         * processes hold, until about three quarters of the card is committed.
         * From then on it reports a lower figure, and for the process holding
         * the most that figure is already short by roughly what the others
         * hold: taking them off it would count them twice. So take them off
         * the highest budget seen and use the lower of the two. hipMemGetInfo
         * below does not see the other processes either.
         */
        uint64_t adapter_usage = 0;

        if (effective_budget > wddm_budget_max) {
            wddm_budget_max = effective_budget;
        }
        if (process_usage && adapter_dedicated_usage(&adapter_usage) && adapter_usage > process_usage) {
            ssize_t others = (ssize_t)(adapter_usage - process_usage);

            limit = MIN(limit, (ssize_t)wddm_budget_max - others);
            log(DEBUG, "%s: adapter usage=%zu MB other processes=%zu MB limit=%zd MB\n", __func__,
                (size_t)(adapter_usage / M), (size_t)(others / M), limit / (ssize_t)M);
        }
    }
#endif

    /* budget_deficit() reads deficit_sync without a lock: publish it once, complete. */
    deficit = (ssize_t)total_vram_usage + (ssize_t)WDDM_BUDGET_HEADROOM - limit;

#if defined(AIMDO_CUDA)
    used_nvml = nvml_device && aimdo_nvml_memory_info(nvml_device, &free_vram, &total_vram);
#endif
    if (used_nvml || CHECK_CU(cuMemGetInfo(&free_vram, &total_vram))) {
        ssize_t headroom = used_nvml ? NVML_BUDGET_HEADROOM : CUDA_BUDGET_HEADROOM / 2;
        ssize_t deficit_cuda = headroom - (ssize_t)free_vram;

        log(DEBUG,
            "%s: device memory free=%zu MB total=%zu MB deficit_cuda=%zd MB\n",
            __func__, free_vram / M, total_vram / M, deficit_cuda / (ssize_t)M);

        if (deficit_cuda > deficit) {
            deficit = deficit_cuda;
            *prevailing_deficit_method = used_nvml ? "NVML (Windows)" : "cuMemGetInfo (Windows)";
        }
    }

    deficit_sync = deficit;

    log(DEBUG, "%s: prevailing method %s\n", __func__, *prevailing_deficit_method);
    return true;
}

void aimdo_wddm_cleanup(void)
{
    if (g_wddm_adapter) {
        g_wddm_adapter->lpVtbl->Release(g_wddm_adapter);
        g_wddm_adapter = NULL;
    }
    if (g_dxcore_adapter) {
        g_dxcore_adapter->lpVtbl->Release(g_dxcore_adapter);
        g_dxcore_adapter = NULL;
    }
}
