#include "plat.h"
#include "aimdo-time.h"
#include "xfer-file.h"

#if !defined(_WIN32) && !defined(_WIN64)
#include <errno.h>
#include <sys/resource.h>

#define INTEGRATED_RAM_HEADROOM_MIN (2ULL * G)
#define INTEGRATED_RAM_HEADROOM_MAX (8ULL * G)
#define INTEGRATED_SIMPLE_ONLY_DEFICIT (-(ssize_t)(1ULL << 60))

/* Every ROCm VMM physical allocation holds a dmabuf file descriptor, so the
 * default soft limit runs out while VRAM is still available. Raise it to the
 * hard limit once at startup.
 */
static void raise_open_file_limit(void) {
    struct rlimit limit;

    if (getrlimit(RLIMIT_NOFILE, &limit) != 0 || limit.rlim_cur >= limit.rlim_max) {
        return;
    }
    limit.rlim_cur = limit.rlim_max;
    if (setrlimit(RLIMIT_NOFILE, &limit) != 0) {
        log(WARNING, "comfy-aimdo could not raise RLIMIT_NOFILE (errno=%d)\n", errno);
    }
}

static size_t calculate_integrated_ram_headroom(size_t total_bytes) {
    size_t headroom = total_bytes / 16;

    if (headroom < INTEGRATED_RAM_HEADROOM_MIN) {
        return INTEGRATED_RAM_HEADROOM_MIN;
    }
    if (headroom > INTEGRATED_RAM_HEADROOM_MAX) {
        return INTEGRATED_RAM_HEADROOM_MAX;
    }

    return headroom;
}

static bool is_integrated_cuda_device(CUdevice dev) {
    int integrated = 0;

    return CHECK_CU(cuDeviceGetAttribute(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, dev)) &&
           integrated;
}

static bool read_mem_available_bytes(size_t *mem_available_bytes) {
    char line[256];
    FILE *handle;

    if (!mem_available_bytes || !(handle = fopen("/proc/meminfo", "r"))) {
        return false;
    }

    while (fgets(line, sizeof(line), handle)) {
        unsigned long long mem_available_kib;

        if (sscanf(line, "MemAvailable: %llu kB", &mem_available_kib) == 1) {
            fclose(handle);
            *mem_available_bytes = (size_t)(mem_available_kib * K);
            return true;
        }
    }

    fclose(handle);
    return false;
}
#endif

_Thread_local AimdoContext *g_devctx;
int64_t simple_vram_headroom = VRAM_HEADROOM;
static bool nvml_pressure;

static AimdoContext *g_all_devctxs;
static size_t g_all_devctx_count;

void hostbuf_file_reader_cleanup(void);

SHARED_EXPORT
void set_simple_vram_headroom(int64_t bytes) {
    simple_vram_headroom = bytes;
}

SHARED_EXPORT
int64_t get_simple_vram_headroom(void) {
    return simple_vram_headroom;
}

SHARED_EXPORT
void set_nvml_pressure(bool enabled) {
    nvml_pressure = enabled;
}

SHARED_EXPORT
void *get_devctx(int device_id) {
    for (size_t i = 0; i < g_all_devctx_count; i++) {
        if (g_all_devctxs[i]._device_id == device_id) {
            return &g_all_devctxs[i];
        }
    }

    return NULL;
}

bool set_devctx_for_device(int device_id) {
    for (size_t i = 0; i < g_all_devctx_count; i++) {
        if (g_all_devctxs[i]._device_id == device_id) {
            set_devctx(&g_all_devctxs[i]);
            return true;
        }
    }
    set_devctx(NULL);
    return false;
}

bool set_devctx_for_current_cuda_device(void) {
    CUdevice device;

    if (!CHECK_CU(cuCtxGetDevice(&device))) {
        set_devctx(NULL);
        return false;
    }

    return set_devctx_for_device((int)device);
}

SHARED_EXPORT
bool plat_init() {
    log_reset_shots();
#if !defined(_WIN32) && !defined(_WIN64)
    raise_open_file_limit();
#endif
    if (!aimdo_cuda_runtime_init()) {
        return false;
    }
    if (!xfer_file_init()) {
        aimdo_cuda_runtime_cleanup();
        return false;
    }
    if (aimdo_setup_hooks()) {
        return true;
    }

    xfer_file_cleanup();
    aimdo_cuda_runtime_cleanup();
    return false;
}

SHARED_EXPORT
void plat_cleanup() {
    xfer_file_cleanup();
    aimdo_teardown_hooks();
    aimdo_cuda_runtime_cleanup();
}

bool cuda_budget_deficit(const char **prevailing_deficit_method) {
    uint64_t now = GET_TICK();
    size_t free_vram = 0;
    size_t total_vram = 0;
    bool used_nvml = false;

    if (now - control_timestamp_last_check < 2000) {
        return true;
    }
    control_timestamp_last_check = now;
    total_vram_last_check = total_vram_usage;

#if !defined(_WIN32) && !defined(_WIN64)
    if (integrated_device) {
        size_t mem_available = 0;

        if (!read_mem_available_bytes(&mem_available)) {
            deficit_sync = INTEGRATED_SIMPLE_ONLY_DEFICIT;
            return false;
        }

        deficit_sync = (ssize_t)integrated_ram_headroom - (ssize_t)mem_available;
        *prevailing_deficit_method = "/proc/meminfo (integrated RAM)";
        log(DEBUG,
            "%s: MemAvailable poll available=%zu MB headroom=%zu MB deficit_sync=%zd MB recorded=%zu MB\n",
            __func__, mem_available / M, integrated_ram_headroom / M,
            deficit_sync / (ssize_t)M, total_vram_usage / M);
        log(DEBUG, "%s: prevailing method %s\n", __func__, *prevailing_deficit_method);
        return true;
    }
#endif

#if (defined(_WIN32) || defined(_WIN64)) && defined(AIMDO_CUDA)
    used_nvml = nvml_device && aimdo_nvml_memory_info(nvml_device, &free_vram, &total_vram);
#endif
    if (!used_nvml && !CHECK_CU(cuMemGetInfo(&free_vram, &total_vram))) {
        return false;
    }
    deficit_sync = (ssize_t)VRAM_HEADROOM - (ssize_t)free_vram;
    log(DEBUG,
        "%s: device memory poll free=%zu MB total=%zu MB deficit_sync=%zd MB recorded=%zu MB\n",
        __func__, free_vram / M, total_vram / M, deficit_sync / (ssize_t)M, total_vram_usage / M);
    *prevailing_deficit_method = used_nvml ? "NVML" : "cuMemGetInfo";
    log(DEBUG, "%s: prevailing method %s\n", __func__, *prevailing_deficit_method);
    return true;
}

SHARED_EXPORT
void aimdo_analyze(void *devctx) {
    size_t free_bytes = 0, total_bytes = 0;

    set_devctx((AimdoContext *)devctx);

    log(DEBUG, "--- VRAM Stats ---\n");

#if (defined(_WIN32) || defined(_WIN64)) && defined(AIMDO_CUDA)
    if (!nvml_device || !aimdo_nvml_memory_info(nvml_device, &free_bytes, &total_bytes)) {
        CHECK_CU(cuMemGetInfo(&free_bytes, &total_bytes));
    }
#else
    CHECK_CU(cuMemGetInfo(&free_bytes, &total_bytes));
#endif
    log(DEBUG, "  Aimdo Recorded Usage:  %7zu MB\n", total_vram_usage / M);
    log(DEBUG, "  Device: %7zu MB / %7zu MB Free\n", free_bytes / M, total_bytes / M);

    vbars_analyze(devctx, true);
    allocations_analyze(true);
}

SHARED_EXPORT
uint64_t get_total_vram_usage(void *devctx) {
    set_devctx((AimdoContext *)devctx);
    return total_vram_usage;
}

SHARED_EXPORT
void cleanup(void) {
    for (size_t i = 0; i < g_all_devctx_count; i++) {
        set_devctx(&g_all_devctxs[i]);
        hostbuf_file_reader_cleanup();
        aimdo_wddm_cleanup();
        va_pool_cleanup();
        allocations_cleanup();

        free(highest_priority_p); /* FIXME: move the model_vbar. */
    }

    free(g_all_devctxs);
    g_all_devctxs = NULL;
    g_all_devctx_count = 0;
    set_devctx(NULL);
}

SHARED_EXPORT
bool init(const int *cuda_device_ids, const uint64_t *extra_vram_headrooms, size_t num_devices) {
    size_t i;

    if (g_all_devctxs ||
        !(g_all_devctxs = calloc(num_devices, sizeof(*g_all_devctxs)))) {
        return false;
    }
    g_all_devctx_count = num_devices;

    for (i = 0; i < num_devices; i++) {
        CUdevice dev;
        char dev_name[256];
        AimdoContext *devctx = &g_all_devctxs[i];

        devctx->_device_id = cuda_device_ids[i];
        devctx->_extra_vram_headroom = extra_vram_headrooms[i];
        devctx->_malloc_async_clamp = UINT64_MAX;
        devctx->_hostbuf_file_reader_active = -1;
        set_devctx(devctx);

        if (!allocations_init() ||
            !va_pool_init() ||
            !CHECK_CU(cuDeviceGet(&dev, cuda_device_ids[i])) ||
            !CHECK_CU(cuDeviceTotalMem(&vram_capacity, dev))) {
            goto fail;
        }

#if !defined(_WIN32) && !defined(_WIN64)
        devctx->_integrated_device = is_integrated_cuda_device(dev);
        if (devctx->_integrated_device) {
            devctx->_integrated_ram_headroom = calculate_integrated_ram_headroom(vram_capacity);
            log(INFO, "comfy-aimdo integrated Linux GPU RAM headroom: %zu MB\n",
                integrated_ram_headroom / M);
        }
#endif

#if (defined(_WIN32) || defined(_WIN64)) && defined(AIMDO_CUDA)
        if (!integrated_device && nvml_pressure) {
            if (aimdo_nvml_device_init(dev, &devctx->_nvml_device)) {
                log(INFO, "comfy-aimdo NVML pressure enabled\n");
            } else {
                log(WARNING, "comfy-aimdo NVML pressure unavailable; falling back to cuMemGetInfo\n");
            }
        }
#endif
        if (!aimdo_wddm_init(dev)) {
            goto fail;
        }

        if (!CHECK_CU(cuDeviceGetName(dev_name, sizeof(dev_name), dev))) {
            sprintf(dev_name, "<unknown>");
        }

        log(INFO, "comfy-aimdo inited for GPU: %s (VRAM: %zu MB)\n",
            dev_name, (size_t)(vram_capacity / (1024 * 1024)));
    }

    set_devctx(NULL);
    return true;

fail:
    cleanup();
    return false;
}
