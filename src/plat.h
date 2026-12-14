#pragma once

#include "gpu_dispatch.h"

/* NOTE: cuda_runtime.h is banned here. Always use the driver APIs.
 * Keep SDK headers out of this project and add any required duck-types
 * to the repo-owned ABI headers instead.
 */

typedef int cudaError_t;
typedef struct CUstream_st *cudaStream_t;

#if defined(__HIP_PLATFORM_AMD__) && !defined(_WIN32) && !defined(_WIN64)
#include <sys/mman.h>
/* Work around ROCm VMM unmap behavior by reprotecting the range after unmap.
 * On systems where this is fixed, remapping PROT_NONE is harmless.
 */
#define unmap_workaround(va, size) \
    mmap((void *)(va), (size), PROT_NONE, \
         MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE | MAP_ANONYMOUS, -1, 0)
#else
#define unmap_workaround(va, size)
#endif

#include <string.h>
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <assert.h>

/* control.c */
bool cuda_budget_deficit(const char **prevailing_deficit_method);

#if defined(_WIN32) || defined(_WIN64)

#define SHARED_EXPORT __declspec(dllexport)

#include <BaseTsd.h>

typedef SSIZE_T ssize_t;

/* shmem-detect.c */
bool aimdo_wddm_init(CUdevice dev);
void aimdo_wddm_cleanup();
bool poll_budget_deficit(const char **prevailing_deficit_method);
/* cuda-detour.c */
bool aimdo_setup_hooks();
void aimdo_teardown_hooks();

#else

#define SHARED_EXPORT

static inline bool aimdo_wddm_init(CUdevice dev) { return true; }
static inline void aimdo_wddm_cleanup() {}
bool aimdo_setup_hooks(void);
void aimdo_teardown_hooks(void);

static inline bool poll_budget_deficit(const char **prevailing_deficit_method) {
    return cuda_budget_deficit(prevailing_deficit_method);
}

#endif

/* module-load.c */
void *aimdo_find_loaded_module(const char *const *libraries, size_t library_count);

#include "control.h"

#define cuInit                      g_cuda.p_cuInit
#define cuGetErrorString            g_cuda.p_cuGetErrorString
#define cuCtxGetDevice              g_cuda.p_cuCtxGetDevice
#define cuCtxSynchronize            g_cuda.p_cuCtxSynchronize
#define cuStreamSynchronize         g_cuda.p_cuStreamSynchronize
#define cuDeviceGet                 g_cuda.p_cuDeviceGet
#define cuDeviceGetAttribute        g_cuda.p_cuDeviceGetAttribute
#define cuDeviceTotalMem            g_cuda.p_cuDeviceTotalMem
#define cuDeviceGetName             g_cuda.p_cuDeviceGetName
#define cuMemGetInfo                g_cuda.p_cuMemGetInfo
#define cuMemAllocHost              g_cuda.p_cuMemAllocHost
#define cuMemFreeHost               g_cuda.p_cuMemFreeHost
#define cuMemHostRegister           g_cuda.p_cuMemHostRegister
#define cuMemHostUnregister         g_cuda.p_cuMemHostUnregister
#define cuMemAddressReserve         g_cuda.p_cuMemAddressReserve
#define cuMemAddressFree            g_cuda.p_cuMemAddressFree
#define cuMemCreate                 g_cuda.p_cuMemCreate
#define cuMemMap                    g_cuda.p_cuMemMap
#define cuMemSetAccess              g_cuda.p_cuMemSetAccess
#define cuMemUnmap                  g_cuda.p_cuMemUnmap
#define cuMemRelease                g_cuda.p_cuMemRelease
#define cuMemcpyHtoDAsync           g_cuda.p_cuMemcpyHtoDAsync
#define cuMemcpyDtoHAsync           g_cuda.p_cuMemcpyDtoHAsync
#define cuEventCreate               g_cuda.p_cuEventCreate
#define cuEventDestroy              g_cuda.p_cuEventDestroy
#define cuEventRecord               g_cuda.p_cuEventRecord
#define cuEventSynchronize          g_cuda.p_cuEventSynchronize
#define cuDeviceGetLuid             g_cuda.p_cuDeviceGetLuid

#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

/* NOTE: align_to must be power of 2 */
#define ALIGN_UP(x, align_to) (((x) + (align_to) - 1) & ~((align_to) - 1))

#define CUDA_PAGE_SIZE   (2 << 20)
#define CUDA_ALIGN_UP(s) ALIGN_UP(s, CUDA_PAGE_SIZE)

typedef unsigned long long ull;
#define K 1024
#define M (K * K)
#define G (M * K)

enum DebugLevels {
    __NONE__ = -1,
    /* Default to everything so if python itegration is hosed, we see prints. */
    ALL = 0,
    CRITICAL,
    AIMDO_LOG_ERROR,
    WARNING,
    INFO,
    DEBUG,
    VERBOSE,
    VVERBOSE,
};

/* debug.c */
extern int log_level;
extern uint64_t log_shot_counter;
const char *get_level_str(int level);
void log_reset_shots();
void aimdo_log(int level, const char *file, int line, const char *format, ...);

#define do_log(do_shot_counter, level, ...) {                                                   \
    static _Thread_local uint64_t _sc_;                                                         \
    if ((!log_level || log_level >= (level)) && _sc_ < log_shot_counter) {                      \
        _sc_ = (do_shot_counter) ? log_shot_counter : 0;                                        \
        aimdo_log((level), __FILE__, __LINE__, __VA_ARGS__);                                    \
    }                                                                                           \
}

#define log(level, ...) do_log(false, level, __VA_ARGS__)
#define log_shot(level, ...) do_log(true, level, __VA_ARGS__)

/* The default VRAM headroom. Different deficit methods with BYO headroom */
#define VRAM_HEADROOM (256 * 1024 * 1024)
extern int64_t simple_vram_headroom;

static inline ssize_t budget_deficit(size_t size) {
    ssize_t deficit_simple, deficit_delta;
    ssize_t deficit;
    const char *prevailing_deficit_method = "unknown";

    poll_budget_deficit(&prevailing_deficit_method);
    deficit_simple = (ssize_t)(total_vram_usage + size) + (ssize_t)simple_vram_headroom -
                     (ssize_t)vram_capacity;
    deficit_delta = deficit_sync + (ssize_t)total_vram_usage -
                    (ssize_t)total_vram_last_check + (ssize_t)size;
    deficit = MAX(deficit_simple, deficit_delta) + (ssize_t)extra_vram_headroom;
    if (deficit > 0) {
        log(DEBUG, "%s: Prevailing Method: %s Deficit: %zu Extra Headroom: %zu Alloc Size %zu\n", __func__,
            deficit_simple > deficit_delta ? "simple" : prevailing_deficit_method,
            (size_t)deficit / M, (size_t)extra_vram_headroom / M, size / M);
    }
    return deficit;
}

static inline int check_cu_impl(CUresult res, const char *label, int oom_level, int error_level) {
    if (res != CUDA_SUCCESS) {
        const char* desc;
        if (cuGetErrorString(res, &desc) != CUDA_SUCCESS) {
            desc = "<FATAL - CANNOT PARSE CUDA ERROR CODE>";

        }
        log(res == CUDA_ERROR_OUT_OF_MEMORY ? oom_level : error_level,
            "CUDA API FAILED (%d): %s: %s\n", (int)res, label, desc);
    }
    return (res == CUDA_SUCCESS);
}
#define CHECK_CU(x) check_cu_impl((x), #x, VVERBOSE, DEBUG)
#define CHECK_CU_OOM_ERROR(x) check_cu_impl((x), #x, AIMDO_LOG_ERROR, DEBUG)
#define CHECK_CU_ERROR(x) check_cu_impl((x), #x, VVERBOSE, AIMDO_LOG_ERROR)

typedef struct AimdoDeviceCtxGuard {
    bool active;
    bool switched;
    bool use_hip_device;
    bool release_on_leave;
    CUdevice target_device;
    int prev_hip_device;
} AimdoDeviceCtxGuard;

/* Ensure the calling thread's GPU driver context matches device_id before
 * creating events, allocating host staging memory, or submitting async copies.
 * When cached_primary_ctx is provided, a primary context retained for cross-
 * device access stays retained in *cached_primary_ctx until released cleanly.
 */
static inline bool aimdo_device_ctx_enter(int device_id, CUcontext *cached_primary_ctx,
                                          AimdoDeviceCtxGuard *guard) {
    if (!guard || device_id < 0) {
        return false;
    }
    memset(guard, 0, sizeof(*guard));

    if (!cuCtxGetDevice) {
        log(AIMDO_LOG_ERROR, "%s: cuCtxGetDevice is unavailable\n", __func__);
        return false;
    }

    CUdevice target_dev = (CUdevice)device_id;
    if (cuDeviceGet && !CHECK_CU(cuDeviceGet(&target_dev, device_id))) {
        return false;
    }

    CUdevice cur_dev = -1;
    CUresult get_res = cuCtxGetDevice(&cur_dev);
    if (get_res == CUDA_SUCCESS && cur_dev == target_dev) {
        guard->active = true;
        guard->target_device = target_dev;
        return true;
    }

    if (g_cuda.p_cuDevicePrimaryCtxRetain &&
        g_cuda.p_cuDevicePrimaryCtxRelease &&
        g_cuda.p_cuCtxPushCurrent &&
        g_cuda.p_cuCtxPopCurrent) {
        CUcontext ctx = cached_primary_ctx ? *cached_primary_ctx : NULL;
        bool newly_retained = false;

        if (!ctx) {
            if (!CHECK_CU(g_cuda.p_cuDevicePrimaryCtxRetain(&ctx, target_dev)) || !ctx) {
                return false;
            }
            newly_retained = true;
        }
        if (!CHECK_CU(g_cuda.p_cuCtxPushCurrent(ctx))) {
            if (newly_retained) {
                CHECK_CU(g_cuda.p_cuDevicePrimaryCtxRelease(target_dev));
            }
            return false;
        }

        CUdevice verify_dev = -1;
        if (!CHECK_CU(cuCtxGetDevice(&verify_dev)) || verify_dev != target_dev) {
            CUcontext popped = NULL;
            CHECK_CU(g_cuda.p_cuCtxPopCurrent(&popped));
            if (newly_retained) {
                CHECK_CU(g_cuda.p_cuDevicePrimaryCtxRelease(target_dev));
            }
            log(AIMDO_LOG_ERROR, "%s: pushed context device mismatch got=%d want=%d\n",
                __func__, (int)verify_dev, (int)target_dev);
            return false;
        }

        if (cached_primary_ctx) {
            if (newly_retained) {
                *cached_primary_ctx = ctx;
            }
            guard->release_on_leave = false;
        } else {
            guard->release_on_leave = true;
        }
        guard->active = true;
        guard->switched = true;
        guard->use_hip_device = false;
        guard->target_device = target_dev;
        return true;
    }

    if (g_cuda.p_hipSetDevice) {
        int prev_dev = (get_res == CUDA_SUCCESS) ? (int)cur_dev : -1;

        if (!CHECK_CU(g_cuda.p_hipSetDevice((int)target_dev))) {
            return false;
        }
        CUdevice verify_dev = -1;
        if (!CHECK_CU(cuCtxGetDevice(&verify_dev)) || verify_dev != target_dev) {
            if (prev_dev >= 0) {
                CHECK_CU(g_cuda.p_hipSetDevice(prev_dev));
            }
            log(AIMDO_LOG_ERROR, "%s: hipSetDevice mismatch got=%d want=%d\n",
                __func__, (int)verify_dev, (int)target_dev);
            return false;
        }
        guard->active = true;
        guard->switched = true;
        guard->use_hip_device = true;
        guard->target_device = target_dev;
        guard->prev_hip_device = prev_dev;
        return true;
    }

    log(AIMDO_LOG_ERROR,
        "%s: current GPU context device=%d (res=%d) does not match requested device=%d\n",
        __func__, (int)cur_dev, (int)get_res, (int)target_dev);
    return false;
}

static inline void aimdo_device_ctx_leave(AimdoDeviceCtxGuard *guard) {
    if (!guard || !guard->active) {
        return;
    }
    if (guard->switched) {
        if (guard->use_hip_device) {
            if (guard->prev_hip_device >= 0 && g_cuda.p_hipSetDevice) {
                CHECK_CU(g_cuda.p_hipSetDevice(guard->prev_hip_device));
            }
        } else {
            if (g_cuda.p_cuCtxPopCurrent) {
                CUcontext popped = NULL;
                CHECK_CU(g_cuda.p_cuCtxPopCurrent(&popped));
            }
            if (guard->release_on_leave && g_cuda.p_cuDevicePrimaryCtxRelease) {
                CHECK_CU(g_cuda.p_cuDevicePrimaryCtxRelease(guard->target_device));
            }
        }
    }
    memset(guard, 0, sizeof(*guard));
}

static inline void aimdo_device_ctx_release_cached(int device_id, CUcontext *cached_primary_ctx) {
    if (!cached_primary_ctx || !*cached_primary_ctx) {
        return;
    }
    CUdevice target_dev = (CUdevice)device_id;
    if (cuDeviceGet) {
        CHECK_CU(cuDeviceGet(&target_dev, device_id));
    }
    if (g_cuda.p_cuDevicePrimaryCtxRelease) {
        CHECK_CU(g_cuda.p_cuDevicePrimaryCtxRelease(target_dev));
    }
    *cached_primary_ctx = NULL;
}

static inline CUresult three_stooges(CUdeviceptr vaddr, size_t size, int device,
                                     CUmemGenericAllocationHandle *handle) {
    CUmemGenericAllocationHandle h = 0;
    CUresult err;

    CUmemAllocationProp prop = {
        .type = CU_MEM_ALLOCATION_TYPE_PINNED,
        .location.type = CU_MEM_LOCATION_TYPE_DEVICE,
        .location.id = device,
    };

    CUmemAccessDesc accessDesc = {
        .location.type = CU_MEM_LOCATION_TYPE_DEVICE,
        .location.id = device,
        .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };

    if (!CHECK_CU_ERROR(err = cuMemCreate(&h, size, &prop, 0))) {
        goto fail;
    }
    if (!CHECK_CU_ERROR(err = cuMemMap(vaddr, size, 0, h, 0))) {
        goto fail_mmap;
    }
    if (!CHECK_CU_ERROR(err = cuMemSetAccess(vaddr, size, &accessDesc, 1))) {
        goto fail_access;
    }
    total_vram_usage += size;

    *handle = h;
    return CUDA_SUCCESS;

fail_access:
    CHECK_CU_ERROR(cuMemUnmap(vaddr, size));
    unmap_workaround(vaddr, size);
fail_mmap:
    CHECK_CU_ERROR(cuMemRelease(h));
fail:
    return err;
}

/* vrambuf.c */
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
bool va_pool_init(void);
void va_pool_cleanup(void);
#else
static inline bool va_pool_init(void) { return true; }
static inline void va_pool_cleanup(void) {}
#endif

/* model_vbar.c */
bool vbars_free(ssize_t size);
SHARED_EXPORT
uint64_t vbars_analyze(void *devctx, bool only_dirty);

/* pyt-cu-alloc.c */
int aimdo_cuda_malloc(CUdeviceptr *dptr, size_t size,
                      CUresult (*true_cuMemAlloc_v2)(CUdeviceptr*, size_t));
int aimdo_cuda_free(CUdeviceptr dptr,
                    CUresult (*true_cuMemFree_v2)(CUdeviceptr));

int aimdo_cuda_malloc_async(CUdeviceptr *devPtr, size_t size, CUstream hStream,
                            CUresult (*true_cuMemAllocAsync)(CUdeviceptr*, size_t, CUstream));
int aimdo_cuda_free_async(CUdeviceptr devPtr, CUstream hStream,
                          CUresult (*true_cuMemFreeAsync)(CUdeviceptr, CUstream));

bool malloc_graph_alloc(CUdeviceptr *ptr, size_t size, CUstream stream, int *result);
bool malloc_graph_free(CUdeviceptr ptr, CUstream stream, int *result);
bool malloc_graph_sync_paused(void);

bool allocations_init(void);
void allocations_cleanup(void);
void allocations_lock(void);
void allocations_unlock(void);
void allocations_analyze(bool only_dirty);
SHARED_EXPORT
void aimdo_analyze(void *devctx);
