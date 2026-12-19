#include "plat.h"

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

static void *g_hip_module;

AimdoCudaDispatch g_cuda;
PFN_deviceGetProperties g_device_get_properties;

typedef CUresult (CUDAAPI *PFN_hipHostMalloc)(void **pp, size_t bytesize, unsigned int flags);
typedef CUresult (CUDAAPI *PFN_hipHostRegister)(void *p, size_t bytesize, unsigned int flags);
typedef CUresult (CUDAAPI *PFN_hipHostUnregister)(void *p);
typedef CUresult (CUDAAPI *PFN_hipGetLastError)(void);

typedef struct {
    void **slot;
    const char *symbol;
} DispatchSymbol;

static PFN_hipGetLastError g_hip_get_last_error;
static PFN_hipHostMalloc g_hip_host_malloc;
static PFN_hipHostRegister g_hip_host_register;
static PFN_hipHostUnregister g_hip_host_unregister;

/* HIP keeps a per-thread "last error" that driver API failures also set.
 * PyTorch reads it on its next launch check, so an error aimdo has already
 * handled and retried past must be consumed here instead of surfacing as an
 * unrelated failure later.
 */
static CUresult CUDAAPI clear_hip_error(CUresult result) {
    if (result != CUDA_SUCCESS && g_hip_get_last_error) {
        (void)g_hip_get_last_error();
    }
    return result;
}

#define HIP_WRAPPER(slot, pfn, params, args) \
    static pfn hip_raw_##slot; \
    static CUresult CUDAAPI hip_hook_##slot params { return clear_hip_error(hip_raw_##slot args); }

HIP_WRAPPER(cuInit, PFN_cuInit, (unsigned int flags), (flags))
HIP_WRAPPER(cuGetErrorString, PFN_cuGetErrorString, (CUresult error, const char **pStr), (error, pStr))
HIP_WRAPPER(cuCtxGetDevice, PFN_cuCtxGetDevice, (CUdevice *device), (device))
HIP_WRAPPER(cuCtxSynchronize, PFN_cuCtxSynchronize, (void), ())
HIP_WRAPPER(cuDeviceGet, PFN_cuDeviceGet, (CUdevice *device, int ordinal), (device, ordinal))
HIP_WRAPPER(cuDeviceGetAttribute, PFN_cuDeviceGetAttribute,
            (int *pi, CUdevice_attribute attrib, CUdevice dev), (pi, attrib, dev))
HIP_WRAPPER(cuDeviceTotalMem, PFN_cuDeviceTotalMem, (size_t *bytes, CUdevice dev), (bytes, dev))
HIP_WRAPPER(cuDeviceGetName, PFN_cuDeviceGetName, (char *name, int len, CUdevice dev), (name, len, dev))
HIP_WRAPPER(cuMemGetInfo, PFN_cuMemGetInfo, (size_t *free_bytes, size_t *total_bytes), (free_bytes, total_bytes))
HIP_WRAPPER(cuMemAlloc_v2, PFN_cuMemAlloc_v2, (CUdeviceptr *dptr, size_t bytesize), (dptr, bytesize))
HIP_WRAPPER(cuMemFree_v2, PFN_cuMemFree_v2, (CUdeviceptr dptr), (dptr))
HIP_WRAPPER(cuMemAllocAsync, PFN_cuMemAllocAsync,
            (CUdeviceptr *dptr, size_t bytesize, CUstream hStream), (dptr, bytesize, hStream))
HIP_WRAPPER(cuMemFreeAsync, PFN_cuMemFreeAsync, (CUdeviceptr dptr, CUstream hStream), (dptr, hStream))
HIP_WRAPPER(cuMemHostRegister, PFN_cuMemHostRegister,
            (void *p, size_t bytesize, unsigned int flags), (p, bytesize, flags))
HIP_WRAPPER(cuMemHostUnregister, PFN_cuMemHostUnregister, (void *p), (p))
HIP_WRAPPER(cuMemFreeHost, PFN_cuMemFreeHost, (void *p), (p))
HIP_WRAPPER(cuMemAddressReserve, PFN_cuMemAddressReserve,
            (CUdeviceptr *ptr, size_t size, size_t alignment, CUdeviceptr addr, unsigned long long flags),
            (ptr, size, alignment, addr, flags))
HIP_WRAPPER(cuMemAddressFree, PFN_cuMemAddressFree, (CUdeviceptr ptr, size_t size), (ptr, size))
HIP_WRAPPER(cuMemCreate, PFN_cuMemCreate,
            (CUmemGenericAllocationHandle *handle, size_t size, const CUmemAllocationProp *prop,
             unsigned long long flags),
            (handle, size, prop, flags))
HIP_WRAPPER(cuMemMap, PFN_cuMemMap,
            (CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
             unsigned long long flags),
            (ptr, size, offset, handle, flags))
HIP_WRAPPER(cuMemSetAccess, PFN_cuMemSetAccess,
            (CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count),
            (ptr, size, desc, count))
HIP_WRAPPER(cuMemUnmap, PFN_cuMemUnmap, (CUdeviceptr ptr, size_t size), (ptr, size))
HIP_WRAPPER(cuMemRelease, PFN_cuMemRelease, (CUmemGenericAllocationHandle handle), (handle))
HIP_WRAPPER(cuMemcpyHtoDAsync, PFN_cuMemcpyHtoDAsync,
            (CUdeviceptr dst, const void *src, size_t bytes, CUstream hStream), (dst, src, bytes, hStream))
HIP_WRAPPER(cuMemcpyDtoHAsync, PFN_cuMemcpyDtoHAsync,
            (void *dst, CUdeviceptr src, size_t bytes, CUstream hStream), (dst, src, bytes, hStream))
HIP_WRAPPER(cuEventCreate, PFN_cuEventCreate, (CUevent *phEvent, unsigned int flags), (phEvent, flags))
HIP_WRAPPER(cuEventDestroy, PFN_cuEventDestroy, (CUevent hEvent), (hEvent))
HIP_WRAPPER(cuEventRecord, PFN_cuEventRecord, (CUevent hEvent, CUstream hStream), (hEvent, hStream))
HIP_WRAPPER(cuEventSynchronize, PFN_cuEventSynchronize, (CUevent hEvent), (hEvent))

static CUresult CUDAAPI aimdo_hip_mem_alloc_host(void **pp, size_t bytesize) {
    return clear_hip_error(g_hip_host_malloc(pp, bytesize, 0));
}

static const DispatchSymbol dispatch_symbols[] = {
    { (void **)&hip_raw_cuInit, "hipInit" },
    { (void **)&hip_raw_cuGetErrorString, "hipDrvGetErrorString" },
    /* hipGetDevice cannot report the absent-context failure cuCtxGetDevice uses,
     * but HIP binds an unbound thread to device 0 and allocates there, so
     * following the current device stays correct.
     */
    { (void **)&hip_raw_cuCtxGetDevice, "hipGetDevice" },
    { (void **)&hip_raw_cuCtxSynchronize, "hipDeviceSynchronize" },
    { (void **)&hip_raw_cuDeviceGet, "hipDeviceGet" },
    { (void **)&hip_raw_cuDeviceGetAttribute, "hipDeviceGetAttribute" },
    { (void **)&hip_raw_cuDeviceTotalMem, "hipDeviceTotalMem" },
    { (void **)&hip_raw_cuDeviceGetName, "hipDeviceGetName" },
    { (void **)&hip_raw_cuMemGetInfo, "hipMemGetInfo" },
    { (void **)&hip_raw_cuMemAlloc_v2, "hipMalloc" },
    { (void **)&hip_raw_cuMemFree_v2, "hipFree" },
    { (void **)&hip_raw_cuMemAllocAsync, "hipMallocAsync" },
    { (void **)&hip_raw_cuMemFreeAsync, "hipFreeAsync" },
    { (void **)&g_hip_host_malloc, "hipHostMalloc" },
    { (void **)&g_hip_host_register, "hipHostRegister" },
    { (void **)&g_hip_host_unregister, "hipHostUnregister" },
    { (void **)&hip_raw_cuMemFreeHost, "hipHostFree" },
    { (void **)&hip_raw_cuMemAddressReserve, "hipMemAddressReserve" },
    { (void **)&hip_raw_cuMemAddressFree, "hipMemAddressFree" },
    { (void **)&hip_raw_cuMemCreate, "hipMemCreate" },
    { (void **)&hip_raw_cuMemMap, "hipMemMap" },
    { (void **)&hip_raw_cuMemSetAccess, "hipMemSetAccess" },
    { (void **)&hip_raw_cuMemUnmap, "hipMemUnmap" },
    { (void **)&hip_raw_cuMemRelease, "hipMemRelease" },
    { (void **)&hip_raw_cuMemcpyHtoDAsync, "hipMemcpyHtoDAsync" },
    { (void **)&hip_raw_cuMemcpyDtoHAsync, "hipMemcpyDtoHAsync" },
    { (void **)&hip_raw_cuEventCreate, "hipEventCreateWithFlags" },
    { (void **)&hip_raw_cuEventDestroy, "hipEventDestroy" },
    { (void **)&hip_raw_cuEventRecord, "hipEventRecord" },
    { (void **)&hip_raw_cuEventSynchronize, "hipEventSynchronize" },
};

static const char *const hip_library_names[] = {
#if defined(_WIN32) || defined(_WIN64)
    "amdhip64_7.dll",
    "amdhip64.dll",
#else
    "libamdhip64.so.7",
    "libamdhip64.so.6",
    "libamdhip64.so",
#endif
};

static void *aimdo_hip_resolve_symbol(const char *symbol) {
#if defined(_WIN32) || defined(_WIN64)
    return (void *)GetProcAddress((HMODULE)g_hip_module, symbol);
#else
    return dlsym(g_hip_module, symbol);
#endif
}

bool aimdo_cuda_runtime_init(void) {
    if (g_cuda.p_cuInit) {
        return true;
    }

    if (!(g_hip_module = aimdo_find_loaded_module(
              hip_library_names, ARRAY_SIZE(hip_library_names)))) {
        return false;
    }

    for (size_t i = 0; i < ARRAY_SIZE(dispatch_symbols); i++) {
        void *resolved = aimdo_hip_resolve_symbol(dispatch_symbols[i].symbol);

        if (!resolved) {
            log(AIMDO_LOG_ERROR, "%s: failed to resolve required HIP symbol %s\n", __func__,
                dispatch_symbols[i].symbol);
            aimdo_cuda_runtime_cleanup();
            return false;
        }
        *dispatch_symbols[i].slot = resolved;
    }

    g_hip_get_last_error = (PFN_hipGetLastError)aimdo_hip_resolve_symbol("hipGetLastError");

    g_cuda.p_cuInit = hip_hook_cuInit;
    g_cuda.p_cuGetErrorString = hip_hook_cuGetErrorString;
    g_cuda.p_cuCtxGetDevice = hip_hook_cuCtxGetDevice;
    g_cuda.p_cuCtxSynchronize = hip_hook_cuCtxSynchronize;
    g_cuda.p_cuDeviceGet = hip_hook_cuDeviceGet;
    g_cuda.p_cuDeviceGetAttribute = hip_hook_cuDeviceGetAttribute;
    g_cuda.p_cuDeviceTotalMem = hip_hook_cuDeviceTotalMem;
    g_cuda.p_cuDeviceGetName = hip_hook_cuDeviceGetName;
    g_cuda.p_cuMemGetInfo = hip_hook_cuMemGetInfo;
    g_cuda.p_cuMemAlloc_v2 = hip_hook_cuMemAlloc_v2;
    g_cuda.p_cuMemFree_v2 = hip_hook_cuMemFree_v2;
    g_cuda.p_cuMemAllocAsync = hip_hook_cuMemAllocAsync;
    g_cuda.p_cuMemFreeAsync = hip_hook_cuMemFreeAsync;
    g_cuda.p_cuMemAllocHost = aimdo_hip_mem_alloc_host;
    g_cuda.p_cuMemHostRegister = hip_hook_cuMemHostRegister;
    g_cuda.p_cuMemHostUnregister = hip_hook_cuMemHostUnregister;
    g_cuda.p_cuMemFreeHost = hip_hook_cuMemFreeHost;
    g_cuda.p_cuMemAddressReserve = hip_hook_cuMemAddressReserve;
    g_cuda.p_cuMemAddressFree = hip_hook_cuMemAddressFree;
    g_cuda.p_cuMemCreate = hip_hook_cuMemCreate;
    g_cuda.p_cuMemMap = hip_hook_cuMemMap;
    g_cuda.p_cuMemSetAccess = hip_hook_cuMemSetAccess;
    g_cuda.p_cuMemUnmap = hip_hook_cuMemUnmap;
    g_cuda.p_cuMemRelease = hip_hook_cuMemRelease;
    g_cuda.p_cuMemcpyHtoDAsync = hip_hook_cuMemcpyHtoDAsync;
    g_cuda.p_cuMemcpyDtoHAsync = hip_hook_cuMemcpyDtoHAsync;
    g_cuda.p_cuEventCreate = hip_hook_cuEventCreate;
    g_cuda.p_cuEventDestroy = hip_hook_cuEventDestroy;
    g_cuda.p_cuEventRecord = hip_hook_cuEventRecord;
    g_cuda.p_cuEventSynchronize = hip_hook_cuEventSynchronize;
    g_cuda.p_cuMemAllocAsync_ptsz = g_cuda.p_cuMemAllocAsync;
    g_cuda.p_cuMemFreeAsync_ptsz = g_cuda.p_cuMemFreeAsync;

    /* Only the R0600 revision is usable: callers read the uuid and luid fields,
     * which the R0000 struct does not have. The unversioned hipGetDeviceProperties
     * export still resolves on current runtimes but carries the R0000 layout, so
     * falling back to it would hand back an unrelated LUID.
     */
    g_device_get_properties =
        (PFN_deviceGetProperties)aimdo_hip_resolve_symbol("hipGetDevicePropertiesR0600");
    if (!g_device_get_properties) {
        log(WARNING, "%s: hipGetDevicePropertiesR0600 unavailable\n", __func__);
    }

    {
        CUresult err = g_cuda.p_cuInit(0);

        if (err != CUDA_SUCCESS) {
            const char *desc = NULL;

            if (g_cuda.p_cuGetErrorString) {
                g_cuda.p_cuGetErrorString(err, &desc);
            }
            log(AIMDO_LOG_ERROR, "%s: hipInit failed with code %d%s%s\n", __func__, (int)err,
                desc ? ": " : "", desc ? desc : "");
            aimdo_cuda_runtime_cleanup();
            return false;
        }
    }

    return true;
}

void aimdo_cuda_runtime_cleanup(void) {
    memset(&g_cuda, 0, sizeof(g_cuda));
    g_device_get_properties = NULL;
    g_hip_get_last_error = NULL;
    g_hip_host_malloc = NULL;
    g_hip_host_register = NULL;
    g_hip_host_unregister = NULL;

    if (!g_hip_module) {
        return;
    }

#if !defined(_WIN32) && !defined(_WIN64)
    dlclose(g_hip_module);
#endif
    g_hip_module = NULL;
}
