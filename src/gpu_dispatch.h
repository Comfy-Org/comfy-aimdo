#pragma once

#include "gpu_abi.h"

#include <stdbool.h>

typedef CUresult (CUDAAPI *PFN_cuInit)(unsigned int flags);
typedef CUresult (CUDAAPI *PFN_cuGetProcAddress)(const char *symbol, void **pfn, int cudaVersion,
                                                 cuuint64_t flags,
                                                 CUdriverProcAddressQueryResult *symbolStatus);
typedef CUresult (CUDAAPI *PFN_cuGetErrorString)(CUresult error, const char **pStr);
typedef CUresult (CUDAAPI *PFN_cuCtxGetDevice)(CUdevice *device);
typedef CUresult (CUDAAPI *PFN_cuDevicePrimaryCtxRetain)(CUcontext *pctx, CUdevice dev);
typedef CUresult (CUDAAPI *PFN_cuDevicePrimaryCtxRelease)(CUdevice dev);
typedef CUresult (CUDAAPI *PFN_cuCtxPushCurrent)(CUcontext ctx);
typedef CUresult (CUDAAPI *PFN_cuCtxPopCurrent)(CUcontext *pctx);
typedef CUresult (CUDAAPI *PFN_hipSetDevice)(int deviceId);
typedef CUresult (CUDAAPI *PFN_cuCtxSynchronize)(void);
typedef CUresult (CUDAAPI *PFN_cuStreamSynchronize)(CUstream hStream);
typedef CUresult (CUDAAPI *PFN_cuDeviceGet)(CUdevice *device, int ordinal);
typedef CUresult (CUDAAPI *PFN_cuDeviceGetAttribute)(int *pi, CUdevice_attribute attrib,
                                                     CUdevice dev);
typedef CUresult (CUDAAPI *PFN_cuDeviceTotalMem)(size_t *bytes, CUdevice dev);
typedef CUresult (CUDAAPI *PFN_cuDeviceGetName)(char *name, int len, CUdevice dev);
typedef CUresult (CUDAAPI *PFN_cuDeviceGetUuid)(CUuuid *uuid, CUdevice dev);
typedef CUresult (CUDAAPI *PFN_cuMemGetInfo)(size_t *free_bytes, size_t *total_bytes);
typedef CUresult (CUDAAPI *PFN_cuMemAlloc_v2)(CUdeviceptr *dptr, size_t bytesize);
typedef CUresult (CUDAAPI *PFN_cuMemFree_v2)(CUdeviceptr dptr);
typedef CUresult (CUDAAPI *PFN_cuMemAllocAsync)(CUdeviceptr *dptr, size_t bytesize,
                                                CUstream hStream);
typedef CUresult (CUDAAPI *PFN_cuMemFreeAsync)(CUdeviceptr dptr, CUstream hStream);
typedef CUresult (CUDAAPI *PFN_cuMemAllocHost)(void **pp, size_t bytesize);
typedef CUresult (CUDAAPI *PFN_cuMemFreeHost)(void *p);
typedef CUresult (CUDAAPI *PFN_cuMemHostRegister)(void *p, size_t bytesize,
                                                 unsigned int flags);
typedef CUresult (CUDAAPI *PFN_cuMemHostUnregister)(void *p);
typedef CUresult (CUDAAPI *PFN_cuMemAddressReserve)(CUdeviceptr *ptr, size_t size,
                                                    size_t alignment, CUdeviceptr addr,
                                                    unsigned long long flags);
typedef CUresult (CUDAAPI *PFN_cuMemAddressFree)(CUdeviceptr ptr, size_t size);
typedef CUresult (CUDAAPI *PFN_cuMemCreate)(CUmemGenericAllocationHandle *handle, size_t size,
                                            const CUmemAllocationProp *prop,
                                            unsigned long long flags);
typedef CUresult (CUDAAPI *PFN_cuMemMap)(CUdeviceptr ptr, size_t size, size_t offset,
                                         CUmemGenericAllocationHandle handle,
                                         unsigned long long flags);
typedef CUresult (CUDAAPI *PFN_cuMemSetAccess)(CUdeviceptr ptr, size_t size,
                                               const CUmemAccessDesc *desc, size_t count);
typedef CUresult (CUDAAPI *PFN_cuMemUnmap)(CUdeviceptr ptr, size_t size);
typedef CUresult (CUDAAPI *PFN_cuMemRelease)(CUmemGenericAllocationHandle handle);
typedef CUresult (CUDAAPI *PFN_cuMemcpyHtoDAsync)(CUdeviceptr dst, const void *src,
                                                  size_t bytes, CUstream hStream);
typedef CUresult (CUDAAPI *PFN_cuMemcpyDtoHAsync)(void *dst, CUdeviceptr src,
                                                  size_t bytes, CUstream hStream);
typedef CUresult (CUDAAPI *PFN_cuEventCreate)(CUevent *phEvent, unsigned int flags);
typedef CUresult (CUDAAPI *PFN_cuEventDestroy)(CUevent hEvent);
typedef CUresult (CUDAAPI *PFN_cuEventRecord)(CUevent hEvent, CUstream hStream);
typedef CUresult (CUDAAPI *PFN_cuEventSynchronize)(CUevent hEvent);
typedef CUresult (CUDAAPI *PFN_cuDeviceGetLuid)(char *luid, unsigned int *deviceNodeMask,
                                                CUdevice dev);

typedef struct AimdoCudaDispatch {
    PFN_cuInit p_cuInit;
    PFN_cuGetProcAddress p_cuGetProcAddress;
    PFN_cuGetErrorString p_cuGetErrorString;
    PFN_cuCtxGetDevice p_cuCtxGetDevice;
    PFN_cuDevicePrimaryCtxRetain p_cuDevicePrimaryCtxRetain;
    PFN_cuDevicePrimaryCtxRelease p_cuDevicePrimaryCtxRelease;
    PFN_cuCtxPushCurrent p_cuCtxPushCurrent;
    PFN_cuCtxPopCurrent p_cuCtxPopCurrent;
    PFN_hipSetDevice p_hipSetDevice;
    PFN_cuCtxSynchronize p_cuCtxSynchronize;
    PFN_cuDeviceGet p_cuDeviceGet;
    PFN_cuDeviceGetAttribute p_cuDeviceGetAttribute;
    PFN_cuDeviceTotalMem p_cuDeviceTotalMem;
    PFN_cuDeviceGetName p_cuDeviceGetName;
    PFN_cuDeviceGetUuid p_cuDeviceGetUuid;
    PFN_cuMemGetInfo p_cuMemGetInfo;
    PFN_cuMemAlloc_v2 p_cuMemAlloc_v2;
    PFN_cuMemFree_v2 p_cuMemFree_v2;
    PFN_cuMemAllocAsync p_cuMemAllocAsync;
    PFN_cuMemAllocAsync p_cuMemAllocAsync_ptsz;
    PFN_cuMemFreeAsync p_cuMemFreeAsync;
    PFN_cuMemFreeAsync p_cuMemFreeAsync_ptsz;
    PFN_cuMemAllocHost p_cuMemAllocHost;
    PFN_cuMemFreeHost p_cuMemFreeHost;
    PFN_cuMemHostRegister p_cuMemHostRegister;
    PFN_cuMemHostUnregister p_cuMemHostUnregister;
    PFN_cuMemAddressReserve p_cuMemAddressReserve;
    PFN_cuMemAddressFree p_cuMemAddressFree;
    PFN_cuMemCreate p_cuMemCreate;
    PFN_cuMemMap p_cuMemMap;
    PFN_cuMemSetAccess p_cuMemSetAccess;
    PFN_cuMemUnmap p_cuMemUnmap;
    PFN_cuMemRelease p_cuMemRelease;
    PFN_cuMemcpyHtoDAsync p_cuMemcpyHtoDAsync;
    PFN_cuMemcpyDtoHAsync p_cuMemcpyDtoHAsync;
    PFN_cuEventCreate p_cuEventCreate;
    PFN_cuEventDestroy p_cuEventDestroy;
    PFN_cuEventRecord p_cuEventRecord;
    PFN_cuEventSynchronize p_cuEventSynchronize;
    PFN_cuDeviceGetLuid p_cuDeviceGetLuid;
    PFN_cuStreamSynchronize p_cuStreamSynchronize;
} AimdoCudaDispatch;

extern AimdoCudaDispatch g_cuda;

typedef CUresult (CUDAAPI *PFN_deviceGetProperties)(void *prop, CUdevice dev);

extern PFN_deviceGetProperties g_device_get_properties;

bool aimdo_cuda_runtime_init(void);
void aimdo_cuda_runtime_cleanup(void);

#if (defined(_WIN32) || defined(_WIN64)) && defined(AIMDO_CUDA)
bool aimdo_nvml_device_init(CUdevice device, void **handle);
bool aimdo_nvml_memory_info(void *handle, size_t *free_bytes, size_t *total_bytes);
#endif
