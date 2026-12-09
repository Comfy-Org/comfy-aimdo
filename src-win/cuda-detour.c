#include "plat.h"
#include <windows.h>
#include <detours.h>

#include "cuda-hooks-shared.h"

/* Detours allocates trampolines in 64 KB regions, and keeps them within this
 * distance of the target, 2 GB less 512 KB.
 */
#define TRAMPOLINE_REGION_SIZE 0x10000
#define TRAMPOLINE_REACH 0x7ff80000

/* Detours copies the first instructions of a target into its trampoline and
 * adjusts their rip-relative operands there. Stock Detours silently truncates
 * the new 32-bit displacement, so a trampoline more than 2 GB from the data
 * such an operand refers to is corrupt, and the process crashes when the hook
 * calls it. That data is in the module that contains the code, so accept the
 * 64 KB region containing address only if all of it is within TRAMPOLINE_REACH
 * of all of that module's image. This also refuses a region that would have
 * worked because the copied instructions refer to nothing that far away. If
 * the module is not known, accept the region as before.
 */
static bool region_in_reach(void *code, void *address) {
    HMODULE module;
    ULONG module_size;
    ULONG_PTR region = (ULONG_PTR)address & ~(ULONG_PTR)(TRAMPOLINE_REGION_SIZE - 1);
    ULONG_PTR lo, hi;

    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)code, &module) ||
        !(module_size = DetourGetModuleSize(module))) {
        return true;
    }
    lo = (ULONG_PTR)module < region ? (ULONG_PTR)module : region;
    hi = (ULONG_PTR)module + module_size > region + TRAMPOLINE_REGION_SIZE ?
         (ULONG_PTR)module + module_size : region + TRAMPOLINE_REGION_SIZE;
    return hi - lo <= TRAMPOLINE_REACH;
}

static void *reserved_trampoline_region;

/* Insurance against the address space near the driver filling up before
 * plat_init(): reserve a free 64 KB block within the jump bounds of target at
 * init(), and release it right before DetourAttach() needs room. The block is
 * found by DetourAllocateRegionWithinJumpBounds(), which searches the way
 * DetourAttach() does for a new region, starting just below target - 1 GB.
 * DetourAttach() first reuses a region it already has, and rounds the target
 * down to 64 KB, which moves the start or end of some later steps of its
 * search by one block. In a sparse address space the block comes from the
 * first step, which is the same in both, so the trampolines land in it unless
 * Detours already has a region in reach or a block that step reaches first
 * has become free since. Otherwise they need not land in it. The block is
 * kept only if region_in_reach() accepts it, which also puts it within 2 GB of
 * the other targets in the same module. It is kept reserved but not committed:
 * Detours only takes MEM_FREE blocks, so it does not use the block until it is
 * released. This runs before plat_init(), so it logs nothing.
 */
void aimdo_reserve_hook_trampolines(void *target) {
    void *region;
    DWORD size;

    if (reserved_trampoline_region) {
        return;
    }

    target = DetourCodeFromPointer(target, NULL);
    if (!(region = DetourAllocateRegionWithinJumpBounds(target, &size))) {
        return;
    }
    if (!region_in_reach(target, region) || !VirtualFree(region, size, MEM_DECOMMIT)) {
        VirtualFree(region, 0, MEM_RELEASE);
        return;
    }
    reserved_trampoline_region = region;
}

static inline bool install_hook_entries(HookEntry *hooks, size_t num_hooks) {
    int status;

    status = (int)DetourTransactionBegin();
    if (status != 0) {
        log(AIMDO_LOG_ERROR, "%s: DetourTransactionBegin failed: %d\n", __func__, status);
        goto fail_abort;
    }

    status = (int)DetourUpdateThread(GetCurrentThread());
    if (status != 0) {
        log(AIMDO_LOG_ERROR, "%s: DetourUpdateThread failed: %d\n", __func__, status);
        goto fail_abort;
    }

    for (size_t i = 0; i < num_hooks; i++) {
        PDETOUR_TRAMPOLINE trampoline;
        PVOID code;

        *hooks[i].true_ptr = *hooks[i].target_ptr;
        if (!*hooks[i].true_ptr ||
            DetourAttachEx(hooks[i].true_ptr, hooks[i].hook_ptr, &trampoline, &code, NULL) != 0) {
            log(AIMDO_LOG_ERROR, "%s: Hook %s failed %p\n", __func__, hooks[i].name, *hooks[i].true_ptr);
            goto fail_abort;
        }
        /* code is where Detours patches, after any jumps from the target.
         * A refusal is final for the process. Aborting frees the trampoline
         * but not its 64 KB region: Detours frees regions only when it commits
         * a detach, and it offers the same region first to the next attach in
         * reach of it, so a later attempt gets the same trampoline and is
         * refused again. The region stays allocated.
         */
        if (trampoline && code && !region_in_reach(code, trampoline)) {
            log(AIMDO_LOG_ERROR, "%s: Hook %s trampoline %p is out of reach of the module of %p\n",
                __func__, hooks[i].name, trampoline, code);
            goto fail_abort;
        }
    }

    /* On failure, Detours aborts the transaction itself. */
    status = (int)DetourTransactionCommit();
    if (status != 0) {
        log(AIMDO_LOG_ERROR, "%s: DetourTransactionCommit failed: %d\n", __func__, status);
        goto fail;
    }

    log(DEBUG, "%s: hooks successfully installed\n", __func__);
    return true;

fail_abort:
    /* DetourTransactionBegin() can fail after taking the transaction, so this
     * releases it too. It is a no-op if another thread owns the transaction. */
    DetourTransactionAbort();
fail:
    /* Nothing is hooked. Clear the true pointers so teardown skips them. */
    for (size_t i = 0; i < num_hooks; i++) {
        *hooks[i].true_ptr = NULL;
    }
    return false;
}

bool aimdo_setup_hooks() {
    if (!hooks[0].target_ptr || !*hooks[0].target_ptr) {
        log(AIMDO_LOG_ERROR, "%s: CUDA hook targets are not resolved\n", __func__);
        return false;
    }

    if (reserved_trampoline_region) {
        log(DEBUG, "%s: releasing %p reserved for the trampolines\n", __func__, reserved_trampoline_region);
        VirtualFree(reserved_trampoline_region, 0, MEM_RELEASE);
        reserved_trampoline_region = NULL;
    }

    log(INFO, "%s: installing %zu hooks\n", __func__, sizeof(hooks) / sizeof(HookEntry));

    return install_hook_entries((HookEntry *)hooks, sizeof(hooks) / sizeof(hooks[0]));
}

void aimdo_teardown_hooks() {
    int status;

    DetourTransactionBegin();
    DetourUpdateThread(GetCurrentThread());

    for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); i++) {
        /* Only detach if we actually successfully resolved the pointer */
        if (*hooks[i].true_ptr) {
            DetourDetach(hooks[i].true_ptr, hooks[i].hook_ptr);
        }
    }

    status = (int)DetourTransactionCommit();
    if (status != 0) {
        log(AIMDO_LOG_ERROR, "%s: DetourDetach failed: %d\n", __func__, status);
    } else {
        log(DEBUG, "%s: hooks successfully removed\n", __func__);
    }
}
