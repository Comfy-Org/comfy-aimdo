#include "plat.h"
#include <windows.h>
#include <detours.h>

#include "cuda-hooks-shared.h"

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
        *hooks[i].true_ptr = *hooks[i].target_ptr;
        if (!*hooks[i].true_ptr ||
            DetourAttach(hooks[i].true_ptr, hooks[i].hook_ptr) != 0) {
            log(AIMDO_LOG_ERROR, "%s: Hook %s failed %p\n", __func__, hooks[i].name, *hooks[i].true_ptr);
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
