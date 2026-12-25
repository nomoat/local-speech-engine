#pragma once
// Only in the Mac tool. build.sh checks that no library for a device has this.
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    LSTX_FAULT_NONE = 0,
    LSTX_FAULT_THROW, // The next prediction damages its output and fails.
    LSTX_FAULT_STALL  // The next prediction takes three seconds.
} LSTXFault;
void lstx_test_fault(LSTXFault fault);
#ifdef __cplusplus
}
#endif
