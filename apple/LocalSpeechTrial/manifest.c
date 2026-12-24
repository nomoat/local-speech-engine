// Compiled for baseline arm64, so an app can call it before using the engine.
#include "LocalSpeechTrial.h"
#include "files.h" // Generated from infra/impo-rewind-trial-models/files.json.

#include <sys/sysctl.h>

const char *lst_version(void) { return "LocalSpeechTrial/1.0.0 external-data"; }
const char *lst_data_version(void) { return LST_DATA_VERSION; }
const char *lst_data_origin(void) { return LST_DATA_ORIGIN; }
int lst_file_count(void) { return (int)(sizeof(kFiles) / sizeof(kFiles[0])); }
const LSTFile *lst_file(int index) {
    return index >= 0 && index < lst_file_count() ? &kFiles[index] : NULL;
}

static bool feature(const char *name) {
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname(name, &value, &size, NULL, 0) == 0 && value != 0;
}

// The engine targets A12 and uses these instructions without another check.
bool lst_cpu_supported(void) {
    return feature("hw.optional.arm.FEAT_LSE") && feature("hw.optional.arm.FEAT_LRCPC");
}
