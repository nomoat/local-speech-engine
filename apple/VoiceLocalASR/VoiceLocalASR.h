#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

// Own one context on one serial queue. A null return value means failure.
// Push accepts mono, little-endian PCM16 at 16 kHz. Every returned string
// contains only new UTF-8 text and is valid until the next call.
typedef struct VoiceASR VoiceASR;
VoiceASR *voiceasr_open(const char *directory);
const char *voiceasr_push(VoiceASR *context, const void *pcm, size_t bytes);
const char *voiceasr_finish(VoiceASR *context);
void voiceasr_cancel(VoiceASR *context);
void voiceasr_close(VoiceASR *context);

// Performance diagnostics only. Workers is zero until tuning has completed.
int voiceasr_has_dot_product(void);
int voiceasr_workers(void);
#ifdef __cplusplus
}
#endif
