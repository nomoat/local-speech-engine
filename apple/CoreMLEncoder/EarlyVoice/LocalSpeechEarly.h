#pragma once
#include "LocalSpeechTrial.h"
#ifdef __cplusplus
extern "C" {
#endif

// Experiment, not part of the SDK. This library replaces LocalSpeechTrial and has
// all of its functions. Never link both. It needs iOS 18.
//
// Speech starts on the CPU engine at once. After lstx_allow and lstx_prepare, a
// Core ML encoder is prepared on another thread. A new utterance uses it only if
// it is ready by then. If it fails, the CPU engine takes over in the middle of the
// utterance, and the text goes on without a gap or a repetition. The audio of
// that utterance then waits while the CPU engine rebuilds its history.
//
// A crash inside Core ML ends the process. This library cannot prevent that, so
// save recordings independently.

typedef struct LSTXSession LSTXSession;

// Like lst_model_open. The CPU engine works right after it. Nothing else starts.
// Keep one session for the app, not one for each recording.
LSTXSession *lstx_open(const char *directory, LSTStatus *status, int *file);
// Returns at once. An open recognizer goes on with the CPU engine. The session
// must not be used by another call at the same time or later.
void lstx_close(LSTXSession *session);

// For lst_detector_open. Valid until lstx_close. Do not close it.
const LSTModel *lstx_model(const LSTXSession *session);
// Use and close it with the lst_recognizer functions, on one serial queue. NULL if
// the last recognizer of this session is still open, or without memory.
LSTRecognizer *lstx_recognizer_open(LSTXSession *session);

// The functions below can be called from any thread. They wait neither for Core
// ML nor for recognition.

// Off at first. Pass true only while the app is in the foreground, and false as
// soon as it leaves it. False cancels a preparation, and moves the current
// utterance to the CPU engine before its next 160 ms group. A Core ML call that
// already runs cannot be interrupted. A prepared model stays, and new utterances
// use it again after true.
void lstx_allow(LSTXSession *session, bool allowed);

typedef enum {
    LSTX_STARTED = 0,
    LSTX_READY,       // Already prepared.
    LSTX_NOT_ALLOWED, // See lstx_allow.
    LSTX_BUSY,        // One preparation or model for the process, also one that is still ending.
    LSTX_INVALID,
    LSTX_FAILED
} LSTXStart;
// Restores, compiles, loads and warms up the encoder. Only this call ever starts
// that, also after a failure. supplement is the file from State/pack_state.py with
// 800 rows. Its SHA-256 must be a constant of the signed app. cache is an existing
// folder of the app that only the app can change, such as its Library/Caches. It
// must not be in the data folder. Only "LocalSpeechEarlyVoice" inside it is used,
// and only if this library made it. The data and the supplement must not be in
// that one. Never fill it from outside: the mark and the receipt detect mistakes
// and damage, not manipulation. All paths must be absolute. A path that is refused is reported as a
// failed preparation, and the CPU engine is not affected.
LSTXStart lstx_prepare(LSTXSession *session, const char *supplement, const char *supplement_sha256, const char *cache);
// Cancels a preparation or gives up the model, for example on memory pressure.
void lstx_unload(LSTXSession *session);

// JSON with the state, the time of each stage, the last error and at most 32
// recent utterances. It has no text and no audio, and errors are cut before a
// path. "finishedSegments" does not count the last utterance until the next one
// starts or the recognizer is closed. Release it with free. NULL without memory.
char *lstx_copy_status(const LSTXSession *session);

#ifdef __cplusplus
}
#endif
