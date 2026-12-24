#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Speech recognition for the private on-device trial. The library contains no
// weights, vocabulary, calibration or credentials. It reads them from verified
// files that the app downloads. VoiceLocalASR is a separate library.

// The functions in this group run on every arm64 device.
const char *lst_version(void);
bool lst_cpu_supported(void);
typedef struct {
    const char *name, *path, *sha256;
    int64_t bytes;
} LSTFile;
const char *lst_data_version(void);
const char *lst_data_origin(void);
int lst_file_count(void);
const LSTFile *lst_file(int index); // NULL when out of range.

typedef enum {
    LST_OK = 0,
    LST_INVALID_ARGUMENT,
    LST_UNSUPPORTED_CPU,
    LST_MISSING_FILE,
    LST_DAMAGED_FILE,
    LST_NO_MEMORY,
    LST_FAILED
} LSTStatus;

// Maps every file and checks its size and SHA-256 before using it. On a file
// error, file receives its index in the manifest, otherwise -1. Detectors and
// recognizers keep the data alive, so the model can be closed before them.
typedef struct LSTModel LSTModel;
LSTModel *lst_model_open(const char *directory, LSTStatus *status, int *file);
void lst_model_close(LSTModel *model);

// All audio is mono, native-endian PCM16 at 16 kHz. Use each detector and each
// recognizer on one serial queue. Different queues for the two are fine.

// VAD v4 speech probabilities, one for every 10 ms after the first 20 ms.
// Returns the number written, or -1. Nothing is consumed if capacity is short.
typedef struct LSTDetector LSTDetector;
LSTDetector *lst_detector_open(const LSTModel *model);
int lst_detector_push(LSTDetector *detector, const int16_t *samples, size_t count, float *scores, size_t capacity);
void lst_detector_close(LSTDetector *detector);

// Streaming recognition without any segmentation of its own. Each returned
// string has only new UTF-8 text and is valid until the next call. NULL means
// failure and resets the context. Call finish at every boundary, and before the
// next push whenever needs_boundary is true. An utterance is at most 48 seconds.
typedef struct LSTRecognizer LSTRecognizer;
LSTRecognizer *lst_recognizer_open(const LSTModel *model);
const char *lst_recognizer_push(LSTRecognizer *recognizer, const int16_t *samples, size_t count);
bool lst_recognizer_needs_boundary(const LSTRecognizer *recognizer);
const char *lst_recognizer_finish(LSTRecognizer *recognizer);
void lst_recognizer_close(LSTRecognizer *recognizer);

#ifdef __cplusplus
}
#endif
