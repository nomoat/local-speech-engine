#pragma once
#include "LocalSpeechTrial.h"
#include "streaming.h"

// Connects other encoder segments to the unchanged SDK recognizer. Defined in
// LocalSpeechTrial.cpp when it is built with ASR_SEGMENT_EXPERIMENT.
const asr::Model& segmentModel(const LSTModel* model);
LSTRecognizer* openSegmentRecognizer(const LSTModel* model, std::shared_ptr<asr::EncoderSegments> segments);
#ifdef ASR_STATE_EXPERIMENT
LSTRecognizer* openGroupRecognizer(const LSTModel* model, std::shared_ptr<asr::EncoderGroup> group);
#endif
