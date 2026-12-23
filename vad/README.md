# Voice activity detection

The voice detector estimates a speech probability every 10 ms. It accepts 16 kHz mono signed 16-bit little-endian PCM. Use the [NumPy implementation](infer.py) for individual frames or the [native implementation](native/) in the live driver.

## Use a file

Run the default setup from the project root to fetch `vad/weights/model.safetensors` and `vad/weights/config.json`. Install NumPy in the Python environment you use for inference.

~~~sh
tools/bootstrap_assets.sh
python3 vad/infer.py assets/samples/public_01.pcm
python3 vad/infer.py assets/samples/public_01.pcm --events
~~~

The first command after setup prints one probability per line. With `--events`, the [window rules](../tools/vad_v4_scores.py) mark the start of speech at 24 of 48 speech frames and its end at 193 of 208 silent frames. A score of at least 0.5 indicates speech. Event positions count scores. An `eof` event indicates the file ended while the detector still considered the speaker active.

## Use a stream

~~~python
import numpy as np
from vad.infer import VadV4
from tools.vad_v4_scores import events

model = VadV4()
with open("assets/samples/public_01.pcm", "rb") as audio:
    def scores():
        while chunk := audio.read(320):
            yield from model.process(np.frombuffer(chunk, dtype="<i2"))

    for event in events(scores()):
        print(event)
~~~

The first score needs 320 samples. Each additional 160 samples yields one more score. Keep one instance per stream to retain the overlap, recent band energies and recurrent state. Pass floating-point input on the same scale as 16-bit samples. Use `reset()` between recordings. `probabilities(pcm)` starts with a fresh state on each call.

## Front end

Divide each sample by 32,768. Apply a 320-sample Kaiser window with beta 4 and a 512-point FFT. Integrate power with 84 area-normalized Slaney mel filters, up to the 8 kHz Nyquist frequency. The default path skips frame mean subtraction and pre-emphasis.

Compare each band over the current and previous five frames. Subtract the ratio of summed minima to summed maxima from one. Suppress stationary sound below 7.5% change and restore power linearly up to 15%. Convert the resulting band power E to `6 × log10(max(E / 10, 1e-7))`. This uses a fixed reference so live processing needs no future audio.

## Network

The configuration describes 29 operators, 38 activations and 27 constant tensors. Input features have shape `[1,1,1,84]`. A convolution with 64 channels and a 13-bin kernel feeds a six-bin max pool. Three LSTM layers use 64 hidden units each. The first receives 768 features, and each later layer receives 64. Hidden and cell states both have shape `[3,1,64]`. The gate order is input, output, forget, cell. Add the two 256-value bias vectors per layer. Batch normalization, two dense layers, ReLU and a final sigmoid produce one score.

## Limits

A historical comparison used 80 synthesized utterances with three seconds of padding on each side. The calibrated front end found the expected boundaries in all 80 clean clips and all 80 clips with white noise at roughly −60 dBFS. The main window had zero false starts in 1,000 synthesized controls. A separate short-window rule had five.

These observations do not establish the false positive rate for microphones. An alert tone can trigger the detector. Very quiet or brief words can be missed, and continuous noise can mask speech. See [live recognition](../live/) for the driver's boundary rules.
