# Streaming model implementation

## Data layout

The five CPU shards store packed matrices, biases, normalization vectors, positional embeddings and rotary tables. The model loader checks the length and digest of each file before using its tensors. The [setup tool](../tools/bootstrap_assets.py) prepares the following data for local builds.

| File | Contents |
|---|---|
| `src/model.cpp` | Graph dimensions, allocation order and integrity checks for the five 64 MiB model shards |
| `src/cmvn.h` | The 80 feature means and inverse standard deviations |
| `src/scales.h` | Activation quantization steps, in projection order |
| `vocab.bin` | 64,000 token entries in ID order, each a little-endian 16-bit byte count followed by that many bytes |

The tokenizer's reversible byte alphabet was decoded once for IDs 512 and above. Low IDs retain the special symbols and numerals. Some pieces hold partial UTF-8. The decoder joins the pieces before validating the resulting string. The desktop commands map `common/vocab.bin` at startup. The static iOS build embeds a copy of the table.

## Reading a matrix

The allocator places each tensor in the first shard with enough remaining bytes. Small tensors can occupy gaps at the end of earlier shards. The loader reproduces that order and verifies the final offsets. SHA-256 checks cover only the cache files because the files lack tensor headers. Audio is never hashed.

Each projection has a bias vector, a vector of weight row sums padded to 32 outputs, and one or more tiles. A tile holds 32 output rows. Four successive input coefficients for row 0 come first, then four for row 1, and so on through row 31. The next group covers the next four inputs. The tile ends with 32 float scales and 32 float offsets.

- A 4-bit byte holds the earlier coefficient in its low nibble. The real coefficient is `(code − 8) × scale`.
- An 8-bit coefficient is a signed byte. Its real value is `code × scale`.

Streaming reads the packed tiles directly with integer dot products (`src/packed.cpp`). The low nibbles of a tile hold the even inputs and the high nibbles the odd ones, so the kernels split the activations in the same way instead of interleaving every weight. I8MM, SDOT and plain NEON versions give the same integers. File mode expands one 4-bit encoder projection at a time for Accelerate matrix multiplication. The 8-bit layers use the packed kernel in both modes. For an input byte vector q with zero point z and step s, each output is

```text
bias + s × weight_scale × (sum(q × code) − 8 × sum(q)) − s × z × weight_row_sum
```

The output vocabulary projection uses a dynamic input range. Its rows also serve as the input embeddings for predicted tokens.

## Inference

1. Measure the signal level every 10 ms. Keep 300 ms of context when trimming quiet edges. Reset model history at pauses of at least two seconds. For speech over 18.5 seconds, use a low-energy cut and retain all segments. Insert a full stop between segments if neither side has punctuation.
2. Use 400 samples per frame with a 160-sample hop. Subtract the frame mean, apply 0.97 pre-emphasis and a Povey window, then compute a 512-point FFT. Sum power through 80 triangular mel filters spanning 20 to 8,000 Hz. Apply natural logarithm and channel normalization. Pad the tail with up to 960 ms of silence to let delayed tokens finish.
3. Apply two stride-two convolutions, then project the 256 × 20 features to width 880. Each encoder block combines two feed-forward paths, rotary attention and a gated depthwise convolution. Attention sees the current group of four rows and all preceding groups. The five-tap convolution stays within its group. Each group produces one 1,024-value audio embedding per 160 ms.
4. Interleave audio and text embeddings in a 12-block transformer with 16 attention heads and cached keys and values. Select the highest-scoring token at each step. Blank ID 64 advances decoder history without printing text. It requests the next audio embedding. A five-step per-chunk limit bounds generation.

The implementation uses floating-point attention, a tanh approximation to GELU and an energy-based segmenter. These choices can lead to different token decisions near a tie. The streaming path keeps every utterance even when the comparison CLI returns only the last one after a long pause.

## Incremental inference

In pipe mode the frontend waits for the first 2,800 samples, then advances by 2,560 samples. It retains the 240 samples needed by overlapping FFT windows. The two strided convolutions see three earlier feature frames. The frontend prepends four cached frames to align the strides and skips the extra row.

Each of the 24 encoder blocks stores its rotated keys and values, contiguous for each head. It evaluates four new acoustic rows at a time. The four rows share each packed 4-bit weight tile through NEON dot products, avoiding an expansion of the full encoder at every step. Each attention head reads the accumulated history and the current group. The decoder keeps its position, keys and values across steps. A blank between groups only adds to the history, so the decoder holds it and processes it together with the next audio embedding. The two rows share one pass over the weights and give the same values as two steps. Partial UTF-8 pieces stay in the decoder until the bytes form a character.

The stream does not wait for a whole utterance to estimate a gain or trim its edges. At an utterance boundary it processes the remaining samples and six padded groups to emit trailing tokens. It then clears both histories and continues using the loaded model. Different silence, gain and rounding near a token tie can cause file and streaming modes to differ.

## Verification

`python3 solution/tests/check.py` checks the sums of all 524,912 rows in 245 matrices against the model's stored row sums. It also compares the packed decoder with direct scalar products. Its CLI tests include a relocated binary, the same path with different audio, both input length limits, volume changes, silence, multiple utterances, invalid inputs, model selection and cache corruption.

The synthetic comparison uses seven local Mandarin voices. The separate report records the spoken scripts, voice settings, transformations, reference transcripts and outputs. It scores the reference transcripts with the evaluator's normalization. Synthesized speech does not establish accuracy on human speakers in a different environment.

On an Apple M5 Pro running macOS 27.2, the separate 80-clip comparison had two edits in 1,428 reference characters (0.14% CER). Against the original spoken scripts, including their punctuation, it had 54 edits in 1,455 characters (3.71%). The two targets differ, especially in punctuation.

A 60-second input made by joining the first 20 clips took 3.92 seconds and reached 696 MB of resident memory. Compared with the separate reference transcripts joined without separators, there were 20 punctuation edits and no differences in the 233 remaining characters. That duration test has no continuous reference transcript and is excluded from the 80-clip score.
