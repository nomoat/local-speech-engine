// Run one pre-segmented utterance per file. Uses the CPU backend of onnxruntime-node.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const ort = require('onnxruntime-node');

async function main(files) {
  if (!files.length) throw new Error('Usage: node infer_onnx.cjs <segment.pcm> [...]');
  const vocab = JSON.parse(fs.readFileSync(path.join(__dirname, 'weights', 'vocab.json'), 'utf8'));
  const session = await ort.InferenceSession.create(path.join(__dirname, 'network.onnx'), {
    executionProviders: ['cpu'],
    intraOpNumThreads: 4,
    interOpNumThreads: 1,
    enableCpuMemArena: false,
  });
  try {
    for (const file of files) {
      const buffer = fs.readFileSync(file);
      if (buffer.length < 2 || buffer.length > 296000 * 2 || buffer.length % 2) {
        throw new Error('Expected up to 18.5 seconds of 16 kHz mono s16le PCM');
      }
      const samples = new Int16Array(buffer.length / 2);
      for (let i = 0; i < samples.length; ++i) samples[i] = buffer.readInt16LE(i * 2);
      const pcm = new ort.Tensor('int16', samples, [samples.length]);
      const { token_ids } = await session.run({ pcm });
      // Tokens can end in the middle of a UTF-8 sequence. Decode the complete byte stream.
      const pieces = Array.from(token_ids.data, id => Buffer.from(vocab[Number(id)], 'base64'));
      console.log(Buffer.concat(pieces).toString('utf8'));
    }
  } finally {
    await session.release();
  }
}

main(process.argv.slice(2)).catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
