"""Verify FP32 Safetensors with MLX on CPU. Input is headerless 16 kHz mono s16le audio."""
import argparse
import array
import base64
import json
import math
import sys
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)


def features(pcm, weights):
    frames = (max(0, (len(pcm)-400)//160+1)+96)//16*16
    samples = mx.array(list(pcm), dtype=mx.float32)
    samples = mx.pad(samples, [(0, frames*160+400-len(pcm))])
    x = mx.as_strided(samples, (frames,400), (160,1))
    x = x - mx.mean(x,axis=-1,keepdims=True)
    x = mx.concatenate([x[:,:1]*.03,x[:,1:]-.97*x[:,:-1]],axis=1)
    window = mx.array([(.5-.5*math.cos(2*math.pi*i/399))**.85 for i in range(400)])
    power = mx.abs(mx.fft.rfft(x*window,n=512))**2
    low = math.log1p(20/700)
    step = (math.log1p(8000/700)-low)/81
    freq = [(math.log1p(k*16000/512/700)-low)/step for k in range(257)]
    bank = mx.array([[max(0.,1-abs(k-i)) for i in range(1,81)] for k in freq])
    logmel = mx.log(mx.maximum(power@bank, 2.**-23))
    return (logmel-weights['frontend.mean'])*weights['frontend.invstd']


def gelu(x):
    return .5*x*(1+mx.tanh(.7978845608*x*(1+.044715*x*x)))


def rescale(x, step):
    if not step:
        step = mx.maximum(mx.max(mx.abs(x),axis=-1,keepdims=True)/127,1e-10)
    return mx.clip(mx.round(x/step),-127,127)*step


class ASR:
    def __init__(self, path):
        self.config = json.loads((path/'config.json').read_text())
        self.steps = self.config['activation_steps']
        self.vocab = list(map(base64.b64decode,json.loads((path/'vocab.json').read_text())))
        self.w = mx.load(path/'model.safetensors')
        mx.eval(self.w)

    def norm(self, x, name):
        d = x - x.mean(axis=-1,keepdims=True)
        a = d * mx.rsqrt((d*d).mean(axis=-1,keepdims=True)+1e-5)
        return a*self.w[name+'.weight'] + self.w[name+'.bias']

    def linear(self, x, name):
        x = rescale(x, self.steps[name])
        return x @ self.w[name+'.weight'].T + self.w[name+'.bias']

    def conv(self, x, name):
        h,w,c = x.shape
        v = mx.pad(x, [(1,1),(1,1),(0,0)])
        patches = mx.as_strided(v, (h//2,w//2,3,3,c),
                                ((w+2)*c*2,c*2,(w+2)*c,c,1))
        patches = rescale(patches.reshape(h//2,w//2,-1),0)
        kernel = self.w[name+'.weight'].transpose(0,2,3,1).reshape(256,-1)
        return mx.maximum(0,patches @ kernel.T + self.w[name+'.bias'])

    def encode(self, pcm):
        x = features(pcm,self.w)
        x = self.conv(x[:,:,None],'frontend.conv1')
        x = self.conv(x,'frontend.conv2')
        t = x.shape[0]
        x = self.linear(x.transpose(0,2,1).reshape(t,-1),'frontend.out')
        cos = self.w['encoder.rotary'][0,:t,None,:]
        sin = self.w['encoder.rotary'][1,:t,None,:]
        group = mx.arange(t)//4
        mask = group[:,None]>=group[None,:]

        def rotate(z):
            a,b = mx.split(z,2,axis=-1)
            return mx.concatenate([a*cos-b*sin,b*cos+a*sin],axis=-1).transpose(1,0,2)

        def ff(v,prefix):
            return self.linear(gelu(self.linear(v,prefix+'up')),prefix+'down')

        for i in range(self.config['encoder_layers']):
            n = f'encoder.layers.{i}.'
            x = x + ff(self.norm(x,n+'norm1'),n+'ff1.')
            q,k,v = mx.split(self.linear(self.norm(x,n+'norm2'),n+'attn.qkv'),3,axis=1)
            q,k = rotate(q.reshape(t,8,110)),rotate(k.reshape(t,8,110))
            v = v.reshape(t,8,110).transpose(1,0,2)
            logits = q @ k.transpose(0,2,1) / math.sqrt(110)
            att = mx.softmax(mx.where(mask,logits,-1e9),axis=-1) @ v
            x = x + self.linear(att.transpose(1,0,2).reshape(t,-1),n+'attn.out')
            a,b = mx.split(self.linear(self.norm(x,n+'norm3'),n+'conv.gate'),2,axis=1)
            gate = (a*mx.sigmoid(b)).reshape(t//4,4,-1)
            padded = mx.pad(gate,[(0,0),(2,2),(0,0)])
            kernel = self.w[n+'conv.depthwise.weight'][:,0,:]
            y = sum(padded[:,j:j+4,:]*kernel[:,j] for j in range(5))
            y = y.reshape(t,-1) + self.w[n+'conv.depthwise.bias']
            x = x + self.linear(gelu(self.norm(y,n+'norm4')),n+'conv.point')
            x = x + ff(self.norm(x,n+'norm5'),n+'ff2.')
            x = self.norm(x,n+'norm6')
            mx.eval(x)
        x = self.norm(x,'encoder.norm').reshape(t//4,-1)
        return self.linear(x,'audio')

    def utterance(self, pcm):
        audio = self.encode(pcm)
        history = [None]*self.config['decoder_layers']
        index = 0
        tokens = self.w['decoder.tokens.weight']
        blank = self.config['blank_id']

        def step(embedding, predict=True):
            nonlocal index
            x = embedding+self.w['decoder.position.weight'][index]
            index += 1
            for i in range(len(history)):
                n = f'decoder.layers.{i}.'
                q,k,v = mx.split(self.linear(self.norm(x,n+'norm1'),n+'attn.qkv')
                                 .reshape(3,16,64),3,axis=0)
                if history[i] is not None:
                    oldk,oldv = history[i]
                    k = mx.concatenate([oldk,k],axis=0)
                    v = mx.concatenate([oldv,v],axis=0)
                history[i] = (k,v)
                logits = (q*k).sum(axis=2,keepdims=True)/8
                y = (mx.softmax(logits,axis=0)*v).sum(axis=0)
                x = x + self.linear(y.reshape(-1),n+'attn.out')
                y = self.linear(self.norm(x,n+'norm2'),n+'ff.up')
                x = x + self.linear(gelu(y),n+'ff.down')
            if not predict:
                mx.eval(history)
                return blank
            y = self.norm(x,'decoder.norm')
            lo,hi = mx.minimum(y.min(),0.),mx.maximum(y.max(),0.)
            s = mx.maximum((hi-lo)/255,1e-12)
            zero = mx.clip(mx.round(127-hi/s),-127,127)
            y = (mx.clip(mx.round(y/s)+zero,-127,127)-zero)*s
            scores = tokens @ y + self.w['decoder.tokens.bias']
            return mx.argmax(scores).item()

        pieces = []
        for frame in range(audio.shape[0]):
            token = step(audio[frame])
            for _ in range(5):
                if token <= 2:
                    break
                if token == blank:
                    if frame+1 < audio.shape[0]:
                        step(tokens[blank], False)
                    break
                if 7 <= token < 30 or token >= 512:
                    pieces.append(self.vocab[token])
                token = step(tokens[token])
        return b''.join(pieces).decode('utf8',errors='ignore')


def segments(samples):
    """Trim pauses and keep individual utterances within the model's context."""
    peak = max(map(abs, samples))
    if 0 < peak < 1000:
        gain = 6000 // peak
        samples = array.array('h', (s*gain for s in samples))
    rms = []
    for start in range(0, len(samples), 160):
        a = samples[start:start+160]
        mean = sum(a) / len(a)
        energy = sum(v*v for v in a) / len(a)
        rms.append(math.sqrt(max(0, energy - mean*mean)))
    floor = sorted(rms)[len(rms)//10]
    loud = max(rms)
    threshold = max(loud*.003, min(2*floor, loud*.035))

    def pieces(start, end):
        while end - start > 1850:
            cuts = range(min(end-200, start+1850), start+1249, -1)
            cut = min(cuts, key=lambda t: sum(rms[t-5:t+5]))
            yield samples[start*160:cut*160]
            start = cut
        yield samples[start*160:end*160]

    first = last = None
    for i, value in enumerate(rms):
        if value <= threshold:
            continue
        if last is not None and i - last > 200:
            yield from pieces(first, last+31)
            first = None
        if first is None:
            first = max(0, i-30)
        last = i
    if first is None:
        yield samples[:12800]
    else:
        yield from pieces(first, last+31)


def transcribe(model, path):
    if not 3200 <= path.stat().st_size <= 1920000 or path.stat().st_size % 2:
        raise ValueError("Expected 0.1 to 60 seconds of mono 16 kHz s16le PCM")
    samples = array.array('h', path.read_bytes())
    if sys.byteorder != "little":
        samples.byteswap()
    text = ""
    marks = tuple("\u3002\uff0c\uff1f\uff01\u3001….,?!")
    for segment in segments(samples):
        part = model.utterance(segment)
        if not part:
            continue
        if text and not text.endswith(marks) and not part.startswith(marks):
            text += "\u3002"
        text += part
    return " ".join(text.splitlines())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent/"weights")
    parser.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    model = ASR(args.weights)
    for fn in args.audio:
        print(transcribe(model, fn), flush=True)
