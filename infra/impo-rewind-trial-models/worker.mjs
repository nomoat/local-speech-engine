// Private data for one person's on-device speech trial. The binding could
// write, so this file is what makes the service read-only: it only calls get
// and head on the exact objects below. No cache, no logs, no uploads.
// worker.test.mjs keeps this table equal to files.json.
const shard = 64 * 1024 * 1024
export const objects = new Map([
  ['/v1/parameters.bin', { bucket: 'TRIAL', bytes: 1608 }],
  ['/v1/vocab.bin', { bucket: 'TRIAL', bytes: 520327 }],
  ['/v1/vad.safetensors', { bucket: 'TRIAL', bytes: 1144924 }],
  ['/v1.0.0/cpu/0_0_0_0_0.static', { bucket: 'MODELS', bytes: shard }],
  ['/v1.0.0/cpu/0_0_0_0_1.static', { bucket: 'MODELS', bytes: shard }],
  ['/v1.0.0/cpu/0_0_0_0_2.static', { bucket: 'MODELS', bytes: shard }],
  ['/v1.0.0/cpu/0_0_0_0_3.static', { bucket: 'MODELS', bytes: shard }],
  ['/v1.0.0/cpu/0_0_0_0_4.static', { bucket: 'MODELS', bytes: shard }]
])

const privateHeaders = {
  'Cache-Control': 'private, no-store',
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'no-referrer'
}
const refuse = status => new Response(null, { status, headers: privateHeaders })

// The code is 32 random bytes in unpadded base64url. Only its SHA-256 is stored here.
async function authorized(request, digest) {
  const match = /^Bearer ([A-Za-z0-9_-]{43})$/.exec(request.headers.get('Authorization') || '')
  if (!match || !/^[0-9a-f]{64}$/.test(digest || '')) return false
  const expected = Uint8Array.from(digest.match(/../g), hex => parseInt(hex, 16))
  const actual = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(match[1]))
  return crypto.subtle.timingSafeEqual(expected, actual)
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url)
    if (url.protocol !== 'https:') return refuse(404)
    if (!await authorized(request, env.ACCESS_SHA256)) return refuse(401)
    const entry = objects.get(url.pathname)
    if (!entry || request.url.includes('?')) return refuse(404)
    if (request.method !== 'GET' && request.method !== 'HEAD') return refuse(405)

    const bucket = env[entry.bucket]
    const key = url.pathname.slice(1)
    let object
    try {
      object = request.method === 'HEAD' ? await bucket.head(key) : await bucket.get(key)
    } catch {
      return refuse(502)
    }
    if (!object) return refuse(404)
    if (object.size !== entry.bytes) {
      await object.body?.cancel()
      return refuse(502)
    }
    return new Response(request.method === 'HEAD' ? null : object.body, { headers: {
      ...privateHeaders,
      'Content-Length': String(object.size),
      'Content-Type': 'application/octet-stream'
    } })
  }
}
