// The R2 bucket itself has no public hostname. Authorization must run before
// every read, even a cache hit. The Worker never accepts uploads or audio.
const shardPath = /^\/v1\.0\.0\/cpu\/0_0_0_0_[0-4]\.static$/
const size = 64 * 1024 * 1024
const privateHeaders = { 'Cache-Control': 'private, no-store' }
const error = status => new Response(null, { status, headers: privateHeaders })

async function authorized(request, digest) {
  const match = /^Bearer ([A-Za-z0-9_-]{32,96})$/.exec(request.headers.get('Authorization') || '')
  if (!match || !/^[0-9a-f]{64}$/.test(digest || '')) return false
  const expected = Uint8Array.from(digest.match(/../g), hex => parseInt(hex, 16))
  const actual = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(match[1]))
  return crypto.subtle.timingSafeEqual(expected, actual)
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url)
    if (url.protocol !== 'https:' || url.search || !shardPath.test(url.pathname)) return error(404)
    if (!['GET', 'HEAD'].includes(request.method)) return error(405)
    if (!await authorized(request, env.ACCESS_SHA256)) return error(401)

    // Never forward the Authorization header to the cache. This synthetic
    // pathname is deliberately outside the public route allowlist.
    const key = new Request(new URL('/_edge' + url.pathname, url.origin))
    const head = request.method === 'HEAD'
    let cached = await caches.default.match(key)
    if (!cached) {
      const path = url.pathname.slice(1)
      const object = head ? await env.MODELS.head(path) : await env.MODELS.get(path)
      if (!object) return error(404)
      if (object.size !== size) return error(502)
      cached = new Response(head ? null : object.body, { headers: {
        'Content-Length': String(object.size),
        'Content-Type': 'application/octet-stream',
        'Cache-Control': 'public, max-age=2592000, immutable',
        'ETag': object.httpEtag
      } })
      if (!head) ctx.waitUntil(caches.default.put(key, cached.clone()))
    }
    const headers = new Headers(cached.headers)
    headers.set('Cache-Control', privateHeaders['Cache-Control'])
    headers.set('X-Content-Type-Options', 'nosniff')
    return new Response(head ? null : cached.body, { headers })
  }
}
