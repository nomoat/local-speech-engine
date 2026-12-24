import assert from 'node:assert/strict'
import { createHash, timingSafeEqual } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import worker, { objects } from './worker.mjs'

// Workers add this method to Web Crypto. Node keeps it elsewhere.
crypto.subtle.timingSafeEqual ??= (a, b) => timingSafeEqual(new Uint8Array(a), new Uint8Array(b))

const manifest = JSON.parse(await readFile(new URL('files.json', import.meta.url)))
const origin = manifest.origin
const code = 'A-_z'.repeat(10) + 'abc'
const digest = createHash('sha256').update(code).digest('hex')

function bucket(calls, name, bytes) {
  const read = method => async key => {
    calls.push(`${name}.${method} ${key}`)
    const entry = objects.get('/' + key)
    if (!entry) return null
    return { size: bytes ?? entry.bytes, body: method === 'get' ? new Blob(['data']).stream() : undefined }
  }
  const forbidden = () => { throw new Error('write attempted') }
  return { get: read('get'), head: read('head'), put: forbidden, delete: forbidden, list: forbidden }
}

function environment(options = {}) {
  const calls = []
  return { calls, env: {
    MODELS: bucket(calls, 'MODELS', options.bytes), TRIAL: bucket(calls, 'TRIAL', options.bytes),
    ...('secret' in options ? { ACCESS_SHA256: options.secret } : { ACCESS_SHA256: digest })
  } }
}

const send = (path, env, { method = 'GET', authorization = `Bearer ${code}`, base = origin } = {}) =>
  worker.fetch(new Request(base + path, { method, headers: authorization ? { Authorization: authorization } : {} }), env)

test('the Worker serves exactly the files in the manifest', () => {
  const listed = manifest.files.map(f => ['/' + f.path, { bucket: f.bucket, bytes: f.bytes }])
  assert.deepEqual([...objects], listed)
  assert.equal(listed.length, 8)
})

test('each file comes from its own private bucket and is never cacheable', async () => {
  for (const file of manifest.files) {
    for (const method of ['GET', 'HEAD']) {
      const { env, calls } = environment()
      const response = await send('/' + file.path, env, { method })
      assert.equal(response.status, 200)
      assert.deepEqual(calls, [`${file.bucket}.${method.toLowerCase()} ${file.path}`])
      assert.equal(response.headers.get('Cache-Control'), 'private, no-store')
      assert.equal(response.headers.get('Content-Length'), String(file.bytes))
      assert.equal(await response.text(), method === 'GET' ? 'data' : '')
    }
  }
})

test('a missing, short or wrong code reads nothing', async () => {
  const path = '/' + manifest.files[0].path
  for (const authorization of [null, 'Bearer ', `Bearer ${code}x`, `Bearer ${code.slice(1)}`, `Basic ${code}`,
    `Bearer ${'x'.repeat(43)}`]) {
    const { env, calls } = environment()
    assert.equal((await send(path, env, { authorization })).status, 401)
    assert.deepEqual(calls, [])
  }
  const unknown = environment()
  assert.equal((await send('/unknown', unknown.env, { authorization: null })).status, 401)
})

test('a Worker without a usable secret refuses everyone', async () => {
  for (const secret of [undefined, '', 'abc', digest.toUpperCase()]) {
    const { env, calls } = environment({ secret })
    assert.equal((await send('/' + manifest.files[0].path, env)).status, 401)
    assert.deepEqual(calls, [])
  }
})

test('other paths, queries, methods and plain HTTP are refused', async () => {
  const path = '/' + manifest.files[0].path
  const { env, calls } = environment()
  for (const other of ['/', path + '?', path + '?x=1', path + '/', '/' + path, '/v1.0.0/cpu/0_0_0_0_5.static',
    '/v1/%70arameters.bin', '/_edge' + path]) assert.equal((await send(other, env)).status, 404, other)
  for (const method of ['POST', 'PUT', 'DELETE', 'OPTIONS'])
    assert.equal((await send(path, env, { method })).status, 405, method)
  assert.equal((await send(path, env, { base: origin.replace('https', 'http') })).status, 404)
  assert.deepEqual(calls, [])
})

test('an object with the wrong size is not served', async () => {
  const { env } = environment({ bytes: 7 })
  const response = await send('/' + manifest.files[0].path, env)
  assert.equal(response.status, 502)
  assert.equal(await response.text(), '')
})
