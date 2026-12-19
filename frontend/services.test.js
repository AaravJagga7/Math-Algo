import test from 'node:test'
import assert from 'node:assert/strict'
import {api} from './src/services/api.js'

test('unavailable models and malformed responses surface errors',async t=>{
  const fetch=t.mock.method(globalThis,'fetch',async()=>Response.json({detail:'Not run'},{status:404}))
  await assert.rejects(api('training'),/Not run/)
  fetch.mock.mockImplementation(async()=>new Response('invalid'))
  await assert.rejects(api('training'),/Invalid API response/)
})

test('predictions use the studio endpoint and preserve zero and null',async t=>{
  const fetch=t.mock.method(globalThis,'fetch',async()=>Response.json({}))
  await api('studio/predict',{pregnancies:0,insulin:null})
  const [url,options]=fetch.mock.calls[0].arguments
  assert.equal(url,'/api/studio/predict')
  assert.deepEqual(JSON.parse(options.body),{pregnancies:0,insulin:null})
})
