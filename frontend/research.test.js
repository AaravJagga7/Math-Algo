import assert from 'node:assert/strict'
import test from 'node:test'
import {coefficient, featureNames, penaltyPaths, segments, scalingSeries, convergenceRows} from './src/services/research.js'

function fit(features, beta, lam=.01, status='converged'){
  return {preprocessing:{features},fit:{beta:[20,...beta],status},cv:{lam}}
}

test('E11 aligns by exact name, including indicators, zero, failed and excluded terms',()=>{
  const rows=[
    fit(['insulin','bmi'],[1,0]),
    fit(['bmi','insulin missing'],[-3,4]),
    fit(['bmi'],[0],.01,'singular')
  ]
  assert.deepEqual(featureNames(rows),['insulin','bmi','insulin missing'])
  assert.deepEqual(rows.map(r=>coefficient(r,'bmi')),[0,-3,'Fit failed'])
  assert.equal(coefficient(rows[1],'insulin'),'Excluded')
  assert.equal(coefficient(rows[1],'insulin missing'),4)
})

test('E09 follows sorted penalties and breaks at failed fits',()=>{
  const rows=[fit(['a','b'],[3,5],1),fit(['b','a'],[2,4],0),fit(['a','b'],[1,2],.1,'singular')]
  const a=penaltyPaths(rows)[0]
  assert.deepEqual(segments(a.points),[[[0,4]],[[1,3]]])
  assert.deepEqual(segments([[0,0],[1,null],[2,NaN],[3,2]]),[[[0,0]],[[3,2]]])
})

test('log10 scaling draws measured points and fits only inside the valid domain',()=>{
  const cases=[1,10,100].map((d,i)=>({d,runs:[{method:'gd',status:i?'converged':'singular',
    timing:{seconds:{median:d*d/10}}}]}))
  const fit={metric:'seconds',method:'gd',slope:2,intercept:-1}
  const [actual,line]=scalingSeries(cases,[fit],'d','seconds')
  assert.equal(actual.style,'scatter')
  assert.deepEqual(actual.points,[[1,1],[2,3]])
  assert.deepEqual(line.points,actual.points)
  assert.equal(scalingSeries(cases,[{...fit,slope:null}],'d','seconds').length,1)
})

test('objective gaps exclude failed, separated and incomparable single solutions',()=>{
  const runs=[2,4,1,0].map(loss=>({final:{loss},status:'converged',initial_loss:8}))
  runs[2].status='iteration_limit'
  runs[3].failure='separated'
  assert.deepEqual(convergenceRows(runs).map(r=>r.at(-1)),[0,2,null,null])
  assert.equal(convergenceRows(runs.slice(0,1))[0].at(-1),null)
})
