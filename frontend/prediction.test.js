import test from 'node:test'
import assert from 'node:assert/strict'
import {example, payload, directParts, radius, dragValue, logistic, validateAnswer} from './src/services/prediction.js'
import {averagePrecision} from './src/services/research.js'

const fields=[
  {key:'pregnancies',limits:[0,10]},
  {key:'glucose',optional:true,limits:[0,200]},
  {key:'bmi',optional:true,limits:[0,50]}
]

test('example measurements and missing values retain valid zeros',()=>{
  assert.deepEqual(Object.values(example),['2','120','72','23','80','28.5','0.450','33'])
  assert.deepEqual(payload(fields,{...example,pregnancies:'0',glucose:''}),{pregnancies:0,glucose:null,bmi:28.5})
  for(const pregnancies of ['',null,'-1','0.5','11','Infinity'])
    assert.throws(()=>payload(fields,{...example,pregnancies}))
  assert.throws(()=>payload(fields,{...example,glucose:'201'}))
})

test('dragging uses supplied bounds and measurement increments',()=>{
  assert.equal(dragValue(fields[0],2,44),'3')
  assert.equal(dragValue(fields[2],28.5,1),'28.6')
  assert.equal(dragValue(fields[1],120,500),'200')
  assert.equal(dragValue(fields[1],120,-500),'0')
})

test('direct bubbles preserve zero and exclusion, leaving derived terms separate',()=>{
  const terms=[
    {feature:'glucose × BMI',group:'interaction',contribution:1},
    {feature:'glucose²',group:'main',contribution:3},
    {feature:'glucose',group:'main',contribution:-2},
    {feature:'pregnancies',group:'main',contribution:0}
  ]
  assert.deepEqual(directParts(fields,terms),[0,-2,null])
  assert.equal(radius(-1,4)**2/radius(4,4)**2,.25)
  assert.equal(radius(0,0),0)
})

test('reconstruction includes interactions and uses the returned threshold',()=>{
  const answer={terms:[{contribution:-1},{contribution:.75}],intercept:.25,logit:0,probability:.5,threshold:.6,classification:0}
  assert.equal(validateAnswer(answer),answer)
  for(const patch of [{threshold:null},{classification:1},{logit:.1},{probability:.49},{terms:[{contribution:null},{contribution:-.25}]}])
    assert.throws(()=>validateAnswer({...answer,...patch}))
  assert.equal(logistic(-1000),0)
  assert.equal(logistic(1000),1)
})

test('average precision weights recall increments at grouped thresholds',()=>{
  assert.equal(averagePrecision([[0,1],[.5,1],[.5,.7],[1,.5]]),.75)
  assert.equal(averagePrecision([[0,1],[.5,.8]]),null)
  assert.equal(averagePrecision([[0,1],[.5,.8],[.3,.5],[1,.4]]),null)
  assert.equal(averagePrecision([]),null)
})
