export const example={
  pregnancies:'2', glucose:'120', blood_pressure:'72', skin_thickness:'23',
  insulin:'80', bmi:'28.5', pedigree:'0.450', age:'33'
}
export const labels={
  pregnancies:'Number of pregnancies',glucose:'2-hour plasma glucose',
  blood_pressure:'Diastolic blood pressure',skin_thickness:'Triceps skinfold thickness',
  insulin:'2-hour serum insulin',bmi:'Body mass index',pedigree:'Diabetes pedigree function',age:'Age'
}
export const unit=f=>f.key==='pedigree'?'dimensionless':f.unit
export const name=key=>labels[key]||key.replaceAll('_',' ')
export const increment=key=>key==='pedigree'?.001:key==='bmi'?.1:1

export function payload(schema,values){
  return Object.fromEntries(schema.map(({key,optional,limits:[low,high]})=>{
    const v=values[key]
    if(optional && v==='') return [key,null]
    const n=Number(v)
    if(v==null||String(v).trim()===''||!Number.isFinite(n)||n<low||n>high||(key==='pregnancies'&&!Number.isInteger(n)))
      throw Error(name(key)+' must be '+(key==='pregnancies'?'a whole number ':'')+'between '+low+' and '+high+'.')
    return [key,n]
  }))
}

export function dragValue(field,start,pixels){
  const [lo,hi]=field.limits
  const step=increment(field.key)
  const next=Math.round((Number(start)+pixels*(hi-lo)/440)/step)*step
  return String(+Math.min(hi,Math.max(lo,next)).toFixed(3))
}

export function directParts(schema,terms){
  return schema.map(f=>terms.find(t=>t.feature===f.key && t.group==='main')?.contribution??null)
}
export const radius=(part,max)=>max?32*Math.sqrt(Math.abs(part)/max):0
export const logistic=z=>1/(1+Math.exp(-z))

export function validateAnswer(answer){
  const sum=answer.terms.reduce((z,t)=>z+t.contribution,answer.intercept)
  if(!Number.isFinite(answer.intercept)||answer.terms.some(t=>!Number.isFinite(t.contribution))
    ||!Number.isFinite(answer.threshold)||answer.threshold<0||answer.threshold>1
    ||!Number.isFinite(sum)||!Number.isFinite(answer.logit)||!Number.isFinite(answer.probability)
    ||Math.abs(sum-answer.logit)>1e-9*Math.max(1,Math.abs(sum))
    ||Math.abs(logistic(answer.logit)-answer.probability)>1e-10
    ||answer.classification!==Number(answer.probability>=answer.threshold))
    throw Error('Unable to verify the prediction. Please retry.')
  return answer
}
