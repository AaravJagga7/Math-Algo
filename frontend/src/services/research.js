import {status} from './labels.js'
// Coefficient 0 is the intercept. The remaining order belongs to each fitted model.
export function coefficient(row, name) {
  const index = row.preprocessing.features.indexOf(name)
  if (index < 0) return 'Excluded'
  if (row.fit.status !== 'converged') return 'Fit failed'
  const value = row.fit.beta[index + 1]
  return Number.isFinite(value) ? value : 'Unavailable'
}

export function featureNames(rows) {
  return [...new Set(rows.flatMap(row => row.preprocessing.features))]
}

export function penaltyPaths(rows) {
  const ordered = [...rows].sort((a,b) => a.cv.lam-b.cv.lam)
  return featureNames(rows).map(name => ({
    name, points: ordered.map(row => [row.cv.lam, coefficient(row,name)])
  }))
}

// A missing observation breaks the polyline. Isolated measurements remain visible.
export function segments(points) {
  const parts = []
  let current
  for (const point of points) {
    if (!point?.every(Number.isFinite)) {
      current = null
      continue
    }
    if (!current) {
      current = []
      parts.push(current)
    }
    current.push(point)
  }
  return parts
}

export function scalingSeries(cases, fits, axis, metric) {
  return fits.filter(f=>f.metric===metric).flatMap((fit,colorIndex)=>{
    const points=[]
    for (const item of cases) {
      const run=item.runs.find(r=>r.method===fit.method)
      const median=run?.timing?.[metric]?.median
      if (run?.status==='converged' && !run.failure && median>0 && item[axis]>0)
        points.push([Math.log10(item[axis]),Math.log10(median)])
    }
    const result=[{name:methodName(fit.method),points,colorIndex,style:'scatter'}]
    if (points.length && Number.isFinite(fit.slope) && Number.isFinite(fit.intercept)) {
      const sizes=points.map(p=>p[0])
      result.push({name:methodName(fit.method)+' fit',colorIndex,style:'fit',
        points:[Math.min(...sizes),Math.max(...sizes)].map(x=>[x,fit.intercept+fit.slope*x])})
    }
    return result
  })
}

// Each invocation covers one fixed design, penalty and start.
export function convergenceRows(runs) {
  const successful=runs.filter(r=>r.status==='converged' && !r.failure && Number.isFinite(r.final?.loss))
  const best=successful.length>1 ? Math.min(...successful.map(r=>r.final.loss)) : null
  return runs.map(r=>{
    const H=r.curvature??r.checkpoints?.at(-1)?.diagnostics
    const final=r.final
    return [methodName(r.method),status(r.failure||r.status),final?.iteration,r.initial_loss??r.trace?.[0]?.loss,
      final?.loss,final?.gradient,final?.step,H?.spectrum?.[0],H?.condition,
      best!=null && successful.includes(r)?final.loss-best:null]
  })
}

export const methodName=key=>({newton:'Newton',gd:'Gradient descent',fd:'Finite-difference Newton',irls:'IRLS',damped:'Damped Newton',backtracking:'Backtracking GD'})[key]||key

// Both areas read the saved curve. Points run from recall 0 to 1, one per distinct score.
function area(points,rule){
  if(!points?.length||points[0][0]!==0||points.at(-1)[0]!==1) return null
  let sum=0
  for(let i=1;i<points.length;i++){
    const [recall,precision]=points[i]
    if(!Number.isFinite(recall)||!Number.isFinite(precision)||recall<points[i-1][0]||precision<0||precision>1)return null
    sum+=rule(recall-points[i-1][0],precision,points[i-1][1])
  }
  return sum
}
// Step-wise average precision: recall increments weighted by the precision at the new threshold.
export const averagePrecision=points=>area(points,(dr,p)=>dr*p)
// Trapezoidal area under the same curve. It differs from average precision.
export const trapezoidArea=points=>area(points,(dr,p,previous)=>dr*(p+previous)/2)

// Theoretical cost of one accepted iteration, with p fitted parameters including the intercept.
export const theory={gd:'O(np)',backtracking:'O(np)',newton:'O(np² + p³)',damped:'O(np² + p³)',irls:'O(np² + p³)',fd:'O(np² + p³)'}

// One sentence from the recorded runs. Failures are described, never hidden.
export function convergenceSummary(runs){
  const find=method=>runs.find(r=>r.method===method)
  const describe=r=>{
    const k=r.final?.iteration??0, steps=k+(k===1?' accepted step':' accepted steps')
    return r.status==='converged'&&!r.failure ? 'converged in '+steps
      : 'stopped after '+steps+' ('+status(r.failure||r.status).toLowerCase()+')'
  }
  const newton=find('newton'), gd=find('gd')
  return newton&&gd ? 'Newton '+describe(newton)+'. Gradient descent '+describe(gd)+'.' : null
}
