import {createValley} from './ValleyScene.jsx'

// Closed-form paths on a quadratic. No data or model fitting.
export default createValley({
  STARTS:[[2.2,1.45],[-2.5,.95],[2.6,-1.1],[-1.5,-1.6]],
  TOP:6, BEST:{b:[0,0],loss:0},
  lossAt:(x,y)=>(x*x+3*y*y)/2,
  description:'Mathematical demo · f(x,y) = (x² + 3y²) / 2. First 12 GD steps at rate 0.5.',
  pathsAt([x,y]){
    return [
      {name:'Gradient descent',color:'#ff8a4c',b:Array.from({length:13},(_,k)=>[x*.5**k,y*(-.5)**k])},
      {name:'Newton',color:'#6ea8ff',b:[[x,y],[0,0]]},
    ]
  },
})
