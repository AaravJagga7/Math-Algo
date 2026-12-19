import { gradientDescent, newton } from './math.js'
import { data } from './data.js'
import { BEST, STOP, X1, lossAt } from './glucose.js'
import { createValley } from './components/ValleyScene.jsx'

const STARTS = [[0.9, 2], [-1.2, -0.5], [0.7, -0.4], [0.9, 0.2]]
const TOP = 430 // the bowl is cut off this far above the lowest loss

export default createValley({STARTS, TOP, BEST, lossAt,
  description: 'The bowl shows the glucose-only objective from the original lesson.',
  pathsAt(start) {
    const opt = { b0: start, stopAt: STOP }
    return [
      { name: 'Gradient descent', color: '#ff8a4c', b: gradientDescent(X1, data.y, opt).path },
      { name: 'Newton', color: '#6ea8ff', b: newton(X1, data.y, opt).map((e) => e.b) },
    ]
  }
})
