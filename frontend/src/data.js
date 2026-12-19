import csv from '../../data/pima-indians-diabetes.csv?raw'
import { loadData, design, newton } from './math.js'

export const data = loadData(csv)
export const ALL = [0, 1, 2, 3, 4, 5, 6, 7]
export const FULL = newton(design(data, ALL), data.y).at(-1)
