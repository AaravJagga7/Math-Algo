// Display names. Internal identifiers never reach the screen.
// Families come from backend/feature_engineering SETS and ABLATIONS.
const FAMILY = {
  M0: 'Linear · original units',
  M1: 'Linear · standardized',
  M2: 'Linear + nonlinear terms',
  M3: 'Linear + interactions',
  M4: 'Linear + nonlinear terms + interactions',
  M5: 'Reduced · selected measurements + glucose × BMI',
  flags: 'Linear + missing-value indicators',
  no_insulin: 'Linear without insulin',
  no_skin: 'Linear without skin thickness',
  no_both: 'Linear without insulin and skin thickness',
}
export const FAMILY_KEYS = Object.keys(FAMILY)
export const family = key => FAMILY[key] || 'Custom feature set'

const IMPUTATION = {
  median: 'median imputation',
  mean: 'mean imputation',
  recorded: 'zeros kept as recorded',
}
export const imputation = key => IMPUTATION[key] || key

/** Model variant for the robustness comparisons: family plus missing-value handling. */
export const variant = cv => family(cv.name) + (cv.impute === 'median' && cv.name !== 'M1' ? '' : ' · ' + imputation(cv.impute))

const MEASUREMENTS = {
  pregnancies: 'Number of pregnancies',
  glucose: '2-hour plasma glucose',
  blood_pressure: 'Diastolic blood pressure',
  skin_thickness: 'Triceps skinfold thickness',
  insulin: '2-hour serum insulin',
  bmi: 'Body mass index',
  pedigree: 'Diabetes pedigree function',
  age: 'Age',
}
const SHORT = {
  pregnancies: 'Pregnancies', glucose: 'Glucose', blood_pressure: 'Blood pressure',
  skin_thickness: 'Skin thickness', insulin: 'Insulin', bmi: 'BMI', pedigree: 'Pedigree', age: 'Age',
}
const DERIVED = {
  'glucose²': 'Glucose²',
  'log1p insulin': 'log(1 + insulin)',
  'age²': 'Age²',
  'glucose × BMI': 'Glucose × BMI',
  'age × pregnancies': 'Age × pregnancies',
}

/** Label for a raw measurement or a fitted term, including derived terms and indicators. */
export function term(key, short = false) {
  const table = short ? SHORT : MEASUREMENTS
  if (table[key]) return table[key]
  if (DERIVED[key]) return DERIVED[key]
  const base = String(key).replace(/ missing$/, '')
  if (base !== key && MEASUREMENTS[base]) return (short ? SHORT : MEASUREMENTS)[base] + ' missing'
  return String(key).replaceAll('_', ' ')
}

const STATUS = {
  converged: 'Converged',
  separated: 'Separated',
  iteration_limit: 'Iteration limit',
  singular: 'Singular Hessian',
  indefinite: 'Indefinite Hessian',
  non_descent: 'Non-descent step',
  line_search_failed: 'Line search failed',
  stagnation: 'Stagnated',
  weight_underflow: 'Weight underflow',
  nonfinite: 'Non-finite value',
}
export const status = key => key == null ? key : STATUS[key] || String(key).replaceAll('_', ' ')

const FIELD = {
  loss: 'Objective', gradient: '‖gradient‖∞', gradient_norm: '‖gradient‖∞', condition: 'κ₂(H)',
  rank: 'Hessian rank', fd_relative: 'FD relative error', fd_relative_error: 'FD relative error',
  fd_asymmetry: 'FD asymmetry', symmetry: 'Hessian asymmetry', asymmetry: 'Hessian asymmetry',
  hessian: 'Hessian evaluations', wls: 'Weighted solves', linear_solves: 'Linear solves',
  definiteness: 'Definiteness checks', rejected: 'Rejected steps',
  iteration: 'Iteration', alpha: 'Step size', step: '‖step‖₂', seconds: 'Elapsed (s)',
  predicted: 'Predicted reduction', actual: 'Actual reduction', residual: 'Newton residual',
  status: 'Status', coefficient_norm: 'Coefficient norm', parameters: 'Parameters',
  cv_auc: 'CV ROC-AUC', cv_accuracy: 'CV accuracy', successful_samples: 'Valid timing samples',
  failed_samples: 'Failed timing samples', traced_step_bytes: 'Peak traced memory per step (bytes)',
  rows: 'Records', negative: 'Negative outcome', positive: 'Positive outcome',
  missing: 'Missing', n: 'Observed', minimum: 'Minimum', maximum: 'Maximum', sd: 'Std. deviation',
  q1: '25th percentile', q3: '75th percentile', low_outliers: 'Low outliers', high_outliers: 'High outliers',
  vif: 'VIF', repeated_rows: 'Repeated records', duplicate_groups: 'Duplicate groups',
  repeated_inputs: 'Repeated inputs', lam: 'λ', training_rate: 'Training prevalence',
  log_loss: 'Log loss', brier: 'Brier score', auc: 'ROC-AUC', f1: 'F1',
}
export const field = key => FIELD[key] || String(key).replaceAll('_', ' ')
