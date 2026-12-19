import { M } from './ui.jsx'

const STEPS = [
  ['Turn a score into a probability',
    <>Add up the measurements with weights: <M>{'\\eta_i=x_i^\\top\\beta'}</M>. A score can be any number, but a probability must lie between 0 and 1. The log of the odds can also be any number, so set the two equal and solve for <M>p</M>.</>,
    '\\begin{gathered}\\log\\frac{p_i}{1-p_i}=\\eta_i\\\\[6pt] p_i=\\sigma(\\eta_i)=\\frac{1}{1+e^{-\\eta_i}}\\end{gathered}'],
  ['Measure how wrong we are',
    <>Choose <M>\beta</M> to make the real outcomes as likely as possible. Taking minus the logarithm turns a product over patients into a sum that we want to be small. Here <M>y_i</M> is 1 for diabetes and 0 otherwise.</>,
    '\\ell(\\beta)=\\sum_i\\Big[\\log(1+e^{\\eta_i})-y_i\\eta_i\\Big]'],
  ['First derivative: which way is downhill?',
    <>The derivative of <M>{'\\log(1+e^{\\eta})'}</M> is <M>{'\\sigma(\\eta)=p'}</M>. By the chain rule, each patient contributes their error <M>p_i-y_i</M> times their measurements.</>,
    '\\begin{gathered}\\frac{\\partial\\ell}{\\partial\\beta_j}=\\sum_i(p_i-y_i)\\,x_{ij}\\\\[4pt] g=X^\\top(p-y)\\end{gathered}'],
  ['Second derivative: how curved is the valley?',
    <>Use <M>{"\\sigma'=\\sigma(1-\\sigma)"}</M> and differentiate again. The weight <M>p_i(1-p_i)</M> is largest for undecided patients. Because weights are positive, the curvature is never negative, so there are no false minima.</>,
    '\\begin{gathered}H=X^\\top WX\\\\[4pt] W=\\operatorname{diag}(w_i),\\quad w_i=p_i(1-p_i)\\\\[4pt] v^\\top Hv=\\sum_i w_i(x_i^\\top v)^2\\ge0\\end{gathered}'],
  ['Newton: jump to the bottom of the matching parabola',
    <>Near the current <M>\beta</M>, replace the loss by the parabola with the same slope and curvature. Its lowest point is where the derivative <M>g+Hs</M> is zero.</>,
    '\\begin{gathered}\\ell(\\beta+s)\\approx\\ell+g^\\top s+\\tfrac12s^\\top Hs\\\\[6pt] s=-H^{-1}g\\end{gathered}'],
  ['The same step, seen from the patients',
    <>Write <M>{'\\tilde x_i=\\pm x_i'}</M> (plus for diabetes, minus otherwise). A patient's <em>margin</em> <M>{'m_i=\\tilde x_i^\\top\\beta'}</M> says how confidently correct the model is, and their <em>surprise</em> <M>r_i=|p_i-y_i|</M> is the probability given to the wrong answer. Newton's step is then a weighted regression: every patient asks for their margin to rise by <M>1/(1-r_i)</M>, and the step is the best compromise.</>,
    '\\min_s\\ \\sum_i r_i(1-r_i)\\left(\\tilde x_i^\\top s-\\frac{1}{1-r_i}\\right)^{2}'],
  ['Why Newton needs so few steps',
    <>Newton's error is roughly squared each time, so 0.01 becomes about 0.0001. Gradient descent only multiplies its error by a fixed factor, which is close to 1 when the valley is long and narrow.</>,
    '\\begin{gathered}\\text{Newton}\\\\ \\|e_{k+1}\\|\\le C\\|e_k\\|^2\\\\[8pt] \\text{Gradient descent}\\\\ \\|e_{k+1}\\|\\approx\\Big(1-\\frac{\\lambda_{\\min}(H)}{L}\\Big)\\|e_k\\|\\end{gathered}'],
]

export default function Maths() {
  return (
    <section id="maths">
      <h2>The maths in seven steps</h2>
      <ol className="steps">
        {STEPS.map(([title, words, eq]) => <li key={title}><h3>{title}</h3><p>{words}</p><M block>{eq}</M></li>)}
      </ol>
    </section>
  )
}
