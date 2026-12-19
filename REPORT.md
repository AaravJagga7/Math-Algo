# Predicting diabetes with logistic regression trained by Newton's method

**How to read this document.** It is written as a lesson. Each section asks one question, answers it with a full derivation, and then checks the answer on real patients. You need calculus (chain rule, Taylor expansion) and basic linear algebra (matrix products, eigenvalues).

**Where the numbers come from.** Every number comes from the 768 real patient records in `data/pima-indians-diabetes.csv`. No data is generated, and the code uses no random numbers. Running `python3 experiments.py` reproduces everything; only the timings will vary between computers.

| Part | Question |
|---|---|
| [1](#1-the-problem) | What are we asked to do? |
| [2](#2-the-data) | What does the data look like? |
| [3](#3-the-model) | Why the logistic function, and what do we minimise? |
| [4](#4-the-gradient-and-the-hessian) | Where do $X^\top(p-y)$ and $X^\top WX$ come from? |
| [5](#5-newtons-method-and-irls) | Why is Newton's method a weighted least-squares solve? |
| [6](#6-the-main-idea-patients-who-ask-for-margin) | **The main idea: what is each patient asking for?** |
| [7](#7-a-complete-example-by-hand) | Can we do it by hand? |
| [8](#8-how-fast-is-each-method) | How fast should each method be, in theory? |
| [9](#9-results-on-all-768-patients) | What happens on the full data? |
| [10](#10-more-features-iterations-and-time) | What happens as features are added? |
| [11](#11-separable-data) | What happens when the data is separable? |
| [12](#12-does-it-predict-diabetes) | Does the model predict well? |
| [13](#13-conclusions) | What have we learned? |

---

## 1. The problem

Given eight medical measurements of a patient, estimate the probability that the patient has diabetes. The project asks us to:

1. derive the gradient $X^\top(p-y)$ and the Hessian $X^\top WX$;
2. compare three ways of training the model: **Newton/IRLS**, **gradient descent**, and **Newton with a finite-difference Hessian**;
3. compare the number of iterations, the time against the number of features, and the behaviour on separable data.

## 2. The data

There are $n=768$ patients, of whom 268 have diabetes (34.9%).

| Feature | Mean | Standard deviation | Recorded as 0 |
|---|---|---|---|
| Pregnancies | 3.845 | 3.367 | 111 |
| Glucose | 120.895 | 31.952 | 5 |
| Blood pressure | 69.105 | 19.343 | 35 |
| Skin thickness | 20.536 | 15.942 | 227 |
| Insulin | 79.799 | 115.169 | 374 |
| BMI | 31.993 | 7.879 | 11 |
| Pedigree | 0.472 | 0.331 | 0 |
| Age | 33.241 | 11.753 | 0 |

**A warning.** Zero pregnancies is possible, but a living person cannot have a blood pressure or BMI of 0. In those columns, and in glucose, skin thickness and insulin, zero means "not measured". Filling the gaps would mean inventing values, so I keep the records as they are. Section 12 repeats the analysis on the 392 patients with no such gaps.

**Standardising.** Each feature is replaced by $z=(x-\text{mean})/\text{sd}$, so that all features have a comparable size. A column of ones is added for the intercept. Patient $i$ is then a vector $x_i\in\mathbb R^{9}$, and stacking the patients as rows gives the matrix $X$ of size $768\times 9$. The label is $y_i=1$ for diabetes and $y_i=0$ otherwise.

## 3. The model

A linear score $\eta_i=x_i^\top\beta$ can be any real number, but a probability must lie between 0 and 1. The odds $p/(1-p)$ lie in $(0,\infty)$, so the *logarithm* of the odds can be any real number. That makes it the natural quantity to set equal to the score:

$$\log\frac{p_i}{1-p_i}=x_i^\top\beta .$$

Solving for $p_i$ gives $p_i=(1-p_i)e^{\eta_i}$, so $p_i(1+e^{\eta_i})=e^{\eta_i}$ and

$$p_i=\sigma(\eta_i),\qquad \sigma(\eta)=\frac{1}{1+e^{-\eta}} .$$

**What to minimise.** The model gives the observed label $y_i$ probability $p_i^{y_i}(1-p_i)^{1-y_i}$. Treating patients as independent, we multiply these together. Maximising that product is the same as minimising its negative logarithm:

$$\ell(\beta)=-\sum_{i=1}^n\Big[y_i\log p_i+(1-y_i)\log(1-p_i)\Big].$$

Since $\log p_i=\eta_i-\log(1+e^{\eta_i})$ and $\log(1-p_i)=-\log(1+e^{\eta_i})$, this simplifies to

$$\boxed{\;\ell(\beta)=\sum_{i=1}^n\Big[\log(1+e^{\eta_i})-y_i\eta_i\Big],\qquad \eta_i=x_i^\top\beta\;}$$

## 4. The gradient and the Hessian

### 4.1 One small lemma

$$\sigma'(\eta)=\frac{e^{-\eta}}{(1+e^{-\eta})^2}=\frac{1}{1+e^{-\eta}}\cdot\frac{e^{-\eta}}{1+e^{-\eta}}=\sigma(\eta)\big(1-\sigma(\eta)\big).$$

### 4.2 The gradient

Take one patient and one coefficient $\beta_j$. Since $\partial\eta_i/\partial\beta_j=x_{ij}$, the chain rule gives

$$\frac{\partial\ell}{\partial\beta_j}=\sum_{i}\left[\frac{e^{\eta_i}}{1+e^{\eta_i}}-y_i\right]x_{ij}=\sum_i(p_i-y_i)\,x_{ij}.$$

This is the dot product of column $j$ of $X$ with the vector $p-y$. Writing all $j$ together:

$$\boxed{\;g=\nabla\ell(\beta)=X^\top(p-y)\;}$$

### 4.3 The Hessian

Differentiate again. The labels are constants, and the lemma gives $\partial p_i/\partial\beta_k=p_i(1-p_i)x_{ik}$, so

$$\frac{\partial^2\ell}{\partial\beta_j\partial\beta_k}=\sum_i x_{ij}\,p_i(1-p_i)\,x_{ik}.$$

With $W=\mathrm{diag}(w_1,\dots,w_n)$ and $w_i=p_i(1-p_i)$:

$$\boxed{\;H=\nabla^2\ell(\beta)=X^\top WX\;}$$

### 4.4 The loss is convex

For any vector $v$,

$$v^\top Hv=(Xv)^\top W(Xv)=\sum_i w_i\,(x_i^\top v)^2\ \ge 0,$$

so $\ell$ is convex and every stationary point is a global minimum. Each $w_i>0$, so equality requires $Xv=0$. If the columns of $X$ are linearly independent, then $v=0$. In that case $\ell$ is *strictly* convex and has **at most one** minimiser.

"At most one" leaves room for none at all. Section 11 shows that this really happens.

### 4.5 With a ridge penalty

Adding $\frac{\lambda}{2}\|\beta\|^2$ changes the gradient to $g+\lambda\beta$ and the Hessian to $H+\lambda I$. For simplicity the penalty here includes the intercept.

## 5. Newton's method and IRLS

### 5.1 Newton's step

Near the current $\beta$, replace $\ell$ by its second-order Taylor polynomial:

$$\ell(\beta+s)\approx\ell(\beta)+g^\top s+\tfrac12 s^\top Hs .$$

Setting the derivative in $s$ to zero gives $Hs=-g$, so

$$s=-H^{-1}g=(X^\top WX)^{-1}X^\top(y-p).$$

### 5.2 The same step as weighted least squares

Define the *working response* $\;\zeta=X\beta+W^{-1}(y-p)$. Then

$$\beta+s=(X^\top WX)^{-1}\big[X^\top WX\beta+X^\top(y-p)\big]=(X^\top WX)^{-1}X^\top W\zeta .$$

These are the normal equations of the problem

$$\min_{b}\ \sum_i w_i\,(\zeta_i-x_i^\top b)^2 .$$

So **each Newton step is a weighted linear regression**. The weights change after every step, which explains the name *iteratively reweighted least squares* (IRLS). Newton and IRLS are one algorithm with two ways of doing the arithmetic.

## 6. The main idea: patients who ask for margin

The formula for $\zeta$ is correct, but it does not say what the algorithm is *doing*. Here is a way of looking at it that explains the rest of the project.

### 6.1 Margin and surprise

Recode the labels as $s_i=2y_i-1\in\{-1,+1\}$ and define two quantities for each patient:

- **margin** $m_i=s_i\,x_i^\top\beta$. It is positive when the patient is on the correct side, and large when the model is confidently correct.
- **surprise** $r_i=|p_i-y_i|$, the probability the model gave to the *wrong* answer.

If $y_i=1$, then $r_i=1-\sigma(\eta_i)=\sigma(-\eta_i)$. If $y_i=0$, then $r_i=\sigma(\eta_i)$. Both cases are the single formula $r_i=\sigma(-m_i)$. With $\tilde x_i=s_ix_i$, everything can be rewritten using the surprise alone:

$$\ell=\sum_i-\log(1-r_i),\qquad g=-\sum_i r_i\tilde x_i,\qquad w_i=r_i(1-r_i).$$

### 6.2 The margin-request identity

> **Theorem 1.** The Newton step $s$ is the solution of
> $$\min_{s}\ \sum_i r_i(1-r_i)\left(\tilde x_i^\top s-\frac{1}{1-r_i}\right)^2 .$$

**Proof.** Set the derivative in $s$ to zero:

$$\sum_i r_i(1-r_i)\,\tilde x_i\tilde x_i^\top s=\sum_i r_i(1-r_i)\cdot\frac{1}{1-r_i}\,\tilde x_i=\sum_i r_i\tilde x_i .$$

Since $s_i^2=1$, the matrix on the left is $\sum_i w_ix_ix_i^\top=H$. The right side is $-g$. So $Hs=-g$. ∎

**In words.** The quantity $\tilde x_i^\top s$ is the change in patient $i$'s margin. So at each step:

> Every patient asks for their margin to rise by $\dfrac{1}{1-r_i}$, and the request carries weight $r_i(1-r_i)$. Newton's step is the best compromise.

| Patient | Surprise $r$ | Asks for | Weight |
|---|---|---|---|
| Undecided (start, $\beta=0$) | 0.5 | +2 | 0.25 |
| Correct and confident | 0.01 | +1.01 | 0.0099 |
| Wrong and confident | 0.99 | +100 | 0.0099 |

Nobody ever asks for less than $+1$. This has three consequences, which we use below.

1. **The first step.** At $\beta=0$ everyone asks for $+2$ with equal weight. The first Newton step is therefore an *ordinary* least-squares regression with target $2s_i$.
2. **If the requests conflict**, they eventually cancel: $\sum_i r_i\tilde x_i=0$. This is exactly the condition $g=0$, so the algorithm stops at a finite answer.
3. **If the requests can all be met**, they are met again at every step, and the algorithm never settles. This is separable data.

### 6.3 One run, two possible proofs

Call the data **separable** if some $\beta$ gives every patient a positive margin.

> **Theorem 2.** Suppose there are numbers $\alpha_i\ge0$, not all zero, with $\sum_i\alpha_i\tilde x_i=0$. Then the data is not separable. If moreover every $\alpha_i>0$ and $X$ has independent columns, then $\ell$ has exactly one minimiser.

**Proof.** If $\beta$ separated the data, then $\tilde x_i^\top\beta>0$ for all $i$, so $0=\big(\sum_i\alpha_i\tilde x_i\big)^\top\beta=\sum_i\alpha_i\,\tilde x_i^\top\beta>0$, a contradiction.

For the second claim, take any direction $u\ne0$. Independent columns mean the numbers $\tilde x_i^\top u$ are not all zero, while $\sum_i\alpha_i\tilde x_i^\top u=0$ with every $\alpha_i>0$. So at least one of them is negative. That patient's loss $\log(1+e^{-m_i})$ tends to infinity as we travel along $u$. A convex function that tends to infinity in every direction has a minimiser, and by Section 4.4 it is unique. ∎

Now the key observation: **at the minimiser, the surprises $r_i$ are such numbers $\alpha_i$**, because $g=0$ says $\sum_ir_i\tilde x_i=0$ and every $r_i>0$. The residuals that Newton computes anyway are a *proof* that the data overlaps.

This gives a test that runs inside Newton's method. After each step:

- if all margins are positive, stop: $\beta$ itself proves the data is **separable**;
- otherwise remove the small imbalance from the surprises. With $S$ the matrix whose rows are $\tilde x_i^\top$, set $\alpha=r-S(S^\top S)^{-1}S^\top r$. Then $S^\top\alpha=0$. If every $\alpha_i>0$, stop: $\alpha$ proves the data **overlaps**.

There is no tolerance to choose on the size of $\beta$. Such a verdict can even be checked in exact fractions, and Section 11 does so.

### 6.4 What is new here, honestly

The ingredients are classical. IRLS is standard; Theorem 2 is the easy half of Gordan's theorem (1873); Albert and Anderson (1984) related separation to the existence of the estimate. What this project contributes is the way they are combined: reading each Newton step as a set of margin requests, using that reading to predict both the fast and the runaway behaviour, and turning the residuals of an ordinary run into a checkable proof. I have not made a literature search to establish that nobody has presented it this way before.

## 7. A complete example by hand

Use glucose only, with all 768 patients. The model is $\eta_i=\beta_0+\beta_1z_i$, where $z_i$ is standardised glucose.

**Sums we need.** Standardising gives $\sum z_i=0$ and $\sum z_i^2=768$. From the data, $\sum y_i=268$ and $\sum z_iy_i=170.7968$.

### Step 1, from $\beta=(0,0)$

Every $p_i=\frac12$ and every $w_i=\frac14$.

$$g=\begin{pmatrix}\sum(\tfrac12-y_i)\\ \sum z_i(\tfrac12-y_i)\end{pmatrix}=\begin{pmatrix}384-268\\ 0-170.7968\end{pmatrix}=\begin{pmatrix}116\\-170.7968\end{pmatrix},\qquad H=\tfrac14\begin{pmatrix}768&0\\0&768\end{pmatrix}=\begin{pmatrix}192&0\\0&192\end{pmatrix}.$$

$$s=-H^{-1}g=\begin{pmatrix}-116/192\\170.7968/192\end{pmatrix}=\begin{pmatrix}-0.604167\\0.889567\end{pmatrix}.$$

The loss falls from $768\ln2=532.3370$ to $410.4957$.

### Step 2, from $\beta=(-0.604167,\ 0.889567)$

Recomputing $p_i$ and $w_i$ for all patients gives

$$g=\begin{pmatrix}16.80263\\-31.40274\end{pmatrix},\qquad H=\begin{pmatrix}153.02696&20.37638\\20.37638&123.15688\end{pmatrix}.$$

$$\det H=153.02696\times123.15688-20.37638^2=18846.32-415.20=18431.13$$

$$s_0=-\frac{123.15688(16.80263)-20.37638(-31.40274)}{18431.13}=-\frac{2069.36+639.87}{18431.13}=-0.14699$$

$$s_1=-\frac{-20.37638(16.80263)+153.02696(-31.40274)}{18431.13}=\frac{342.38+4805.47}{18431.13}=0.27930$$

### All the steps

| $k$ | $\beta_0$ | $\beta_1$ | Loss | Size of next step in $\beta_1$ |
|---|---|---|---|---|
| 0 | 0 | 0 | 532.337035 | 0.89 |
| 1 | −0.60416667 | 0.88956685 | 410.495735 | 0.28 |
| 2 | −0.75115894 | 1.16886844 | 404.450779 | 0.040 |
| 3 | −0.77108279 | 1.20934847 | 404.359849 | 0.00076 |
| 4 | −0.77143732 | 1.21011126 | 404.359819 | 0.00000026 |
| 5 | −0.77143744 | 1.21011152 | 404.359819 | 0.00000000000003 |

Towards the end, the number of correct digits roughly doubles at each step. Section 8 proves that this is no accident.

### Using the answer

The first patient in the file has glucose 148, so $z=(148-120.8945)/31.9518=0.84832$ and

$$\eta=-0.77144+1.21011(0.84832)=0.25513,\qquad p=\frac{1}{1+e^{-0.25513}}=0.563 .$$

The model says 56%, and this patient does have diabetes. Further readings:

- In original units the slope is $1.21011/31.9518=0.03787$ per mg/dL. An extra 10 mg/dL multiplies the *odds* by $e^{0.3787}=1.46$.
- The probability reaches one half when $\eta=0$, at glucose $141.3$.

## 8. How fast is each method?

### 8.1 Newton: the error is squared

Let $\beta^*$ be the minimiser and $e_k=\beta_k-\beta^*$. Since $g(\beta^*)=0$, the fundamental theorem of calculus gives $g(\beta_k)=\int_0^1H(\beta^*+\tau e_k)\,e_k\,d\tau$. Hence for a full Newton step

$$e_{k+1}=e_k-H(\beta_k)^{-1}g(\beta_k)=H(\beta_k)^{-1}\int_0^1\big[H(\beta_k)-H(\beta^*+\tau e_k)\big]e_k\,d\tau .$$

**How quickly can $H$ change?** Only $w=\sigma(1-\sigma)$ depends on $\beta$, and its derivative is $\sigma(1-\sigma)(1-2\sigma)$. Put $u=1-2\sigma$, so the size of the derivative is $\frac14(1-u^2)|u|$. This is largest at $u^2=\frac13$, with value $\frac{1}{6\sqrt3}$. Therefore

$$\|H(\beta)-H(\beta')\|\le M\|\beta-\beta'\|,\qquad M=\frac{1}{6\sqrt3}\,\max_i\|x_i\|\;\lambda_{\max}(X^\top X).$$

The two points inside the integral are $(1-\tau)\|e_k\|$ apart, and $\int_0^1(1-\tau)\,d\tau=\frac12$, so

$$\boxed{\;\|e_{k+1}\|\le\frac{M}{2\,\lambda_{\min}(H(\beta_k))}\,\|e_k\|^2\;}$$

This is **quadratic convergence**. It applies once $\beta_k$ is close to $\beta^*$. Further away, the code halves the step whenever the loss would not fall enough.

### 8.2 Gradient descent: the error is multiplied by a constant

Gradient descent uses $\beta_{k+1}=\beta_k-\frac1Lg(\beta_k)$. Since $w_i\le\frac14$, every Hessian satisfies $\lambda_{\max}(H)\le L$ with $L=\frac14\lambda_{\max}(X^\top X)$. This is the step that guarantees the loss never rises.

Near the solution $g(\beta_k)\approx H^*e_k$, so $e_{k+1}\approx(I-H^*/L)\,e_k$. The slowest component shrinks by the factor

$$\boxed{\;\rho=1-\frac{\lambda_{\min}(H^*)}{L}\;}$$

The number of iterations is therefore roughly proportional to $L/\lambda_{\min}(H^*)$.

### 8.3 Newton with a finite-difference Hessian

Column $j$ of $H$ is the derivative of the gradient in direction $j$:

$$H_{\cdot j}\approx\frac{g(\beta+he_j)-g(\beta-he_j)}{2h}.$$

In the Taylor expansion the even terms cancel, leaving an error of order $h^2$. Rounding contributes an error of order $\varepsilon/h$, where $\varepsilon\approx10^{-16}$. Minimising $h^2+\varepsilon/h$ gives $2h=\varepsilon/h^2$, so

$$h\sim\varepsilon^{1/3}\approx10^{-5}.$$

### 8.4 Cost of one iteration

| Method | Work per iteration | Order |
|---|---|---|
| Gradient descent | one gradient | $nd$ |
| Newton | build $X^\top WX$, solve | $nd^2+d^3$ |
| IRLS | least-squares solve of an $n\times d$ system | $nd^2$ (for $n\ge d$), larger constant |
| Newton, finite differences | $2d$ gradients, solve | $nd^2+d^3$, larger constant |

## 9. Results on all 768 patients

Every method stops when the gradient is $10^{-6}$ of its starting size. Times are medians of up to 15 runs.

| Method | Iterations | Time (ms) | Final loss | Distance to $\beta^*$ |
|---|---|---|---|---|
| Newton | **5** | 0.45 | 361.722689 | 4e-10 |
| IRLS | **5** | 0.68 | 361.722689 | 4e-10 |
| Newton, finite differences | **5** | 2.30 | 361.722689 | 4e-10 |
| Gradient descent | 91 | 2.10 | 361.722689 | 6e-6 |

![Convergence and finite-difference error](fig_convergence.png)

**Check of 8.1.** The Newton errors are squared, as predicted: the ratio in the last column settles down instead of growing.

| $k$ | $\lVert e_k\rVert $ | $\lVert e_{k+1}\rVert /\lVert e_k\rVert ^2$ |
|---|---|---|
| 0 | 1.705 | 0.199 |
| 1 | 0.578 | 0.390 |
| 2 | 0.130 | 0.453 |
| 3 | 0.00769 | 0.473 |
| 4 | 0.0000279 | |
| 5 | 0.00000000037 | |

**Check of 8.2.** Here $L=402.12$ and $\lambda_{\min}(H^*)=46.75$, so theory predicts $\rho=0.8837$. The measured factor is **0.8836**.

**Check of 8.3.** The error is smallest at $h=10^{-5}$, where it is 2e-11. To the right it falls by 100 for each factor of 10 in $h$, which is the $h^2$ law. To the left rounding takes over.

**Check of 5.2.** Newton and IRLS iterates never differ by more than 2e-15, which is rounding error.

### The fitted model

| Feature | $\beta$ | Standard error | Odds ratio per 1 SD | 95% interval |
|---|---|---|---|---|
| Intercept | −0.871 | 0.097 | | |
| Pregnancies | 0.415 | 0.108 | 1.51 | 1.23 to 1.87 |
| **Glucose** | **1.124** | 0.119 | **3.08** | 2.44 to 3.88 |
| Blood pressure | −0.257 | 0.101 | 0.77 | 0.63 to 0.94 |
| Skin thickness | 0.010 | 0.110 | 1.01 | 0.81 to 1.25 |
| Insulin | −0.137 | 0.104 | 0.87 | 0.71 to 1.07 |
| **BMI** | **0.707** | 0.119 | **2.03** | 1.61 to 2.56 |
| Pedigree | 0.313 | 0.099 | 1.37 | 1.13 to 1.66 |
| Age | 0.175 | 0.110 | 1.19 | 0.96 to 1.48 |

Standard errors are the square roots of the diagonal of $H^{-1}$, so Newton's method supplies them almost for free. Glucose and BMI are the strongest predictors. These are associations, not causes. The negative sign for blood pressure should not be trusted: it vanishes when patients with missing values are left out (Section 12).

## 10. More features: iterations and time

To get more features without inventing data, I use products of the real measurements, such as glucose × BMI or age². All products up to degree 2, 3 and 4 give 44, 164 and 494 features. A ridge penalty $\lambda=1$ is used in every row so that a finite answer always exists.

| Features $d$ | $L/\lambda_{\min}$ | Newton: iterations, ms | IRLS: ms | Finite differences: ms | Gradient descent: iterations, ms |
|---|---|---|---|---|---|
| 1 | 1.3 | 3, 0.25 | 0.30 | 0.39 | 8, **0.18** |
| 2 | 2.6 | 4, **0.37** | 0.43 | 0.74 | 25, 0.57 |
| 4 | 3.3 | 4, **0.37** | 0.50 | 1.16 | 35, 0.84 |
| 8 | 8.4 | 5, **0.45** | 0.71 | 2.27 | 88, 2.00 |
| 44 | 113 | 6, **0.72** | 3.72 | 12.5 | 1,035, 24.1 |
| 164 | 3,148 | 8, **2.87** | 30.9 | 100 | 22,048, 829 |
| 494 | 9,974 | 10, **20.4** | 188 | 787 | 76,180, 6,068 |

IRLS and finite differences take the same number of iterations as Newton in every row. ($L$ and $\lambda_{\min}$ include the penalty.)

![Iterations and time against number of features](fig_scaling.png)

**What to notice.**

1. Newton's iterations go only from 3 to 10 while the features go from 1 to 494.
2. Gradient descent's iterations follow $L/\lambda_{\min}$, as Section 8.2 predicts. Products of the same eight measurements are strongly correlated, which makes $\lambda_{\min}$ small.
3. Gradient descent is fastest only for $d=1$. At $d=494$ it is about 300 times slower than Newton, although each of its steps is far cheaper.
4. The finite-difference Hessian gives the same answer but costs 39 times more at $d=494$. It is best used to check a hand-derived Hessian.
5. IRLS is 9 times slower than Newton at $d=494$ because it uses an orthogonal least-squares solver. In return it never forms $X^\top WX$, which squares the condition number.

## 11. Separable data

### 11.1 Finding separable data among real patients

Take the first $m$ patients in the file, with all 8 features. If a group is separable then so is every smaller group inside it, so there is a single point where separability is lost. The test of Section 6.3 finds it:

| First $m$ patients | Verdict | Newton steps needed |
|---|---|---|
| 10 | separable | 1 |
| 16 | separable | 5 |
| **17** | **separable** | 5 |
| **18** | **overlapping** | 8 |
| 20 | overlapping | 7 |
| 50 | overlapping | 2 |
| 768 | overlapping | 3 |

I ran 94 cases: every $m$ from 10 to 100, then 200, 400 and 768. Each verdict was confirmed in two independent ways: by **exact rational arithmetic** on the decimals in the file, and by a linear-programming solver. All 94 agreed.

Patient 18 has glucose of only 107 and yet has diabetes. Adding that one person makes the requests incompatible.

**All 768 patients, more features.** With products up to degree 2 or 3, the patients still overlap. With degree 4 (494 features) **all 768 become separable**, and the test proves it in 4 steps. These three verdicts were checked in floating point only.

*A subtle point.* In the degree-3 model one patient has surprise of about $10^{-91}$, so rounding makes it impossible to certify that all $\alpha_i>0$. Theorem 2 needs only $\alpha_i\ge0$ to rule out separation, so the code sets the negligible patients to zero and succeeds with the other 726. The linear-programming solver failed on this case.

### 11.2 Why there is no minimiser

Let $u$ separate the data, so every $\tilde x_i^\top u>0$. Then along the ray $\beta=tu$

$$\ell(tu)=\sum_i\log\!\big(1+e^{-t\,\tilde x_i^\top u}\big)\longrightarrow0\quad\text{as }t\to\infty,$$

while $\ell(\beta)>0$ for every finite $\beta$. The infimum is 0 and is never reached. **The maximum-likelihood estimate does not exist.**

### 11.3 How Newton runs away: the factor $1/e$

When every patient is classified confidently, $r_i\approx0$ and every request $1/(1-r_i)$ is close to exactly $+1$. Suppose the step can satisfy the requests of the patients that dominate the loss. Their margins all rise by 1, and since the loss is then close to $\sum_ie^{-m_i}$,

$$\ell_{k+1}\approx\sum_ie^{-(m_i+1)}=\frac{\ell_k}{e}=0.3679\,\ell_k .$$

So the margin-request idea predicts a definite number. Here are the first 17 patients:

| $k$ | Loss | $\ell_k/\ell_{k-1}$ | Smallest margin | $\lVert \beta\rVert $ | $\lambda_{\max}(H)$ |
|---|---|---|---|---|---|
| 0 | 11.78 | | 0 | 0 | 23.5 |
| 4 | 4.013 | 0.8673 | −0.640 | 7.7 | 9.23 |
| 5 | 2.192 | 0.5462 | **0.621** | 23.0 | 8.62 |
| 6 | 0.6232 | 0.2843 | 2.153 | 54.1 | 3.50 |
| 8 | 0.07778 | 0.3605 | 4.307 | 101.8 | 0.49 |
| 10 | 0.01042 | 0.3669 | 6.325 | 147.0 | 0.067 |
| 12 | 0.001409 | 0.3678 | 8.328 | 192.0 | 0.0091 |
| 15 | 7.0e-5 | **0.3679** | 11.328 | 259.3 | 4.5e-4 |
| 20 | 4.7e-7 | **0.3679** | 16.328 | 371.5 | 3.0e-6 |
| 25 | 3.2e-9 | **0.3679** | 21.328 | 483.7 | 2.0e-8 |

The prediction holds to four digits: the smallest margin rises by exactly 1 per step, and the loss is divided by $e$. Three things follow.

- Newton loses its quadratic convergence, because there is no point to converge to.
- $\|\beta\|$ grows by about 22 per step without end.
- The Hessian tends to the zero matrix, so eventually the linear system cannot be solved reliably.

![Newton on 17 and 18 patients](fig_separable.png)

With patient 18 added, Newton settles at loss 6.8175 and $\|\beta\|=3.72$. One patient makes the difference between no answer and a finite one.

### 11.4 A number that tells the two cases apart

Let $\delta^2=g^\top H^{-1}g$, called the squared *Newton decrement*. It is computed at every step anyway.

> **Theorem 3.** If the data overlaps and the minimiser exists, then $\delta^2\to0$ along the Newton iterates. If the data is separable, there is a constant $c>0$, depending only on the data, such that $\delta^2\ge c\sum_ir_i$ at every $\beta$.

**Proof.** In the first case $g\to0$ while $H\to H^*$, which is invertible, so $\delta^2\to0$.

In the second case, let $u$ be a separating direction and let $a_i=\tilde x_i^\top u$, so all $a_i$ lie in some interval $[\gamma,R]$ with $\gamma>0$. The Cauchy–Schwarz inequality in the inner product defined by $H$ gives $(g^\top u)^2\le(g^\top H^{-1}g)(u^\top Hu)$. Therefore

$$\delta^2\ \ge\ \frac{(g^\top u)^2}{u^\top Hu}=\frac{\big(\sum r_ia_i\big)^2}{\sum r_i(1-r_i)a_i^2}\ \ge\ \frac{\big(\sum r_ia_i\big)^2}{\sum r_ia_i^2}.$$

Next, $(a_i-\gamma)(R-a_i)\ge0$ means $a_i^2+\gamma R\le(\gamma+R)a_i$. Multiply by $r_i$ and add up:

$$\sum r_ia_i^2+\gamma R\sum r_i\le(\gamma+R)\sum r_ia_i .$$

The left side is at least $2\sqrt{\gamma R\,\sum r_ia_i^2\,\sum r_i}$, because an arithmetic mean is at least the geometric mean. Squaring and rearranging:

$$\frac{(\sum r_ia_i)^2}{\sum r_ia_i^2}\ \ge\ \frac{4\gamma R}{(\gamma+R)^2}\sum r_i .\qquad∎$$

When the surprises are small the loss is close to $\sum r_i$, so $\delta^2/\ell$ is a useful signal:

| $k$ | $\delta^2/\ell$, 17 patients | $\delta^2/\ell$, 18 patients |
|---|---|---|
| 0 | 0.732 | 0.631 |
| 3 | 0.178 | 0.027 |
| 5 | 1.179 | 0.0013 |
| 7 | 1.015 | 2e-9 |
| 10 | 1.001 | 0 (rounding level) |
| 20 | 1.000 | 0 (rounding level) |

It tends to 1 in the separable case and to 0 in the overlapping case.

### 11.5 Gradient descent on the same 17 patients

| Iterations | Loss | $\lVert \beta\rVert $ | Smallest margin |
|---|---|---|---|
| 100 | 4.504 | 3.9 | −0.500 |
| 1,000 | 3.389 | 9.9 | −0.268 |
| 10,000 | 1.083 | 38.1 | 1.290 |
| 100,000 | 0.113 | 88.3 | 3.699 |

Gradient descent runs away too, but so slowly that one could mistake it for convergence. Each step is proportional to the gradient, which shrinks with the loss. Once the loss is small it behaves like $1/k$, and $\|\beta\|$ grows only like $\log k$. Newton reaches a smaller loss in 8 steps than gradient descent does in 100,000.

### 11.6 The cure

A ridge penalty makes $\ell(\beta)+\frac\lambda2\|\beta\|^2$ strictly convex, and it tends to infinity in every direction, so exactly one minimiser exists for every $\lambda>0$.

| $\lambda$ | Newton iterations | Gradient descent iterations | $\lVert \beta\rVert $ |
|---|---|---|---|
| 1 | 6 | 208 | 1.45 |
| 0.1 | 7 | 1,357 | 3.82 |
| 0.01 | 10 | 16,321 | 11.89 |
| 0.001 | 11 | 126,581 | 41.14 |

The answer is now finite, but it depends on $\lambda$: the penalty supplies information that the data does not contain.

## 12. Does it predict diabetes?

A model must be judged on patients it has not seen. I use 10-fold cross-validation, where the fold is the row number modulo 10, so no shuffling is involved. Means and standard deviations are computed from the training folds only.

| Data | Accuracy | Always answering "no" | Sensitivity | Specificity | AUC |
|---|---|---|---|---|---|
| All 768 patients | **77.9%** | 65.1% | 57.5% | 88.8% | 0.827 |
| 392 complete records | **78.1%** | 66.8% | 56.9% | 88.5% | 0.843 |

On all 768 patients:

| | Predicted yes | Predicted no |
|---|---|---|
| **Has diabetes** | 154 | 114 |
| **No diabetes** | 56 | 444 |

The model ranks patients well, but at the threshold $p>0.5$ it **misses 114 of the 268 patients with diabetes**. For medical screening a lower threshold would be needed, at the price of more false alarms.

On the 392 complete records the blood-pressure coefficient is −0.02, against −0.26 before. The apparent protective effect came from treating missing values as zeros, or from the change of patients. Other limits: the sample is small, and all patients are women of Pima heritage aged 21 or over, so the model should not be applied to other populations without testing.

## 13. Conclusions

1. The gradient is $X^\top(p-y)$ and the Hessian is $X^\top WX$. The loss is convex, so any minimum is global.
2. Newton and IRLS are the same algorithm. Each step is a weighted regression in which **every patient asks for a margin increase of $1/(1-r_i)$**.
3. On the real data Newton needs 5 iterations and gradient descent 91. Both rates match the theory.
4. Newton was fastest for every size tested except $d=1$, and the gap widened as features were added.
5. A finite-difference Hessian does not change the iterations, only the cost. The best step is $h\approx10^{-5}$.
6. The first 17 patients are separable and the first 18 are not. On separable data no estimate exists, and Newton's loss falls by exactly the predicted factor $1/e$ per step. A ridge penalty restores a unique answer.
7. Newton's own margins and residuals prove which case we are in.

## 14. Exercises

1. Show that $\sigma(-\eta)=1-\sigma(\eta)$, and use it to derive $r_i=\sigma(-m_i)$.
2. For a model with only an intercept, show that $p=\bar y$ at the minimum. For this data, show that $\beta_0=\ln(268/500)=-0.624$.
3. Use Theorem 1 to explain why a confidently wrong patient asks for a lot but has little influence on the step.
4. Show that if one group of patients is separable, every smaller group inside it is also separable.
5. Show that replacing $x$ by $(x-\text{mean})/\text{sd}$ cannot change whether data is separable when an intercept is included.

## 15. Files

| File | Contents |
|---|---|
| `logreg.py` | The solvers, the separability test and the exact check |
| `experiments.py` | Every experiment in this document |
| `results.txt` | Raw output |
| `fig_*.png` | Figures |

Run with `python3 experiments.py` (about 20 seconds; needs NumPy, Matplotlib and SciPy). The script silences one category of NumPy warning about `matmul`, which appears to be a false alarm on macOS, and checks that the fitted coefficients in the solver comparisons are finite.

## References

- P. Gordan (1873), *Über die Auflösung linearer Gleichungen mit reellen Coefficienten*, Mathematische Annalen 6.
- A. Albert and J. A. Anderson (1984), *On the existence of maximum likelihood estimates in logistic regression models*, Biometrika 71.
- D. Soudry et al. (2018), *The implicit bias of gradient descent on separable data*, JMLR 19 (the $\log k$ growth in Section 11.5).
- J. W. Smith et al. (1988), *Using the ADAP learning algorithm to forecast the onset of diabetes mellitus* (origin of the dataset).
