#### Order Statistics without Independence:

#### Distributions and Expectations

**Introduction**

```
Order statistics are the sorted values of a sample of random variables. Given $n$ random variables $X_1,
X_2, \dots, X_n$, we denote their order statistics by $X_{(1)} \le X_{(2)} \le \cdots \le X_{(n)}$, so $X_{(1)}$ is
the minimum and $X_{(n)}$ the maximum. For example, if $X_{(r)}$ is the $r$th order statistic, then $X_{(n)}
=\max{X_1,\ldots,X_n}$ and $X_{(1)}=\min{X_1,\ldots,X_n}$. In classical probability textbooks, it is
usually assumed that the $X_i$ are independent and identically distributed (i.i.d.) continuous variables.
In that case, elegant formulas exist for the distribution of $X_{(r)}$. For instance, if each $X_i$ has
cumulative distribution function (CDF) $F(x)$ and probability density function (PDF) $f(x)$, then the CDF of
the $r$th order statistic is :
```
```
and differentiating gives the PDF :
```
```
These formulas have intuitive combinatorial explanations. As a quick example, for i.i.d. Uniform(0,1)
samples, $X_{(r)}$ follows a Beta$(r,\;n-r+1)$ distribution, so $E[X_{(r)}]=\frac{r}{n+1}$. In general, exact
formulas for $E[X_{(r)}]$ in the i.i.d. case can be obtained by integrating the above PDF or using Beta
function identities, but those are well-understood results in classical statistics texts.
```
```
However, real-world samples often violate the independence assumption or have non-identical
distributions. The distribution theory becomes much more complex when the $X_i$ are not independent
(they may be correlated or otherwise dependent) or have different marginal distributions. Many standard
references (e.g. the book by David and Nagaraja) focus on independent cases and provide little about
dependent cases. In this report, we explore how to recover the distribution (or at least the expected
value) of a given order statistic $X_{(r)}$ without assuming independence. We consider both continuous and
discrete cases (and note where mixed discrete-continuous cases introduce special issues), though
continuous distributions will be the primary focus. We will first illustrate the challenges with a simple
example, then present two categories of methods: exact methods (which yield an exact distribution or
expectation) and approximate methods (which trade some accuracy for feasibility). For each method, we
outline how it works algorithmically, explain any advanced mathematical concepts (such as the permanent
of a matrix), apply the method to a common example, and discuss computational complexity and error
guarantees. The goal is to provide a self-contained understanding accessible to readers with a basic
background in calculus, linear algebra, probability, and statistics, with references for further details.
```
```
1 2
3
```
```
4
```
```
FX ( r )( x )= P ( X ( r )≤ x )= [ F ( x )] [ 1 −
j = r
```
∑

```
n
(
j
```
```
n
) j F ( x )] n − j ,
```
```
5
```
```
fX ( r )( x )= f ( x )[ F ( x )] [ 1 −
( r − 1 )!( n − r )!
```
```
n! r − 1
F ( x )] n − r.
```
```
6
7
```
```
8
```
## Xe

-

### YCITEXcet--- -X(n)


**Example Scenario (Running Example):** To ground the discussion, consider a small example of $n=3$
continuous random variables $X_1, X_2, X_3$. Suppose each $X_i$ has a marginal normal distribution (not
necessarily identical means), and they are **dependent** with some correlation structure (for concreteness,
say a common correlation $\rho$ between each pair). We will not assume independence. We might be
interested in the distribution of the **median** $X_{(2)}$ or the **maximum** $X_{(3)}$ in this dependent trio.
Throughout the report, we will refer back to this example to illustrate each method. In the independent i.i.d.
case, the median’s distribution could be derived by the above formulas (e.g. if $X_i\sim N(0,1)$ i.i.d., $X_{(2)}
$ has a known distribution). But with correlation $\rho>0$, intuitively we expect the spread of the order
statistics to shrink (the observations tend to move together), making the minimum larger and the
maximum smaller on average than in the independent case. We will see how each method can handle such
dependence.

Before diving into methods, it’s worth summarizing the general **goal** : we want $P(X_{(r)} \le x)$ or
$f_{X_{(r)}}(x)$, or at least $E[X_{(r)}]$, for arbitrary dependencies. Fundamentally, **without independence,
one needs the joint distribution of the sample** to determine order stats. For continuous variables,
$P(X_{(r)} \le x)$ means “at least $r$ out of $n$ variables are $\le x$.” This can be computed by summing
joint probabilities of events like “exactly $m$ variables $\le x$” for $m=r,r+1,\dots,n$. We will see that this
leads to inclusion–exclusion combinatorial sums. For discrete variables, one must also account for the
possibility of ties (two values being equal), which complicates matters of “$r$th smallest” since multiple
variables can share the same value. In mixed discrete-continuous cases, ties can occur at the discrete mass
points. Nonetheless, the methodologies fall into similar categories for all these cases, with adjustments as
noted.

**Exact Methods for Order Statistic Distributions**

Exact methods provide a precise formula or algorithm for the distribution or expectation of $X_{(r)}$. These
methods typically require complete knowledge of the joint distribution of $(X_1,\ldots,X_n)$ and often
become computationally infeasible for large $n$ or complex dependency structures. We discuss two main
approaches: (1) **Analytical inclusion-exclusion formulas** (which can be interpreted in terms of integrating
joint densities or summing probabilities), and (2) **Permanent-based formulas** (which arise in the case of
independent but non-identically distributed samples). We also mention special-case solutions and discuss
complexity.

**Inclusion–Exclusion Integral Formulas**

One general approach uses the inclusion-exclusion principle to build the CDF of $X_{(r)}$ from joint CDFs of
subsets of variables. For any set of indices $I={i_1,\dots,i_m}$, let $F_{[i_1,\dots,i_m]}(x)$ denote the joint
CDF $P(X_{i_1}\le x,\dots, X_{i_m}\le x)$ of those $m$ variables. If the $X_i$ are continuous, no two variables
tie at exactly $x$ with positive probability, so “$X_{(r)} \le x$” is equivalent to “at least $r$ of the $X_i$ are $
\le x$.” Using inclusion-exclusion, one can derive :

This formula (a form of Theorem 2.1 in Güngör _et al._ , 2009) is quite general. It expresses the CDF of the
$r$th order statistic for _dependent_ random variables in terms of all $m$-variate CDFs of the original

```
9
```
```
9
```
```
P ( X ( r )≤ x )= (− 1 ) F ( x ,..., x ).
m = r
```
∑

```
n
m − r (
r − 1
```
```
m − 1
)
1 ≤ i 1 <⋯< im ≤ n
```
∑ [ _i_ 1 ,..., _im_ ]

```
9
```
##### P

-

# Xol) then

## Yeshare

Known

###### distribution

## P(X(r)-X)

## Excus

## (X), E(Xcr)


variables (for $m=r$ up to $n$). Intuitively, the inner sum adds up the probabilities that any specific set of
$m$ variables are $\le x$, then the alternating inclusion-exclusion coefficients adjust for over-counting
intersections where more than $m$ variables are $\le x$. In our running example of three correlated
normals for the median $X_{(2)}$, this formula would give:

```
$P(X_{(2)} \le x) = P(\text{at least 2 out of 3}\le x)$
$= \sum_{m=2}^{3} (-1)^{m-2}\binom{m-1}{1}\sum_{|I|=m} P(X_i \le x\ \forall i\in I)$
$= P(X_1\le x, X_2\le x) + P(X_1\le x, X_3\le x) + P(X_2\le x, X_3\le x)$ $\qquad{} - 2\;P(X_1\le x, X_2\le x,
X_3\le x)\,. $
```
Here $P(X_i\le x, X_j\le x)$ are bivariate CDFs and $P(X_1\le x,X_2\le x,X_3\le x)$ is the trivariate CDF at $
(x,x,x)$. If the joint distribution (e.g. the correlation structure) is known, one could in principle plug those in.
For a trivariate normal, these are multivariate normal CDF values which can be evaluated by numerical
integration. This yields the exact CDF of the median at $x$. Differentiating the general formula can similarly
give a PDF expression (though it will involve joint density functions of order $m$). Expectations can also be
derived: once $F_{X_{(r)}}(x)$ or $f_{X_{(r)}}(x)$ is known, one can integrate to find $E[X_{(r)}] = \int_{-\infty}
^{\infty} x\, dF_{X_{(r)}}(x)$ or use $E[X_{(r)}] = \int_0^\infty P(X_{(r)}>t)\,dt$ (assuming nonnegative variables
for the latter integral). In practice, computing these high-dimensional integrals exactly is challenging except
for small $n$.

For **discrete** random variables, a similar inclusion-exclusion formula holds, but using probability mass
functions (pmf) or distribution functions $P_{[i_1,\dots,i_m]}(x)$ that are stepwise-constant. Ties cause
subtle differences: e.g. if some $X_i$ equal $X_j$ exactly, how do we rank them? Typically one defines
$X_{(r)}$ as the $r$th smallest _value_ , with ties counted in order of occurrence or both counting as occupying
multiple order ranks. The general formula still works by using the _distribution functions_ $P_{[i_1,\dots,i_m]}
(x) = P(\text{each }X_{i_k}\le x)$. But if the distribution has atoms (point masses), then events like “at
least $r$ values $\le x$” might have jumps at points of the pmf and need careful interpretation (the formula
will include those discontinuities properly as long as we include all joint probabilities). In fact, if there are a
finite number of distinct values the variables can take, one can compute the exact distribution of order stats
by enumerating those values. For instance, if $X_1,\ldots,X_n$ are dependent Bernoulli or categorical
variables, one could list all $2^n$ outcomes, sort each outcome’s values, and directly tally probabilities for
each possible order statistic value. This brute force is impractical except for very small $n$. The inclusion-
exclusion formula is a combinatorial summary that is more efficient than enumerating all outcomes, but it
still involves summing over $\binom{n}{m}$ subsets for each $m$, which grows combinatorially with $n$.

**Algorithmically,** using inclusion-exclusion for exact distribution means: 1. **Obtain joint CDFs** for all subsets
of variables. In many cases, the joint CDF $F_{[i_1,\dots,i_m]}(x)$ might be computed by integrating the joint
PDF over the region $(-\infty,x]^m$ (for continuous) or summing joint pmf entries $\le x$ (for discrete). For
our example, we would need the bivariate and trivariate normal CDF values. These might be available in
closed-form for some distributions (e.g. if $X_i$ have special dependencies), but generally require numerical
methods.

2. **Sum over subsets:** Plug these into the inclusion-exclusion sum. This involves summing $\sum_{m=r}^n
\binom{m-1}{r-1} (-1)^{m-r}$ times a sum of $\binom{n}{m}$ terms. For moderate $n$, this is a lot of terms.
For example, $n=20$ and $r\approx 10$ would involve thousands of terms. In our $n=3$ example, it’s
manageable (just a few terms).
3. **Compute CDF or PDF:** The result is an exact CDF value. One can repeat for various $x$ to trace out the
whole distribution of $X_{(r)}$. Alternatively, differentiate the symbolic formula to get a PDF expression,
which might simplify by cancellation of alternating sums.
    -
    -
    -

```
10
```

4. **Compute expectation if needed:** Either integrate the resulting distribution or sometimes use known
identities. For instance, an identity for continuous variables is $E[X_{(r)}] = \int_{0}^1 F^{-1}(u)\, \frac{n!}
{(r-1)!(n-r)!} u^{\,r-1}(1-u)^{\,n-r} du$ for i.i.d. cases. In the dependent case, no such closed one-
dimensional formula exists generally; one would compute $E[X_{(r)}]$ by evaluating $\int_0^\infty P(X_{(r)}
>t)\,dt$ using the inclusion-exclusion expression for the tail probability $P(X_{(r)}>t)$ (which is $P(\text{at
most }r-1 \text{ values} \le t)$). This again reduces to sums of joint survival probabilities $P(X_{i_1}>t,
\dots,X_{i_m}>t)$.

The inclusion-exclusion approach **works for any dependency structure** in principle, and it is exact. Its
drawback is **computational explosion** : the number of terms grows exponentially with $n$. For large $n$ or
for arbitrary dependency, this is infeasible without further structure.

**Permanent Representations (Independent Non-Identical Cases)**

When the variables are _independent_ but not identically distributed (i.n.i.d.), the general inclusion-exclusion
formula simplifies because joint CDFs factor into products of marginal CDFs. In fact, there is a remarkable
formula involving the **permanent** of a matrix. The **permanent** of an $n\times n$ matrix $A=[a_{ij}]$ is
defined as $\operatorname{per}(A) = \sum_{\sigma\in S_n}\;\prod_{i=1}^n a_{i,\sigma(i)}$, i.e. sum of
products like the determinant but without alternating signs. (A determinant sums $\pm
a_{1,\sigma(1)}a_{2,\sigma(2)}\cdots a_{n,\sigma(n)}$ with sign flips; the permanent takes all terms
positive.) In probability, permanent expressions often arise from inclusion-exclusion sums. In fact, **Vaughan
and Venables (1972)** showed that order statistic densities can be expressed via permanents. Later, the
**Bapat–Beg theorem (1989)** gave a compact permanent formula for the joint distribution of all order
statistics of independent, non-identical variables. In simple terms, if $F_i(x)$ is the CDF of $X_i$, the
probability that the sorted sample falls below certain thresholds can be written as a permanent of a matrix
built from the $F_i(x)$ values and their differences.

For example, for independent (but possibly different) $X_1,\dots,X_n$, the CDF of the $r$th order statistic
can be written in a permanent form instead of summing over $\binom{n}{m}$ subsets. In the special case
of identical distribution, this permanent formula reduces to the earlier binomial expression. The permanent
form is more compact conceptually, but computing a permanent exactly is itself a hard problem (in general,
computing permanents is #P-hard, which is even harder than NP-hard in complexity theory). For
moderate $n$, one can compute permanents using algorithms like Ryser’s formula (which is $O(n2^n)$
complexity). But in practice even $n=20$ or $30$ might be pushing it. The Bapat–Beg theorem’s formula
“solves” the distribution symbolically but at the cost of computing permanents of large matrices, so it is not
computationally efficient for large $n$. Researchers have found some improvements in special cases –
for instance, if there are only two distinct distributions among the $X_i$, one can exploit structure to
compute the order statistic distribution faster (polynomial time for fixed $r$). In general, though, **exact
computation remains intractable for large samples** due to the exponential growth in complexity.

To illustrate, suppose in our running example the variables were independent but had different CDFs $F_1,
F_2, F_3$. Then the probability $P(X_{(2)} \le x)$ could be obtained by a permanent of a $3\times3$ matrix
constructed from values $F_i(x)$ and $1-F_i(x)$. Without going into the full general formula, it conceptually
would be:

```
11
```
```
12 13
```
```
13
```
```
14 15
```
```
15
```
```
16
```
```
16
```
```
16
```

where the matrix has $i_1 = r-1 = 1$ columns of $F_i(x)$ (repeated) and $n-i_1 = 2$ columns of the
remaining $(1-F_i(x))$ for each $i$, as per the Bapat–Beg theorem. The permanent expands to sum
terms corresponding to picking either $F_i(x)$ or $(1-F_i(x))$ from each row in a way that exactly 2 of the
$F_i(x)$ terms are chosen in total. It turns out this equals the inclusion-exclusion sum we wrote earlier, but
in one combined expression. For larger $n$, the permanent handles the combinatorial bookkeeping of
inclusion-exclusion implicitly.

**Interpretation of the Permanent:** Unlike a determinant, a permanent does not have cancellation – every
combination contributes positively. This mirrors the inclusion-exclusion formula where alternating signs
cause many cancellations for continuous distributions. The permanent representation thus can be
numerically unstable or cumbersome for large matrices, but it provides a nice theoretical form. It also has
connections to combinatorial probability: e.g. the permanent of a certain 0-1 matrix might count the
number of ways events can occur. In our context, it counts contributions of various assignment of order
ranks to particular variables.

**Special Cases:** In some cases of dependency, one can transform the problem to an equivalent independent
case. For example, if $X_i$ are _exchangeable_ (all have the same distribution and a symmetric dependence
structure), there may be closed-form results for extreme order statistics. One classic result: if
$X_1,\dots,X_n$ are perfectly _dependent_ (i.e. $X_1=\cdots=X_n$ almost surely), then $X_{(1)} = X_{(2)} = \cdots
= X_{(n)} = X_1$. So in the extreme of full dependence, the order statistics distribution is just that of a single
$X_i$. More realistically, if variables have a joint distribution like a multivariate normal, there are known
formulas for the distribution of the maximum when $n$ is small (e.g. for bivariate normal, $P(X_{(2)} \le x) =
P(X_1 \le x, X_2 \le x)$ can be expressed via the bivariate normal CDF formula involving the correlation). For
larger $n$, exact formulas exist for the max of a multivariate normal in terms of multivariate CDFs (similar
to inclusion-exclusion). No simple closed form exists in general, but for specific correlation structures (like
an equicorrelated normal), bounds or series expansions can sometimes be derived.

Another special scenario: if the $X_i$ have a known _copula_ (a function that captures the dependence
structure separate from marginals), one can sometimes derive the distribution of $X_{(r)}$ via properties of
that copula. For instance, if the dependence is given by a _max-copula_ or _min-copula_ , it might simplify the
problem (those copulas essentially fix one of the order stats). In general, though, there isn’t a one-size-fits-
all closed form for dependent order stats, so we often turn to approximate methods once $n$ or
dependency complexity grows.

**Computational Complexity:** As noted, exact methods suffer from combinatorial explosion. The inclusion-
exclusion formula involves summing on the order of $2^n$ terms in the worst case (though fewer if we stop
at $m=r$ in the sum, it is still $\sum_{m=r}^n \binom{n}{m}$ which is $O(2^n)$). The permanent calculation
similarly has complexity super-exponential in $n$ in general (there is no known polynomial-time algorithm
for permanents of arbitrary matrices). Therefore, for large $n$ (even, say, $n>20$ or $30$), exact
computation is impractical except in special cases or using clever algorithms that exploit structure. For
example, if only the distribution of the maximum is needed ($r=n$), one can sometimes do better: $P(X_{(n)}
\le x) = P(X_1 \le x,\dots,X_n \le x)$ which for independent case is just $\prod_{i=1}^n F_i(x)$, and for
dependent case it is just the full joint CDF at $(x,\dots,x)$ (which might be easier to compute than summing

```
P ( X ( 2 )≤ x )= per ,
2! 1!
```
```
1 F^1 ( x )
F 2 ( x )
F 3 ( x )
```
```
F 1 ( x )
F 2 ( x )
F 3 ( x )
```
```
1 − F 1 ( x )
1 − F 2 ( x )
1 − F 3 ( x )
```
```
15
```
```
16
16
```

subsets). Similarly $P(X_{(1)} > x) = P(\min > x) = P(X_1 > x,\dots,X_n > x)$ equals the joint _survival_ probability
at $(x,\dots,x)$. Those are single-term formulas but require evaluating the $n$-variate CDF or survival
function. For other order stats or partial order stats (like the median), we’re stuck with sums or integrals.

In summary, exact methods are feasible for: - **Small $n$:** We can enumerate or sum over subsets, or
compute a manageable permanent. - **Special distributions:** where integrals factor nicely or known
formulas exist (e.g. independent cases or certain symmetric dependencies). Beyond that, we must
approximate.

**Approximate Methods for Order Statistics**

When exact calculation is infeasible, we turn to approximations. Approximate methods either _numerically
simulate_ the problem or _use analytical approximations_ (e.g. asymptotic theory or heuristic assumptions) to
get the distribution or expectation of $X_{(r)}$. We will cover: **(a)** Monte Carlo simulation techniques, **(b)**
asymptotic approximations (for large sample sizes or extreme values), and **(c)** other heuristics and empirical
approaches (including error-bounding methods). For each, we note the trade-off between accuracy and
computational effort, and any known error bounds.

**Monte Carlo Simulation**

**Monte Carlo simulation** is a broadly applicable approach: if we can generate random samples from the
joint distribution of $(X_1,\dots,X_n)$, we can empirically approximate the distribution of any order statistic.
The algorithm is straightforward:

```
Generate $N$ simulated samples of $(X_1,\dots,X_n)$ from the known joint distribution. Each
“sample” means we draw one value for each $X_i$ according to their dependence (for example, using
a multivariate random number generator or copula simulation).
Compute the order statistic for each sample. That is, sort each sample’s values to find $X_{(1)},
\dots,X_{(n)}$, then record the value of the $r$th order stat. For instance, in our example, generate 3
correlated normals and take their median $X_{(2)}$. Repeat this $N$ times.
Estimate the distribution: Use the $N$ realizations of $X_{(r)}$ to approximate its CDF or PDF. For
instance, to estimate $F_{X_{(r)}}(x) = P(X_{(r)}\le x)$, we can take the proportion of simulations in
which the observed $X_{(r)} \le x$. By varying $x$ and recording these proportions, we trace out an
empirical CDF. We could also form a histogram or kernel density estimate for the PDF from the
samples. If only the expected value $E[X_{(r)}]$ is needed, we can directly approximate it by the
sample mean of the $N$ simulated $X_{(r)}$ values.
```
**Example application:** For the 3-variable normal example, we could simulate, say, $N=100,000$ triples $
(X_1,X_2,X_3)$ with the given correlation $\rho$. For each triple, compute the median. After $N$ trials, we
might estimate $E[X_{(2)}]$ by the average of these $100,000$ medians, and estimate $P(X_{(2)} \le x)$ by
the fraction of medians $\le x$ for various $x$. This gives a numerical approximation to the true distribution
of the median under dependence.

**Accuracy and error:** Monte Carlo is a **stochastic approximation** – it doesn’t give a closed form, but rather
a numerical result with some randomness. The error can be made arbitrarily small by increasing $N$. In
fact, by the law of large numbers and central limit theorem, the simulation-based estimate of a probability
(or expectation) converges to the true value, and the _standard error_ (uncertainty) of the estimate is about

```
1.
```
```
2.
```
```
3.
```

$O(1/\sqrt{N})$. In other words, to gain an extra decimal place of accuracy (roughly 10× smaller error), one
must simulate about 100× more samples. This $\sim 1/\sqrt{N}$ convergence is a fundamental property of
Monte Carlo estimators. For example, if $N=10,000$ gives a standard error of say $0.005$ (for a
probability estimate), then $N=100,000$ would reduce it to about $0.0016$. The error rate is _independent of
dimension or complexity of the distribution_ – that’s a big advantage of Monte Carlo: it works in high
dimensions (large $n$) just as easily, as long as you can generate the samples. The disadvantage is that it
can be slow to reach very high precision, since error decreases slowly with $N$. However, often a moderate
$N$ (tens of thousands or low millions of samples) gives 2–3 decimal place accuracy, which is enough for
practical purposes. One can also compute confidence intervals for estimates to quantify the uncertainty. For
instance, an estimate of $E[X_{(r)}]$ will come with a Monte Carlo standard error $\approx \sigma/\sqrt{N}$
where $\sigma$ is the true standard deviation of $X_{(r)}$ (unknown, but can be estimated from the sample
of simulations).

**Computational cost:** Simulating $N$ samples of size $n$ has cost $O(N \times C)$, where $C$ is the cost to
generate one sample of $(X_1,\dots,X_n)$ and compute the order stat. If generating one sample involves
something like sampling from a multivariate distribution, $C$ might be $O(n^2)$ or similar (for example,
generating a correlated normal via Cholesky decomposition is $O(n^2)$, and sorting $n$ values is $O(n\log
n)$ which is negligible for small $n$ but could be the main cost if $n$ is large and generating is easy). In our
example, $n=3$ so sorting is trivial; generating correlated normals might involve a $3\times3$ Cholesky
factorization once and then 3 random normal draws per sample – very fast. So $N=100,000$ is no problem.
If $n$ were, say, 1000, generating each sample might be heavier, but still Monte Carlo scales linearly in $N$.
There is no combinatorial explosion here, which is a huge advantage over exact methods. The trade-off is
that we get approximate answers with statistical noise.

**Variance reduction:** There are advanced simulation techniques to improve efficiency. For example, _Latin
Hypercube Sampling_ or _Quasi-Monte Carlo_ methods use more structured sampling to reduce variance in the
estimates. For certain problems, _importance sampling_ can focus on the tail behavior (useful if we care about
extreme order statistics like the maximum’s far-right tail). These methods can sometimes reduce the
effective error constant, but they generally still have $1/\sqrt{N}$ convergence in theory.

**When simulation is useful:** Monte Carlo is especially attractive if we only need an expectation or a few
distribution quantiles and we have a reliable way to sample from the joint distribution. It’s often used when
the analytical integration required by exact formulas is too complex. For example, if $n=100$ and the $X_i$
have some complicated dependence, deriving a formula for $X_{(50)}$ (the median) might be hopeless
analytically. But simulating many 100-dimensional vectors and taking medians is straightforward with
modern computing. We should note that simulation gives no _closed-form insight_ – we get numbers, not
formulas. If one needs a symbolic expression or an exact value, Monte Carlo won’t provide that. But for
many practical purposes (estimating a probability or expected order statistic), it’s more than sufficient.

Finally, we mention that **bootstrapping** (resampling from observed data) can be seen as a related empirical
method. If one doesn’t even know the joint distribution fully, but has data, one might bootstrap to estimate
order stat distributions. However, in our context we assume the joint distribution is known; the issue is just
the difficulty of theoretical calculation. So standard Monte Carlo (simulate from the known model) is
appropriate.

```
17
```
```
17
```

**Asymptotic and Large-Sample Approximations**

Another powerful approach is to use theoretical approximations that become exact in certain limits,
typically as the sample size $n$ grows large or as we look at extreme order statistics. These approximations
can yield simple formulas to approximate the distribution or moments of $X_{(r)}$ for sufficiently large $n$.
They often come with error bounds or at least qualitative estimates of error for finite $n$. We cover two
main types: **central order statistic approximations** (for order statistics not at the extremes, often using
the Central Limit Theorem) and **extreme value theory** (for maxima or minima when $n$ is large).

**Approximation via Central Limit Theorem (CLT):** For order statistics that correspond to _interior quantiles_
(not the very extremes), it is known that as $n\to\infty$, the distribution of $X_{(r)}$ (properly normalized)
approaches a normal distribution. In fact, if $r = \lfloor p n \rfloor$ for some fraction $0<p<1$ (e.g. the
median corresponds to $p=0.5$), then under mild conditions on the distribution of $X_i$,

which yields an approximate normal distribution. More precisely, for i.i.d. cases one can show $\sqrt{n}
\big(X_{(r)} - F^{-1}(p)\big)$ converges in distribution to a normal with mean $0$ and variance $\frac{p(1-p)}
{[f(F^{-1}(p))]^2}$ (this comes from treating the order statistic as a sample quantile and using the Delta
method on the CLT for sample proportions). For example, the median of i.i.d. samples is asymptotically
normal with variance approximately $\frac{1}{4n[f(F^{-1}(0.5))]^2}$. This gives a way to approximate the
distribution of $X_{(r)}$ for large $n$: treat it as normal centered at $F^{-1}(r/(n+1))$ (approximately) with
the above variance. Even for moderate $n$, this can be surprisingly accurate if $r$ is not too close to 1 or
$n$.

In the presence of **dependence** , the situation is more complicated, but similar principles apply if the
dependence is “weak” (e.g. variables are correlated but not perfectly). For example, if $(X_i)$ are a stationary
weakly-dependent sequence, the order statistics might still satisfy a form of asymptotic normality, but the
variance formula will involve the joint dependence structure. There is research on asymptotic distributions
of order stats from dependent sequences (mixing conditions, etc.), but a simple general statement is: if the
sample behaves like an i.i.d. sample of size $n_{\text{eff}}$ (some effective independent sample size due to
correlation), one might plug $n_{\text{eff}}$ into the i.i.d. formula. For positively correlated data,
$n_{\text{eff}}$ is smaller than $n$ (effectively less information), so the order statistic has more variability
than the i.i.d. case. Conversely, negative correlation can make order stats more stable. In absence of a
specific formula, one might estimate the variance of $X_{(r)}$ empirically or via the delta method on the
joint distribution if known. For instance, for our 3-variable example (small $n$ though), one could derive
$Var(X_{(2)})$ in terms of pairwise correlations. But for large $n$, it might be easier to rely on simulation or
approximations.

**Extreme Value Theory (EVT):** The largest ($X_{(n)}$) and smallest ($X_{(1)}$) order stats often require
special treatment. As $n$ grows, $X_{(n)}$ typically grows with $n$ (for unbounded distributions) and its
distribution might converge, after rescaling, to one of the classical extreme value distributions (Gumbel,
Fréchet, or Weibull, depending on the tail of the underlying distribution). For example, if $X_i$ are i.i.d.
Exponential or Normal, $X_{(n)}$ (max) grows roughly like $\log n$ or some function of $n$; one can find
normalizing sequences $a_n$, $b_n$ such that $P{(X_{(n)}-b_n)/a_n \le x} \to G(x)$ as $n\to\infty$ for a
certain Gumbel distribution $G(x) = \exp(-e^{-x})$. If we have many samples, we can approximate the

```
X ( r )≈ F −^1 ( p ) with fluctuations on the order of  σn ∼ ,
f ( F −^1 ( p ))
```
```
1
p ( 1 − p ) n
```
```
18
```
```
18
```

distribution of the maximum by this limiting law for large $n$. For instance, the maximum of $n$ i.i.d.
standard normal variables is approximately $\mu_n + \sigma_n Z$ where $\mu_n \approx \sqrt{2\ln n}$ (the
approximate mean of the max) and $\sigma_n \approx 1/\sqrt{2\ln n}$, and $Z$ follows a Gumbel
distribution. These approximations get better as $n$ increases. They also often give a sense of _tail
behavior_ – e.g. one can estimate $P(X_{(n)} > x)$ for large $x$ using extreme value tail approximations.

For **dependent** variables, extreme value theory is trickier: if the variables are strongly correlated, the
maximum doesn’t grow as fast with $n$ (in the extreme case of perfect dependence, $X_{(n)}$ equals the
common value, so it doesn’t grow with $n$ at all). Extreme value theory has been extended to _stationary
dependent sequences_ (lead to concepts like extremal index which effectively reduces the intensity of
extremes due to clustering). But for an arbitrary dependence structure, one may not have a clean
asymptotic law. Nonetheless, one can often bound the extremes between the independent-case extreme
(upper bound on spread) and fully dependent extreme (lower bound on spread). For example, for any set of
random variables, regardless of dependence, we have:

the lower bound achieved if one variable is always the largest, the upper if they tend to take turns being the
largest with no correlation. These bounds are usually loose. There are also inequalities like **Slepian’s lemma**
for Gaussian variables, which can compare the distribution of maxima under different correlation
assumptions. Such inequalities can give heuristic error bounds: e.g. if you ignore a weak correlation, the
error in $P(X_{(n)} \le x)$ might be bounded by some function of correlation (though a general rule is
complicated).

**Case study – Clark’s approximation for Normal maxima:** A notable heuristic is **Clark’s approximation
(1961)** for the maximum of correlated normal variables. Clark derived formulae for the first few moments of
$X_{(n)}$ when $(X_i)$ are jointly normal with a given covariance, and used those to approximate the
distribution. Essentially, he treated the maximum as if it were a _half-normal_ distribution adjusted to
match the mean and variance he computed. This provides a quick way to estimate $E[X_{(n)}]$ and
$Var(X_{(n)})$ for correlated normals without Monte Carlo. The error is usually small when correlations are
moderate and $n$ is not extremely large. For example, if $n=10$ and pairwise correlations are about
0.5, Clark’s approximation might estimate $E[\max]$ within a few percent of the true value. As $\rho \to 1$
(strong dependence), the approximation correctly trends to the smaller spread (since if $\rho=1$ all values
equal, $\max = X_{(1)}$). As $\rho \to 0$ (independence), it approaches the i.i.d. extreme value result. This is
a good example of using known results (like moment formulas or asymptotic forms) as a heuristic even
when an exact distribution isn’t available.

**Using asymptotic approximations in practice:** One typically uses CLT approximations for central order
stats if $n$ is large (say $n \ge 30$ or 50) and one needs a quick analytic answer. For example, if we have
$n=1000$ and want the 10th percentile ($r=100$) of the sample distribution, we might say $X_{(100)}
\approx F^{-1}(0.1)$ with a standard deviation $\approx \sqrt{0.1 _0.9}/(f(F^{-1}(0.1))\sqrt{1000})$ and hence
$X_{(100)}$ is about normal with that mean and variance. If we wanted an approximate 95% confidence interval
for that order statistic, we could compute it from this normal approximation. If precision is needed, one can use
refined versions like the Cornish-Fisher expansion_ * to adjust for skewness in the order statistic distribution.
There are known expansions for order statistics (Reiss (1989) compiled many such approximations ).

```
19
```
```
E [ X ]≤
i
```
```
max i E [ X ( n )]≤ E [ X ],
i = 1
```
∑

```
n
i
```
```
20
```
```
21
```
```
19
```
```
22
```

For extremes, if $n$ is large and variables not too dependent, using an extreme value distribution fit might
yield a decent approximation for tail probabilities. For instance, one might fit a Gumbel distribution to the
max by matching $P(X_{(n)} \le x) \approx \exp(-\lambda e^{-x/\alpha})$ with $\lambda,\alpha$ chosen so
that the mean and variance match those of the actual $X_{(n)}$ (maybe obtained from Clark’s formulas or
simulation for a few moments). This hybrid approach combines theoretical tail forms with moment
matching.

**Error guarantees:** Asymptotic approximations come with heuristic error rates. The CLT gives an error on
the order of $O(1/\sqrt{n})$ typically for distribution approximation (Berry–Esseen theorem gives a bound
on the difference between the true distribution and the normal approximation in terms of third moments,
usually $O(1/\sqrt{n})$ for i.i.d. cases). So for $n=100$, one might expect maybe a few percent error in tail
probabilities using the normal approximation for a central order stat. For extreme value approximations,
the convergence can be slower and highly dependent on the tail of the distribution – sometimes it’s only
logarithmic. One must often resort to empirical evidence or theoretical bounds specific to the distribution
class. For example, for i.i.d. normal maxima, the Gumbel approximation error decreases slowly; one can
improve it by including second-order term corrections. There are results in extreme value theory giving
rates of convergence if the distribution’s tail behavior is known (Von Mises conditions etc., which can give an
$O(1/\ln n)$ type error for some distributions).

In summary, asymptotic methods give **formulas that are quick to evaluate** and often quite accurate for
large samples. They are less useful for small $n$ (where exact or simulation methods are better) or in cases
of very strong dependence (where the “effective $n$” might be much smaller, so one should adjust
accordingly). It’s always good to validate an approximation either by a smaller simulation or by known
special cases.

**Heuristic and Other Approximation Methods**

Beyond Monte Carlo and formal asymptotic theory, there are various heuristic approaches. Many involve
simplifying the dependence structure or using bounds/inequalities:

```
Independence or Weak-Dependence Approximation: If the dependence is complicated, one crude
approach is to ignore it initially — compute the order statistic distribution as if the variables were
independent (perhaps using the independent formulas or even assuming identical distribution if not
too different). This gives a baseline. Then one can adjust for dependence qualitatively: for positive
correlation, the actual distribution of extremes will be narrower (less variable) than the independent
case, and for negative correlation it will be broader. For example, if our 3-variable example had $
\rho=0.5$, we might first pretend $\rho=0$ and compute the median’s distribution using the i.i.d.
formula (if $X_i$ were identically distributed for simplicity). Then knowing $\rho=0.5$ will make the
median less variable (the three values tend to be closer together), we could adjust the variance
downward by some factor. This is heuristic, but sometimes there are known formulas for these
adjustments. In Gaussian cases, one can use Boole’s inequality or Bonferroni inequalities to bound
$P(X_{(n)} \le x)$ between assuming extreme correlation scenarios. These give error bounds on the
independence approximation. For instance, one bound is $P(X_{(n)} \le x)$ under any dependence is
at least $\max{0, \,1 - \sum_{i=1}^n [1-F_i(x)]}$ by the union bound, and at most $\min{F_1(x)+
\cdots+F_n(x),\,1}$ by a related inclusion-exclusion bound. These can be far apart, but if the
probabilities overlap, one gets a range. Such bounds are more useful for small tail probabilities.
```
-


```
Analytical bounds on expectations: There are results for bounding $E[X_{(r)}]$ without full
distribution knowledge. For example, using order statistic inequalities: $E[X_{(r)}]$ is at least as large
as the $r$th smallest of the expectations $E[X_i]$ and at most the $r$th largest of the expectations
(by Chebyshev’s sum inequality for positively associated variables). If the $X_i$ are identical in
distribution, this just says $E[X_{(r)}]$ is between certain quantiles, not very informative. But if they
differ, one can sort the means. Also, distribution-free bounds exist: for any random variables (not
necessarily independent), there are known Tukey–Hoeffding bounds and others for order statistics
under given marginal distributions (they leverage that the most spread-out scenario and the most
concentrated scenario yield extremal expectations). For instance, there are “Fréchet–Hoeffding”
bounds for the CDF of the minimum and maximum given only marginals: $P(X_{(n)} \le x)$ is at least
$\max_i F_i(x)$ and at most $\min{1,\sum_i F_i(x)}$ (the latter comes from the comonotonic case),
which in the identical case become $[F(x)]^n \le P(\max \le x) \le F(x)$, recovering that positive
dependence (comonotonic) makes extremes more likely small. Such bounds can hint at the error
when assuming independence: for positively dependent data, the true $P(\max \le x)$ lies above the
independent case $[F(x)]^n$ (since they move together, it’s more likely they all fall below $x$),
whereas for negatively dependent data, $P(\max \le x)$ lies below $[F(x)]^n$. This gives a directional
correction.
```
```
Empirical fitting: If one has some data or can do a small simulation, another approach is to fit a
parametric distribution to the order statistic. For example, one might guess that $X_{(r)}$ follows
approximately a Beta distribution (common for order stats in i.i.d. cases) even under dependence,
and try to fit the parameters by matching the mean and variance (which might be computable from
known covariances). Or fit a normal distribution to a central order stat by matching mean and
variance. This is not rigorous but can be effective if one chooses a reasonable family.
```
```
Iterative numerical methods: In some cases, one can approximate the distribution by solving
equations. For instance, one could solve for $P(X_{(r)} \le x)$ by numerical integration or root-finding
without evaluating all subsets. There are dynamic programming algorithms for computing order-
statistic distributions for independent case (by convolving distributions sequentially). For dependent
cases, one could imagine a recursive approach if the dependency structure has Markov properties
(e.g. if $X_i$ form a Markov chain, maybe one could derive recursion for the distribution of the
maximum up to position $k$). These are specialized and beyond our scope, but worth noting:
algorithms can sometimes exploit structure to approximate distributions more efficiently than brute
force.
```
**Error Trade-offs:** Heuristics often lack strict error bounds, but one can often bracket the answer by extreme
assumptions. For example, one can compute $E[X_{(r)}]$ assuming all variables are perfectly positively
correlated (which means $X_{(1)}=\cdots=X_{(n)}$, so $E[X_{(r)}]=E[X_{(1)}]$ in that case) and assuming they
are independent (use the formula or simulation). The true answer will lie between those. The difference
between these extremes can be considered an uncertainty range. If that range is small, the heuristic
independent approximation is not too bad. If it’s large, one may need a better method.

In the context of our running example (3 correlated normals), one heuristic to get $E[X_{(3)}]$ (the max) is:
use the formula for two independent normals (there’s a closed form for $E[\max(X_1,X_2)]$ in terms of $
\rho$) and then extend to three by approximating $E[\max(X_1,X_2,X_3)] \approx E[\max(\max(X_1,X_2),
X_3)]$. Another approach: note $E[X_{(3)}] = E[\max(X_1,X_2,X_3)] \approx \mu + \sigma \cdot a$ for some
$a$ that depends on $\rho$ and $n$. If $\rho=0$, $a$ would be the independent case quantile (around 1.

-
-
-


for 3 normals); if $\rho=1$, $a=0$ (since max = original value). One might interpolate $a$ as a decreasing
function of $\rho$. While this is not formal, it demonstrates using intuition about dependence to adjust
known results.

**Comparing Methods and Conclusion**

To wrap up, let’s summarize the methods in terms of **feasibility** and **accuracy** :

```
Exact inclusion-exclusion (general exact method): Feasible for small $n$ or when joint CDFs can be
computed for required subsets. It gives an exact answer for any dependency. The algorithmic
complexity is exponential in $n$, which severely limits its use for large problems. For example,
with $n=10$, the formula for a middle order stat would involve hundreds of terms; at $n=20$,
thousands; at $n=100$, an astronomical number. If one only needs $X_{(1)}$ or $X_{(n)}$, it simplifies
to a single joint CDF evaluation, which is a big simplification (so extremes are easier than medians in
that sense). The inclusion-exclusion method essentially translates the problem into computing
multivariate probabilities of various events, so its difficulty is directly tied to how easy it is to
compute those. If the joint distribution is something like a multinormal with moderate dimension,
one can use algorithms for the multivariate normal CDF for maybe up to $n\sim 10$ dimensions
reliably – beyond that, approximations or simulation would be preferred.
```
```
Permanent formula (exact for independent non-iid): Feasible for moderate $n$ (maybe up to 15 or
20) if implemented with a clever algorithm. It’s elegant and avoids writing summations explicitly, but
computing permanents is the bottleneck. There has been progress for special cases (like the “block
permanents” method for two populations ), but in general it’s not a polynomial-time solution. For
independent cases, though, one can often derive simpler exact formulas by other means (like known
results in the literature), so the permanent is more of theoretical interest.
```
```
Monte Carlo simulation (approximate): Feasible for virtually any $n$ as long as sampling is possible.
It scales linearly with the number of simulations $N$ and linearly with $n$ (per simulation cost). It
provides approximate answers with statistical error $\sim O(1/\sqrt{N})$. One can make $N$
large to reduce error, but there are diminishing returns (to get 10× more precision requires 100×
more samples). Monte Carlo is often the go-to when $n$ is large or the dependence is very complex
(no analytic handle). Its accuracy is tunable: you can run until the estimate stabilizes to your desired
precision. For expectation calculations, Monte Carlo often converges faster than for full distribution,
because an expectation is a single number that can be averaged without needing to resolve the
shape of a distribution. For example, $E[X_{(r)}]$ can be estimated with less simulation than
estimating the whole CDF to high resolution.
```
```
Asymptotic approximations (approximate analytic): Feasible for large $n$ when a formula is needed
quickly. They require certain conditions (e.g. a smooth underlying distribution for CLT to apply, or $n$
large enough that extreme value approximations hold). The time complexity here is negligible – it’s
just plugging into a formula. The error is the main concern: usually $O(1/\sqrt{n})$ for central order
stats , and often unknown for finite $n$ in extremes (but improves as $n$ grows). These
approximations do not depend on simulating, so they are instantaneous to evaluate; the challenge is
deriving the formula in the first place. Fortunately, for many common distributions, tables and
results are available (e.g. approximate quantiles for normal order statistics are tabulated, etc.). For
dependent data, one might have to adjust these approximations. If dependencies are weak (say
```
-

```
16
```
-

```
16
```
-

```
17
```
-

```
18
```

```
correlations decay or $X_i$ are from many populations but independent across, etc.), asymptotic
results often still hold, maybe with modified variance. If dependencies are strong, asymptotic
approaches might need more advanced theory (like using the concept of effective samples or mixing
conditions).
```
```
Heuristic and bounding methods: Feasible when an exact result is too hard but one can get bracketing
cases. They have the advantage of often requiring minimal computation (just evaluate a known
bound or treat as independent etc.), but their accuracy varies case by case. They are useful for sanity
checks (e.g. if someone computes an approximate probability that seems to violate a known bound,
then something’s off). Error guarantees are usually loose: bounds give worst-case limits rather than
tight approximations. Still, they can sometimes guarantee that the approximation is within, say, X%
of the true value if conditions are met (for instance, certain coupling arguments can bound the error
of treating weakly dependent observations as independent by a term involving the covariance).
```
In practice, one might combine methods. For example, use asymptotic theory to get an initial guess, then
refine with a small Monte Carlo simulation around that guess, and ensure results are consistent with known
bounds. The choice of method depends on what information is available and the size of the problem:

```
If $n$ is small (like our $n=3$ example or up to $n=5$ or $6$), exact integration/inclusion-
exclusion is often doable and gives a precise answer. We manually computed the distribution of the
median for $n=3$ earlier with inclusion-exclusion. That approach could be extended to $n=4,5$ by
similar case distinctions, albeit with growing complexity.
If $n$ is moderate (say 10–50) and the joint distribution is known but complicated, Monte Carlo is a
safe bet to estimate things.
If $n$ is very large (hundreds or more), asymptotic approximations become appealing to avoid
simulating huge samples, especially for central order statistics. For extremes with large $n$,
extreme value theory provides guidance on the tail behavior (but one might still use Monte Carlo
for final calibration if possible).
If dependency is extreme (like all variables are identical or nearly so), one might reduce the problem
(e.g. if they are all equal, the order stats are trivial; if they have a common factor plus independent
noise, maybe condition on that factor, etc.). Recognizing such structure can convert a dependent
case into something more tractable.
```
To conclude, the field of order statistics beyond the independent case is rich and complex. We have exact
formulas like the inclusion-exclusion sum or permanent expressions that are theoretically satisfying
but computationally heavy. On the other hand, we have practical tools like simulation and asymptotic
formulas that can handle large and dependent data with controlled errors (e.g. simulation error decreasing
as $1/\sqrt{N}$ , CLT error $\sim 1/\sqrt{n}$ for large $n$ ). In any serious application, it’s wise to use
multiple approaches to validate results – for instance, using a small simulation to verify an asymptotic
approximation’s accuracy, or checking an exact small-$n$ formula against a simulation for consistency. With
the combination of these methods, one can recover either the full distribution or at least the expectation of
$X_{(r)}$ under very general conditions, without assuming independence.

**References (Numerical Style)**

```
Wikipedia – Order Statistic (2025) : Definitions and basic formulas for order statistics in the i.i.d.
case.
```
-
-
-
-
-

```
9 13
```
```
17 18
```
```
1.
4 5
```

```
Güngör, M., Bulut, Y., & Çalık, S. (2009) : “Distributions of Order Statistics.” Applied Mathematical
Sciences, 3(16), 795-802. – Provides general formulas for order statistic distributions for identically/
non-identically distributed, dependent/independent, discrete/continuous cases. Introduces
the use of permanents in order statistic densities and gives inclusion-exclusion results.
Bapat, R.B. & Beg, M.I. (1989) : “Order Statistics for Nonidentically Distributed Variables and
Permanents.” Sankhyā Series A, 51(1), 79–93. – Introduces what is now known as the Bapat–Beg
theorem, expressing joint distributions of order statistics via matrix permanents. Highlights
complexity issues with permanent calculations.
Vaughan, R.J. & Venables, W.N. (1972) : “Permanent expressions for order statistics densities.” J. Roy.
Statist. Soc. Ser. B 34, 308-310. – An earlier result showing that order statistic densities can be written
in closed form involving permanents.
David, H.A. (1981) : “Order Statistics.” 2nd Ed. – A classical reference on order statistics theory for
independent cases. (Not much on dependent cases, as noted by later authors .)
Reiss, R.-D. (1989) : “Approximate Distributions of Order Statistics – with Applications to Nonparametric
Statistics.” Springer. – A comprehensive work on approximation methods for order statistics,
including asymptotic expansions and approximations for both central and extreme order statistics
.
Glueck, D.H. et al. (2008) : “Fast computation by block permanents of CDFs of order statistics from several
populations.” Comm. Statist. Theory Meth. 37(18), 2815–2824. – Discusses algorithmic improvements
using block matrix permanents for computing order statistic distributions in special cases (like two
populations), reducing complexity in those cases.
Holton, G. (online) : “Bias, Standard Error and Mean Squared Error” (value-at-risk.net) – Explanation of
standard error decreasing with square root of sample size , relevant to Monte Carlo precision.
Clark, C.E. (1961) : “The Greatest of a Finite Set of Random Variables.” Operations Research, 9(2),
145-162. – Provides approximations for the distribution of the maximum of a set of (dependent)
random variables, particularly joint normal variables, by matching moments (leading to a half-
normal or similar approximation).
Leadbetter, M.R., Lindgren, G., & Rootzén, H. (1983) : “Extremes and Related Properties of Random
Sequences and Processes.” Springer. – A text on extreme value theory, including results for dependent
sequences and conditions for convergence to extreme value distributions (useful for understanding
$X_{(n)}$ behavior as $n$ large).
```
```
2.
```
```
9 13
```
```
3.
```
```
15
16
4.
```
```
13
5.
8
6.
```
```
22
7.
```
```
16
8.
17
9.
```
```
21
```
10.


Order statistic - Wikipedia
https://en.wikipedia.org/wiki/Order_statistic

emunix.emich.edu
https://emunix.emich.edu/~aross15/q/papers/bounds_Emax.pdf

Microsoft Word - gungor
https://www.m-hikari.com/ams/ams-password-2009/ams-password13-16-2009/gungorAMS13-16-2009-2.pdf

[FREE] For n random variables that are independent and identically ...
https://brainly.com/question/

Bapat–Beg theorem - Wikipedia
https://en.wikipedia.org/wiki/Bapat%E2%80%93Beg_theorem

Bias, Standard Error and Mean Squared Error
https://www.value-at-risk.net/bias/

[PDF] Quantiles and Order Statistics - Cambridge Core - Journals & Books ...
https://resolve.cambridge.org/core/services/aop-cambridge-core/content/view/
E7814FE2333DECEA856F95249DFC0627/9780521496032c21_p304-315_CBO.pdf/quantiles_and_order_statistics.pdf

[PDF] The Greatest of a Finite Set of Random Variables - Charles E. Clark
https://people.eecs.berkeley.edu/~alanmi/research/timing/papers/clark1961.pdf

```
1 2 3 4 5 6 7
```
```
8 19 20
```
```
9 10 12 13 22
```
```
11
```
```
14 15 16
```
```
17
```
```
18
```
```
21
```

