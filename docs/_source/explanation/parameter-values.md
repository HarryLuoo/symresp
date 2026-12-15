# About where the parameter values come from

Symmetry fixes the form of a tight-binding model and leaves its parameters free
([About symmetric tight-binding models](#explanation-tight-binding-models)). The values of the
parameters must come from somewhere else. Here we name the four sources that symresp knows, give
the status of each one today, and explain why one of them, band energies, does not fix the
response.

## The four sources and their status

We compare the sources by how far symresp carries each one today. The status is one of three
words. *Supported*: a stored run uses the source. *Experimental*: the code exists, and no stored
run uses it on the input it is meant for. *Not implemented*: no code exists. In the last column
we name the run or the code behind the status; the stored runs are in `resources/symresp-runs/`
(ours).

Two terms of the table need a definition first. DFT, density-functional theory, is the
first-principles method whose band structure Roig et al. reproduce with their model (Roig et al.
2024, p. 2). The program Wannier90 turns a first-principles calculation into a tight-binding
model (Zhang et al. 2022, p. 1); we call such a model a *Wannier model*.

| source of the parameter values | status | evidence |
|---|---|---|
| a published model | supported | the RuO₂ tutorial, with the model of Roig et al.; the black phosphorus run |
| values typed into the input file | experimental | the input file accepts the key `values`; no stored run uses it |
| band data, through `fit_bands` and `fit_eigenpairs` | experimental | tested on one material with data from a Wannier model, never on DFT output |
| DFT output | not implemented | symresp has no reader for it |

One source is supported, a published model; the steps are in
[How to take parameter values from a published model](#how-to-values-from-a-published-model).
For a material without a published model on the chosen orbitals, symresp has the two
experimental sources and no other. Typed values are numbers that a person already has: symresp
takes them as they are and sets a parameter that the person leaves out to zero
([The input file](#reference-input-file)). We treat band data in the last three sections.

## A published model fixes every value

A published model is a tight-binding model on the same orbitals whose hopping amplitudes its
authors print. The family of the
symmetric model is $H=\sum_p x_pH_p$, where each $H_p$ is a known table of hopping amplitudes.
We set this sum equal to the published model, one hopping amplitude at a time. The sum is linear
in the $x_p$, so these equations are linear, and least squares gives their one solution without a
starting guess (`params.fit_hr`). The largest difference that remains is the *misfit*.

A misfit of zero means that the published model is a member of the family. Its hopping
amplitudes then equal those of the symmetric model at the fitted values, and every quantity that
we compute from the symmetric model is a quantity of the published model. The published model is
a member when three conditions hold (ours):

1. it satisfies the symmetry condition for every symmetry operation of the crystal that we gave
   to `model.build`;
2. it has no hopping amplitude beyond the neighbours that the family keeps;
3. the family holds every term that the symmetry allows, which is the second question of
   [About what each check shows](#explanation-checks).

In the stored runs the misfit is zero to rounding: $5.6\times10^{-17}$ eV for the model of Roig
et al., whose largest hopping amplitude is 0.35 eV
(`resources/symresp-runs/ruo2/RuO2_Jx/report.txt`), and at most $4\times10^{-16}$ eV for the
seven models of the black phosphorus run
(`resources/symresp-runs/black-phosphorus/black_phosphorus.txt`) (ours).

The word *supported* is a statement about symresp. We do not rate the values of a published
model, which carry the choices of its authors. For the model of Roig et al., we name the origin
of each number in step 6 of
[RuO₂: from the name of the material to a Hall conductivity](#tutorial-ruo2).

## Band energies alone do not fix the response

The band energies $E_n(\mathbf k)$ are the eigenvalues of $H(\mathbf k)$. The Berry curvature, and
with it the anomalous Hall conductivity and the Berry curvature dipole, depends on the
eigenvectors
([About Berry curvature and the anomalous Hall conductivity](#explanation-berry-curvature)). Two
Hamiltonians can have the same eigenvalues at every $\mathbf k$ and different eigenvectors. For a
nonmagnetic crystal we can write down such a pair inside one family.

::: statement Statement 1 (two members with the same bands and opposite Berry curvature)
Let the crystal be nonmagnetic, so that time reversal alone is one of its symmetry operations,
and let all orbitals of the model sit on one atom of the cell. If $H(\mathbf k)$ is a member of
the family, then

$$H'(\mathbf k)=H(-\mathbf k)$$

is a member too. At every $\mathbf k$ the two have the same band energies, and the Berry
curvatures of each band $n$ are opposite, $\Omega'_{n,ab}(\mathbf k)=-\Omega_{n,ab}(\mathbf k)$.
(ours)
:::

::: derivation
We start from the symmetry condition on the Bloch Hamiltonian
([About symmetric tight-binding models](#explanation-tight-binding-models)). A symmetry operation
$Q$ with rotation part $R$ acts on the orbitals by a matrix $P(Q)$, and a member of the family
satisfies

$$\begin{aligned}
P(Q)^{-1}H(\mathbf k)P(Q)&=H(R^{-1}\mathbf k) &&\text{for } Q \text{ without time reversal,}\\
P(Q)^{-1}H(\mathbf k)P(Q)&=H^*(-R^{-1}\mathbf k) &&\text{for } Q \text{ with time reversal}
\end{aligned}$$

(Zhang et al. 2022, p. 4, Eqs. (13) and (14)). $H^*$ is the complex conjugate of the matrix $H$.
In MagneticTB's convention $P(Q)$ does not depend on $\mathbf k$ (Zhang et al. 2022, p. 7). Time
reversal alone, $\mathcal T$, has $R=1$. Its matrix $P(\mathcal T)$ is the unit matrix for real
orbitals without spin and $i\sigma_y$ on the two spin states of each orbital with spin (Zhang et
al. 2022, pp. 3 and 4), so it is unitary. The three claims follow in turn (ours).

*Same band energies.* The second condition for $Q=\mathcal T$, complex conjugated, relates $H'$
to $H$ at the same $\mathbf k$:

$$\begin{aligned}
H'(\mathbf k)=H(-\mathbf k)&=\big[P(\mathcal T)^{-1}H(\mathbf k)P(\mathcal T)\big]^*\\
&=U\,H(\mathbf k)^*\,U^\dagger,\qquad U=\big[P(\mathcal T)^{-1}\big]^* .
\end{aligned}$$

Let $u_n$ be the eigenvector of $H(\mathbf k)$ for band $n$. The energy $E_n$ is real, so

$$H u_n=E_nu_n\ \Rightarrow\ H^*u_n^*=E_nu_n^*\ \Rightarrow\ H'\,(Uu_n^*)=E_n\,(Uu_n^*) .$$

$H'(\mathbf k)$ has the energies of $H(\mathbf k)$, with the eigenvectors $u'_n=Uu_n^*$.

*Opposite Berry curvature.* Where band $n$ touches no other band, its Berry curvature is a sum
over the other bands
([About Berry curvature and the anomalous Hall conductivity](#explanation-berry-curvature)):

$$\Omega_{n,ab}=-2\,\mathrm{Im}\sum_{m\neq n}\frac{v_{a,nm}\,v_{b,mn}}{(E_n-E_m)^2},\qquad
v_{a,nm}=u_n^\dagger\,(\partial_{k_a}H)\,u_m .$$

$U$ does not depend on $\mathbf k$, so $\partial_{k_a}H'=U(\partial_{k_a}H)^*U^\dagger$ and

$$\begin{aligned}
v'_{a,nm}&=(Uu_n^*)^\dagger\,U(\partial_{k_a}H)^*U^\dagger\,(Uu_m^*)\\
&=\big[u_n^\dagger(\partial_{k_a}H)u_m\big]^*=v_{a,nm}^* .
\end{aligned}$$

The energies are the same and every product $v_{a,nm}v_{b,mn}$ turns into its complex conjugate.
The imaginary part changes sign, and $\Omega'_{n,ab}=-\Omega_{n,ab}$.

*Membership.* We write the two conditions at $-\mathbf k$ and use $H(-\mathbf q)=H'(\mathbf q)$:

$$\begin{aligned}
P(Q)^{-1}H'(\mathbf k)P(Q)&=H(-R^{-1}\mathbf k)=H'(R^{-1}\mathbf k) &&\text{without time reversal,}\\
P(Q)^{-1}H'(\mathbf k)P(Q)&=H^*(R^{-1}\mathbf k)=H'^*(-R^{-1}\mathbf k) &&\text{with time reversal.}
\end{aligned}$$

$H'$ satisfies both conditions for every $Q$. With all orbitals on one atom, the phase of each
term of $H(\mathbf k)$ holds a lattice vector alone, so $H'$ has on each lattice vector the
hopping amplitudes that $H$ has on the opposite one. The two vectors have the same length, so
$H'$ keeps the same neighbours. $H'$ is therefore a
member, provided the family holds every Hamiltonian that satisfies the conditions with these
orbitals and neighbours ([About what each check shows](#explanation-checks)).
:::

Let $x$ be the parameter values of $H$ and $x'$ those of $H'$. A fit to band energies gives $x$
and $x'$ the same misfit and cannot choose between them. The two differ whenever the Berry
curvature is not zero, and they give opposite Berry curvature at every $\mathbf k$. The diagonal
elements $v_{a,nn}$ are real, so $H$ and $H'$ also have the same band velocities, and the Berry
curvature dipole, which is linear in $\Omega$ (`kubo.responses`), has opposite sign for the two
(ours). For a magnetic crystal, time reversal alone is not a symmetry operation and Statement 1
does not apply; we have not tested a fit to band energies on a magnetic crystal (ours).

For orbitals that are even under inversion, as $d$ orbitals are, $H'$ is the model of the
inverted crystal. The inversion about the atom moves each orbital from the cell at a lattice
vector to the cell at the opposite one and changes neither its sign nor its spin, and by the
last step of the derivation the hopping amplitudes that result are those of $H'$. The band
energies of a nonmagnetic crystal therefore cannot tell the crystal from its inverted image
(ours).

## A test on a MoSe₂ monolayer

We tested a fit to band energies on a case where we know the answer. Everything in this section
and the next is ours: the script is `resources/symresp-runs/mose2/mose2_fit.py`, and its output is
`mose2_fit.txt` in the same folder.

The reference is a Wannier model of the MoSe₂ monolayer with 28 states and spin-orbit coupling,
number JVASP-649 of the JARVIS-DFT database. The monolayer is nonmagnetic. The symmetric model
has six states: the orbitals $d_{z^2}$, $d_{xy}$ and $d_{x^2-y^2}$ of the Mo atom, each with both
spins. All of them sit on one atom, so Statement 1 applies. From the Wannier model we took what a
plot of the band structure holds: the energies of four bands, the two highest filled ones and the
two lowest empty ones, at 73 points on the path Γ–K–M–Γ. `fit_bands` fitted the symmetric model to
these energies by nonlinear least squares, from 40 random sets of starting values. We then
compared a quantity that the fit never saw: the Berry curvature $\Omega_z=\Omega_{xy}$ of the four
bands at K, the point $(\tfrac13,\tfrac13,0)$ in units of the reciprocal lattice vectors. The
Wannier model gives $-16.8$, $-25.6$, $+24.2$ and $+15.6$ Å$^2$, from the lowest band to the
highest.

We repeated the test for three sizes of the symmetric model. The argument `shells` of
`model.build` counts the on-site terms as 1, so `shells` = 2, 3 and 4 keep hopping up to the
first, second and third neighbours. The band misfit is the root mean square over the four bands
and the 73 points. A *good* fit has a misfit below twice that of the best fit. The second band is
the upper filled one, with $-25.6$ Å$^2$ in the Wannier model.

| `shells` | parameters | band misfit of the best fit (meV) | good fits, of 40 | good fits with the right sign for the second band | $\Omega_z$ at K of the best fit (Å$^2$) |
|---|---|---|---|---|---|
| 2 | 15 | 52.5 | 38 | 19 | $+20.0$, $-38.2$, $+27.6$, $-17.0$ |
| 3 | 24 | 24.6 | 35 | 14 | $+28.6$, $-19.5$, $-23.4$, $+30.7$ |
| 4 | 36 | 8.5 | 21 | 8 | $-21.8$, $+23.0$, $+22.3$, $-27.2$ |

The band energies fit, and the Berry curvature does not follow them. With `shells` = 4 the best
fit reproduces the four bands to 8.5 meV and gives two of the four curvatures the wrong sign.
Among the good fits of each row, half or fewer give the second band the right sign: 19 of 38, 14
of 35 and 8 of 21. For `shells` = 4 the curvature of the second band ranges from $-37.6$ to
$+53.9$ Å$^2$ over the 21 good fits. Of the 40 fits of each row, 1, 1 and 2 give all four
curvatures the right sign and a size within 50% of the Wannier model's.

The exchange of $H$ and $H'$ in Statement 1 changes the four signs together. The monolayer has
a mirror plane normal to $z$ through the Mo atoms, so its inverted image is the monolayer turned
by 180° about $z$, and $H'$ has at K the curvature that $H$ has at $-$K. The test compares the
curvature at the one point K of the monolayer as the structure file of the Wannier model orients
it. A fit with four wrong signs therefore has the four right signs for the monolayer turned by
180°: it is the $H'$ of a member with four right signs. Of the good fits of the three rows, 6, 3
and 6 have four wrong signs and 5, 8 and 5 have four right ones (`mose2_fit.json`, which the
script writes into the same folder). The other 27, 24 and 10 good fits have mixed signs, which
the exchange cannot produce: such a fit is neither a member with four right signs nor the $H'$
of one. The best fit of each row is one of them, with two right signs and two wrong ones. The
family therefore holds members with other eigenvectors, and in each row one of them reproduces
the four bands more closely than every fit with four right signs (ours).

## What the eigenvectors add

The eigenvector of $H(\mathbf k)$ for band $n$ holds one complex amplitude per orbital of the
model. Suppose we know these amplitudes $a_n(\mathbf k)$ together with the energies. The model
must then satisfy

$$\sum_p x_p\,H_p(\mathbf k)\,a_n(\mathbf k)=E_n(\mathbf k)\,a_n(\mathbf k)$$

for every band and every $\mathbf k$. These equations are linear in the $x_p$, so least squares
solves them without a starting guess (`fit_eigenpairs`). They separate the two members of
Statement 1: with the amplitudes $a_n=u_n$, $H$ satisfies them, and $H'$, whose eigenvectors are
$Uu_n^*$, in general does not. We fit in two steps. Step 1 solves the linear equations. Step 2 runs the fit to
the band energies from the solution of step 1.

For the test we took the amplitudes from the eigenvectors of the Wannier model, restricted to the
six orbitals of the symmetric model. These orbitals carry 67% of the four bands on average. We
compare the band misfit and $\Omega_z$ at K after each step; the Wannier model gives $-16.8$,
$-25.6$, $+24.2$ and $+15.6$ Å$^2$.

| `shells` | step 1: band misfit (meV) | step 1: $\Omega_z$ at K (Å$^2$) | step 2: band misfit (meV) | step 2: $\Omega_z$ at K (Å$^2$) |
|---|---|---|---|---|
| 2 | 438 | $-9.8$, $-17.7$, $+9.0$, $+16.9$ | 132.3 | $-5.7$, $-3.5$, $+19.8$, $+24.4$ |
| 3 | 360 | $-14.0$, $-26.0$, $+26.2$, $+14.0$ | 58.5 | $-18.0$, $-25.1$, $+23.9$, $+17.7$ |
| 4 | 294 | $-11.7$, $-17.2$, $+3.4$, $+13.8$ | 12.2 | $-20.1$, $-23.2$, $+19.8$, $+23.1$ |

All four signs are right in every row and after either step. Step 1 alone misses the bands by
294 meV or more: the linear equations cannot hold exactly when, on average, a third of each
eigenvector sits on orbitals that the model lacks. After step 2 the model with `shells` = 3 gives
every curvature within 14% of the Wannier model's at a band misfit of 58.5 meV, and the model
with `shells` = 4 within 50% at 12.2 meV. With `shells` = 2 the two filled bands come out at
$-5.7$ and $-3.5$ Å$^2$ where the Wannier model has $-16.8$ and $-25.6$.

Both fitting functions stay experimental for three reasons. We tested one material. Its data
came from a Wannier model and not from the output of a DFT program. And symresp has no reader
for the output of a DFT program, neither for the band energies nor for the amplitudes.
From the test we conclude that eigenvector data can select the member with the right signs. We
cannot conclude from it how close the response of a fitted model with few orbitals comes to that
of the material.

## Sources

- Z. Zhang, Z.-M. Yu, G.-B. Liu and Y. Yao, *MagneticTB: A package for tight-binding model of
  magnetic and non-magnetic materials*, Comput. Phys. Commun. 270, 108153 (2022). The file
  `literature/Zhang_2022_MagneticTB.pdf` is the preprint arXiv:2105.09504v1, and our page numbers
  are those printed in it.
- M. Roig, A. Kreisel, Y. Yu, B. M. Andersen and D. F. Agterberg, *Minimal models for
  altermagnetism*, Phys. Rev. B 110, 144412 (2024); `literature/Roig_2024_Minimal-models-altermagnetism.pdf`.
- Our runs: `resources/symresp-runs/mose2/mose2_fit.py` with its outputs `mose2_fit.txt` and
  `mose2_fit.json`;
  `resources/symresp-runs/ruo2/RuO2_Jx/report.txt`;
  `resources/symresp-runs/black-phosphorus/black_phosphorus.txt`.
- Section 5 of our note `notes/symmetry-to-response.html`, which first reported the MoSe₂ test,
  with a figure of the 120 fits.
