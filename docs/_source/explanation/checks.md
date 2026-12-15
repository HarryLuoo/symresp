# About what each check shows

`model.build` returns a family of Hamiltonians, and we call it the most general one that the
symmetry allows. That claim has two halves, and a check of one half does not test the other.
Here we separate the two halves, say which of the seven existing checks bears on which, and say
for each check whether its reference comes from outside our own work.

## Two questions

We keep the orbitals and the neighbours fixed. The symmetry condition on $H(\mathbf k)$ (Zhang et
al. 2022, p. 4, Eqs. (13) and (14);
[About symmetric tight-binding models](#explanation-tight-binding-models)) is linear in the
hopping amplitudes, so the Hamiltonians that satisfy it form a real vector space $V$.
`model.build` returns terms $H_p$, and the family $H=\sum_p x_pH_p$ with real $x_p$ is a second
real vector space $W$.

::: statement Statement 1 (the two questions)
**Question 1.** Does every returned term satisfy the symmetry condition? In symbols: is
$W\subseteq V$?

**Question 2.** Is no allowed term missing? In symbols: is $V\subseteq W$?

The family is the most general one that the symmetry allows when both answers are yes: $W=V$.
(ours)
:::

A wrong answer to question 1 and a wrong answer to question 2 differ in their effect. A term
outside $V$ breaks the symmetry: with a nonzero value it can lift a degeneracy of the bands or
produce a component of a response that the symmetry forbids. A term missing from $W$ breaks no
symmetry. Its effect is that no parameter values reach a Hamiltonian that holds the term: a fit
to such a Hamiltonian leaves a misfit, and a component of a response that needs the term comes
out as zero although the symmetry allows it (ours).

::: statement Statement 2 (a test of the symmetry cannot find a missing term)
Take a family with $W\subseteq V$ and remove terms from it. Every member of the smaller family is
a member of $W$ and therefore of $V$: its band energies and its responses still have the
symmetry. A check that tests whether an output has the symmetry passes for the smaller family as
it does for the full one. Such a check bears on question 1 only. (ours)
:::

A check bears on question 2 only if it compares the family with allowed terms that someone found
in another way, for example with a model that its authors derived from the same symmetry by hand.

## The seven checks

The calculation has five stages: (1) the symmetry operations of the crystal, which the program
[spglib](#reference-spglib) finds; (2) the allowed components of a response; (3) the family;
(4) the parameter values; (5) the response (ours). We go through the checks in the order of the
stages and put last the one that we have not run. For each one we give the two things that it
compares, the question on which it bears, and the origin of its reference: *print* for a formula
or a result in a paper, *a program by others*, or *ours*.

| check | compares | bears on | origin of the reference |
|---|---|---|---|
| MagneticTB's own default check | the Hamiltonian with the input symmetry operations, inside MagneticTB | question 1, in our reading of its description | a program by others |
| the check inside `model.build` | our hopping matrices with MagneticTB's own evaluation of $H(\mathbf k)$ | neither | a program by others |
| `model.spectrum_symmetry_error` | the band energies at $\mathbf k$ with those at the images of $\mathbf k$ | question 1, through the band energies | ours |
| an exact fit with `params.fit_hr` | the family with a published model | question 2, for that model at its printed values | print |
| `tensor.violation` | a computed response with the allowed components | question 1, for the terms with nonzero values | ours |
| `kubo.responses` against BerryTools | two programs on the same hopping matrices | neither | a program by others |
| the MoS₂ comparison of Zhang et al. | MagneticTB's model with a printed model | questions 1 and 2, for one model | print; reported by its authors, not run by us |

Three checks bear on question 1 for a family that we build, and one of them has a reference from
outside our work. One check bears on question 2 for a family that we build, the exact fit, and it
needs a published model. Two checks bear on neither question. The last row is a result in print
that we have not repeated. In the next three sections we say, for each check, what a pass leaves
open.

## The checks that bear on question 1

**MagneticTB's own check.** Zhang et al. write that by default MagneticTB will "check all the
input symmetry operations to ensure the Hamiltonian is correct", and that the option
`symmetryset` restricts the function `symham` to a list of operations, since the generators of
the group are enough to get the Hamiltonian (Zhang et al. 2022, pp. 6 and 7). They describe the
Mathematica package, and they do not say which two things the program compares. We read the
sentence as a test of the returned Hamiltonian against every operation, which is question 1
(ours). symresp calls the Python version 0.1.0 of MagneticTB. That version returns a flag
`covariance_verified`, and `Model.summary` prints it in the line "covariance check by
MagneticTB". No document in this repository states what the Python version tests before it sets
the flag (ours).

**`model.spectrum_symmetry_error`.** The function gives every parameter a random value, draws four
random $\mathbf k$, and compares the band energies at $\mathbf k$ with the band energies at the
image of $\mathbf k$ under each symmetry operation: $R\mathbf k$ for an operation with rotation
part $R$, and $-R\mathbf k$ when the operation includes time reversal. It returns the largest
difference. The symmetry condition makes $H$ at the image of $\mathbf k$ equal to $H(\mathbf k)$
or to its complex conjugate, up to a change of basis, so the energies must agree. The function
uses our hopping matrices and the operations, and nothing of the way in which MagneticTB imposed
the condition. A pass leaves open whether the eigenvectors transform as the condition demands,
because the function compares eigenvalues only. In the stored runs the largest difference is
$1.1\times10^{-14}$ eV for RuO₂ (`resources/symresp-runs/ruo2/RuO2_Jx/report.txt`) and at most
$10^{-14}$ eV for the 24 models that we built for magnetic structures of the MAGNDATA collection
(`resources/symresp-runs/magndata_survey.txt`) (ours).

**`tensor.violation`.** `tensor.allowed` finds the allowed components of a response from the
symmetry operations alone, without a model. `tensor.violation` returns the fraction of a computed
response that lies outside these components. A term that breaks the symmetry can produce such a
part only if its value is not zero, so a pass covers at most the terms whose values are not zero: for
RuO₂, 21 of the 53 parameters, with a violation of $2.6\times10^{-16}$
(`resources/symresp-runs/ruo2/RuO2_Jx/report.txt`). A pass leaves open the other terms and the
size of the allowed component. A violation that is not zero can also come from the program of
stage 5: on the same hopping matrices BerryTools gives $4.4\times10^{-4}$ (same file), and the page
of `berrytools.run` gives the cause under Limits (ours).

## The checks that bear on question 2

**An exact fit of a published model.** `params.fit_hr` returns the misfit between the family and a
published model. A misfit of zero places one vector in $W$: the published model at its printed
parameter values. If its authors derived the model from the same symmetry, this vector lies in
$V$ as well. One fit does not show that $W$ holds each term of the published model, because $W$
may hold this one combination of the terms and not the terms themselves. An exact fit of each
term alone, with its parameter at 1 and the others at 0, or a correspondence of parameters as in
the MoS₂ comparison below, would show it (ours). Roig et al. constrain the terms of their model
by the space group, the point group and the site symmetry of the magnetic atoms (Roig et al.
2024, p. 3). Their model fits with
a misfit of $5.6\times10^{-17}$ eV (`resources/symresp-runs/ruo2/RuO2_Jx/report.txt`) (ours). A
pass leaves open every allowed term that the published model does not contain. It also leaves
question 1 open: a family with an added term that breaks the symmetry still contains the
published model (ours).

**The MoS₂ comparison of Zhang et al.** Zhang et al. build with MagneticTB the model of the MoS₂
monolayer with the orbitals $d_{z^2}$, $d_{xy}$ and $d_{x^2-y^2}$ on the Mo atom in space group
187, with on-site terms and nearest neighbours. They report that it agrees with the three-band
model of Liu et al. (their Ref. [14]), and they print which of MagneticTB's eight parameters
corresponds to which of the eight parameters of Liu et al. (Zhang et al. 2022, p. 8). A
correspondence of eight parameters to eight bears on both questions for this one model:
MagneticTB returns no term that the printed model lacks, and lacks none that it has (ours). The
comparison is a report by the authors about the Mathematica package. We have not repeated it
with symresp, and we list it as not run in [Validation cases](#reference-validation-cases).

## The checks that bear on neither question

**The check inside `model.build`.** MagneticTB holds $H(\mathbf k)$ in its own form, and
`model.build` reads each $H_p$ from it as hopping matrices. Before it returns, `model.build`
compares $H(\mathbf k)$ from our tables with MagneticTB's own evaluation, at three random
$\mathbf k$ with random parameter values, and stops with an error if the two differ by more than
$10^{-9}$. A pass shows that our tables carry MagneticTB's model. A term that MagneticTB returns
in error or leaves out is then in error or missing in our tables as well (ours).

**`kubo.responses` against BerryTools.** The two programs read the same hopping matrices and
evaluate the same formula. For RuO₂ on $41^3$ mesh points `kubo.responses` gives
$\sigma_{xz}=27.01$ S/cm and BerryTools 27.00 S/cm
(`resources/symresp-runs/ruo2/RuO2_Jx/report.txt`). The comparison tests the code of
stage 5. It tests neither the formula, which the two programs share, nor the model, which is the
same file for both (ours).

## Where the reference comes from

A check compares a result with a reference. When our own code produces both, a pass shows that
two parts of our code agree, and an error that both parts share, such as a convention read the
wrong way, passes with them. When the reference comes from print or from a program by others, a
pass shows agreement with work that shares no code with ours. We sort the seven checks by this
property (ours).

| the reference is | checks | what in the check is still ours |
|---|---|---|
| in print | an exact fit with `params.fit_hr`; the MoS₂ comparison of Zhang et al. | for the fit: the script that writes the printed model into three files, and the fit; for MoS₂: nothing, and we have not run it |
| a program by others | MagneticTB's own check; the check inside `model.build`; `kubo.responses` against BerryTools | for MagneticTB's own check: nothing; for the check inside `model.build`: our hopping matrices; for BerryTools: `kubo.responses` |
| ours | `model.spectrum_symmetry_error`; `tensor.violation` | everything after the symmetry operations, which spglib returns |

For question 1, the reference from outside is MagneticTB's own check, and our two checks support
it for the band energies and for the terms with nonzero values. For question 2, every reference
is in print and covers one model. For a family without a published model on the same orbitals, no
check bears on question 2. The answer then rests on MagneticTB's method: the program first
generates the Hamiltonian with translation symmetry only and then applies the symmetry condition
to it (Zhang et al. 2022, p. 4), and this procedure loses no allowed term if the program carries
it out without error (ours).

None of the seven checks bears on the size of a response. The size depends on the parameter
values ([About where the parameter values come from](#explanation-parameter-values)) and on the
formula of stage 5
([About Berry curvature and the anomalous Hall conductivity](#explanation-berry-curvature)). We compare
one size with print in
[About the difference from Roig et al.'s Fig. 6](#explanation-roig-fig-6).

## Sources

- Z. Zhang, Z.-M. Yu, G.-B. Liu and Y. Yao, *MagneticTB: A package for tight-binding model of
  magnetic and non-magnetic materials*, Comput. Phys. Commun. 270, 108153 (2022). The file
  `literature/Zhang_2022_MagneticTB.pdf` is the preprint arXiv:2105.09504v1, and our page numbers
  are those printed in it. Its Ref. [14] is G.-B. Liu, W.-Y. Shan, Y. Yao, W. Yao and D. Xiao,
  *Three-band tight-binding model for monolayers of group-VIB transition metal dichalcogenides*,
  Phys. Rev. B 88, 085433 (2013), which is not in `literature/`.
- M. Roig, A. Kreisel, Y. Yu, B. M. Andersen and D. F. Agterberg, *Minimal models for
  altermagnetism*, Phys. Rev. B 110, 144412 (2024); `literature/Roig_2024_Minimal-models-altermagnetism.pdf`.
- The code of the checks: `code/symresp/model.py`, `params.py`, `tensor.py`, `kubo.py` and
  `berrytools.py`.
- Our runs: `resources/symresp-runs/ruo2/RuO2_Jx/report.txt` and
  `resources/symresp-runs/magndata_survey.txt`.
