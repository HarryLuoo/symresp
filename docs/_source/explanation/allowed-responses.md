# About allowed responses

The symmetry of a crystal forbids some components of a response tensor and ties others to each
other, whatever the Hamiltonian of the crystal is. We state the condition that the symmetry
imposes, derive the method by which `tensor.allowed` finds every tensor that satisfies it, and
apply both to the Hall vector of RuO₂.

## A response tensor

A small applied field produces a response proportional to the field, and the coefficients form
the response tensor. An electric field $\mathbf E$ produces a current density $\mathbf j$ through
the conductivity tensor $\sigma_{ab}$:

$$j_a=\sigma_{ab}E_b ,$$

where $a$ and $b$ run over the Cartesian axes $x,y,z$ and we sum over the repeated index $b$
(Ascencio 2026, p. 2, Eq. (1.3), prints this relation for a spin current, with one more index
for the direction of the spin). The number of indices of a tensor is its rank $r$
(Ascencio 2026, p. 34); the conductivity has $r=2$.

## The image of a tensor under a symmetry operation

A symmetry operation $g$ of a magnetic crystal is a rotation or reflection with the $3\times3$
matrix $R_g$, followed by a translation, with or without time reversal. We introduce these
operations in [About the symmetry of a magnetic crystal](#explanation-magnetic-symmetry). We set
$\theta_g=1$ if $g$ includes time reversal and $\theta_g=0$ if not.

::: statement Statement 1 (the image of a tensor)
The operation $g$ maps a tensor $T$ with $r$ indices to the tensor $T'$ with the components

$$T'_{i_1\cdots i_r}=s_g\,(R_g)_{i_1j_1}\cdots(R_g)_{i_rj_r}\,T_{j_1\cdots j_r},\qquad
s_g=(\det R_g)^{p}\,(-1)^{q\,\theta_g},$$

with a sum over the repeated indices $j_1,\dots,j_r$. The number $p$ is 1 for an *axial* tensor
and 0 for a *polar* tensor. The number $q$ is 1 for a tensor that changes sign under time
reversal and 0 for a tensor that does not.
:::

We obtain the formula from four rules.

**Rotation or reflection of a vector.** A polar vector has the image $\mathbf v'=R_g\mathbf v$,
and an axial vector has the image $\mathbf m'=(\det R_g)\,R_g\,\mathbf m$. Ascencio writes both
rules for a vector that depends on the wave vector $\mathbf k$ of an electron state, where the
operation also acts on $\mathbf k$ (Ascencio 2026, p. 30, Eqs. (2.28) and (2.29)). The velocity
of an electron is polar, and its magnetic moment is axial (Ascencio 2026, p. 48). The determinant
is $+1$ for a rotation and $-1$ for a reflection and for inversion, $R_g=-1$. Inversion therefore
reverses a polar vector and leaves an axial vector unchanged (Ascencio 2026, p. 35). The extra
sign appears because an axial vector is a cross product of two polar vectors, as the angular
momentum $\mathbf L=\mathbf r\times\mathbf p$ is, and every orthogonal matrix $R$ satisfies
$(R\mathbf a)\times(R\mathbf b)=(\det R)\,R\,(\mathbf a\times\mathbf b)$ (ours).

**A tensor with several indices.** The components of a tensor that is built from products of
vector components transform as those products do, so each index takes one factor $R_g$
(Ascencio 2026, p. 33). The determinants of the axial factors multiply. The product of a polar
and an axial vector takes one factor $\det R_g$, so $p=1$ (Ascencio 2026, p. 35). The product of
two axial vectors takes $(\det R_g)^2=1$, so $p=0$ (Ascencio 2026, p. 50; Ascencio calls an axial
tensor a pseudotensor).

**Time reversal.** Time reversal does not rotate a vector. It reverses the velocity of an
electron (Ascencio 2026, p. 35) and its magnetic moment (Ascencio 2026, p. 48). A tensor that is
built from such vectors takes the product of their signs, $+1$ or $-1$, and $q$ records which of
the two (Ascencio 2026, p. 34, item 3, and p. 35, step 3). We use this rule for the four
quantities of `tensor.preset`, each a property of the crystal in equilibrium: a magnetization
or a polarization, which exists without a field, or a sum over the electron states, as the Hall
vector of the last section is (ours). The rule does not hold for a tensor that describes
dissipation, such as the part of the conductivity $\sigma_{ab}$ that is symmetric in $a$ and
$b$: the current reverses under time reversal and the electric field does not, so the rule
would give $q=1$, and the condition of the next section would then forbid this part in every
crystal without magnetic moments, whose group contains time reversal itself (ours).
Ascencio lists a second effect of time reversal apart from the sign, Onsager reciprocity, which
exchanges two indices, $T_{ab}\to\pm T_{ba}$ (Ascencio 2026, p. 34, item 5).
This effect governs the conductivity, and `tensor.allowed` has no input for it: the tool does
not treat a tensor of this kind (ours).

**Translation.** Only the rotation or reflection of $g$ acts on a response tensor of the whole
crystal; the translation does not enter (Ascencio 2026, p. 48). The matrices $R_g$ with their
$\theta_g$ form the magnetic point group of the crystal.

Ascencio treats rotations, reflections and time reversal one at a time. We combine them into
the one factor $s_g$ for an operation of a magnetic crystal (ours).

## Neumann's principle

::: statement Statement 2 (Neumann's principle)
A response tensor $T$ of a crystal equals its image under every symmetry operation $g$ of the
crystal:

$$T_{i_1\cdots i_r}=s_g\,(R_g)_{i_1j_1}\cdots(R_g)_{i_rj_r}\,T_{j_1\cdots j_r}
\qquad\text{for every } g .$$
:::

An operation $g$ maps the crystal onto itself. The crystal after the operation is therefore the
same crystal, with the same tensor $T$; it is also the image of the crystal, with the image $T'$
of Statement 1. Hence $T=T'$. Ascencio carries this argument out for a rotation or reflection and
a tensor that is a sum over the wave vectors $\mathbf k$ of the electron states: the operation
maps the set of all $\mathbf k$ onto itself, so that relabelling the terms of the sum returns the
same tensor with transformed components (Ascencio 2026, pp. 32–33). For an operation with time
reversal, and a tensor to which the rule for $q$ applies, we use the same argument with the sign
$(-1)^{q}$; no source in the repository prints that case (ours). The field calls the statement Neumann's principle; none of our sources uses the
name (ours). The statement holds equally for a property that a crystal has without an applied
field, such as a net magnetization, a tensor with $r=1$ (ours).

Each operation gives $3^r$ linear equations for the $3^r$ components of $T$. An equation that
sets a component equal to minus itself forbids the component, other equations tie components to
each other, and the remaining components are free. The condition tells us which components may
differ from zero. Their values depend on the material and need a calculation or a measurement
(Ascencio 2026, p. 50).

## The average over the group

We store $T$ as a column of $3^r$ numbers, one for each choice of the indices $i_1\cdots i_r$.
Statement 1 then multiplies the column by a matrix $M_g$ of size $3^r\times3^r$,

$$(M_g)_{i_1\cdots i_r,\;j_1\cdots j_r}=s_g\,(R_g)_{i_1j_1}\cdots(R_g)_{i_rj_r},$$

and Statement 2 reads $M_gT=T$ for every $g$.

::: statement Statement 3 (the average over the group)
For a crystal with $N$ symmetry operations, let

$$P=\frac1N\sum_{g}M_g .$$

A tensor $T$ satisfies $M_gT=T$ for every $g$ if and only if $PT=T$. The allowed tensors are the
eigenvectors of $P$ with eigenvalue 1 (ours).
:::

::: derivation
The product $hg$ of two symmetry operations is again a symmetry operation of the crystal, with
$R_{hg}=R_hR_g$ and $\theta_{hg}=\theta_h+\theta_g$ modulo 2, so that $M_hM_g=M_{hg}$. We prove
the two directions in turn.

$$\begin{aligned}
M_gT=T\ \text{for every } g\quad&\Rightarrow\quad PT=\frac1N\sum_gM_gT=\frac1N\sum_gT=T,\\
M_hP=\frac1N\sum_gM_hM_g&=\frac1N\sum_gM_{hg}=P
&&\text{the products run once over all operations,}\\
PT=T\quad&\Rightarrow\quad M_hT=M_hPT=PT=T&&\text{for every } h.
\end{aligned}$$

In the second line, the product $hg$ may differ from an operation of the list by a lattice
translation, which $M$ does not contain. The same line gives $P^2=\frac1N\sum_hM_hP=P$. A matrix
with $P^2=P$ has only the eigenvalues 0 and 1, and the number of independent allowed tensors is
the trace of $P$.
:::

`tensor.allowed` builds $P$ from the list of operations and returns its eigenvectors with
eigenvalue 1 (ours).

## The Hall vector of RuO₂

The anomalous Hall conductivity is the part of $\sigma_{ab}$ that is antisymmetric in $a$ and $b$
and exists without a magnetic field. An antisymmetric tensor with two indices has three
independent components, and we collect them in the Hall vector $\mathbf h$, with
$\sigma_{ab}=\epsilon_{abc}h_c$ (ours).

We first need $p$ and $q$ for $\mathbf h$. The electron states of a crystal carry a wave vector
$\mathbf k$ and a band number $n$. Roig et al. write the Hall conductivity as an integral of the
Berry curvature over the filled bands,

$$\sigma_{ij}=-\frac{e^2}{\hbar}\int_{\mathrm{BZ}}\frac{d\mathbf k}{(2\pi)^3}\sum_nf_n(\mathbf k)\,\Omega_{n,ij}(\mathbf k)$$

(Roig et al. 2024, p. 9, Eq. (28)). The integral runs over the Brillouin zone, the set of all
distinct $\mathbf k$; $f_n$ is the occupation of a state; and $\Omega_{n,ij}$ is the Berry
curvature of band $n$, a property of its states that we define in
[About Berry curvature and the anomalous Hall conductivity](#explanation-berry-curvature). The
three independent components of $\Omega_{n,ij}$ form a vector. This vector is axial
(Ascencio 2026, p. 48) and changes sign under time reversal (Ascencio 2026, p. 35). The
occupation depends only on the energy of the state, which is equal at wave vectors that a
symmetry operation maps onto each other (Ascencio 2026, p. 49, Eq. (3.10)). The Hall vector is
therefore a sum of axial vectors that change sign under time reversal, and it has $r=1$, $p=1$
and $q=1$ (ours). Statement 2 becomes

$$\mathbf h=(\det R_g)\,(-1)^{\theta_g}\,R_g\,\mathbf h\qquad\text{for every } g .$$

A magnetic moment has the same $p$ and $q$. The symmetry therefore allows $\mathbf h$ along
exactly those directions along which it allows a net magnetization (ours).

RuO₂ has two Ru atoms in its cell. A magnetic order is an arrangement of magnetic moments on the
atoms of a crystal. In the order that we consider, the two Ru atoms carry opposite moments, and
the direction of the moments decides which operations are symmetry operations. Roig et al. describe the order by a vector $\mathbf J$ parallel to the
moments (Roig et al. 2024, p. 3). We write $M_x$ for the mirror that reverses $x$, with
$R=\mathrm{diag}(-1,1,1)$, and $M_y$, $M_z$ likewise. Roig et al. state the following
(Roig et al. 2024, p. 9, Section IV.B):

- With the moments along $z$, the mirrors $M_x$, $M_y$ and $M_z$ are symmetry operations, and the
  anomalous Hall effect vanishes.
- With the moments along $x$ or along $y$, an anomalous Hall effect can exist if the spin of an
  electron couples to its motion (spin-orbit coupling). Moments along $x$ break $M_x$ and $M_z$,
  and $\sigma_{xz}$ can be finite.

Spin-orbit coupling enters through the list of symmetry operations. Our operations turn the
spins of the electrons and the magnetic moments with the same $R_g$ that moves the atoms
(Statement 2 of [About the symmetry of a magnetic crystal](#explanation-magnetic-symmetry)),
and these are all the symmetry operations only if spin-orbit coupling ties the spin of an
electron to its motion. Without it, a rotation of all spins alone leaves every energy unchanged,
and for moments along one line, time reversal followed by a rotation of all spins by 180° about
an axis normal to the moments is a further symmetry operation; it acts on $\mathbf h$ as time
reversal alone does and gives $\mathbf h=-\mathbf h$ (ours). In the model of Roig et al. the
Hall conductivity is proportional to the strength of the spin-orbit coupling when the coupling
is weak (Roig et al. 2024, p. 9).

**Moments along $z$.** A mirror without time reversal has $\det R_g=-1$ and $\theta_g=0$, so
that Statement 2 reads $\mathbf h=-R_g\mathbf h$:

$$\begin{aligned}
M_x:\quad&(h_x,h_y,h_z)=-(-h_x,\,h_y,\,h_z)&&\Rightarrow\ h_y=h_z=0,\\
M_y:\quad&(h_x,h_y,h_z)=-(\,h_x,-h_y,\,h_z)&&\Rightarrow\ h_x=h_z=0.
\end{aligned}$$

Two of the three mirrors force $\mathbf h=0$, which is the result of Roig et al. (ours).

**Moments along $x$.** For this order `crystal.symmetry` finds eight symmetry operations, the
magnetic space group 58.398 of the Belov-Neronova-Smirnova tables (ours; the file
`resources/symresp-runs/ruo2/RuO2_Jx/report.txt` holds the group and the allowed Hall vector of
this run, and the Example of `crystal.symmetry` prints the eight operations). All eight $R_g$ are
diagonal. For each operation we give the diagonal of $R_g$, the two signs that enter $s_g$, and
the diagonal of $M_g=s_gR_g$, the matrix $M_g$ of the previous section for $r=1$.

| | operation | $R_g$ | $\theta_g$ | $\det R_g$ | $s_g$ | $M_g$ |
|---|---|---|---|---|---|---|
| 1 | identity | $(1,1,1)$ | 0 | $+1$ | $+1$ | $(1,1,1)$ |
| 2 | inversion | $(-1,-1,-1)$ | 0 | $-1$ | $-1$ | $(1,1,1)$ |
| 3 | rotation by 180° about $z$, with time reversal | $(-1,-1,1)$ | 1 | $+1$ | $-1$ | $(1,1,-1)$ |
| 4 | $M_z$ with time reversal | $(1,1,-1)$ | 1 | $-1$ | $+1$ | $(1,1,-1)$ |
| 5 | rotation by 180° about $x$, with time reversal | $(1,-1,-1)$ | 1 | $+1$ | $-1$ | $(-1,1,1)$ |
| 6 | $M_x$ with time reversal | $(-1,1,1)$ | 1 | $-1$ | $+1$ | $(-1,1,1)$ |
| 7 | rotation by 180° about $y$ | $(-1,1,-1)$ | 0 | $+1$ | $+1$ | $(-1,1,-1)$ |
| 8 | $M_y$ | $(1,-1,1)$ | 0 | $-1$ | $-1$ | $(-1,1,-1)$ |

Every $M_g$ has $+1$ as its second entry, so every operation leaves $h_y$ unchanged. Operations
3 and 4 reverse $h_z$, operations 5 and 6 reverse $h_x$, and operations 7 and 8 reverse both. The
average of the last column is

$$P=\frac18\sum_gM_g=\mathrm{diag}(0,1,0),$$

and its one eigenvector with eigenvalue 1 points along $y$. The symmetry allows
$\mathbf h=(0,h_y,0)$, and $\sigma_{xz}=-h_y$ is the only component of the anomalous Hall
conductivity that may differ from zero (ours). This result agrees with the statement of Roig
et al.: $M_y$ is a symmetry operation (operation 8), $M_x$ and $M_z$ are symmetry operations only
together with time reversal (operations 6 and 4), and the allowed component is $\sigma_{xz}$.

For moments along $y$ the same steps give $\mathbf h$ along $x$, the component $\sigma_{yz}$
(ours; the loop in step 7 of
[How to find which responses a magnetic order allows](#how-to-allowed-responses) returns the
three cases). We compute the value of $h_y$ for moments along $x$ in
[RuO₂: from the name of the material to a Hall conductivity](#tutorial-ruo2).

## Sources

- C. O. Ascencio, *Emergent Berry curvature-enabled electro-optic and spintronic phenomena in
  topological chiral crystals*, PhD dissertation, University of Minnesota (August 2026),
  unpublished. File `literature/Ascencio_2026_Dissertation.pdf`. We cite the page numbers printed
  on the pages: p. 2 of the introduction, Section 2.6 (pp. 29–36) and Section 3.3 (from p. 47).
- M. Roig, A. Kreisel, Y. Yu, B. M. Andersen and D. F. Agterberg, *Minimal models for
  altermagnetism*, Phys. Rev. B 110, 144412 (2024). File
  `literature/Roig_2024_Minimal-models-altermagnetism.pdf`.
