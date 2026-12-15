# About symmetric tight-binding models

In a tight-binding model we describe the electrons of a crystal with a few orbitals per atom and the matrix elements of the Hamiltonian between them. We define these matrix elements, build the matrix $H(\mathbf k)$ from them, and derive the condition that each symmetry operation of the crystal puts on them. The condition fixes the form of the model and leaves a set of real numbers free, the parameters. [MagneticTB](#reference-magnetictb) solves the condition for us.

## Orbitals, hopping amplitudes and on-site energies

A crystal repeats one unit cell. A lattice vector $\mathbf R$ is a shift that maps the crystal onto itself, and an atom sits at $\mathbf R+\mathbf d$, where $\mathbf d$ is its position inside the cell. On some of the atoms we place atomic orbitals $\varphi_m$, such as the $s$, $p_x$ or $d_{xy}$ orbital known from the hydrogen atom, and we write the state of an electron in the crystal as a superposition of these orbitals on all atoms (Zhang et al. 2022, p. 2, Eq. (1)).

In this set of states the Hamiltonian $\hat H$ of one electron is a matrix. Its element between orbital $m$ on the atom at $\mathbf d$ and orbital $m'$ on the atom at $\mathbf R+\mathbf d'$ is

$$E_{mm'}(\mathbf d,\mathbf R+\mathbf d')=\langle\varphi_m(\mathbf r-\mathbf d)|\,\hat H\,|\varphi_{m'}(\mathbf r-\mathbf R-\mathbf d')\rangle$$

(Zhang et al. 2022, p. 2, Eq. (2)). Between two different orbitals this number is the *hopping amplitude*: when it is nonzero, an electron that starts in one orbital acquires an amplitude in the other as time passes (ours). Between an orbital and itself it is the *on-site energy*, the expectation value of $\hat H$ in that orbital.

Zhang et al. give the position of an atom two labels, one for its orbit, which we define in [About the symmetry of a magnetic crystal](#explanation-magnetic-symmetry), and one for its number within the orbit, and they call the orbit a Wyckoff position (Zhang et al. 2022, p. 2). We write $\mathbf d$ without labels.

::: statement Statement 1 (hopping matrix)
Let $\Phi(\mathbf r-\mathbf d)$ be the row of the $M$ orbitals on the atom at $\mathbf d$, and $\Phi'(\mathbf r-\mathbf R-\mathbf d')$ the row of the $M'$ orbitals on the atom at $\mathbf R+\mathbf d'$. The matrix elements between the two atoms form the $M\times M'$ matrix

$$E(\mathbf d,\mathbf R+\mathbf d')=\langle\Phi(\mathbf r-\mathbf d)|\,\hat H\,|\Phi'(\mathbf r-\mathbf R-\mathbf d')\rangle .$$

(Zhang et al. 2022, p. 2, Eq. (3))
:::

A tight-binding model is the list of these matrices, one for each pair of atoms. Two properties of $\hat H$ shorten the list (ours). A shift of both atoms by one lattice vector does not change the matrix, so the first atom may always lie in the cell $\mathbf R=0$. And $\hat H$ is Hermitian, so the matrix of the reversed pair is the Hermitian conjugate:

$$E(\mathbf d',-\mathbf R+\mathbf d)=E(\mathbf d,\mathbf R+\mathbf d')^\dagger .$$

## From the hopping matrices to the Bloch Hamiltonian

A shift by a lattice vector maps the crystal onto itself and therefore commutes with $\hat H$. We can then choose energy eigenstates that the shift by $\mathbf R$ multiplies by a phase $e^{i\mathbf k\cdot\mathbf R}$. The vector $\mathbf k$ that fixes these phases is the *crystal momentum*, and the property is Bloch's theorem. From each orbital in the unit cell we build one state with this property, the Bloch sum

$$\psi_{\mathbf d m\mathbf k}(\mathbf r)=\frac{1}{\sqrt N}\sum_{\mathbf R}e^{i\mathbf k\cdot(\mathbf R+\mathbf d)}\,\varphi_m(\mathbf r-\mathbf R-\mathbf d),\qquad \psi_{\mathbf d m\mathbf k}(\mathbf r+\mathbf R)=e^{i\mathbf k\cdot\mathbf R}\,\psi_{\mathbf d m\mathbf k}(\mathbf r),$$

with $N$ the number of unit cells in the crystal (Zhang et al. 2022, p. 2, Eq. (1)). With $n$ orbitals in the unit cell there are $n$ Bloch sums at each $\mathbf k$. The matrix of $\hat H$ between them is the $n\times n$ matrix $H(\mathbf k)$, the *Bloch Hamiltonian*.

::: statement Statement 2 (the Bloch Hamiltonian)
The block of $H(\mathbf k)$ between the orbitals on the atoms at $\mathbf d$ and at $\mathbf d'$ is

$$H_{\mathbf d\mathbf d'}(\mathbf k)=\sum_{\mathbf R}e^{i\mathbf k\cdot(\mathbf R+\mathbf d'-\mathbf d)}\,E(\mathbf d,\mathbf R+\mathbf d') .$$

(Zhang et al. 2022, p. 2, Eq. (4))
:::

::: derivation
Zhang et al. print the result. We insert the two Bloch sums (ours):

$$\begin{aligned}
\langle\psi_{\mathbf d m\mathbf k}|\hat H|\psi_{\mathbf d' m'\mathbf k}\rangle
&=\frac1N\sum_{\mathbf R_1,\mathbf R_2}e^{i\mathbf k\cdot(\mathbf R_2+\mathbf d'-\mathbf R_1-\mathbf d)}\,\langle\varphi_m(\mathbf r-\mathbf R_1-\mathbf d)|\hat H|\varphi_{m'}(\mathbf r-\mathbf R_2-\mathbf d')\rangle\\
&=\frac1N\sum_{\mathbf R_1,\mathbf R}e^{i\mathbf k\cdot(\mathbf R+\mathbf d'-\mathbf d)}\,E_{mm'}(\mathbf d,\mathbf R+\mathbf d') &&\text{with }\mathbf R=\mathbf R_2-\mathbf R_1\\
&=\sum_{\mathbf R}e^{i\mathbf k\cdot(\mathbf R+\mathbf d'-\mathbf d)}\,E_{mm'}(\mathbf d,\mathbf R+\mathbf d') &&\text{the sum over }\mathbf R_1\text{ gives }N .
\end{aligned}$$

In the second line we shift both orbitals by $-\mathbf R_1$, which does not change the matrix element.
:::

When the orbitals are orthonormal, the $n$ eigenvalues of $H(\mathbf k)$ are the energies of an electron with crystal momentum $\mathbf k$ (ours). The phase of each term holds the displacement $\mathbf R+\mathbf d'-\mathbf d$ between the two atoms. Zhang et al. call this choice convention I, and the choice of Wannier90's hopping file, in which the phase holds the lattice vector alone, convention II (Zhang et al. 2022, p. 7, Eq. (15); [Conventions](#reference-conventions)).

## How a symmetry operation acts on the orbitals

A symmetry operation maps the crystal onto itself ([About the symmetry of a magnetic crystal](#explanation-magnetic-symmetry)). We write $Q=\{R\vert\mathbf t\}$ for the operation $\mathbf r\mapsto R\,\mathbf r+\mathbf t$, with $R$ a rotation or reflection and $\mathbf t$ a translation. As in the paper, the italic $R$ is the rotation or reflection and the bold $\mathbf R$ is a lattice vector.

The operation moves the atom at $\mathbf d$ to the position $Q\mathbf d=R\,\mathbf d+\mathbf t$, where an atom of the same orbit sits, in the same cell or in another one (Zhang et al. 2022, p. 2). It also turns the orbitals that the atom carries.

::: statement Statement 3 (the matrix of an operation on the orbitals of one atom)
The rotation or reflection $R$ turns each orbital of an atom into a combination of the orbitals on that atom:

$$\hat R\,\Phi(\mathbf r)=\Phi(R^{-1}\mathbf r)=\Phi(\mathbf r)\,D(R) .$$

$\hat R$ is the operator that applies $R$ to a function, and $D(R)$ is an $M\times M$ matrix. (Zhang et al. 2022, p. 3, Eq. (7))
:::

For example, the mirror $z\to-z$ leaves an $s$ orbital unchanged, $D=1$, and reverses the sign of a $p_z$ orbital, $D=-1$ (ours). Statement 3 holds for orbitals without spin and an operation without time reversal. Zhang et al. treat three more cases (Zhang et al. 2022, pp. 3 and 4).

- **Time reversal, no spin.** Some operations map a magnetic crystal onto itself only together with time reversal $\mathcal T$; we write them $Q=\{R\vert\mathbf t\}\mathcal T$. On orbitals without spin, $\mathcal T$ is complex conjugation, and the matrix $D(R\mathcal T)$ follows from $\hat R\hat{\mathcal T}\,\Phi(\mathbf r)=\Phi(\mathbf r)\,D(R\mathcal T)$ (Eq. (8)). For real orbitals $D(\mathcal T)$ is the identity matrix (p. 3).
- **Spin, no time reversal.** Each orbital comes in a spin-up and a spin-down copy, $\Phi^s=\{\Phi\uparrow,\Phi\downarrow\}$ (Eq. (9)). A rotation by the angle $\alpha$ about the unit vector $\mathbf n$ also turns the spin, by the matrix $D^{1/2}(R)=\exp(-\tfrac12 i\alpha\,\mathbf n\cdot\boldsymbol\sigma)$ with $\boldsymbol\sigma$ the Pauli matrices. A reflection is a rotation times the inversion, and it turns the spin as that rotation does (Eq. (10) and the text below it). $D(R)$ follows from $\hat R\,\Phi^s(\mathbf r)=\Phi^s(\mathbf r)\,D(R)$ (Eq. (11)).
- **Spin and time reversal.** As the first case, with $\mathcal T=i\sigma_y\mathcal K$ in place of the complex conjugation $\mathcal K$ (p. 4).

For the $n$ orbitals of the whole unit cell, Zhang et al. collect these matrices in one $n\times n$ matrix $P(Q)$. Its block between the atoms at $\mathbf d$ and at $\mathbf d'$ is

$$P_{\mathbf d\mathbf d'}(Q)=\begin{cases}D(R)\ \text{or}\ D(R\mathcal T) & \text{if }\mathbf d\text{ and }Q\mathbf d'\text{ differ by a lattice vector,}\\ 0 & \text{otherwise}\end{cases}$$

(Zhang et al. 2022, p. 4, Eq. (12)). Two facts about $Q$ fix $P(Q)$: which atom $Q$ moves to which, and how $Q$ turns the orbitals.

## The condition on the hopping matrices

Because $Q$ maps the crystal onto itself, the hopping matrix between two atoms and the hopping matrix between their images differ only by the turning of the orbitals.

::: statement Statement 4 (the symmetry condition on the hopping matrices)
For an operation $Q=\{R\vert\mathbf t\}$ without time reversal,

$$E(Q\mathbf d,\,Q(\mathbf R+\mathbf d'))=D(R)\,E(\mathbf d,\mathbf R+\mathbf d')\,D'(R)^\dagger ,$$

and for an operation $Q=\{R\vert\mathbf t\}\mathcal T$ with time reversal,

$$E(Q\mathbf d,\,Q(\mathbf R+\mathbf d'))=D(R\mathcal T)\,E^*(\mathbf d,\mathbf R+\mathbf d')\,D'(R\mathcal T)^\dagger .$$

$D$ belongs to the orbitals on the first atom and $D'$ to those on the second; $E^*$ is the complex conjugate of $E$. (Zhang et al. 2022, p. 3, Eqs. (5), (6), in our shortened labels)
:::

::: derivation
We follow Appendix A of Zhang et al. Let $\hat T(\mathbf d)$ shift a function by $\mathbf d$, so that $\Phi(\mathbf r-\mathbf d)=\hat T(\mathbf d)\Phi(\mathbf r)$. Applying $Q$ after this shift equals applying $R$ first and then shifting by $Q\mathbf d$: $\hat Q\,\hat T(\mathbf d)=\hat T(Q\mathbf d)\,\hat R$ (Zhang et al. 2022, p. 12). A symmetry operation leaves the Hamiltonian unchanged, $\hat Q^\dagger\hat H\hat Q=\hat H$. Then

$$\begin{aligned}
E(\mathbf d,\mathbf R+\mathbf d')
&=\langle\hat T(\mathbf d)\Phi|\,\hat Q^\dagger\hat H\hat Q\,|\hat T(\mathbf R+\mathbf d')\Phi'\rangle &&\hat Q^\dagger\hat H\hat Q=\hat H\\
&=\langle\hat Q\hat T(\mathbf d)\Phi|\,\hat H\,|\hat Q\hat T(\mathbf R+\mathbf d')\Phi'\rangle\\
&=\langle\hat T(Q\mathbf d)\hat R\Phi|\,\hat H\,|\hat T(Q(\mathbf R+\mathbf d'))\hat R\Phi'\rangle &&\hat Q\hat T(\mathbf d)=\hat T(Q\mathbf d)\hat R\\
&=D(R)^\dagger\,\langle\hat T(Q\mathbf d)\Phi|\,\hat H\,|\hat T(Q(\mathbf R+\mathbf d'))\Phi'\rangle\,D'(R) &&\text{Statement 3}\\
&=D(R)^\dagger\,E(Q\mathbf d,Q(\mathbf R+\mathbf d'))\,D'(R)
\end{aligned}$$

(Zhang et al. 2022, p. 12, Eq. (A.1)). $D(R)$ is unitary, because $\hat R$ keeps the orbitals of one atom orthonormal (ours). Multiplying by $D(R)$ from the left and by $D'(R)^\dagger$ from the right gives the first equation.

An operation with time reversal is antiunitary: $\langle\hat Q\psi|\hat Q\phi\rangle=\langle\psi|\phi\rangle^*$. The same steps then start from $E^*$ in place of $E$ and end with $D(R\mathcal T)$ in place of $D(R)$ (Zhang et al. 2022, p. 12, Eq. (A.2)).
:::

The condition acts in two ways (ours). An operation that maps a pair of atoms onto a different pair gives the hopping matrix of the second pair from that of the first. An operation that maps a pair onto itself, or onto the reversed pair, gives equations between the entries of one hopping matrix; the reversed pair enters through the Hermitian conjugate of the first section.

## The condition on the Bloch Hamiltonian

::: statement Statement 5 (the symmetry condition on the Bloch Hamiltonian)
For an operation $Q=\{R\vert\mathbf t\}$ without time reversal,

$$P(Q)^{-1}\,H(\mathbf k)\,P(Q)=H(R^{-1}\mathbf k),$$

and for an operation $Q=\{R\vert\mathbf t\}\mathcal T$ with time reversal,

$$P(Q)^{-1}\,H(\mathbf k)\,P(Q)=H^*(-R^{-1}\mathbf k) .$$

(Zhang et al. 2022, p. 4, Eqs. (13), (14))
:::

::: derivation
We insert Statement 4 into Statement 2, as Zhang et al. do in their Appendix A. Let $\mathbf R_s$ be the lattice vector for which $Q\mathbf d'+\mathbf R_s$ lies in the unit cell. Only the atom at that position contributes to the product with $P(Q)$:

$$\begin{aligned}
\left[H(\mathbf k)P(Q)\right]_{\mathbf d\mathbf d'}
&=\sum_{\mathbf R}e^{i\mathbf k\cdot(\mathbf R+Q\mathbf d'+\mathbf R_s-\mathbf d)}\,E(\mathbf d,\mathbf R+Q\mathbf d'+\mathbf R_s)\,D'(R)\\
&=\sum_{\mathbf R}e^{i\mathbf k\cdot(Q(\mathbf R+\mathbf d')-\mathbf d)}\,E(\mathbf d,Q(\mathbf R+\mathbf d'))\,D'(R) &&\text{sum over }R\,\mathbf R\text{ in place of }\mathbf R+\mathbf R_s\\
&=\sum_{\mathbf R}e^{iR^{-1}\mathbf k\cdot(\mathbf R+\mathbf d'-Q^{-1}\mathbf d)}\,E(\mathbf d,Q(\mathbf R+\mathbf d'))\,D'(R) &&Q\mathbf x-Q\mathbf y=R(\mathbf x-\mathbf y)\\
&=\sum_{\mathbf R}e^{iR^{-1}\mathbf k\cdot(\mathbf R+\mathbf d'-Q^{-1}\mathbf d)}\,D(R)\,E(Q^{-1}\mathbf d,\mathbf R+\mathbf d') &&\text{Statement 4}
\end{aligned}$$

(Zhang et al. 2022, p. 12, Eq. (A.3)). In the third line we also use $\mathbf k\cdot R\,\mathbf x=R^{-1}\mathbf k\cdot\mathbf x$, which holds because $R$ is orthogonal. On the other side, $P_{\mathbf d\mathbf d''}(Q)$ differs from zero for one atom $\mathbf d''$ of the unit cell, the one with $Q\mathbf d''+\mathbf R_u=\mathbf d$ for a lattice vector $\mathbf R_u$. Since $Q^{-1}\mathbf x=R^{-1}(\mathbf x-\mathbf t)$, this atom sits at $\mathbf d''=Q^{-1}(\mathbf d-\mathbf R_u)=Q^{-1}\mathbf d-R^{-1}\mathbf R_u$, and $R^{-1}\mathbf R_u$ is a lattice vector. Statement 2 for the block of $H(R^{-1}\mathbf k)$ between $\mathbf d''$ and $\mathbf d'$ gives

$$\begin{aligned}
\left[P(Q)H(R^{-1}\mathbf k)\right]_{\mathbf d\mathbf d'}
&=\sum_{\mathbf R}e^{iR^{-1}\mathbf k\cdot(\mathbf R+\mathbf d'-Q^{-1}\mathbf d+R^{-1}\mathbf R_u)}\,D(R)\,E(Q^{-1}\mathbf d-R^{-1}\mathbf R_u,\mathbf R+\mathbf d')\\
&=\sum_{\mathbf R}e^{iR^{-1}\mathbf k\cdot(\mathbf R+R^{-1}\mathbf R_u+\mathbf d'-Q^{-1}\mathbf d)}\,D(R)\,E(Q^{-1}\mathbf d,\mathbf R+R^{-1}\mathbf R_u+\mathbf d') &&\text{shift of both atoms by }R^{-1}\mathbf R_u\\
&=\sum_{\mathbf R}e^{iR^{-1}\mathbf k\cdot(\mathbf R+\mathbf d'-Q^{-1}\mathbf d)}\,D(R)\,E(Q^{-1}\mathbf d,\mathbf R+\mathbf d') &&\text{sum over }\mathbf R+R^{-1}\mathbf R_u\text{ in place of }\mathbf R
\end{aligned}$$

(Zhang et al. 2022, p. 13, Eq. (A.4)), which is the last line of the first calculation. Hence $H(\mathbf k)P(Q)=P(Q)H(R^{-1}\mathbf k)$ (Eq. (A.5)), which is the first equation.

With time reversal we use the second equation of Statement 4, and $E^*$ replaces $E$ in the last line. The sum of $e^{iR^{-1}\mathbf k\cdot\mathbf x}E^*$ is the complex conjugate of the sum of $e^{-iR^{-1}\mathbf k\cdot\mathbf x}E$, and the latter is a block of $H(-R^{-1}\mathbf k)$. The right-hand side therefore becomes $P(Q)\,H^*(-R^{-1}\mathbf k)$ (Zhang et al. 2022, p. 13, Eqs. (A.6) to (A.8)).
:::

Statement 5 is the condition that the model returned by MagneticTB satisfies. Zhang et al. first write the Hamiltonian that has the symmetry of the lattice translations alone and then reduce it with these two equations (Zhang et al. 2022, p. 4).

## Why free parameters remain

::: statement Statement 6 (the model is a sum over parameters)
The most general tight-binding model that satisfies Statement 4 for every operation of the magnetic space group is

$$H(\mathbf k)=\sum_p x_p\,H_p(\mathbf k) ,$$

with one fixed matrix function $H_p(\mathbf k)$ and one free real number $x_p$, the *parameter*, for each $p$. (ours)
:::

::: derivation
We take as unknowns the real and the imaginary part of every entry of every hopping matrix. Three sets of equations hold between them: the two equations of Statement 4 and the Hermitian conjugate of the first section. Each equation is linear in the unknowns and has no constant term. The sum of two solutions is therefore a solution, and so is a real multiple of a solution; a complex multiple is not, because the second equation of Statement 4 contains $E^*$. The solutions form a real vector space. We choose a basis of it, the sets of hopping matrices $E_p$, and every solution is $\sum_p x_p E_p$ with real $x_p$. Statement 2 is linear in $E$, so $H(\mathbf k)=\sum_p x_p H_p(\mathbf k)$, where $H_p(\mathbf k)$ is the Bloch Hamiltonian of $E_p$.
:::

Symmetry fixes the $H_p$ and leaves the $x_p$ open, because every equation relates hopping amplitudes to each other and none sets a scale of energy (ours). At least one parameter always remains: in the model with one common on-site energy $x$ and no hopping, $H(\mathbf k)$ is $x$ times the identity matrix, which satisfies Statement 5 for every operation (ours). The values of the parameters depend on the material, and we take them from a source outside symmetry ([About where the parameter values come from](#explanation-parameter-values)).

## n-th neighbours

The sum over $\mathbf R$ in Statement 2 runs over all pairs of atoms. Atomic orbitals decay away from their atom, so the hopping amplitude between distant atoms is small, and we keep only the pairs up to a chosen distance (ours). The *n-th neighbours* are the pairs of atoms at the n-th shortest distance; the nearest neighbours are the first. The pairs of an atom with itself have distance zero, and their matrices hold the on-site energies.

A symmetry operation keeps the distance between two atoms. It maps n-th neighbours onto n-th neighbours, and the condition of Statement 4 relates hopping matrices of one distance only. We can therefore solve the condition for each distance alone, each parameter belongs to one distance, and a model without the distant pairs still satisfies Statement 5 (ours). MagneticTB works in this way: it returns the terms of one distance per call (Zhang et al. 2022, p. 6).

How many distances we keep is our choice, as is the choice of the orbitals. The model is the most general one within these two choices (ours).

## Example: a chain with an s and a p orbital

The example is ours. Atoms sit on a line at $x=ja$ for every integer $j$, one atom per unit cell at $\mathbf d=0$, and the lattice vectors are $ja\,\hat{\mathbf x}$. Each atom carries an $s$ and a $p_x$ orbital, without spin: $\Phi=(s,\,p_x)$. We use two symmetry operations of this chain, the inversion $\mathbf r\to-\mathbf r$ about an atom and time reversal, and we keep the on-site terms and the nearest neighbours.

**The matrices $D$.** The inversion leaves $s$ unchanged and reverses the sign of $p_x$, so Statement 3 gives $D=\mathrm{diag}(1,-1)$. The orbitals are real, so $D(\mathcal T)$ is the identity, and the second equation of Statement 4 with $Q=\mathcal T$ becomes $E=E^*$: every hopping matrix is real (Zhang et al. 2022, p. 3).

**The on-site matrix.** A real Hermitian $2\times2$ matrix has three entries, $\varepsilon_s$, $\varepsilon_p$ and the element $w$ between $s$ and $p_x$. The inversion maps the atom onto itself, and Statement 4 gives

$$\begin{pmatrix}\varepsilon_s & w\\ w & \varepsilon_p\end{pmatrix}=D\begin{pmatrix}\varepsilon_s & w\\ w & \varepsilon_p\end{pmatrix}D^\dagger=\begin{pmatrix}\varepsilon_s & -w\\ -w & \varepsilon_p\end{pmatrix}\quad\Longrightarrow\quad w=0 .$$

**The nearest neighbours.** The matrix from the atom at $0$ to the atom at $a$ has four real entries. The inversion maps this pair onto the pair from $0$ to $-a$, which is also the reversed pair after a shift by $a$. Statement 4 and the Hermitian conjugate give two expressions for the same matrix:

$$\begin{aligned}
E(0,a)&=\begin{pmatrix}t_{ss} & t_{sp}\\ t_{ps} & t_{pp}\end{pmatrix},\\
E(0,-a)&=D\,E(0,a)\,D^\dagger=\begin{pmatrix}t_{ss} & -t_{sp}\\ -t_{ps} & t_{pp}\end{pmatrix} &&\text{Statement 4,}\\
E(0,-a)&=E(0,a)^\dagger=\begin{pmatrix}t_{ss} & t_{ps}\\ t_{sp} & t_{pp}\end{pmatrix} &&\text{Hermitian conjugate.}
\end{aligned}$$

They agree only if $t_{ps}=-t_{sp}$. The sign has a simple origin: the $s$ orbital of the right neighbour overlaps the positive lobe of $p_x$, and the $s$ orbital of the left neighbour the negative lobe.

**The Bloch Hamiltonian.** Statement 2 with $\mathbf d=\mathbf d'=0$ and $k=\mathbf k\cdot\hat{\mathbf x}$ gives

$$\begin{aligned}
H(k)&=E(0,0)+e^{ika}E(0,a)+e^{-ika}E(0,-a)\\
&=\begin{pmatrix}\varepsilon_s+2t_{ss}\cos ka & 2i\,t_{sp}\sin ka\\ -2i\,t_{sp}\sin ka & \varepsilon_p+2t_{pp}\cos ka\end{pmatrix}.
\end{aligned}$$

- Five parameters remain: $\varepsilon_s$, $\varepsilon_p$, $t_{ss}$, $t_{pp}$ and $t_{sp}$. Without the two symmetry operations the same two distances hold twelve real numbers: four in the Hermitian on-site matrix and eight in the complex matrix $E(0,a)$.
- $H(k)$ has the form of Statement 6. The matrix that multiplies $t_{sp}$, for instance, is $H_p(k)=-2\sin ka\,\sigma_y$.
- $H(k)$ satisfies Statement 5. For the inversion, $P=D$ and $R^{-1}\mathbf k=-\mathbf k$: the product $D\,H(k)\,D$ reverses the sign of the two off-diagonal entries, as the change from $k$ to $-k$ does. For time reversal, $P$ is the identity, and $H^*(-k)=H(k)$ because each off-diagonal entry changes sign twice.
- Symmetry gives no value for any of the five parameters.

## Sources

Z. Zhang, Z.-M. Yu, G.-B. Liu and Y. Yao, "MagneticTB: A package for tight-binding model of magnetic and non-magnetic materials", Comput. Phys. Commun. 270, 108153 (2022). The file `literature/Zhang_2022_MagneticTB.pdf` is the arXiv version, arXiv:2105.09504v1, and we cite its page numbers. We use its Section 2 (pp. 2 to 4, Eqs. (1) to (14)), its Section 3.2 (pp. 6 and 7) and its Appendix A (pp. 12 and 13, the proofs of Eqs. (5), (6), (13) and (14)).
