# About Berry curvature and the anomalous Hall conductivity

`kubo.responses` and [BerryTools](#reference-berrytools) compute the anomalous Hall conductivity of a tight-binding model from one formula. We build that formula from the velocity matrix, the Berry curvature of a band and a sum over the occupied states, and give its units. We then say what the $\mathbf k$ mesh, the temperature, the broadening and the positions of the orbitals do to the number that the programs return.

## The Bloch Hamiltonian and the velocity matrix

In a tight-binding model we keep a few orbitals in each cell of the crystal and write the Hamiltonian of an electron with hopping amplitudes: $(H_{\mathbf R})_{mn}$ is the matrix element of the Hamiltonian between orbital $m$ in the cell at the origin and orbital $n$ in the cell at the lattice vector $\mathbf R$. A state of an electron in a crystal changes by the phase factor $e^{i\mathbf k\cdot\mathbf R}$ under a translation by $\mathbf R$, and $\mathbf k$ is its wave vector (Zhang et al. 2022, p. 2). For each $\mathbf k$ the hopping amplitudes combine into one Hermitian matrix with one row per orbital, the Bloch Hamiltonian

$$H_{mn}(\mathbf k)=\sum_{\mathbf R}(H_{\mathbf R})_{mn}\,e^{i\mathbf k\cdot(\mathbf R+\mathbf c_n-\mathbf c_m)},$$

where $\mathbf c_n$ is the position of orbital $n$ in its cell (Zhang et al. 2022, p. 2, Eq. (2), in other symbols). We build this matrix in [About symmetric tight-binding models](#explanation-tight-binding-models). Its eigenvalues $E_{n\mathbf k}$ are the band energies, and its eigenvectors $|n\mathbf k\rangle$ hold the amplitude of band $n$ on each orbital:

$$H(\mathbf k)\,|n\mathbf k\rangle=E_{n\mathbf k}\,|n\mathbf k\rangle .$$

The band energies at $\mathbf k$ and at $\mathbf k+\mathbf G$ are equal for every reciprocal lattice vector $\mathbf G$, a vector with $e^{i\mathbf G\cdot\mathbf R}=1$ for every lattice vector $\mathbf R$, because the two matrices differ by a unitary transformation (Zhang et al. 2022, p. 7, Eq. (17)). One cell of $\mathbf k$ space, the Brillouin zone, therefore holds every distinct state.

::: statement Statement 1 (velocity matrix)
The velocity operator of an electron with the Bloch Hamiltonian $H(\mathbf k)$ is $\hat v_a=\frac{1}{\hbar}\,\partial H(\mathbf k)/\partial k_a$ (Qiao et al. 2018, p. 1). Its matrix between two eigenvectors, without the factor $1/\hbar$, is the velocity matrix

$$v_{a,nm}(\mathbf k)=\langle n\mathbf k|\,\partial_{k_a}H(\mathbf k)\,|m\mathbf k\rangle,\qquad a=x,y,z .$$

A diagonal element is the slope of a band, $v_{a,nn}=\partial E_{n\mathbf k}/\partial k_a$ (Qiao et al. 2018, p. 3, Eq. (20)).
:::

The derivative of the Bloch Hamiltonian multiplies each hopping amplitude by $i$ times the vector from orbital $m$ to orbital $n$ (ours):

$$\partial_{k_a}H_{mn}(\mathbf k)=\sum_{\mathbf R}i\,(\mathbf R+\mathbf c_n-\mathbf c_m)_a\,(H_{\mathbf R})_{mn}\,e^{i\mathbf k\cdot(\mathbf R+\mathbf c_n-\mathbf c_m)} .$$

## The Berry curvature of a band

The eigenvalue equation fixes the eigenvector $|n\mathbf k\rangle$ only up to a phase factor at each $\mathbf k$. When $\mathbf k$ moves slowly around a closed path $C$, the state returns to itself times a phase factor, and one part of that phase depends only on the path. Ascencio derives this part, the Berry phase, as

$$\gamma_n=\oint_C\mathbf A_n(\mathbf k)\cdot d\mathbf k,\qquad \mathbf A_n(\mathbf k)=i\,\langle n\mathbf k|\nabla_{\mathbf k}\,n\mathbf k\rangle ,$$

and names $\mathbf A_n$ the Berry connection (Ascencio 2026, dissertation, p. 7). By Stokes' theorem the Berry phase is the flux through the path of the Berry curvature (Ascencio 2026, dissertation, p. 8)

$$\boldsymbol\Omega_n(\mathbf k)=\nabla_{\mathbf k}\times\mathbf A_n(\mathbf k).$$

A new choice of phase, $|n\mathbf k\rangle\to e^{i\phi(\mathbf k)}|n\mathbf k\rangle$, changes $\mathbf A_n$ by $-\nabla_{\mathbf k}\phi$ (Ascencio 2026, dissertation, p. 7) and leaves $\boldsymbol\Omega_n$ unchanged, since the curl of a gradient vanishes. The Berry curvature is therefore a property of the band.

A diagonalization routine chooses the phase of each eigenvector independently at each $\mathbf k$, so a program cannot differentiate the eigenvectors that it gets. The programs use a form of the Berry curvature that needs the velocity matrix and the band energies at one $\mathbf k$ only.

::: statement Statement 2 (Berry curvature as a sum over the other bands)
Roig et al. define the Berry curvature of band $n$ through the projector $P_n=|n\mathbf k\rangle\langle n\mathbf k|$ onto the band (Roig et al. 2024, p. 8, Eq. (25)):

$$\Omega_{n,ab}=-2\,\mathrm{Im}\,T_{n,ab},\qquad T_{n,ab}=\mathrm{Tr}\,\big[(\partial_{k_a}P_n)\,(1-P_n)\,(\partial_{k_b}P_n)\big].$$

Where band $n$ touches no other band, this definition equals a sum over the other bands $m$ (ours, derived below):

$$\Omega_{n,ab}(\mathbf k)=-2\,\mathrm{Im}\sum_{m\neq n}\frac{v_{a,nm}(\mathbf k)\,v_{b,mn}(\mathbf k)}{(E_{n\mathbf k}-E_{m\mathbf k})^2},\qquad \Omega_{n,c}=\tfrac12\,\epsilon_{cab}\,\Omega_{n,ab}.$$

The three independent components of the antisymmetric $\Omega_{n,ab}$ are the components of the vector $\boldsymbol\Omega_n=\nabla_{\mathbf k}\times\mathbf A_n$: $\Omega_{n,z}=\Omega_{n,xy}$, $\Omega_{n,x}=\Omega_{n,yz}$, $\Omega_{n,y}=\Omega_{n,zx}$. BerryTools evaluates this sum (BerryTools, `functions/functions_wannier90/general_berry_curvature.m`).
:::
::: derivation
We write $|n\rangle$ for $|n\mathbf k\rangle$ and $\partial_a$ for $\partial_{k_a}$, and insert $1-P_n=\sum_{m\neq n}|m\rangle\langle m|$ into the definition of Roig et al.

$$\begin{aligned}
\partial_aP_n&=|\partial_an\rangle\langle n|+|n\rangle\langle\partial_an| ,\\
(\partial_aP_n)\,(1-P_n)\,(\partial_bP_n)&=|n\rangle\,\langle\partial_an|\,(1-P_n)\,|\partial_bn\rangle\,\langle n| &&\text{since }(1-P_n)|n\rangle=0\text{ and }\langle n|(1-P_n)=0,\\
T_{n,ab}&=\langle\partial_an|\,(1-P_n)\,|\partial_bn\rangle &&\text{the trace, with }\langle n|n\rangle=1\\
&=\sum_{m\neq n}\langle\partial_an|m\rangle\,\langle m|\partial_bn\rangle ,\\
\langle m|\partial_bH|n\rangle+E_m\langle m|\partial_bn\rangle&=E_n\langle m|\partial_bn\rangle &&\text{from }\partial_b\big(H|n\rangle=E_n|n\rangle\big)\text{ and }\langle m|n\rangle=0,\\
\langle m|\partial_bn\rangle&=\frac{v_{b,mn}}{E_n-E_m},\qquad \langle\partial_an|m\rangle=\frac{v_{a,nm}}{E_n-E_m} &&\text{the second is the conjugate of the first, with }a\text{ for }b,\\
T_{n,ab}&=\sum_{m\neq n}\frac{v_{a,nm}\,v_{b,mn}}{(E_n-E_m)^2} .
\end{aligned}$$

The same $T_{n,ab}$ gives the curl of the Berry connection. The normalization $\langle n|n\rangle=1$ makes $\langle n|\partial_bn\rangle$ imaginary, so $\langle\partial_an|n\rangle\langle n|\partial_bn\rangle$ is real and drops out of the imaginary part:

$$\begin{aligned}
-2\,\mathrm{Im}\,T_{n,ab}&=-2\,\mathrm{Im}\,\langle\partial_an|\partial_bn\rangle\\
&=i\,\big(\langle\partial_an|\partial_bn\rangle-\langle\partial_bn|\partial_an\rangle\big)\\
&=\partial_aA_{n,b}-\partial_bA_{n,a} &&\text{with }A_{n,b}=i\langle n|\partial_bn\rangle .
\end{aligned}$$
:::

Three consequences follow from the sum (ours). Two bands that come close in energy at some $\mathbf k$ give each other a large curvature there, through the denominator. The two bands of a pair give each other opposite contributions, because the exchange of $n$ and $m$ turns $v_{a,nm}v_{b,mn}$ into its complex conjugate; summed over all bands, the curvature therefore vanishes at every $\mathbf k$. The unit of $\Omega_{n,ab}$ is a length squared, since $v$ carries one length and one energy.

Where two bands are degenerate, the denominator vanishes. BerryTools and `kubo.responses` add a small energy $\eta$, the broadening, to keep it finite:

$$(E_{n\mathbf k}-E_{m\mathbf k})^2\;\to\;(E_{n\mathbf k}-E_{m\mathbf k})^2+\eta^2$$

(BerryTools, `functions/functions_wannier90/general_berry_curvature.m`; Qiao et al. 2018, p. 2, Eq. (2), at zero frequency). In a crystal without scattering, $\eta$ is zero (Qiao et al. 2018, p. 1).

## The anomalous Hall conductivity

An electric field $\mathbf E$ changes the wave vector of an electron at the rate $\hbar\dot{\mathbf k}=-e\mathbf E$, and an electron in band $n$ then moves with the velocity

$$\dot{\mathbf r}=\frac{1}{\hbar}\frac{\partial E_{n\mathbf k}}{\partial\mathbf k}-\dot{\mathbf k}\times\boldsymbol\Omega_n(\mathbf k)$$

(Ascencio 2026, dissertation, p. 15, without a magnetic field). Ascencio calls the second term the anomalous velocity. It is perpendicular to the field and needs no magnetic field. Summed over the occupied states, it is a current perpendicular to $\mathbf E$: the anomalous Hall current. The anomalous Hall conductivity is the part $\sigma_{ab}$ of the conductivity tensor, $j_a=\sigma_{ab}E_b$, that carries this current.

::: statement Statement 3 (anomalous Hall conductivity)
$$\sigma_{ab}=-\frac{e^2}{\hbar}\int_{\mathrm{BZ}}\frac{d^3k}{(2\pi)^3}\sum_nf_n(\mathbf k)\,\Omega_{n,ab}(\mathbf k),\qquad f_n(\mathbf k)=\frac{1}{e^{(E_{n\mathbf k}-\mu)/k_BT}+1}$$

(Roig et al. 2024, p. 9, Eq. (28)). The integral runs over the Brillouin zone. $f_n(\mathbf k)$ is the Fermi function: the probability that the state is occupied at temperature $T$, when the electrons fill the states up to the Fermi energy $\mu$. On a uniform mesh of $N$ points the programs replace $\int d^3k/(2\pi)^3$ by $\frac{1}{NV}\sum_{\mathbf k}$, with $V$ the volume of the cell (Qiao et al. 2018, p. 2).
:::
::: derivation
We sum the anomalous velocity over the occupied states (ours). A crystal has $d^3k/(2\pi)^3$ states per volume in each band, and each electron carries the charge $-e$.

$$\begin{aligned}
\dot{\mathbf r}_{\mathrm{anom}}&=-\dot{\mathbf k}\times\boldsymbol\Omega_n=\frac{e}{\hbar}\,\mathbf E\times\boldsymbol\Omega_n &&\text{with }\hbar\dot{\mathbf k}=-e\mathbf E,\\
\mathbf j&=-e\int\frac{d^3k}{(2\pi)^3}\sum_nf_n\,\dot{\mathbf r}_{\mathrm{anom}}=-\frac{e^2}{\hbar}\int\frac{d^3k}{(2\pi)^3}\sum_nf_n\,\mathbf E\times\boldsymbol\Omega_n ,\\
j_a&=-\frac{e^2}{\hbar}\int\frac{d^3k}{(2\pi)^3}\sum_nf_n\,\epsilon_{abc}\,E_b\,\Omega_{n,c}=\sigma_{ab}E_b &&\text{with }\epsilon_{abc}\,\Omega_{n,c}=\Omega_{n,ab}.
\end{aligned}$$
:::

The sum runs over every occupied state and not only over the states at the Fermi energy; BerryTools names its routine after this Fermi sea (`routines/routines_wannier90/compute_sea_conductivity_energy.m`). Since the curvature summed over all bands vanishes, a model in which every band is full has $\sigma_{ab}=0$ (ours). The sum has no part that is symmetric in $a$ and $b$: the ordinary conductivity, which depends on scattering, is not in it (ours).

An antisymmetric $\sigma_{ab}$ has three independent numbers. `kubo.hall_vector` collects them in the Hall vector $h_c=\tfrac12\epsilon_{cab}\sigma_{ab}$, for which $\mathbf j=\mathbf E\times\mathbf h$. By the second line of the derivation the Hall vector is the Berry curvature vector summed over the occupied states (ours):

$$\mathbf h=-\frac{e^2}{\hbar}\int_{\mathrm{BZ}}\frac{d^3k}{(2\pi)^3}\sum_nf_n(\mathbf k)\,\boldsymbol\Omega_n(\mathbf k).$$

Symmetry decides whether the sum can be nonzero. We introduce time reversal and inversion in [About the symmetry of a magnetic crystal](#explanation-magnetic-symmetry). Time-reversal symmetry makes the Berry curvature odd, $\boldsymbol\Omega_n(-\mathbf k)=-\boldsymbol\Omega_n(\mathbf k)$, and inversion symmetry makes it even (Ascencio et al. 2026, pp. 3–4). In a crystal with time-reversal symmetry the contributions of $\mathbf k$ and $-\mathbf k$ therefore cancel in $\mathbf h$ (ours). An anomalous Hall conductivity needs a crystal without time-reversal symmetry, such as a crystal with ordered magnetic moments. We find the components that the symmetry operations of a given magnetic crystal allow in [About allowed responses](#explanation-allowed-responses).

## The Berry curvature dipole

`kubo.responses` returns a second sum over the same curvature. In a crystal with time-reversal symmetry and without inversion symmetry, where $\sigma_{ab}$ vanishes, the derivative of the curvature can keep a nonzero sum (Ascencio et al. 2026, p. 4). A derivative with respect to $k_a$ reverses the parity in $\mathbf k$: where time-reversal symmetry makes $\boldsymbol\Omega_n$ odd, $\partial\Omega_{n,b}/\partial k_a$ is even and the contributions of $\mathbf k$ and $-\mathbf k$ add, and where inversion symmetry makes $\boldsymbol\Omega_n$ even, the derivative is odd and they cancel (ours).

::: statement Statement 4 (Berry curvature dipole)
$$D_{ab}=\int_{\mathrm{BZ}}\frac{d^3k}{(2\pi)^3}\sum_nf_n\,\frac{\partial\Omega_{n,b}}{\partial k_a}=\int_{\mathrm{BZ}}\frac{d^3k}{(2\pi)^3}\sum_n\Big(-\frac{\partial f_n}{\partial E_{n\mathbf k}}\Big)\,\frac{\partial E_{n\mathbf k}}{\partial k_a}\,\Omega_{n,b}$$

(Ascencio et al. 2026, p. 3, Eq. (8), who write the index of the curvature first, sum over $\mathbf k$ in place of the integral, and write $\partial E_{n\mathbf k}/\partial k_a$ as $\hbar$ times the band velocity). The second form follows from the first by an integration by parts over the Brillouin zone, in which the boundary term vanishes because the integrand is periodic in $\mathbf k$ (ours).
:::

The factor $-\partial f_n/\partial E_{n\mathbf k}$ is large only within a few $k_BT$ of the Fermi energy, so the second form is a sum over the states near the Fermi energy. $D_{ab}$ has no unit in a bulk crystal: $d^3k$ carries an inverse volume and $\partial\Omega/\partial k$ a volume.

## Units

Both programs take energies in eV and lengths in Å. We list the unit of each factor of Statement 3 in that system; the last row is the result that the programs return.

| quantity | unit |
|---|---|
| band energy, Fermi energy $\mu$, broadening $\eta$ | eV |
| wave vector $\mathbf k$ | Å⁻¹ |
| velocity matrix $v$ | eV Å |
| Berry curvature $\Omega$ | Å² |
| $\frac{1}{NV}\sum f\,\Omega$ | Å⁻¹ |
| $\sigma_{ab}$ as returned | S/cm |

Qiao et al. state the unit of their curvature term as a length squared and give $e^2/\hbar=2.434\times10^{-4}$ S (Qiao et al. 2018, p. 2). The last two rows differ by this factor and by $10^8$, the number of Å in one cm: a sum of 1 Å⁻¹ is a conductivity of $2.434\times10^{4}$ S/cm (BerryTools, `routines/routines_wannier90/compute_sea_conductivity_energy.m`). Both programs take the temperature in kelvin and use $k_B=8.617\times10^{-5}$ eV/K.

## What the mesh, the temperature and the broadening do

The mesh and the broadening are settings of the calculation, and the temperature enters the programs in one place.

**The mesh.** The programs sum over the points $\mathbf k=\sum_i(j_i/N_i)\,\mathbf b_i$ with $j_i=0,\dots,N_i-1$, where the $\mathbf b_i$ are the reciprocal lattice vectors (BerryTools, `functions/functions_wannier90/generate_kmesh.m`). By Statement 2 the curvature is largest where two bands come close, and a coarse mesh puts few points into such a region. Qiao et al. report the same for the spin Hall conductivity, whose formula differs from Statement 3 in one operator (Qiao et al. 2018, p. 2): the rapid variation occupies a small part of the Brillouin zone (p. 6), and their value for platinum moves from 2300.56 to 2279.62 $(\hbar/e)$ S/cm between meshes of $40^3$ and $100^3$ points (p. 7, Table I, rows 4 and 7). The authors of the BerryTools tutorial tell the user to try larger meshes until the result stops changing (BerryTools tutorial, §4, PDF p. 5).

For the RuO₂ model of the tutorial we have $\sigma_{xz}$ at 116 K on four meshes (ours). In the last column we name the place that holds each number.

| mesh | $\sigma_{xz}$ (S/cm) | held in |
|---|---|---|
| $15^3$ | 45.48 | the comment block of `berrytools.run` |
| $41^3$ | 27.01 | `resources/symresp-runs/ruo2/RuO2_Jx/report.txt` |
| $81^3$ | 28.11 | step 7 of [RuO₂: from the name of the material to a Hall conductivity](#tutorial-ruo2) |
| $201^3$ | 27.56 | `resources/ruo2-runs/roig-check/num_201.txt`, from a separate script with the lattice constant 4.4968 Å in place of 4.492 Å |

The value on $15^3$ points is 65% above the value on $201^3$ points. The values on $41^3$ and $81^3$ points lie within about 2% of it. Neither program tests convergence; the user repeats the run on a finer mesh.

**The temperature.** $T$ enters Statement 3 only through the Fermi function. At $T=0$ the Fermi function is a step: a state below $\mu$ counts fully and a state above it does not count. At $T>0$ the states within a few $k_BT$ of $\mu$ count in part. Our runs use 116 K, where $k_BT=10$ meV, the value of Roig et al.'s Fig. 6 (Roig et al. 2024, p. 10, caption of Fig. 6). The temperature changes nothing else: the hopping amplitudes and the magnetic order stay as the model gives them (ours). A lower temperature narrows the range of energies in which the Fermi function changes, so fewer mesh points fall into that range and the sum needs a finer mesh (ours).

**The broadening.** $\eta$ acts only at $\mathbf k$ points where two bands lie closer than a few $\eta$. There it limits the contribution of the pair, which without $\eta$ grows as $1/(E_{n\mathbf k}-E_{m\mathbf k})^2$ (ours). For the anomalous Hall conductivity both programs use $\eta=1$ meV (BerryTools, `functions/functions_wannier90/general_berry_curvature.m`; the default of `kubo.responses`). The authors of the BerryTools tutorial call $\eta$ the damping parameter and set it to 25 meV for another routine of the program (BerryTools tutorial, §4, PDF p. 7).

## Why the positions of the orbitals enter

A Wannier function is a function localized around one point of the cell, built from the Bloch states of a set of bands (Qiao et al. 2018, p. 2, Eq. (7)). A set of Wannier functions serves as the orbitals of a tight-binding model (Qiao et al. 2018, p. 2), and the files that BerryTools reads call the position $\mathbf c_n$ of an orbital its Wannier centre.

The hopping amplitudes alone, without the positions, define a second matrix,

$$\tilde H_{mn}(\mathbf k)=\sum_{\mathbf R}(H_{\mathbf R})_{mn}\,e^{i\mathbf k\cdot\mathbf R}$$

(Zhang et al. 2022, p. 7, Eq. (15)). Zhang et al. call the Bloch Hamiltonian with the positions convention I and this matrix convention II, and relate the two by a diagonal unitary matrix (Zhang et al. 2022, p. 7, Eq. (16)):

$$\tilde H(\mathbf k)=V(\mathbf k)\,H(\mathbf k)\,V(\mathbf k)^\dagger,\qquad V_{mn}(\mathbf k)=e^{i\mathbf k\cdot\mathbf c_m}\,\delta_{mn}.$$

The hopping file of Wannier90 follows convention II (Zhang et al. 2022, p. 7). BerryTools reads that file and the Wannier centres and forms the matrix of convention I before it diagonalizes (BerryTools, `functions/functions_wannier90/general_berry_curvature.m`).

::: statement Statement 5 (the positions change the Berry curvature and not the band energies)
$H(\mathbf k)$ and $\tilde H(\mathbf k)$ have the same band energies. Their Berry curvatures differ by the curl of the mean position of the band (ours):

$$\Omega_{n,ab}(\mathbf k)=\tilde\Omega_{n,ab}(\mathbf k)+\partial_{k_a}\bar r_{n,b}(\mathbf k)-\partial_{k_b}\bar r_{n,a}(\mathbf k),\qquad \bar{\mathbf r}_n(\mathbf k)=\sum_j\mathbf c_j\,w_{n,j}(\mathbf k),$$

where $w_{n,j}(\mathbf k)$, the squared modulus of component $j$ of the eigenvector, is the weight of band $n$ on orbital $j$.
:::
::: derivation
A unitary transformation keeps the eigenvalues. If $|\tilde n\rangle$ is the eigenvector of $\tilde H$ with energy $E_n$, then $|n\rangle=V^\dagger|\tilde n\rangle$ is the eigenvector of $H$ with the same energy. $V$ is diagonal with entries of modulus 1, so both eigenvectors have the same weights $w_{n,j}$. We insert $|n\rangle$ into the Berry connection.

$$\begin{aligned}
\mathbf A_n&=i\,\langle n|\nabla_{\mathbf k}n\rangle=i\,\langle\tilde n|\,V\,\nabla_{\mathbf k}\big(V^\dagger|\tilde n\rangle\big)\\
&=i\,\langle\tilde n|\nabla_{\mathbf k}\tilde n\rangle+i\,\langle\tilde n|\,V\,(\nabla_{\mathbf k}V^\dagger)\,|\tilde n\rangle\\
&=\tilde{\mathbf A}_n+\sum_j\mathbf c_j\,w_{n,j} &&\text{since }\big(V\,\nabla_{\mathbf k}V^\dagger\big)_{jj}=-i\,\mathbf c_j\\
&=\tilde{\mathbf A}_n+\bar{\mathbf r}_n .
\end{aligned}$$

The curl $\Omega_{n,ab}=\partial_{k_a}A_{n,b}-\partial_{k_b}A_{n,a}$ of both sides is the statement.
:::

The sum of Statement 2 is the Berry curvature of the crystal only with the matrix of convention I and the true positions. The Berry connection in the velocity of an electron is the one of the cell-periodic part $u_{n\mathbf k}(\mathbf r)=e^{-i\mathbf k\cdot\mathbf r}\psi_{n\mathbf k}(\mathbf r)$ of the Bloch state $\psi_{n\mathbf k}$ (Ascencio 2026, dissertation, p. 12; Qiao et al. 2018, p. 2, Eq. (6), and p. 3, Eq. (21)). In convention I the basis function of orbital $j$ in the cell at $\mathbf R$ carries the phase $e^{i\mathbf k\cdot(\mathbf R+\mathbf c_j)}$ (Zhang et al. 2022, p. 2, Eq. (1)), which is the value of $e^{i\mathbf k\cdot\mathbf r}$ at the position of the orbital. The eigenvector of $H(\mathbf k)$ then holds the amplitudes of $u_{n\mathbf k}$ on the orbitals, if we treat each orbital as a point at its centre (ours). In convention II the phase is $e^{i\mathbf k\cdot\mathbf R}$ for every orbital of the cell, and the eigenvector differs from those amplitudes by $V(\mathbf k)$. The authors of BerryTools note in the code that the program needs the phases from the positions of the Wannier centres to compute topological properties correctly (BerryTools, `functions/functions_wannier90/general_berry_curvature.m`). Ascencio states the requirement on the positions in terms of symmetry: orbitals that are not centred at the positions that the space group prescribes break symmetries of the crystal, and results such as the spin Hall conductivity then do not match the material (Ascencio, Wyckoff slides, slide 2). symresp writes the positions of the atoms that carry the orbitals as Wannier centres (ours).

We tested Statement 5 on the RuO₂ model (ours; `resources/ruo2-runs/roig-check/link_checks_output.txt`, lines "A2 Jx"). One run used the true positions of the two Ru atoms, a second run put both at the origin, and a third exchanged them. At the first of four random $\mathbf k$ points the band energies of the three runs agree to $10^{-15}$ eV, and $\Omega_{xz}$ of the lowest band is $-0.009$, $-0.597$ and $-1.185$ Å².

The sum over the mesh did not change in this test: $\sigma_{xz}=26.9832$ S/cm on $41^3$ points for all three sets of positions. The result follows from two properties of the added term of Statement 5 (ours). The term is a derivative of $\bar{\mathbf r}_n(\mathbf k)$, which is periodic in $\mathbf k$ because $\tilde H(\mathbf k)$ is (Zhang et al. 2022, p. 7), so its integral over the Brillouin zone vanishes for a band that is full. The bands of the RuO₂ model are partly filled, and there inversion symmetry removes the term: $E_{n\mathbf k}$ and $\bar{\mathbf r}_n(\mathbf k)$ are even in $\mathbf k$, the derivative of $\bar{\mathbf r}_n$ is odd, and the mesh holds $-\mathbf k$ with every $\mathbf k$. For a partly filled band of a crystal without such a symmetry the added term does not sum to zero, and wrong positions then change $\sigma_{ab}$ (ours). The Berry curvature at a single $\mathbf k$, as in a map of the curvature over the Brillouin zone, depends on the positions in every crystal.

## Sources

- C. O. Ascencio, *Emergent Berry curvature-enabled electro-optic and spintronic phenomena in topological chiral crystals*, PhD dissertation, University of Minnesota (2026). `literature/Ascencio_2026_Dissertation.pdf`.
- C. O. Ascencio, D. J. P. de Sousa, S. Lee and T. Low, *Symmetry-isolated magnetoelectric electro-optic effects in noncentrosymmetric metals*, manuscript dated July 19, 2026 (unpublished). `literature/Ascencio_2026_Symmetry-isolated-MEEO.pdf`.
- C. Ascencio, *Crystallographic Orbits & Wyckoff Positions*, slides (unpublished). `literature/Ascencio_2026_Wyckoff-slides.pdf`.
- BerryTools, version 1.0, the program in `code/BerryTools/`. Its tutorial: C. O. Ascencio, M. Khan, H. Luo and T. Low, *Tutorial: How to compute materials coefficients with BerryTools* (July 2026), `resources/BerryTools_Tutorial.pdf`. The file has no printed page numbers; "PDF p." counts its pages from 1.
- J. Qiao, J. Zhou, Z. Yuan and W. Zhao, *Calculation of intrinsic spin Hall conductivity by Wannier interpolation*, Phys. Rev. B 98, 214402 (2018). `literature/Qiao_2018_SHC-Wannier-interpolation.pdf`.
- M. Roig, A. Kreisel, Y. Yu, B. M. Andersen and D. F. Agterberg, *Minimal models for altermagnetism*, Phys. Rev. B 110, 144412 (2024). `literature/Roig_2024_Minimal-models-altermagnetism.pdf`.
- Z. Zhang, Z.-M. Yu, G.-B. Liu and Y. Yao, *MagneticTB: A package for tight-binding model of magnetic and non-magnetic materials*, Comput. Phys. Commun. 270, 108153 (2022). `literature/Zhang_2022_MagneticTB.pdf`.
