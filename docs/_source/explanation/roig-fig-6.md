# About the difference from Roig et al.'s Fig. 6

For the model of RuO₂ with four states that Roig et al. give, `kubo.responses` and BerryTools
return an anomalous Hall conductivity $\sigma_{xz}$ of 27 to 28 S/cm, where Roig et al. plot about
6 S/cm in their Fig. 6(e). Their analytic Berry curvature, Eq. (29), gives values of that size.
We trace the difference between Eq. (29) and the sum that the programs evaluate to the prefactor
that Roig et al. print in their Eq. (27) and to the terms that they leave out of their Eq. (29).
The whole analysis is ours, of 2026-11-02, and nobody else has confirmed it: a statement below
that ends with (ours) has no support but our derivation or our runs, and only a statement with a
citation is in print.

## What Roig et al. print

Roig et al. describe a crystal with two magnetic atoms in the cell, in RuO₂ the two Ru atoms, by
one orbital on each atom with both spins: four states. Their Hamiltonian at the wave vector
$\mathbf k$ is

$$H=\varepsilon_{0,\mathbf k}+t_{x,\mathbf k}\,\tau_x+t_{z,\mathbf k}\,\tau_z+\tau_y\,\boldsymbol\lambda_{\mathbf k}\cdot\boldsymbol\sigma+\tau_z\,\mathbf J\cdot\boldsymbol\sigma$$

(Roig et al. 2024, p. 3, Eq. (1)). The Pauli matrices $\tau_i$ act on the two atoms and the Pauli
matrices $\sigma_i$ on the spin. The energy $\varepsilon_{0,\mathbf k}$ is the same on both atoms.
The function $t_{x,\mathbf k}$ collects the hopping amplitudes between the two atoms, and
$t_{z,\mathbf k}$ those between an atom and its copies in other cells. The vector
$\boldsymbol\lambda_{\mathbf k}$ is the spin-orbit coupling, the coupling between the spin of an
electron and its motion. The vector $\mathbf J$ is the magnetic order: the two atoms carry
opposite moments parallel to $\mathbf J$ (Roig et al. 2024, p. 3, the two paragraphs after
Eq. (1)). We build $H(\mathbf k)$ from hopping amplitudes in
[About symmetric tight-binding models](#explanation-tight-binding-models).

For RuO₂, Roig et al. take one $d_{xy}$ orbital on each Ru atom (Roig et al. 2024, p. 5). In the
table we give their functions of $\mathbf k$ (Roig et al. 2024, p. 5, Eqs. (5) and (6); p. 4,
Eq. (3)) and, in the last three columns, the parity of each function when one component of
$\mathbf k$ changes sign. We read the parities from the printed forms (ours). We read $k_x$, $k_y$
and $k_z$ as the components of the wave vector times the lattice constants $a$, $a$ and $c$ of
the tetragonal cell, pure numbers (ours), and from here on we drop the subscript $\mathbf k$.

| function | form for RuO₂ | $k_x\to-k_x$ | $k_y\to-k_y$ | $k_z\to-k_z$ |
|---|---|---|---|---|
| $\varepsilon_0$ | $t_1(\cos k_x+\cos k_y)-\mu+t_2\cos k_z+t_3\cos k_x\cos k_y+t_4(\cos k_x+\cos k_y)\cos k_z+t_5\cos k_x\cos k_y\cos k_z$ | even | even | even |
| $t_x$ | $t_8\cos\frac{k_x}{2}\cos\frac{k_y}{2}\cos\frac{k_z}{2}$ | even | even | even |
| $t_z$ | $t_6\sin k_x\sin k_y+t_7\sin k_x\sin k_y\cos k_z$ | odd | odd | even |
| $\lambda_x$ | $\lambda\sin\frac{k_z}{2}\sin\frac{k_x}{2}\cos\frac{k_y}{2}$ | odd | even | odd |
| $\lambda_y$ | $-\lambda\sin\frac{k_z}{2}\sin\frac{k_y}{2}\cos\frac{k_x}{2}$ | even | odd | odd |

The function $t_z$ is odd in $k_x$ and in $k_y$; we use this row in Statement 2. In their Eq. (3)
Roig et al. give a third component, $\lambda_z$, with a strength of its own. In the captions of
Fig. 5 and Fig. 6 they name one strength, $\lambda$, and we set $\lambda_z=0$ (ours). The values
are
$t_1,\dots,t_8=-0.05,\ 0.7,\ 0.5,\ -0.15,\ -0.4,\ -0.6,\ 0.3,\ 1.7$ eV and $\mu=0.25$ eV
(Roig et al. 2024, p. 15, Table V), $J=0.2$ eV and $\lambda=0.1$ eV (Roig et al. 2024, p. 9,
caption of Fig. 5), and the temperature $T=0.01$, in eV as all their energies (Roig et al. 2024,
p. 10, caption of Fig. 6; p. 5).

A band $n$ is one of the four eigenvalues of $H$ as a function of $\mathbf k$, with the eigenstate
$|\psi_n\rangle$ and the projector $P_n=|\psi_n\rangle\langle\psi_n|$. The Berry curvature of a
band is built from the derivatives of its eigenstate with respect to $\mathbf k$; we introduce it in
[About Berry curvature and the anomalous Hall conductivity](#explanation-berry-curvature). With
$\partial_i=\partial/\partial k_i$, Roig et al. define it as

$$\Omega_{n,ij}=-2\,\mathrm{Im}\,\mathrm{Tr}\big[(\partial_iP_n)(1-P_n)(\partial_jP_n)\big]$$

(Roig et al. 2024, p. 8, Eq. (25) and the sentence after it), and they compute the anomalous Hall
conductivity as

$$\sigma_{ij}=-\frac{e^2}{\hbar}\int_{\rm BZ}\frac{d\mathbf k}{(2\pi)^3}\sum_nf_n(\mathbf k)\,\Omega_{n,ij}$$

(Roig et al. 2024, p. 9, Eq. (28)). Here $f_n=f(E_n)$ is the Fermi-Dirac occupation of band $n$,
with $f(E)=1/(e^{E/T}+1)$ and $E_n$ the eigenvalue of $H$: $\varepsilon_0$ already holds $-\mu$,
so we put the Fermi level at zero energy, as `resources/ruo2-runs/roig_check.py` does (ours). BZ
is the Brillouin zone, in which each component of $\mathbf k$ runs over one interval of length
$2\pi$. $H$ itself does not have this period: a step of $2\pi$ in one component reverses the
signs of $t_x$, $\lambda_x$ and $\lambda_y$, which hold $k_x/2$, $k_y/2$ and $k_z/2$, and turns
$H$ into $\tau_zH\tau_z$. The band energies and the Berry curvature are the same for $H$ and
$\tau_zH\tau_z$, since $\tau_z$ is unitary and does not depend on $\mathbf k$, so the summand has
the period $2\pi$ (ours).

For $\mathbf J=(J,0,0)$ (Roig et al. 2024, p. 8), Roig et al. label the four bands by
$\alpha=\pm$ and $\beta=\pm$ and print the Berry curvature to linear order in the spin-orbit
coupling,

$$\begin{aligned}
\Omega_{\alpha,\beta,ij}=\frac{1}{E_{\alpha,\beta}^3}\sum_{m,n=i,j}\varepsilon_{mn}\Big[&(J+\beta\,t_{z,\mathbf k})\,\partial_m\lambda_{x,\mathbf k}\,\partial_nt_{x,\mathbf k}\\
&+\beta\,t_{x,\mathbf k}\,\partial_mt_{z,\mathbf k}\,\partial_n\lambda_{x,\mathbf k}+\beta\,\lambda_{x,\mathbf k}\,\partial_mt_{x,\mathbf k}\,\partial_nt_{z,\mathbf k}\Big]
\end{aligned}$$

with $\varepsilon_{mn}$ the antisymmetric tensor (Roig et al. 2024, p. 9, Eq. (27)). For RuO₂ they
print

$$\Omega_{\alpha,\beta,xz}=\frac{1}{8E_{\alpha,\beta}^3}\,\lambda\,t_8\,J\cos^2\!\Big(\frac{k_y}{2}\Big)(\cos k_z-\cos k_x)$$

and write that this form includes only the terms that do not average to zero in the integral of
their Eq. (28) (Roig et al. 2024, p. 9, Eq. (29)). The band energies $E_{\alpha,\beta}$ are those
of their Eq. (4) (Roig et al. 2024, p. 4); without spin-orbit coupling they write them as
$E_{\alpha,\beta}=\alpha\sqrt{t_x^2+(J+\beta\,t_z)^2}$ (Roig et al. 2024, p. 9). In the second form
they leave out $\varepsilon_0$, and we read the $E_{\alpha,\beta}$ in $1/E_{\alpha,\beta}^3$ in the
same way, as the band energy measured from $\varepsilon_0$ (ours).

Roig et al. plot the curvature of Eq. (29) in Fig. 5 (Roig et al. 2024, p. 9, caption of Fig. 5),
and in Fig. 6 the conductivity against $\lambda$ at $J=0.2$ on $201^3$ points of $\mathbf k$,
panel (e), and against $J$ at $\lambda=0.1$ on $401^3$ points, panel (f) (Roig et al. 2024, p. 10,
caption of Fig. 6). On the solid curve of Fig. 6(e) we read about 6 S/cm at $\lambda=0.1$ eV
(ours, from the plot on p. 10).

## The Berry curvature without an expansion in the spin-orbit coupling

Roig et al. keep in Eq. (27) the component of the spin-orbit coupling along $\mathbf J$, which is
$\lambda_x$ (Roig et al. 2024, p. 9). We keep the same component, set $\lambda_y=\lambda_z=0$, and
derive the Berry curvature of $H$ from Eq. (25) without expanding in $\lambda_x$. For two
functions $A$ and $B$ of $\mathbf k$ we write

$$\epsilon(A,B)=\partial_xA\,\partial_zB-\partial_zA\,\partial_xB .$$

::: statement Statement 1 (the prefactor is $1/(2E^3)$)
Let $\mathbf J=(J,0,0)$ and $\boldsymbol\lambda=(\lambda_x,0,0)$. Then $H$ commutes with
$\sigma_x$, and on the states with $\sigma_x=s$, $s=\pm1$, it is the $2\times2$ matrix

$$H_s=\varepsilon_0+\mathbf d_s\cdot\boldsymbol\tau,\qquad \mathbf d_s=\big(t_x,\ s\,\lambda_x,\ t_z+sJ\big).$$

Its two bands have the energies $\varepsilon_0+E$ with $E=\alpha|\mathbf d_s|$, $\alpha=\pm1$, and
the Berry curvature

$$\Omega_{\alpha,s,xz}=\frac{1}{2E^3}\Big[(J+s\,t_z)\,\epsilon(\lambda_x,t_x)+s\,t_x\,\epsilon(t_z,\lambda_x)+s\,\lambda_x\,\epsilon(t_x,t_z)\Big].$$

The bracket is the bracket of Roig et al.'s Eq. (27) for $(i,j)=(x,z)$ with $\beta=s$. The
prefactor is half of the $1/E_{\alpha,\beta}^3$ that they print. The formula holds for
$\lambda_x$ of any size (ours).
:::

::: derivation
We reduce $H$ to two $2\times2$ matrices, derive the Berry curvature of a $2\times2$ matrix from
Eq. (25), and insert $\mathbf d_s$.

*The two matrices.* With $\mathbf J=(J,0,0)$ and $\boldsymbol\lambda=(\lambda_x,0,0)$, every term
of $H$ contains the unit matrix or $\sigma_x$ in spin, so $[H,\sigma_x]=0$. On a state with
$\sigma_x=s$,

$$\begin{aligned}
\tau_y\,\lambda_x\,\sigma_x&\to s\,\lambda_x\,\tau_y,\\
\tau_z\,J\,\sigma_x&\to s\,J\,\tau_z,\\
H&\to\varepsilon_0+t_x\,\tau_x+s\,\lambda_x\,\tau_y+(t_z+sJ)\,\tau_z=\varepsilon_0+\mathbf d_s\cdot\boldsymbol\tau .
\end{aligned}$$

At $\lambda_x=0$, $|\mathbf d_s|^2=t_x^2+(J+s\,t_z)^2$, the energies that Roig et al. print without
spin-orbit coupling (Roig et al. 2024, p. 9) with $\beta=s$.

*The curvature of a $2\times2$ matrix.* Let $H=\varepsilon_0+\mathbf d\cdot\boldsymbol\tau$ with a
real vector $\mathbf d(\mathbf k)$ and $\hat{\mathbf d}=\mathbf d/|\mathbf d|$. Since
$(\hat{\mathbf d}\cdot\boldsymbol\tau)^2=1$, the projector onto the band with energy
$\varepsilon_0+\alpha|\mathbf d|$ is $P=\tfrac12(1+\alpha\,\hat{\mathbf d}\cdot\boldsymbol\tau)$. We
write $\mathbf a=\partial_x\hat{\mathbf d}$ and $\mathbf b=\partial_z\hat{\mathbf d}$, so that
$\partial_xP=\tfrac{\alpha}{2}\,\mathbf a\cdot\boldsymbol\tau$ and
$\partial_zP=\tfrac{\alpha}{2}\,\mathbf b\cdot\boldsymbol\tau$, and we use
$\mathrm{Tr}(\tau_a\tau_b)=2\delta_{ab}$ and $\mathrm{Tr}(\tau_a\tau_b\tau_c)=2i\epsilon_{abc}$:

$$\begin{aligned}
\mathrm{Tr}\big[(\partial_xP)(1-P)(\partial_zP)\big]
&=\frac18\,\mathrm{Tr}\big[(\mathbf a\cdot\boldsymbol\tau)\,(1-\alpha\,\hat{\mathbf d}\cdot\boldsymbol\tau)\,(\mathbf b\cdot\boldsymbol\tau)\big]&&\text{with }\alpha^2=1\\
&=\frac14\,\mathbf a\cdot\mathbf b-\frac{i\alpha}{4}\,\mathbf a\cdot(\hat{\mathbf d}\times\mathbf b),\\
\Omega_{\alpha,xz}&=-2\,\mathrm{Im}\,\mathrm{Tr}\big[(\partial_xP)(1-P)(\partial_zP)\big]&&\text{Eq. (25)}\\
&=\frac{\alpha}{2}\,\mathbf a\cdot(\hat{\mathbf d}\times\mathbf b)\\
&=-\frac{\alpha}{2}\,\hat{\mathbf d}\cdot\big(\partial_x\hat{\mathbf d}\times\partial_z\hat{\mathbf d}\big)\\
&=-\frac{\alpha}{2|\mathbf d|^3}\,\mathbf d\cdot\big(\partial_x\mathbf d\times\partial_z\mathbf d\big)&&\text{see below}\\
&=-\frac{1}{2E^3}\,\mathbf d\cdot\big(\partial_x\mathbf d\times\partial_z\mathbf d\big)&&\text{with }E=\alpha|\mathbf d|,\ E^3=\alpha|\mathbf d|^3 .
\end{aligned}$$

In the step marked "see below",
$\partial\hat{\mathbf d}=\partial\mathbf d/|\mathbf d|-\mathbf d\,(\mathbf d\cdot\partial\mathbf d)/|\mathbf d|^3$,
and the second part, which is parallel to $\mathbf d$, drops out of the triple product. The factor
$\tfrac12$ of the result comes from the two factors $\tfrac12$ of $\partial_xP$ and $\partial_zP$,
the factor $\tfrac12$ of $1-P$, the factor 2 of the trace and the factor 2 of Eq. (25).

*The triple product for $\mathbf d_s$.* With
$\partial\mathbf d_s=(\partial t_x,\ s\,\partial\lambda_x,\ \partial t_z)$, we expand the
determinant with the rows $\mathbf d_s$, $\partial_x\mathbf d_s$, $\partial_z\mathbf d_s$ along its
first row, and then use $\epsilon(A,B)=-\epsilon(B,A)$ and $s^2=1$:

$$\begin{aligned}
\mathbf d_s\cdot\big(\partial_x\mathbf d_s\times\partial_z\mathbf d_s\big)
&=t_x\,s\,\epsilon(\lambda_x,t_z)-s\,\lambda_x\,\epsilon(t_x,t_z)+(t_z+sJ)\,s\,\epsilon(t_x,\lambda_x)\\
&=-\Big[(J+s\,t_z)\,\epsilon(\lambda_x,t_x)+s\,t_x\,\epsilon(t_z,\lambda_x)+s\,\lambda_x\,\epsilon(t_x,t_z)\Big] .
\end{aligned}$$

Inserting this into the last line of the previous block gives the formula of the statement.

*The bracket of Eq. (27).* For $(i,j)=(x,z)$ and $\varepsilon_{xz}=-\varepsilon_{zx}=1$,

$$\sum_{m,n=x,z}\varepsilon_{mn}\,\partial_mA\,\partial_nB=\partial_xA\,\partial_zB-\partial_zA\,\partial_xB=\epsilon(A,B),$$

so the three terms of Eq. (27) are the three terms of our bracket with $\beta=s$. The sign
$\varepsilon_{xz}=+1$ is the sign of Roig et al.'s own Eq. (29), which equals
$J\,\epsilon(\lambda_x,t_x)/E^3$ with this sign, as we derive under Statement 2.

*A check on numbers.* At six random $\mathbf k$, with $J=0.2$ and $\lambda=0.1$, we computed the
Berry curvature of each of the four bands from the eigenvectors of the $4\times4$ matrix $H$ with
$\lambda_y=0$. The formula of the statement agrees with it to a relative difference of
$2.2\times10^{-15}$, and the formula with the prefactor $1/E^3$ is twice as large at every point
(ours; `resources/ruo2-runs/roig-check/pointwise_out.txt`).
:::

## The terms that Roig et al. leave out of Eq. (29)

Roig et al. write that Eq. (29) includes only the terms that do not average to zero in the
integral over the Brillouin zone (Roig et al. 2024, p. 9). We split the
bracket of Statement 1 into the term with $J$ and the rest, $J\,g_J+s\,G$, with

$$g_J=\epsilon(\lambda_x,t_x),\qquad G=t_z\,\epsilon(\lambda_x,t_x)+t_x\,\epsilon(t_z,\lambda_x)+\lambda_x\,\epsilon(t_x,t_z),$$

and we collect the occupations and the factor $1/(2E^3)$ of the two bands with $\sigma_x=s$ in the
weight

$$W_s(\mathbf k)=\sum_{\alpha=\pm1}\frac{f\big(\varepsilon_0+\alpha|\mathbf d_s|\big)}{2\,\big(\alpha|\mathbf d_s|\big)^3},$$

where $f$ is the Fermi-Dirac function.

::: statement Statement 2 (the terms left out of Eq. (29) do not integrate to zero)
For the functions of RuO₂, $g_J=\tfrac18\,\lambda\,t_8\cos^2\tfrac{k_y}{2}\,(\cos k_z-\cos k_x)$, so
Roig et al.'s Eq. (29) is the term $J\,g_J$ of the bracket with their prefactor $1/E^3$. With the
curvature of Statement 1, their Eq. (28) becomes

$$\sigma_{xz}=-\frac{e^2}{\hbar}\int_{\rm BZ}\frac{d\mathbf k}{(2\pi)^3}\Big[\underbrace{J\,g_J\,(W_++W_-)}_{\text{the term of Eq. (29)}}+\underbrace{G\,(W_+-W_-)}_{\text{the terms left out}}\Big].$$

The function $G$ is odd in $k_x$ and in $k_y$. The difference $W_+-W_-$ is odd in $k_x$ and in
$k_y$ too, because $W_s(-k_x,k_y,k_z)=W_{-s}(k_x,k_y,k_z)$ and
$W_s(k_x,-k_y,k_z)=W_{-s}(k_x,k_y,k_z)$. Their product is even in each component of $\mathbf k$,
and parity does not make its integral vanish. To first order in $J$ and in $\lambda$, the product
is of the order $J\lambda$, the order of the term that Roig et al. keep in Eq. (29) (ours).
:::

::: derivation
We compute $g_J$, sum the curvature of Statement 1 over the four bands, and find the parities of
$G$ and of $W_s$ from the table of the first section.

*The term of Eq. (29).* The derivatives are
$\partial_x\lambda_x=\tfrac{\lambda}{2}\sin\tfrac{k_z}{2}\cos\tfrac{k_x}{2}\cos\tfrac{k_y}{2}$,
$\partial_z\lambda_x=\tfrac{\lambda}{2}\cos\tfrac{k_z}{2}\sin\tfrac{k_x}{2}\cos\tfrac{k_y}{2}$,
$\partial_xt_x=-\tfrac{t_8}{2}\sin\tfrac{k_x}{2}\cos\tfrac{k_y}{2}\cos\tfrac{k_z}{2}$ and
$\partial_zt_x=-\tfrac{t_8}{2}\cos\tfrac{k_x}{2}\cos\tfrac{k_y}{2}\sin\tfrac{k_z}{2}$, so

$$\begin{aligned}
g_J&=\partial_x\lambda_x\,\partial_zt_x-\partial_z\lambda_x\,\partial_xt_x\\
&=-\frac{\lambda\,t_8}{4}\cos^2\frac{k_y}{2}\Big[\sin^2\frac{k_z}{2}\cos^2\frac{k_x}{2}-\cos^2\frac{k_z}{2}\sin^2\frac{k_x}{2}\Big]\\
&=-\frac{\lambda\,t_8}{4}\cos^2\frac{k_y}{2}\cdot\frac{(1-\cos k_z)(1+\cos k_x)-(1+\cos k_z)(1-\cos k_x)}{4}\\
&=\frac{\lambda\,t_8}{8}\cos^2\frac{k_y}{2}\,(\cos k_z-\cos k_x) .
\end{aligned}$$

Eq. (29) is $J\,g_J/E^3$.

*The sum over the four bands.* The band $(\alpha,s)$ has the occupation
$f(\varepsilon_0+\alpha|\mathbf d_s|)$ and the curvature of Statement 1, so

$$\begin{aligned}
\sum_{s=\pm1}\sum_{\alpha=\pm1}f\,\Omega_{\alpha,s,xz}
&=\sum_{s=\pm1}\big[J\,g_J+s\,G\big]\,W_s\\
&=J\,g_J\,(W_++W_-)+G\,(W_+-W_-) .
\end{aligned}$$

*The parity of $G$.* A derivative $\partial_x$ reverses the parity in $k_x$, and each term of
$\epsilon(A,B)$ holds one $\partial_x$ and one $\partial_z$. With $P_A=\pm1$ for the parity of $A$
in one component, $\epsilon(A,B)$ therefore has the parity $-P_AP_B$ in $k_x$, $-P_AP_B$ in $k_z$
and $+P_AP_B$ in $k_y$. From the table of the first section:

| | $k_x\to-k_x$ | $k_y\to-k_y$ | $k_z\to-k_z$ |
|---|---|---|---|
| $g_J=\epsilon(\lambda_x,t_x)$ | even | even | even |
| $t_z\,\epsilon(\lambda_x,t_x)$ | odd | odd | even |
| $t_x\,\epsilon(t_z,\lambda_x)$ | odd | odd | even |
| $\lambda_x\,\epsilon(t_x,t_z)$ | odd | odd | even |

Each of the three terms of $G$ is odd in $k_x$ and in $k_y$.

*The parity of $W_s$.* Under $k_x\to-k_x$, the functions $\varepsilon_0$, $t_x$ and $\lambda_x^2$
keep their values and $t_z$ changes sign, so

$$\begin{aligned}
|\mathbf d_s|^2=t_x^2+\lambda_x^2+(t_z+sJ)^2\ &\to\ t_x^2+\lambda_x^2+(-t_z+sJ)^2\\
&=t_x^2+\lambda_x^2+(t_z-sJ)^2\\
&=|\mathbf d_{-s}|^2,\\
W_s(-k_x,k_y,k_z)&=W_{-s}(k_x,k_y,k_z) .
\end{aligned}$$

The same holds under $k_y\to-k_y$, and $W_s$ keeps its value under $k_z\to-k_z$. So $W_+-W_-$ is
odd in $k_x$, odd in $k_y$ and even in $k_z$, and $G\,(W_+-W_-)$ is even in all three. At five
random $\mathbf k$ the numbers have these parities
(ours; `resources/ruo2-runs/roig-check/w2_out.txt`).

*The order in $J$ and $\lambda$.* $W_s$ depends on $s$ only through
$|\mathbf d_s|^2=D+2sJt_z$ with $D=t_x^2+\lambda_x^2+t_z^2+J^2$. To first order in $J\,t_z$,

$$W_+-W_-=4\,J\,t_z\,\frac{\partial W}{\partial|\mathbf d|^2}\bigg|_{|\mathbf d|^2=D},$$

and $G$ is linear in $\lambda$, so $G\,(W_+-W_-)$ is of the order $J\lambda$, as $J\,g_J$ is. The
weights of the two values of $s$ are equal only where $J=0$ or $t_z=0$. If we replace both $W_s$ by
their mean $\tfrac12(W_++W_-)$, each of the three terms of $G$ sums to 0.0000 S/cm on the mesh of
the next section (ours; `resources/ruo2-runs/roig-check/w1_201.txt`, the rows `z_nav`, `x_nav`,
`l_nav`).
:::

## The numbers

We evaluate Eq. (28) for the values of the first section on a mesh of $N^3$ points
$k_i=2\pi\,(n_i-(N-1)/2)/N$, $n_i=0,\dots,N-1$, with $N=201$. With $k_i$ a pure number, the two
derivatives $\partial_x$ and $\partial_z$ in the curvature carry the factors $a$ and $c$, and the
integral $\int d\mathbf k/(2\pi)^3$ is
$1/(a^2c)$ times the mean over the mesh, so

$$\sigma_{xz}=-\frac{e^2}{\hbar}\,\frac1a\,\Big\langle\sum_nf_n\,\Omega_{n,xz}\Big\rangle_{\text{mesh}}$$

with $e^2/\hbar=2.434\times10^{-4}$ S and $a=4.4968$ Å (ours). In the table, each row is one
choice of the curvature in this sum, and the three columns of numbers are $\sigma_{xz}$ in S/cm at
three values of $J$, all at $\lambda=0.1$ eV and $T=0.01$ eV. In each row with Eq. (29) or
Eq. (27) we name the energy $E$ that we put in $1/E^3$ and in the occupation $f(\varepsilon_0+E)$.
In the last two rows we compute the curvature of the
four bands from the eigenvectors of the $4\times4$ matrix $H$, with no analytic formula. In the
last column we name the file in `resources/ruo2-runs/roig-check/` that holds the numbers, and we
put a dash where we did not run an evaluation. Every row but the first is ours.

| curvature in the sum | $J=0.12$ | $J=0.2$ | $J=0.3$ | where |
|---|---|---|---|---|
| Roig et al., Fig. 6(e) at $\lambda=0.1$ and Fig. 6(f), read from the plots | about −75 | about 6 in (e), about 5 in (f) | about 31 | Roig et al. 2024, p. 10 |
| Eq. (29) as printed, energies of Eq. (4) | −75.23 | 4.54 | 30.99 | `sweeps29.txt` |
| the same on $401^3$ points, the mesh of Fig. 6(f) | −77.53 | 4.54 | 30.99 | `j401.txt` |
| Eq. (29) as printed, energies of Eq. (4) at $\lambda=0$ | −152.29 | 6.54 | 32.60 | `sweeps29.txt` |
| Eq. (29) as printed, $E=\alpha\lvert\mathbf d_s\rvert$ | – | 6.10 | – | `extra_out.txt` |
| Eq. (29) with the prefactor $1/(2E^3)$, $E=\alpha\lvert\mathbf d_s\rvert$ | – | 3.05 | – | `w1_201.txt`, row `J` |
| Eq. (27) as printed: all terms, prefactor $1/E^3$, $E=\alpha\lvert\mathbf d_s\rvert$ | – | 55.09 | – | `num_201.txt`, `eq27` |
| Statement 1: all terms, prefactor $1/(2E^3)$ | −7.70 | 27.55 | 34.90 | `num_201.txt`, `extra_out.txt`, `corr` |
| of this, the terms left out of Eq. (29) | – | 24.50 | – | `w1_201.txt`, row `dropped` |
| four bands of $H$ with $\lambda_y=0$ | −7.70 | 27.55 | 34.90 | `num_201.txt`, `extra_out.txt`, `exact_nly` |
| four bands of $H$ with $\lambda_x$ and $\lambda_y$ | −6.68 | 27.56 | 35.09 | `num_201.txt`, `extra_out.txt`, `exact` |

We find five things in the table (ours).

- With Eq. (29) as printed and the energies of Eq. (4) we get the values of Fig. 6(f) at all
  three $J$: −75.23, 4.54 and 30.99 S/cm where we read about −75, 5 and 31, the minimum at
  $J=0.12$ included. From this agreement we conclude that Roig et al. computed Fig. 6(f) from
  Eq. (29). It does not single out the energies of Eq. (4): for $E=\alpha|\mathbf d_s|$ we have
  no stored value at $J=0.12$ and $J=0.3$.
- For Fig. 6(e) we get the size and not the two curves. Roig et al. assign the solid curve to the
  energies of Eq. (4) and the dashed curve to those energies at $\lambda\to0$ (Roig et al. 2024,
  p. 9; legend of Fig. 6(e), p. 10). At $\lambda=0.1$ we read about 6.1 S/cm on the solid curve
  and about 5.4 S/cm on the dashed one, and with these two choices we get 4.54 and 6.54 S/cm: our
  two values lie in the opposite order to the two curves. With $E=\alpha|\mathbf d_s|$, which
  holds $\lambda_x$ and not $\lambda_y$ and which Roig et al. do not name, we get 6.10 S/cm,
  which equals our reading of the solid curve at this one $\lambda$. For Fig. 6(e) we therefore conclude only that Eq. (29) gives values
  of the plotted size, 4.5 to 6.5 S/cm.
- The formula of Statement 1 equals the sum over the four bands with $\lambda_y=0$ in every
  printed digit, at all three $J$. Putting $\lambda_y$ back changes the sum by 0.01 S/cm at
  $J=0.2$ and by 1.0 S/cm at $J=0.12$.
- The sum over the four bands is 27.56 S/cm at $J=0.2$, which is 4.2 to 6.1 times the three
  values that we get with Eq. (29). At $J=0.12$ the sum is −6.68 S/cm, where we get −75 S/cm with
  Eq. (29).
- Neither difference alone closes the gap. With the prefactor $1/(2E^3)$ and the one term of
  Eq. (29) we get 3.05 S/cm; with all terms and the prefactor $1/E^3$ we get 55.09 S/cm, twice
  the sum over the four bands. The terms that Roig et al. leave out of Eq. (29) contribute 24.50
  of 27.55 S/cm, 89%.

The last row is the sum that `kubo.responses` and BerryTools evaluate. The script
`resources/ruo2-runs/roig_check.py` builds $H$ from the printed functions, without symresp, and
computes this row on any mesh. With $N=81$ it prints 28.08 S/cm, where `kubo.responses` returns
28.11 S/cm on the same mesh in step 7 of
[RuO₂: from the name of the material to a Hall conductivity](#tutorial-ruo2). The lattice constant
is 4.4968 Å in the script and 4.492 Å in the structure file of the tutorial, and $\sigma_{xz}$ is
proportional to $1/a$: $28.08\times4.4968/4.492=28.11$ (ours).

## What the analysis leaves open

- Nobody outside this project has checked Statement 1, Statement 2 or the runs.
- We do not reproduce the two curves of Fig. 6(e), and we do not know which energy and which
  occupation Roig et al. used for them.
- We found no lattice constant in the paper (ours, from a search of its text). The script uses
  $a=4.4968$ Å, and every number of the table is proportional to $1/a$.
- We set $\lambda_z=0$. A value of $\lambda_z$ other than zero adds terms to $H$ that this page
  does not treat.
- Roig et al. quote $\sigma_{xz}=36.4$ S/cm for RuO₂ from a first-principles calculation
  (Roig et al. 2024, p. 9). A model with four states need not reproduce that value, so its
  distance from 6 or from 28 S/cm tests neither formula (ours).

## Sources

- M. Roig, A. Kreisel, Y. Yu, B. M. Andersen and D. F. Agterberg, "Minimal models for
  altermagnetism", Physical Review B 110, 144412 (2024);
  `literature/Roig_2024_Minimal-models-altermagnetism.pdf`. The journal prints page $n$ as
  144412-$n$.
- Our case study of 2026-11-02, Section 8: `notes/_source/magnetictb/content.html` at commit
  `50030ba` of this repository.
- Our scripts and their stored output: `resources/ruo2-runs/roig_check.py` and the folder
  `resources/ruo2-runs/roig-check/`.
