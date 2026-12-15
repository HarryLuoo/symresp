# About the symmetry of a magnetic crystal

We define what `crystal.symmetry` returns for a crystal with magnetic moments: its symmetry operations, the type of its magnetic space group, the orbits of its atoms and the site-symmetry group of an atom. We also derive the rule by which an operation changes a magnetic moment. RuO₂ with moments along $x$, the crystal of step 4 of [RuO₂: from the name of the material to a Hall conductivity](#tutorial-ruo2), is the example.

## A symmetry operation maps the crystal onto itself

A crystal is a pattern of atoms that repeats in three independent directions: a translation by $n_1\mathbf a_1+n_2\mathbf a_2+n_3\mathbf a_3$, with integers $n_1,n_2,n_3$ and the three lattice vectors $\mathbf a_1,\mathbf a_2,\mathbf a_3$ of the cell, maps the pattern onto itself (Souvignier 2016, p. 22, Section 1.3.2). We call such a translation a lattice translation. Rotations and reflections can also map the pattern onto itself.

::: statement Statement 1 (symmetry operation)
A symmetry operation $g$ of a crystal is a mapping of space that preserves distances and angles and maps the crystal onto itself. It moves the point at $\mathbf r$ to

$$g\,\mathbf r=R_g\,\mathbf r+\mathbf t_g ,$$

with $R_g$ a $3\times3$ matrix, the rotation or reflection of $g$, and $\mathbf t_g$ a vector, the translation of $g$. The symmetry operations of a crystal form a group, the space group of the crystal (Souvignier 2016, p. 22).
:::

Souvignier writes the pair as $(\boldsymbol W,\boldsymbol w)$, and Zhang et al. write it as $\{R\mid\mathbf t\}$ (Zhang et al. 2022, p. 3). Since $g$ preserves distances and angles, $R_g$ is an orthogonal matrix and $\det R_g=\pm1$: $+1$ for a rotation, and $-1$ for a reflection, for the inversion $R_g=-1$, and for a rotation combined with the inversion (ours).

The space group contains every lattice translation, so it has infinitely many operations. The operations $(R_g,\mathbf t_g+\mathbf t)$, with $\mathbf t$ running over the lattice translations, share one matrix $R_g$, and crystallographers list one operation of each such set, with the components of $\mathbf t_g$ along the lattice vectors between 0 and 1 (Souvignier 2016, p. 30). By the number of operations of a group we mean the number of these sets. The space group of the atoms of RuO₂, $P4_2/mnm$ (number 136), has 16 operations in this count (ours; step 2 of the tutorial).

## Time reversal reverses a magnetic moment

The magnetic moment $\mathbf m$ of an atom comes from the angular momenta of its electrons: the orbital angular momentum $\mathbf L=\mathbf x\times\mathbf p$ and the spin $\mathbf S$ each contribute a moment proportional to themselves. In a crystal with magnetic order, the moments of the atoms have fixed directions, and the arrangement of the moments repeats with the lattice (ours). Time reversal, which we write $T$, replaces the time $t$ by $-t$. It leaves every position unchanged and reverses every momentum (Ascencio 2026b, slide 6; Zhang et al. 2022, p. 12). It therefore reverses $\mathbf L$ and $\mathbf S$ (Ascencio 2026b, slide 7), and with them every magnetic moment (Liu et al. 2023, p. 2).

::: statement Statement 2 (the image of a magnetic moment)
An operation $g$ moves an atom from $\mathbf r$ to $R_g\mathbf r+\mathbf t_g$ and changes its magnetic moment $\mathbf m$ to

$$g\,\mathbf m=(\det R_g)\,(-1)^{\theta_g}\,R_g\,\mathbf m ,$$

where $\theta_g=1$ if $g$ includes time reversal and $\theta_g=0$ if it does not (spglib documentation, "Flags to control action of magnetic symmetry operations").
:::

::: derivation
We apply $g$ to $\mathbf L=\mathbf x\times\mathbf p$, with $\mathbf x$ measured from the nucleus of the atom. The matrix $R_g$ turns both vectors, and time reversal changes the sign of $\mathbf p$ alone. For an orthogonal matrix $R$ and two vectors $\mathbf a$ and $\mathbf b$, $(R\mathbf a)\times(R\mathbf b)=(\det R)\,R\,(\mathbf a\times\mathbf b)$, so

$$\begin{aligned}
\mathbf x\times\mathbf p\;\mapsto\;&(R_g\mathbf x)\times\big((-1)^{\theta_g}R_g\,\mathbf p\big)\\
=\;&(\det R_g)\,(-1)^{\theta_g}\,R_g\,(\mathbf x\times\mathbf p) .
\end{aligned}$$

The translation $\mathbf t_g$ moves the nucleus and the electron by the same vector, so it does not change $\mathbf x$. The spin is an angular momentum and changes as $\mathbf L$ does (ours).
:::

The factor $\det R_g$ makes a moment change differently from a position. The inversion sends $\mathbf r$ to $-\mathbf r$ and leaves $\mathbf m$ unchanged. The mirror $R_g=\mathrm{diag}(1,1,-1)$ keeps $m_z$, the component normal to the mirror plane, and reverses $m_x$ and $m_y$ (ours).

## The magnetic space group and its four types

::: statement Statement 3 (magnetic space group)
The magnetic space group of a crystal is the set of all operations $g$, with or without time reversal, that map every atom onto an atom of the same element with the same magnetic moment: if the atom at $\mathbf r$ carries the moment $\mathbf m$, the atom at $g\,\mathbf r$ carries the moment $g\,\mathbf m$ of Statement 2.
:::

Zhang et al. describe the operations of a magnetic space group as combinations of space-group operations and time reversal (Zhang et al. 2022, p. 1). The condition on the atoms and the moments is our wording of the test that `crystal.symmetry` applies (ours). A program tests the condition within a tolerance; [spglib](#reference-spglib) gives the tolerance that the tool uses.

There are 1651 magnetic space groups in three dimensions, and Liu et al. divide them into four types by the way in which time reversal enters (Liu et al. 2023, p. 2). In the table, $G$ is a space group, whose operations do not include time reversal, and $TG$ is the set of the operations of $G$, each combined with time reversal. The last column gives the magnetic order that a group of the type can describe, as Liu et al. state it. An order is ferromagnetic if the moments of a cell add to a nonzero vector, and antiferromagnetic if they add to zero (ours).

| type | the magnetic space group $M$ | number of groups | magnetic order |
|---|---|---|---|
| I | $M=G$: no operation includes time reversal | 230 | ferromagnetic or antiferromagnetic |
| II | $M=G+TG$: every operation of $G$, once without and once with time reversal | 230 | none: a crystal without moments |
| III | $M=H+T(G-H)$: $H$ holds half of the operations of $G$, and each operation of the other half is combined with time reversal | 674 | ferromagnetic or antiferromagnetic |
| IV | $M=G+T\{E\mid\mathbf t_0\}G$: every operation of $G$, once alone and once combined with time reversal and the translation by $\mathbf t_0$, half of a lattice translation | 517 | antiferromagnetic |

Two rows follow from Statement 3 in one step each (ours). A group of type II contains $T$ itself. $T$ leaves every atom in place and reverses its moment, so Statement 3 requires $\mathbf m=-\mathbf m$, and every moment is zero. Conversely, for a crystal without moments Statement 2 gives $g\,\mathbf m=0$ for $\theta_g=0$ and for $\theta_g=1$, so the group holds every operation of the space group of the atoms twice: $2\times16=32$ operations for the atoms of RuO₂ without moments. Liu et al. call the groups of type II gray (Liu et al. 2023, p. 2). A group of type IV contains $T$ combined with the translation by $\mathbf t_0$. This operation requires the moment $-\mathbf m$ on the atom at $\mathbf r+\mathbf t_0$, so the moments cancel in pairs and the order is antiferromagnetic. The atoms alone repeat with $\mathbf t_0$; the moments repeat with $2\mathbf t_0$ and not with $\mathbf t_0$, so the lattice translation of which $\mathbf t_0$ is half belongs to the crystal with its moments (ours).

The tables of Belov, Neronova and Smirnova (BNS) give each magnetic space group a number of two integers, such as 58.398 (Liu et al. 2023, p. 6). `Symmetry` holds this number and the type.

## RuO₂ with moments along x has eight operations

The cell of RuO₂ is tetragonal, with the lattice vectors along $x$, $y$ and $z$. It holds two Ru atoms, at $(0,0,0)$ and $(\tfrac12,\tfrac12,\tfrac12)$ in units of the lattice vectors, and four O atoms without moments. In step 4 of the tutorial we give the first Ru atom the moment $(1,0,0)$ and the second $(-1,0,0)$. `crystal.symmetry` returns eight operations for this crystal (ours; the Example of `crystal.symmetry` prints them, and `resources/symresp-runs/ruo2/RuO2_Jx/report.txt` holds their number and the orbits). We give one row per operation. The symbol names $R_g$: $2$ is a rotation by 180° about the named axis, $m$ a reflection in the plane normal to the named axis and $\bar1$ the inversion; a prime marks time reversal. Every $R_g$ is diagonal. The translations of rows 5 to 8 have a component along the axis of the rotation and components in the plane of the reflection, so these operations are screw rotations and glide reflections (ours; Souvignier 2016, p. 31, for the two names). The fourth column is $g\,\mathbf m$ of Statement 2 for a moment $\mathbf m=(m_x,m_y,m_z)$, and the last column is the atom at $g\,\mathbf r$ for the first Ru atom.

| operation | diagonal of $R_g$ | $\mathbf t_g$ | $g\,\mathbf m$ | the first Ru atom moves to |
|---|---|---|---|---|
| $1$ | $(1,1,1)$ | $(0,0,0)$ | $(m_x,m_y,m_z)$ | itself |
| $\bar1$ | $(-1,-1,-1)$ | $(0,0,0)$ | $(m_x,m_y,m_z)$ | itself |
| $2'$ about $z$ | $(-1,-1,1)$ | $(0,0,0)$ | $(m_x,m_y,-m_z)$ | itself |
| $m'$ normal to $z$ | $(1,1,-1)$ | $(0,0,0)$ | $(m_x,m_y,-m_z)$ | itself |
| $2'$ about $x$ | $(1,-1,-1)$ | $(\tfrac12,\tfrac12,\tfrac12)$ | $(-m_x,m_y,m_z)$ | the second Ru atom |
| $m'$ normal to $x$ | $(-1,1,1)$ | $(\tfrac12,\tfrac12,\tfrac12)$ | $(-m_x,m_y,m_z)$ | the second Ru atom |
| $2$ about $y$ | $(-1,1,-1)$ | $(\tfrac12,\tfrac12,\tfrac12)$ | $(-m_x,m_y,-m_z)$ | the second Ru atom |
| $m$ normal to $y$ | $(1,-1,1)$ | $(\tfrac12,\tfrac12,\tfrac12)$ | $(-m_x,m_y,-m_z)$ | the second Ru atom |

Every operation of the table satisfies Statement 3 for the first Ru atom, with $\mathbf m=(1,0,0)$. The operations of rows 1 to 4 return the atom to its place with the moment $(1,0,0)$. The operations of rows 5 to 8 move it onto the second Ru atom with the moment $(-1,0,0)$, which is the moment of that atom. The operations of rows 3 to 6 include time reversal, and none of the eight is $T$ alone or $T$ combined with a translation alone. The translation by $(\tfrac12,\tfrac12,\tfrac12)$ does map each Ru atom onto the other, whose moment is opposite, but it moves the O atom at $(0.306,0.306,0)$ to $(0.806,0.806,\tfrac12)$, where no atom sits, so its combination with $T$ is not a symmetry operation. The group therefore has type III: in the notation of the table of types, $G$ holds the eight operations without their time reversal, and $H$ the operations of rows 1, 2, 7 and 8. Its BNS number is 58.398 (ours; the file `resources/symresp-runs/structures/RuO2_MAGNDATA-0.607.vasp` holds the positions of the O atoms).

The space group of the atoms has 16 operations. The eight that are missing from the table exchange the $x$ and $y$ axes. They turn a moment along $x$ into a moment along $y$, which no Ru atom carries, with or without time reversal. For the measured structure, with the moments along $z$, all 16 operations remain, eight of them with time reversal; the BNS number is 136.499 (ours; step 2 of the tutorial).

## Orbits and site-symmetry groups

::: statement Statement 4 (orbit and site-symmetry group)
The orbit of an atom is the set of all atoms onto which the operations of the group map it (Ascencio 2026a, slide 3). The site-symmetry group of an atom is the set of the operations that leave the atom at its position (Ascencio 2026a, slides 5 and 6; Souvignier 2016, p. 31).
:::

Ascencio and Souvignier define both for a point and a space group. We use them for an atom and the magnetic space group (ours).

In the table of RuO₂, the operations of rows 1 to 4 form the site-symmetry group of the first Ru atom, and its orbit holds both Ru atoms. The four O atoms form one orbit, and two operations keep each of them in place (ours; `report.txt`). For both orbits, the number of atoms of the orbit in the cell times the number of operations in the site-symmetry group is 8, the number of operations of the group. The product has this value for every orbit: each operation maps the atom onto one atom of its orbit, and if $g$ maps it onto the atom $j$, the operations that map it onto $j$ are the products of $g$ with the operations of the site-symmetry group, which are equally many for every $j$ (ours).

The site-symmetry group restricts the direction of the moment. An operation $s$ of this group maps the atom onto itself, so Statement 3 requires $s\,\mathbf m=\mathbf m$. For the first Ru atom, the operations of rows 3 and 4 require $(m_x,m_y,-m_z)=(m_x,m_y,m_z)$: in this group the moment of a Ru atom lies in the $xy$ plane (ours).

MagneticTB takes one atom of each orbit, with its position and the direction of its moment (Zhang et al. 2022, p. 5), and `Symmetry` holds this list. Zhang et al. name the entry of an orbit a Wyckoff position. A Wyckoff position is a class of orbits whose points have the same site-symmetry group (Ascencio 2026a, slide 7).

## Sources

- B. Souvignier, "A general introduction to space groups", International Tables for Crystallography, Vol. A, Chapter 1.3, pp. 22–41 (2016). `literature/Souvignier_2016_Space-groups-ITA-ch1.3.pdf`.
- C. Ascencio (2026a), "Crystallographic Orbits & Wyckoff Positions", slides, unpublished. `literature/Ascencio_2026_Wyckoff-slides.pdf`. We count the title slide as slide 1.
- C. Ascencio (2026b), "Time-Reversal Symmetry and Kramer's Degeneracy", slides, unpublished. `literature/Ascencio_2026_Kramers-slides.pdf`. We count the title slide as slide 1.
- G.-B. Liu, Z. Zhang, Z.-M. Yu, Y. Yao, "MSGCorep: A package for corepresentations of magnetic space groups", arXiv:2211.10740v1 (19 November 2022). `literature/Liu_2023_MSGCorep.pdf`; we cite it by the year in the name of the file.
- Z. Zhang, Z.-M. Yu, G.-B. Liu, Y. Yao, "MagneticTB: A package for tight-binding model of magnetic and non-magnetic materials", Comput. Phys. Commun. 270, 108153 (2022). `literature/Zhang_2022_MagneticTB.pdf`, the arXiv version, whose page numbers we cite.
- spglib documentation, version 2.7.0, `spglib.readthedocs.io/en/v2.7.0`, page "Flags to control action of magnetic symmetry operations".
