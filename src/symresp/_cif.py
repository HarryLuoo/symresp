"""Read one cell of a crystal from a `.cif` or a magnetic `.mcif` file.

Both readers build the lattice with pymatgen's `Lattice.from_parameters`, so the two
formats share one Cartesian frame, the frame that `prepare_crystal` keeps.
"""
from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice
from pymatgen.io.cif import CifParser
from pymatgen.io.vasp import Poscar

_ELEMENT = re.compile(r'[A-Z][a-z]?')
_TERM = re.compile(r'([+-]?)(\d+(?:/\d+)?)?\*?([xyz])?')


def is_vasp_path(path: Path) -> bool:
    """True for VASP POSCAR/CONTCAR filenames or .vasp/.poscar suffixes (case-insensitive)."""
    upper_name = path.name.upper()
    upper_suffix = path.suffix.upper()
    return upper_name.startswith(('POSCAR', 'CONTCAR')) or upper_suffix in ('.VASP', '.POSCAR')


def is_nonmagnetic_path(path: Path) -> bool:
    """True for nonmagnetic structure formats (.cif or VASP POSCAR/CONTCAR)."""
    return path.suffix.lower() == '.cif' or is_vasp_path(path)


def read_structure(path: Path, symprec: float, mag_symprec: float):
    """Return `(lattice, frac, species, cart_moments)` for every atom of the cell in the file."""
    if path.suffix.lower() == '.mcif':
        return _read_mcif(path, symprec, mag_symprec)
    if path.suffix.lower() == '.cif':
        return _read_cif(path)
    if is_vasp_path(path):
        return _read_vasp(path)
    raise ValueError(f'{path.name}: expected a .cif, .mcif, or VASP POSCAR/CONTCAR file')


def _read_vasp(path: Path):
    try:
        s = Poscar.from_file(str(path), check_for_potcar=False).structure
    except FileNotFoundError:
        raise
    except Exception as error:
        raise ValueError(f'{path.name}: cannot read VASP structure ({error})') from error
    if not s.is_ordered:
        raise ValueError(f'{path.name}: partial occupancies are not supported')
    if len(s) == 0:
        raise ValueError(f'{path.name}: structure contains no atoms')
    species = [_element(str(site.specie)) for site in s]
    return s.lattice.matrix, s.frac_coords, species, np.zeros((len(s), 3))


def _read_cif(path: Path):
    # frac_tolerance=0: pymatgen must not snap noisy coordinates before Brick 1 measures max_pos_shift
    s = CifParser(str(path), frac_tolerance=0).parse_structures(primitive=False)[0]
    if not s.is_ordered:
        raise ValueError(f'{path.name}: partial occupancies are not supported')
    species = [_element(str(site.specie)) for site in s]
    return s.lattice.matrix, s.frac_coords, species, np.zeros((len(s), 3))


def _number(text: str) -> float:
    return float(re.sub(r'\(\d+\)$', '', text.strip()))


def _element(text: str) -> str:
    m = _ELEMENT.match(text.strip())
    if m is None:
        raise ValueError(f'cannot read an element symbol from {text!r}')
    return m.group(0)


def _parse_op(text: str):
    """Parse 'x+1/2,-y,z,+1' into an integer matrix W, an exact translation t and the time-reversal sign."""
    parts = [p.strip().replace(' ', '') for p in text.split(',')]
    if len(parts) != 4:
        raise ValueError(f'magnetic operation {text!r} must have four parts')
    W = np.zeros((3, 3), int)
    t = [Fraction(0)] * 3
    for i, part in enumerate(parts[:3]):
        pos = 0
        while pos < len(part):
            m = _TERM.match(part, pos)
            if m is None or m.end() == pos:
                raise ValueError(f'cannot read {part!r} in magnetic operation {text!r}')
            sign = -1 if m.group(1) == '-' else 1
            coef = Fraction(m.group(2)) if m.group(2) else Fraction(1)
            if m.group(3):
                if coef.denominator != 1:
                    raise ValueError(f'non-integer rotation entry in {text!r}')
                W[i, 'xyz'.index(m.group(3))] += sign * int(coef)
            else:
                t[i] += sign * coef
            pos = m.end()
    theta = int(parts[3])
    if theta not in (1, -1):
        raise ValueError(f'time-reversal part of {text!r} must be +1 or -1')
    return W, t, theta


def _require_scalar(d: dict, key: str, name: str) -> str:
    if key not in d:
        raise ValueError(f'{name}: missing required .mcif tag {key!r}')
    val = d[key]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f'{name}: .mcif tag {key!r} must be a non-empty scalar value')
    return val


def _require_col(d: dict, key: str, name: str, hint: str = '') -> list[str]:
    if key not in d:
        extra = f' ({hint})' if hint else ''
        raise ValueError(f'{name}: missing required .mcif tag {key!r}{extra}')
    val = d[key]
    col = [val] if isinstance(val, str) else list(val)
    if not col or any(not isinstance(v, str) or not v.strip() for v in col):
        raise ValueError(f'{name}: .mcif loop column {key!r} must be non-empty')
    return col


def _read_mcif(path: Path, symprec: float, mag_symprec: float):
    d = _parse_mcif_block(path.read_text(encoding='utf-8-sig', errors='replace'), path.name)
    if any(k.startswith('_cell_wave_vector') or k.startswith('_atom_site_moment_fourier') for k in d):
        raise ValueError(f'{path.name}: incommensurate structures are not supported')

    pars = [_number(_require_scalar(d, f'_cell_length_{x}', path.name)) for x in 'abc'] + \
           [_number(_require_scalar(d, f'_cell_angle_{x}', path.name)) for x in ('alpha', 'beta', 'gamma')]
    lattice = Lattice.from_parameters(*pars).matrix
    lengths = np.linalg.norm(lattice, axis=1)

    op_strs = _require_col(
        d, '_space_group_symop_magn_operation_xyz', path.name,
        hint='export a MAGNDATA-style .mcif with a _space_group_symop_magn_operation_xyz loop, '
             'or use prepare_crystal_from_arrays',
    )
    ops = [_parse_op(x) for x in op_strs]
    if '_space_group_symop_magn_centering_xyz' in d:
        cent_strs = _require_col(d, '_space_group_symop_magn_centering_xyz', path.name)
    else:
        cent_strs = ['x,y,z,+1']
    centerings = [_parse_op(x) for x in cent_strs]

    labels = _require_col(d, '_atom_site_label', path.name)
    n_sites = len(labels)
    fract_cols = [_require_col(d, f'_atom_site_fract_{x}', path.name) for x in 'xyz']
    for axis, col in zip('xyz', fract_cols):
        if len(col) != n_sites:
            raise ValueError(f'{path.name}: _atom_site_fract_{axis} has {len(col)} entries for {n_sites} sites')
    for k, val in d.items():
        if k.startswith('_atom_site_') and not k.startswith(('_atom_site_moment', '_atom_site_aniso')) and isinstance(val, list):
            if len(val) != n_sites:
                raise ValueError(f'{path.name}: {k} has {len(val)} entries for {n_sites} sites')

    types = _require_col(d, '_atom_site_type_symbol', path.name) if '_atom_site_type_symbol' in d else labels
    if len(types) != n_sites:
        raise ValueError(f'{path.name}: _atom_site_type_symbol has {len(types)} entries for {n_sites} sites')
    if '_atom_site_occupancy' in d:
        _check_occupancy(path, labels, d['_atom_site_occupancy'])

    # moments in crystal-axis components: m_cart = sum_i m_i a_i / |a_i|, so m_frac_i = m_i / |a_i|
    moments = {}
    if '_atom_site_moment_label' in d:
        mom_labels = _require_col(d, '_atom_site_moment_label', path.name)
        axes = [f'_atom_site_moment_crystalaxis_{x}' for x in 'xyz']
        if not all(k in d for k in axes):
            raise ValueError(f'{path.name}: moments must be given as three crystal-axis components')
        mom_cols = [_require_col(d, k, path.name) for k in axes]
        for k, col in zip(axes, mom_cols):
            if len(col) != len(mom_labels):
                raise ValueError(f'{path.name}: {k} has {len(col)} entries for {len(mom_labels)} moment sites')
        for i, label in enumerate(mom_labels):
            moments[label] = np.array([_number(col[i]) for col in mom_cols]) / lengths

    unknown = set(moments) - set(labels)
    if unknown:
        raise ValueError(f'{path.name}: moments on unknown sites {sorted(unknown)}')

    frac, species, mfrac = [], [], []
    for i, label in enumerate(labels):
        x0 = np.array([_number(col[i]) for col in fract_cols])
        m0 = moments.get(label, np.zeros(3))
        for Wc, tc, thc in centerings:
            for W, t, th in ops:
                Wt, tt = Wc @ W, Wc @ np.array(t, float) + np.array(tc, float)
                x = (Wt @ x0 + tt) % 1.0
                m = th * thc * round(np.linalg.det(Wt)) * (Wt @ m0)
                dup = _find(x, frac, lattice, symprec)
                if dup is None:
                    frac.append(x)
                    species.append(_element(types[i]))
                    mfrac.append(m)
                elif np.abs((mfrac[dup] - m) @ lattice).max() > mag_symprec or species[dup] != _element(types[i]):
                    raise ValueError(f'{path.name}: two atoms of the expanded cell coincide '
                                     f'with different elements or moments')
    frac, mfrac = np.array(frac), np.array(mfrac)
    return lattice, frac, species, mfrac @ lattice


def _list_end(line: str, i: int, name: str) -> int:
    """Index of the ']' that closes the '[' at line[i], on the same line, skipping nested brackets and
    quoted strings; it must be followed by whitespace or end of line."""
    depth, j, n = 0, i, len(line)
    while j < n:
        c = line[j]
        if c in '\'"' and (line[j - 1] == '[' or line[j - 1].isspace()):
            k = line.find(c, j + 1)
            if k < 0:
                raise ValueError(f'{name}: unclosed quoted string in bracketed list')
            j = k
        elif c == '[':
            depth += 1
        elif c == ']':
            depth -= 1
            if depth == 0:
                if j + 1 < n and not line[j + 1].isspace():
                    raise ValueError(f'{name}: closing bracket must be followed by whitespace or end of line')
                return j
        j += 1
    raise ValueError(f'{name}: unclosed bracketed list')


def _tokenize_cif(text: str, name: str) -> list[tuple[bool, str]]:
    """CIF 1.1 tokens as (is_quoted, value).

    A line starting with ';' opens a text field, which runs to the next line starting with ';'
    (one quoted token; tokenizing resumes after that ';'). A quoted string runs from ' or " at the
    start of a token to the same quote followed by whitespace or end of line, so '#', spaces and
    tag-like words inside it stay part of the value. A '[' at the start of a token opens a bracketed
    list (one value) that must close on the same line. Outside quotes, '#' at the start of a token
    begins a comment that runs to the end of the line; unquoted tokens may not start with ';', ']'
    or '$'.
    """
    tokens, buf, in_text = [], [], False
    for line in text.splitlines():
        start = 0
        if line.startswith(';'):
            if not in_text:
                in_text, buf = True, [line[1:]]
                continue
            if len(line) > 1 and not line[1].isspace():
                raise ValueError(f'{name}: closing semicolon must be followed by whitespace or end of line')
            tokens.append((True, '\n'.join(buf)))
            in_text, buf, start = False, [], 1
        elif in_text:
            buf.append(line)
            continue
        i, n = start, len(line)
        while i < n:
            if line[i].isspace():
                i += 1
            elif line[i] == '#':
                break
            elif line[i] in '\'"':
                q, j = line[i], i + 1
                while j < n and not (line[j] == q and (j + 1 == n or line[j + 1].isspace())):
                    j += 1
                if j >= n:
                    raise ValueError(f'{name}: unclosed quoted string')
                tokens.append((True, line[i + 1:j]))
                i = j + 1
            elif line[i] == '[':                                  # bracketed list, e.g. MAGNDATA k1 [0 0 0]
                j = _list_end(line, i, name)
                tokens.append((True, line[i:j + 1]))
                i = j + 1
            else:
                j = i
                while j < n and not line[j].isspace():
                    j += 1
                if line[i] in ';]$':
                    raise ValueError(f'{name}: invalid unquoted CIF token {line[i:j]!r}')
                tokens.append((False, line[i:j]))
                i = j
    if in_text:
        raise ValueError(f'{name}: unclosed semicolon text field')
    return tokens


def _parse_mcif_block(text: str, name: str) -> dict:
    """The single data block of a CIF 1.1 text: {normalized tag: value or list of loop values}.

    Tags are normalized case-insensitively with '.' read as '_'; a repeated tag, a second data
    block, a malformed loop or any other stray token raises.
    """
    tokens = _tokenize_cif(text, name)
    if not tokens or tokens[0][0] or not tokens[0][1].lower().startswith('data_') or len(tokens[0][1]) <= 5:
        raise ValueError(f'{name}: expected a data_ block header first')

    def is_kw(tok):
        low = tok[1].lower()
        return not tok[0] and (low.startswith('_') or low in ('loop_', 'stop_', 'global_')
                               or low.startswith(('data_', 'save_')))

    def new_key(raw):
        if len(raw) <= 1:
            raise ValueError(f'{name}: empty CIF data name {raw!r}')
        key = raw.lower().replace('.', '_')
        if key in d:
            raise ValueError(f'{name}: duplicate or conflicting CIF tag {raw!r}')
        return key

    d = {}
    i, n = 1, len(tokens)
    while i < n:
        quoted, tok = tokens[i]
        low = tok.lower()
        if not quoted and low.startswith('data_'):
            raise ValueError(f'{name}: expected exactly one data block')
        if not quoted and low == 'loop_':
            i += 1
            cols = []
            while i < n and not tokens[i][0] and tokens[i][1].startswith('_'):
                key = new_key(tokens[i][1])
                if key in cols:
                    raise ValueError(f'{name}: duplicate or conflicting CIF tag {tokens[i][1]!r}')
                cols.append(key)
                i += 1
            if not cols:
                raise ValueError(f'{name}: loop_ without data names')
            vals = []
            while i < n and not is_kw(tokens[i]):
                vals.append(tokens[i][1])
                i += 1
            if not vals or len(vals) % len(cols):
                raise ValueError(f'{name}: loop of {cols} has {len(vals)} values, '
                                 f'not a positive multiple of {len(cols)}')
            for k, col in enumerate(cols):
                d[col] = vals[k::len(cols)]
        elif not quoted and tok.startswith('_'):
            key = new_key(tok)
            if i + 1 >= n or is_kw(tokens[i + 1]):
                raise ValueError(f'{name}: CIF tag {tok!r} has no value')
            d[key] = tokens[i + 1][1]
            i += 2
        else:
            raise ValueError(f'{name}: unexpected CIF token {tok!r}')
    return d


def _check_occupancy(path: Path, labels, occupancy):
    """Every listed site must be fully occupied: |occ - 1| <= 1e-6, no '?' or '.'."""
    occ = [occupancy] if isinstance(occupancy, str) else list(occupancy)
    if len(occ) != len(labels):
        raise ValueError(f'{path.name}: _atom_site_occupancy has {len(occ)} entries for {len(labels)} sites')
    for label, text in zip(labels, occ):
        if not isinstance(text, str) or text.strip() in ('', '?', '.'):
            raise ValueError(f'{path.name}: site {label} has no occupancy ({text!r})')
        try:
            value = _number(text)
        except ValueError as error:
            raise ValueError(f'{path.name}: cannot read the occupancy {text!r} of site {label}') from error
        if not abs(value - 1.0) <= 1e-6:
            raise ValueError(f'{path.name}: site {label} has occupancy {value}; '
                             f'partial or mixed occupancies are not supported')


def _find(x, frac, lattice, tol):
    if not frac:
        return None
    dx = np.array(frac) - x
    dx -= np.round(dx)
    dist = np.linalg.norm(dx @ lattice, axis=1)
    j = int(np.argmin(dist))
    return j if dist[j] <= tol else None
