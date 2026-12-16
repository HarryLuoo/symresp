# Maintaining `symresp`

This guide sets the engineering boundaries for keeping `symresp` small, trustworthy, and easy to maintain.

## 1. Reuse mature libraries; do not overengineer

- Check `numpy`, `scipy`, `spglib`, `pymatgen`, `WannierBerri`, and `MagneticTB` before writing custom code.
- Write custom code only for `symresp`'s actual value-add—magnetic-symmetry checking, sign and unit conventions, tight-binding fitting, and thin adapters—or for a confirmed temporary upstream workaround.
- Prefer deleting code over adding abstraction layers, wrapper classes, or speculative extensibility hooks.

## 2. Upstream dependencies and PRs

- Exact-pin libraries whose private internals `symresp` touches (`wannierberri==26.11` in `pyproject.toml`); use lower-bound version ranges only on stable public APIs.
- Quarantine all glue to an upstream library inside one adapter module (`wb_bridge.py` for WannierBerri, `tb.py` for MagneticTB) and share one internal constructor helper instead of duplicating glue across call sites.
- Push bugfixes upstream when practical, and use new upstream releases to **delete** local workarounds—never stack `if pkg.__version__ >= ...` compatibility branches across multiple old releases.
- Bump a pinned dependency in its own dedicated PR (never mixed with feature work), guarded by the full physics regression suite to catch silent sign, unit, or convention shifts rather than import errors alone.

## 3. Public API and physics discipline

- Only the 29 names in `symresp.__all__` are public API; internal modules (`wb_bridge`, `native_engine`, `_cif`) can change freely.
- Grow the API strictly on demand—add a new parameter or tolerance knob only when a real calculation hits a wall.
- Keep physics invariants strict and fail loudly: right-handed lattice, Hermitian $H(\mathbf{R})$, explicit `spin_order`, Convention-I $\mathbf{A}_{mm}(\mathbf{0}) = \mathbf{0}$, and a closed $\mathbf{k}$-mesh.

## 4. Active workarounds to delete later

| Workaround & location | Why it exists | Upstream fix that lets us delete it |
|---|---|---|
| `wb_context` file-handle (`FortranFileR`/`open`) & logging monkey-patches in `src/symresp/wb_bridge.py` | Prevents leaked file descriptors and `wannierberri.{log,out}` files from polluting the caller's working directory | WannierBerri release that closes reader handles cleanly and supports silent mode without CWD logs |
| Custom `.win` projection/block parser in `src/symresp/wb_bridge.py` | `wannier90io` eagerly crashes on `exclude_bands : 1-12, 35-44`, and WannierBerri's `WIN` rejects `au`/`atomic`/`angstroms` and leaves projections raw | `wannier90io` / WannierBerri release fixing range parsing and unit spellings while exposing parsed projections cleanly |
| Explicit `MagneticTB 2.0.10` GitHub release wheel URL in `.github/workflows/ci.yml` and `README.md` | `MagneticTB` is not yet published on PyPI and reports package version `0.1.0` at tag `2.0.10` | `MagneticTB` published on PyPI with a matching semantic version |

## 5. Release checklist

1. Cut a feature branch off `main`.
2. Bump `symresp.__version__`, update `README.md` and any stale notes in `docs/_source/`, and rebuild `docs/symresp-docs.html` with `docs/_source/build.py`.
3. Build the wheel and run the full `pytest` suite from `/tmp` against the installed wheel.
4. Open a PR and verify green Linux CI.
5. Merge to `main` and push an annotated tag `vX.Y.Z`.
