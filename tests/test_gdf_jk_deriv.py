"""One-pass GDF J/K derivatives of several densities against gpu4pyscf's one call per density."""

import numpy as np
import pytest


def _gpu4pyscf_available():
    try:
        import cupy as cp
        import gpu4pyscf  # noqa: F401
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _gpu4pyscf_available(), reason="GPU4PySCF CUDA device is unavailable")


def _make_engine(basis):
    from pyscf.pbc import df, dft, gto
    from lib_pprpa.grad.pprpa_gamma_gdf_gpu import _GDFDerivativeEngine, make_gpu_gdf_mf

    # a small cubic box: a skewed primitive cell needs many more lattice images
    cell = gto.Cell()
    cell.atom = [("H", (0.03, -0.02, 0.01)), ("H", (1.45, 0.2, -0.1))]
    cell.a = np.diag([5.0, 5.2, 5.4])
    cell.unit = "Bohr"
    cell.basis = basis
    cell.pseudo = "gth-pbe"
    cell.ke_cutoff = 40.0
    cell.precision = 1e-8
    cell.verbose = 0
    cell.build()

    gamma = np.zeros((1, 3))
    mf = dft.RKS(cell, xc="pbe")
    mf.exxdiv = None
    mf.with_df = df.GDF(cell, kpts=gamma)
    mf.with_df.auxbasis = "weigend"
    mf.with_df.linear_dep_threshold = 1e-10
    mf.with_df.build(j_only=False, with_j3c=False)
    s_e, s_u = np.linalg.eigh(mf.get_ovlp())
    mf.mo_coeff = s_u / np.sqrt(s_e)[None, :]
    mf.mo_energy = np.arange(cell.nao, dtype=float)
    mf.mo_occ = np.zeros(cell.nao)
    mf.mo_occ[:cell.nelectron // 2] = 2.0
    mf.e_tot = 0.0
    mf.converged = True
    return _GDFDerivativeEngine(make_gpu_gdf_mf(mf))


@pytest.fixture(scope="module")
def engine():
    return _make_engine("gth-dzvp")


@pytest.fixture(scope="module")
def engine_d():
    # a d shell: the sorted Cartesian AOs of the integrals differ from the spherical ones
    return _make_engine({"H": [[0, [1.3, 1.0]], [0, [0.35, 1.0]], [1, [0.9, 1.0]],
                               [2, [1.1, 1.0]]]})


def _separate(engine, dm, hermi, j_factor, k_factor, exxdiv):
    """gpu4pyscf's Gamma-point derivative of one density."""
    from gpu4pyscf.pbc.df.grad.rhf import _jk_energy_per_atom
    return np.asarray(_jk_energy_per_atom(
        engine.opt, dm, hermi=hermi, j_factor=j_factor, k_factor=k_factor, exxdiv=exxdiv,
        omega=0.0, linear_dep_threshold=engine.linear_dep_threshold))


def _densities(nao):
    import cupy as cp
    rng = np.random.default_rng(23)
    c = rng.standard_normal((nao, nao))
    d = c[:, :3] @ c[:, :3].T * 0.3              # PSD, like a reference density
    p = rng.standard_normal((nao, nao))
    p = (p + p.T) * 0.05                         # indefinite, like a relaxed correction
    x = rng.standard_normal((nao, nao)) * 0.1
    return [cp.asarray(a) for a in (d + p, p, (x - x.T) * 0.5, (x + x.T) * 0.5)]


@pytest.mark.parametrize("hybrid, exxdiv", [(0.0, None), (0.25, None), (0.25, "ewald")])
def test_one_pass_matches_separate_calls(engine, hybrid, exxdiv):
    """The pp-RPA terms Q(D+P) - Q(P) + K(antisymmetric X) - K(symmetric X) in one pass."""
    t, p, xa, xs = _densities(engine.gpu_mf.cell.nao)
    terms = [(t, 1, 1.0, hybrid, exxdiv, 1.0), (p, 1, 1.0, hybrid, exxdiv, -1.0),
             (xa, 2, 0.0, 2.0, None, 1.0), (xs, 1, 0.0, 2.0, None, -1.0)]
    ref = sum(w * _separate(engine, dm, h, j, k, e) for dm, h, j, k, e, w in terms)
    de = engine.jk_sum(terms)
    assert de.shape == ref.shape == (engine.gpu_mf.cell.natm, 3)
    np.testing.assert_allclose(de, ref, rtol=0, atol=1e-9 * max(1.0, abs(ref).max()))


def test_gamma_antisymmetric_matches_kpoint_path(engine):
    """An antisymmetric density takes the Gamma path, which pbc.df.grad.krhf sends through its
    complex k-point path."""
    from gpu4pyscf.pbc.df.grad.krhf import _jk_energy_per_atom
    xa = _densities(engine.gpu_mf.cell.nao)[2]
    de = engine.jk_sum([(xa, 2, 0.0, 2.0, None, 1.0)])
    ref = np.asarray(_jk_energy_per_atom(
        engine.opt, xa[None], engine.kpts, hermi=2, j_factor=0.0, k_factor=2.0,
        exxdiv=None, omega=0.0, linear_dep_threshold=engine.linear_dep_threshold))
    np.testing.assert_allclose(de, ref, rtol=0, atol=1e-9 * max(1.0, abs(ref).max()))


@pytest.mark.parametrize("hybrid", [0.0, 0.25])
def test_strain_matches_separate_calls(engine, hybrid):
    """The strain derivative of the one-pass sum, fitted from the stored cderi, against
    gpu4pyscf's fit from the 0th-order integrals, one call per density."""
    from gpu4pyscf.pbc.df.grad.rhf import _get_ejk_derivatives
    from lib_pprpa.grad.gdf_jk_deriv import ejk_derivatives
    t, p, xa, xs = _densities(engine.gpu_mf.cell.nao)
    terms = [(t, 1, 1.0, hybrid, None, 1.0), (p, 1, 1.0, hybrid, None, -1.0),
             (xa, 2, 0.0, 2.0, None, 1.0), (xs, 1, 0.0, 2.0, None, -1.0)]
    ref, ref_sigma = 0, 0
    for dm, h, j, k, e, w in terms:
        de_t, sigma_t = _get_ejk_derivatives(
            engine.opt, dm, hermi=h, j_factor=j, k_factor=k, exxdiv=e, omega=0.0,
            linear_dep_threshold=engine.linear_dep_threshold)
        ref = ref + w * np.asarray(de_t)
        ref_sigma = ref_sigma + w * np.asarray(sigma_t)
    de, sigma = ejk_derivatives(engine.opt, engine.gpu_mf.with_df, terms)
    np.testing.assert_allclose(de, ref, rtol=0, atol=1e-9 * max(1.0, abs(ref).max()))
    np.testing.assert_allclose(sigma, ref_sigma, rtol=0,
                               atol=1e-9 * max(1.0, abs(ref_sigma).max()))


@pytest.mark.parametrize("exxdiv", [None, "ewald"])
@pytest.mark.parametrize("which", ["engine", "engine_d"])
def test_cross_term_matches_full_rank_difference(request, which, exxdiv):
    """The hybrid reference terms J(D+P) - J(P) + K(D+P) - K(P) as J-only terms plus K(D) and
    the D/P cross term, for a low-rank D: same nuclear and strain derivatives."""
    from lib_pprpa.grad.gdf_jk_deriv import ejk_derivatives
    eng = request.getfixturevalue(which)
    t, p = _densities(eng.gpu_mf.cell.nao)[:2]
    d = t - p
    k = 0.25
    with_df = eng.gpu_mf.with_df
    ref, ref_sigma = ejk_derivatives(
        eng.opt, with_df, [(t, 1, 1.0, k, exxdiv, 1.0), (p, 1, 1.0, k, exxdiv, -1.0)])
    de, sigma = ejk_derivatives(
        eng.opt, with_df, [(t, 1, 1.0, 0.0, None, 1.0), (p, 1, 1.0, 0.0, None, -1.0),
                  (d, 1, 0.0, k, exxdiv, 1.0)],
        cross_terms=[(d, p, k, exxdiv, 1.0)])
    np.testing.assert_allclose(de, ref, rtol=0, atol=1e-9 * max(1.0, abs(ref).max()))
    np.testing.assert_allclose(sigma, ref_sigma, rtol=0, atol=1e-9 * max(1.0, abs(ref_sigma).max()))
    # the exchange part alone, so a K error is not hidden under the larger Coulomb part
    ref_k = ejk_derivatives(
        eng.opt, with_df, [(t, 1, 0.0, k, exxdiv, 1.0), (p, 1, 0.0, k, exxdiv, -1.0)])[0]
    de_k = ejk_derivatives(eng.opt, with_df, [(d, 1, 0.0, k, exxdiv, 1.0)],
                           cross_terms=[(d, p, k, exxdiv, 1.0)])[0]
    assert abs(ref_k).max() > 1e-6
    np.testing.assert_allclose(de_k, ref_k, rtol=0, atol=1e-9 * max(1.0, abs(ref_k).max()))


def test_aux_apply_in_place_on_leading_rows(monkeypatch):
    """C (naux, nfit) applied in place to a block whose leading nfit rows hold the fit, the
    truncated-metric case of the cderi fit, over several slices."""
    import cupy as cp
    from lib_pprpa.grad import gdf_jk_deriv
    rng = np.random.default_rng(5)
    m = rng.standard_normal((7, 5))
    fit = rng.standard_normal((5, 4, 3))
    ref = np.einsum('uv,vij->uij', m, fit)
    out = cp.empty((7, 4, 3))
    out[:5] = cp.asarray(fit)
    # two i per slice
    monkeypatch.setattr(gdf_jk_deriv, "free_bytes", lambda: int(7 * 3 * 8 * 2 / .4) + 1)
    monkeypatch.setattr(gdf_jk_deriv, "plan_budget", lambda free: free)
    gdf_jk_deriv._aux_apply(cp.asarray(m), out[:5], out=out)
    np.testing.assert_allclose(out.get(), ref, rtol=0, atol=1e-13)


def test_fit_from_cderi_uses_its_stored_metric_factor(engine):
    """The fit reads the metric factor the cderi's rows were fitted with from its store, never
    a recomputed one: j2c's eigenvectors come out with other signs when j2c's roundoff differs
    (NV215, where a different free memory changed gpu4pyscf's Fourier blocks of j2c), here half
    of them flipped.  gpu4pyscf's own build keeps no factor and is refused."""
    import copy
    from lib_pprpa.grad.gdf_jk_deriv import ejk_derivatives
    t, p, xa, xs = _densities(engine.gpu_mf.cell.nao)
    terms = [(t, 1, 1.0, 0.25, None, 1.0), (p, 1, 1.0, 0.25, None, -1.0),
             (xa, 2, 0.0, 2.0, None, 1.0), (xs, 1, 0.0, 2.0, None, -1.0)]
    with_df = engine.gpu_mf.with_df
    ref = ejk_derivatives(engine.opt, with_df, terms)[0]
    store = with_df._cderi[0]
    kept = store.aux_coeff
    try:
        store.aux_coeff = kept.copy()
        store.aux_coeff[:, ::2] *= -1
        de = ejk_derivatives(engine.opt, with_df, terms)[0]
    finally:
        store.aux_coeff = kept
    assert abs(de - ref).max() > 1e-6 * max(1.0, abs(ref).max())

    stock = copy.copy(with_df)
    stock.reset()
    stock.build(j_only=False)
    with pytest.raises(ValueError, match="metric factor"):
        ejk_derivatives(engine.opt, stock, terms)


def test_sr_pass_planned_after_the_fit(engine, monkeypatch):
    """The SR derivative pass plans its auxiliary batches from the memory free after the
    cderi fit, when the cderi's device rows are released (NV215 with a 147 GB device tier
    on a B200): planned while the device was still full, the batch was one function and an
    auxiliary p shell overflowed its buffer."""
    import lib_pprpa.grad.gdf_jk_deriv as mod
    t, p, xa, xs = _densities(engine.gpu_mf.cell.nao)
    terms = [(t, 1, 1.0, 0.0, None, 1.0), (p, 1, 1.0, 0.0, None, -1.0),
             (xa, 2, 0.0, 2.0, None, 1.0), (xs, 1, 0.0, 2.0, None, -1.0)]
    with_df = engine.gpu_mf.with_df
    ref, ref_sigma = mod.ejk_derivatives(engine.opt, with_df, terms)

    fitted = []
    real_free_bytes, real_fit = mod.free_bytes, mod.cderi_fit

    def free_bytes():
        # a device full until the fit: room for no cderi row
        return real_free_bytes() if fitted else 1

    def cderi_fit(*args, **kwargs):
        out = real_fit(*args, **kwargs)
        fitted.append(True)
        return out

    monkeypatch.setattr(mod, 'free_bytes', free_bytes)
    monkeypatch.setattr(mod, 'cderi_fit', cderi_fit)
    de, sigma = mod.ejk_derivatives(engine.opt, with_df, terms)
    np.testing.assert_allclose(de, ref, rtol=0, atol=1e-12 * max(1.0, abs(ref).max()))
    np.testing.assert_allclose(sigma, ref_sigma, rtol=0,
                               atol=1e-12 * max(1.0, abs(ref_sigma).max()))


@pytest.mark.parametrize("budget_rows", [0, 1, 7, 10**9])
def test_aux_batch_size_holds_one_shell(engine, budget_rows):
    """A batch is never below one shell of the highest auxiliary l, nor at or above
    gpu4pyscf's task pool; within those bounds it is the rows the budget holds."""
    from gpu4pyscf.df.int3c2e_bdiv import _split_l_ctr_pattern
    from gpu4pyscf.pbc.df.int3c2e import POOL_SIZE
    from lib_pprpa.grad.gdf_jk_deriv import _aux_batch_size
    auxcell = engine.opt.auxcell
    row = 8 * 1000
    batch = _aux_batch_size(auxcell, row, budget_rows * row)
    naux = int(auxcell.ao_loc[-1])
    assert batch < POOL_SIZE and batch <= naux
    offsets, _ = _split_l_ctr_pattern(np.append(0, np.cumsum(auxcell.l_ctr_counts)),
                                      auxcell.uniq_l_ctr, batch)
    loc = auxcell.ao_loc
    assert max(loc[offsets[1:]] - loc[offsets[:-1]]) <= batch
    if budget_rows > 0:
        assert batch >= min(budget_rows, naux, POOL_SIZE - 1)
