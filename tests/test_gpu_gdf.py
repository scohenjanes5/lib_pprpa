"""GPU active-space GDF factors (lib_pprpa.gpu_gdf) against the CPU PySCF GDF."""

import copy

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


def _diamond(with_j3c):
    from pyscf.pbc import df, dft, gto

    a = 3.567 / 0.52917721092
    frac = np.array([[0, 0, 0], [.25, .25, .25], [0, .5, .5], [.25, .75, .75],
                     [.5, 0, .5], [.75, .25, .75], [.5, .5, 0], [.75, .75, .25]])
    shift = 0.02 * np.array([[1, -2, 3]]) * (np.arange(8)[:, None] % 3)
    cell = gto.Cell()
    cell.atom = [("C", x) for x in frac * a + shift]
    cell.a = np.eye(3) * a
    cell.unit = "Bohr"
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pbe"
    cell.mesh = [15, 15, 15]
    cell.precision = 1e-8
    cell.verbose = 0
    cell.build()

    mf = dft.RKS(cell, xc="pbe")
    mf.exxdiv = None
    mf.with_df = df.GDF(cell, kpts=np.zeros((1, 3)))
    mf.with_df.auxbasis = "weigend"
    mf.with_df.linear_dep_threshold = 1e-10
    mf.with_df.build(j_only=False, with_j3c=with_j3c)
    # orthonormal (Lowdin) orbitals: the factors do not need an SCF
    s_e, s_u = np.linalg.eigh(mf.get_ovlp())
    mf.mo_coeff = s_u / np.sqrt(s_e)[None, :]
    mf.mo_energy = np.arange(cell.nao, dtype=float)
    mf.mo_occ = np.zeros(cell.nao)
    mf.mo_occ[:cell.nelectron // 2] = 2.0
    mf.e_tot = 0.0
    mf.converged = True
    return mf


@pytest.fixture(scope="module")
def diamond():
    return _diamond(with_j3c=True)


def _eri(lpq):
    return np.einsum("Lpq,Lrs->pqrs", lpq, lpq)


def _assert_same_fit(rows, ref):
    """Two cderi of the same GDF fit the same ERIs (L^T L).  The rows themselves are not compared:
    a tiered build applies the metric factor in other GEMM shapes than gpu4pyscf's, and with this
    near-singular metric (linear_dep_threshold 1e-10) the summation order moves rows by up to
    4.1e-12 on an H200 (0 on an RTX 5000 Ada; gpu4pyscf's own build is bitwise reproducible),
    while the fitted ERIs (max 0.2) agree to 3.7e-15 there."""
    assert rows.shape == ref.shape
    np.testing.assert_allclose(rows.T @ rows, ref.T @ ref, rtol=0.0, atol=1e-13)


def _stock_gdf(diamond):
    """The GPU GDF of ``diamond`` from gpu4pyscf's own build (make_gpu_gdf_mf builds through
    build_tiered_gdf)."""
    from lib_pprpa.grad.pprpa_gamma_gdf_gpu import make_gpu_gdf_mf

    stock = copy.copy(make_gpu_gdf_mf(diamond).with_df)
    stock.reset()
    stock.build(j_only=False)
    return stock


def test_gpu_factors_reproduce_gdf_integrals(diamond):
    import cupy as cp
    from lib_pprpa.pbc_gdf import get_pyscf_input_sc_gdf

    nocc, moe, lpq_cpu = get_pyscf_input_sc_gdf(diamond, nocc_act=12, nvir_act=10)
    nocc_g, moe_g, lpq_gpu = get_pyscf_input_sc_gdf(diamond, nocc_act=12, nvir_act=10,
                                                     gpu=True)
    assert nocc_g == nocc == 12
    np.testing.assert_array_equal(moe_g, moe)
    assert lpq_gpu.shape == lpq_cpu.shape
    # the same integrals as gpu4pyscf's GDF build (its compressed AO cderi, unpacked)
    C = cp.asarray(diamond.mo_coeff[:, 4:26])
    lpq_stock = cp.concatenate([
        cp.matmul(C.T, cp.matmul(L, C)) for L, _, _ in
        _stock_gdf(diamond).loop_gamma_point(64)]).get()
    np.testing.assert_allclose(_eri(lpq_gpu), _eri(lpq_stock), rtol=0.0, atol=1e-12)
    # gpu4pyscf's and PySCF's GDF builders differ at ~1e-7 here (screening at precision 1e-8)
    np.testing.assert_allclose(_eri(lpq_gpu), _eri(lpq_cpu), rtol=0.0, atol=2e-7)


def test_gpu_factors_independent_of_blocking(diamond):
    from lib_pprpa.gpu_gdf import gdf_active_factors

    mo = diamond.mo_coeff[:, 4:26]
    ref = gdf_active_factors(diamond.with_df, mo)
    # a budget of a few MB splits the aux functions and the G vectors into several blocks
    small = gdf_active_factors(diamond.with_df, mo, max_memory=5_000_000)
    np.testing.assert_allclose(_eri(small), _eri(ref), rtol=0.0, atol=1e-12)


def test_gpu_factors_need_no_ao_cderi():
    from lib_pprpa.pbc_gdf import make_pprpa_gdf

    mf = _diamond(with_j3c=False)
    solver = make_pprpa_gdf(mf, channel="pp", nocc_act=8, nvir_act=8, nroot=1, gpu=True)
    assert mf.with_df._cderi is None
    assert solver.Lpq.shape[1:] == (16, 16)


def test_cderi_factors_match_streamed(diamond):
    from lib_pprpa.grad.pprpa_gamma_gdf_gpu import make_gpu_gdf_mf
    from lib_pprpa.gpu_gdf import cderi_active_factors, gdf_active_factors

    gpu_df = make_gpu_gdf_mf(diamond).with_df
    mo = diamond.mo_coeff[:, 4:26]
    ref = gdf_active_factors(diamond.with_df, mo)
    lpq = cderi_active_factors(gpu_df, mo)
    assert lpq.shape == ref.shape and lpq.flags.c_contiguous
    np.testing.assert_allclose(_eri(lpq), _eri(ref), rtol=0.0, atol=1e-12)
    # a budget of a few MB splits the cderi rows into several blocks
    small = cderi_active_factors(gpu_df, mo, max_memory=2_000_000)
    np.testing.assert_allclose(small, lpq, rtol=0.0, atol=1e-14)


def test_make_pprpa_gdf_reads_gpu_df(diamond):
    from lib_pprpa.grad.pprpa_gamma_gdf_gpu import make_gpu_gdf_mf
    from lib_pprpa.pbc_gdf import make_pprpa_gdf, validate_gdf_context

    gpu_df = make_gpu_gdf_mf(diamond).with_df
    solver = make_pprpa_gdf(diamond, channel="pp", nocc_act=8, nvir_act=8, nroot=1,
                            gpu_df=gpu_df)
    streamed = make_pprpa_gdf(diamond, channel="pp", nocc_act=8, nvir_act=8, nroot=1,
                              gpu=True)
    np.testing.assert_allclose(_eri(solver.Lpq), _eri(streamed.Lpq), rtol=0.0, atol=1e-12)
    validate_gdf_context(solver, diamond)


def _tiered_twin(diamond, tmp_path, ndev, nhost):
    """The stock GPU GDF of ``diamond`` and a tiered twin with ndev device rows, nhost host rows
    and the rest in a scratch file under tmp_path."""
    from lib_pprpa.gpu_gdf import build_tiered_gdf

    stock = _stock_gdf(diamond)
    npair = stock._cderi[0].shape[1]
    twin = copy.copy(stock)
    twin.reset()
    build_tiered_gdf(twin, device_bytes=ndev * 8 * npair, host_bytes=nhost * 8 * npair,
                     scratch_dir=str(tmp_path))
    return stock, twin


def test_tiered_cderi_matches_stock_build(diamond, tmp_path):
    from lib_pprpa.gpu_gdf import cderi_active_factors

    stock, twin = _tiered_twin(diamond, tmp_path, ndev=40, nhost=70)
    store = twin._cderi[0]
    naux = stock._cderi[0].shape[0]
    assert store.shape == stock._cderi[0].shape
    assert (store.ndev, store.nhost) == (40, 70) and store.nfile == naux - 110
    np.testing.assert_array_equal(twin._cderi_idx[0].get(), stock._cderi_idx[0].get())
    full = store[0:naux].get()
    _assert_same_fit(full, stock._cderi[0])
    # slices inside one tier and across the device/host and host/file boundaries
    for q0, q1 in ((3, 17), (30, 50), (100, 120), (35, naux - 2), (115, naux)):
        np.testing.assert_array_equal(store[q0:q1].get(), full[q0:q1])
    mo = diamond.mo_coeff[:, 4:26]
    np.testing.assert_allclose(_eri(cderi_active_factors(twin, mo)),
                               _eri(cderi_active_factors(stock, mo)), rtol=0.0, atol=1e-12)



def test_tiered_cderi_release_device(diamond, tmp_path):
    stock, twin = _tiered_twin(diamond, tmp_path, ndev=40, nhost=70)
    store = twin._cderi[0]
    naux = store.shape[0]
    full = store[0:naux].get()
    store.release_device()
    assert store.dev is None
    # the host and file rows stay readable and unchanged, the device rows raise
    np.testing.assert_array_equal(store[40:naux].get(), full[40:naux])
    for q0, q1 in ((3, 17), (35, 50)):
        with pytest.raises(RuntimeError, match='released'):
            store[q0:q1]


def test_tiered_cderi_through_gpu4pyscf_jk(diamond, tmp_path):
    import cupy as cp

    stock, twin = _tiered_twin(diamond, tmp_path, ndev=40, nhost=70)
    rng = np.random.default_rng(7)
    dm = rng.standard_normal((diamond.cell.nao,) * 2)
    dm = cp.asarray(dm + dm.T)
    vj, vk = stock.get_jk(dm, hermi=1, exxdiv=None)
    tj, tk = twin.get_jk(dm, hermi=1, exxdiv=None)
    np.testing.assert_allclose(tj.get(), vj.get(), rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(tk.get(), vk.get(), rtol=0.0, atol=1e-10)


def test_cderi_pair_factors_layout(diamond, tmp_path):
    from lib_pprpa.gpu_gdf import cderi_active_factors, cderi_pair_factors
    from lib_pprpa.pprpa_eri_gpu import gdf_pair_factors

    _, twin = _tiered_twin(diamond, tmp_path, ndev=40, nhost=70)
    nocc = 12
    mo = diamond.mo_coeff[:, 4:26]
    ref = gdf_pair_factors(cderi_active_factors(twin, mo), nocc)
    F = cderi_pair_factors(twin, mo, nocc)
    assert set(F) == set(ref)
    for key in ref:
        assert F[key].flags.c_contiguous and F[key].shape == ref[key].shape
        np.testing.assert_allclose(F[key].get(), ref[key].get(), rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("sym", ["singlet", "triplet", "general"])
def test_cderi_pair_exchange_matches_get_jk(diamond, tmp_path, sym):
    import cupy as cp
    from lib_pprpa.gpu_gdf import cderi_pair_exchange

    stock, twin = _tiered_twin(diamond, tmp_path, ndev=40, nhost=70)
    orbp = diamond.mo_coeff[:, 4:26]
    n = orbp.shape[1]
    M = np.random.default_rng(11).standard_normal((n, n))
    if sym == "singlet":
        M = M + M.T
    elif sym == "triplet":
        M = M - M.T
    # gpu4pyscf's K of the symmetric (hermi=1) and antisymmetric (hermi=2) parts
    ref = 0.0
    for part, hermi in (((M + M.T) / 2, 1), ((M - M.T) / 2, 2)):
        if np.abs(part).max() > 0:
            dm = cp.asarray(orbp @ part @ orbp.T)
            ref = ref + stock.get_jk(dm, hermi=hermi, with_j=False, exxdiv=None)[1].get()
    ref = ref @ orbp
    tol = 1e-10 * np.abs(ref).max()
    # 200 kB: blocks of a few functions across the device/host/file tiers
    for df, max_memory in ((stock, None), (twin, None), (twin, 200_000)):
        got = cderi_pair_exchange(df, orbp, M, max_memory=max_memory).get()
        np.testing.assert_allclose(got, ref, rtol=0.0, atol=tol)


def test_operator_from_cderi_factors_roots(diamond, tmp_path):
    from lib_pprpa.gpu_gdf import cderi_active_factors, cderi_pair_factors
    from lib_pprpa.pprpa_davidson import ppRPA_Davidson
    from lib_pprpa.pprpa_eri_gpu import (attach_gpu_eri_contraction, gdf_pair_operator,
                                         pair_operator_from_factors, release_gpu_eri)

    _, twin = _tiered_twin(diamond, tmp_path, ndev=40, nhost=70)
    nocc, mo = 8, diamond.mo_coeff[:, 8:24]
    moe = np.linspace(-1.0, 1.0, 16)
    lpq = cderi_active_factors(twin, mo)
    exci = {}
    for name, op in (("lpq", gdf_pair_operator(lpq, nocc, "t")),
                     ("cderi", pair_operator_from_factors(cderi_pair_factors(twin, mo, nocc),
                                                          nocc, "t"))):
        mp = ppRPA_Davidson(nocc, moe, None, channel="pp", nroot=3, residue_thresh=1e-10)
        attach_gpu_eri_contraction(mp, op)
        mp.kernel("t")
        exci[name] = np.asarray(mp.exci_t)
        release_gpu_eri(mp)
    np.testing.assert_allclose(exci["cderi"], exci["lpq"], rtol=0.0, atol=1e-10)


def test_make_pprpa_gdf_operator_route(diamond, tmp_path):
    import pytest
    from lib_pprpa.pbc_gdf import make_pprpa_gdf, validate_gdf_context
    from lib_pprpa.pprpa_eri_gpu import release_gpu_eri

    _, twin = _tiered_twin(diamond, tmp_path, ndev=40, nhost=70)
    kw = dict(channel="pp", nocc_act=8, nvir_act=8, nroot=3, residue_thresh=1e-10)
    ref = make_pprpa_gdf(diamond, gpu_df=twin, **kw)
    ref.kernel("t")
    solver = make_pprpa_gdf(diamond, gpu_df=twin, operator="t", **kw)
    assert solver.Lpq is None
    solver.kernel("t")
    np.testing.assert_allclose(solver.exci_t, ref.exci_t, rtol=0.0, atol=1e-10)
    validate_gdf_context(solver, diamond)
    # the gradient never uses the operator, so releasing it keeps the provenance
    release_gpu_eri(solver)
    validate_gdf_context(solver, diamond)
    with pytest.raises(ValueError):
        make_pprpa_gdf(diamond, operator="t", **kw)


def test_tiered_host_share_follows_max_memory(diamond, tmp_path):
    from pyscf import lib
    from lib_pprpa.gpu_gdf import build_tiered_gdf

    stock = _stock_gdf(diamond)
    naux = stock._cderi[0].shape[0]
    twin = copy.copy(stock)
    used = lib.current_memory()[0]
    # no room beside what the process holds: every row not on the device goes to scratch
    twin.reset()
    build_tiered_gdf(twin, device_bytes=0, max_memory=used / 2, scratch_dir=str(tmp_path))
    store = twin._cderi[0]
    assert (store.ndev, store.nhost, store.nfile) == (0, 0, naux)
    _assert_same_fit(store[0:naux].get(), stock._cderi[0])
    # plenty of room: all of it in host memory
    twin.reset()
    build_tiered_gdf(twin, max_memory=used + 1e6)
    assert (twin._cderi[0].nhost, twin._cderi[0].nfile) == (naux, 0)


def test_make_gpu_gdf_mf_keeps_the_metric_factor(diamond):
    """The gradient's GPU GDF holds gpu4pyscf's cderi, all of it in host memory as gpu4pyscf
    keeps it, and the metric factor (naux_cart, naux) it was fitted with, in host memory (the
    derivative tests check the fit with it)."""
    from lib_pprpa.grad.pprpa_gamma_gdf_gpu import make_gpu_gdf_mf
    from lib_pprpa.gpu_gdf import TieredCderi

    gpu_df = make_gpu_gdf_mf(diamond).with_df
    store = gpu_df._cderi[0]
    stock = _stock_gdf(diamond)
    naux = stock._cderi[0].shape[0]
    assert isinstance(store, TieredCderi)
    assert (store.ndev, store.nhost, store.nfile) == (0, naux, 0)
    _assert_same_fit(store[0:naux].get(), stock._cderi[0])
    assert type(store.aux_coeff) is np.ndarray
    assert store.aux_coeff.shape[1] == naux and store.aux_coeff.shape[0] >= naux


def _fit_inputs(diamond):
    nao = diamond.cell.nao
    rng = np.random.default_rng(3)
    dm = rng.standard_normal((nao, nao))
    a, b = rng.standard_normal((nao, 5)), rng.standard_normal((nao, 7))
    return [dm + dm.T], [(a, b)]


def test_cderi_fit_releases_the_pool_first(diamond, tmp_path, monkeypatch):
    """The fit blocks are allocated after cupy's cached blocks are released: inside pooled()
    large blocks go to cudaMalloc, which the pool's free blocks of earlier passes starved
    (NV215, 147 GB device tier on a B200, out of memory in cderi_fit)."""
    import cupy as cp
    import lib_pprpa.gpu_gdf as mod
    from lib_pprpa.gpu_mem import pooled

    _, twin = _tiered_twin(diamond, tmp_path, ndev=40, nhost=70)
    dms, pairs = _fit_inputs(diamond)
    ref_rho, ref_blocks = mod.cderi_fit(twin, dms, pairs)
    pool = cp.get_default_memory_pool()
    cached = []
    real_free_bytes = mod.free_bytes

    def free_bytes():
        cached.append(pool.free_bytes())
        return real_free_bytes()

    monkeypatch.setattr(mod, 'free_bytes', free_bytes)
    with pooled():
        cp.empty(64 * 1024**2 // 8)     # back to the pool when dropped
        assert pool.free_bytes() >= 64 * 1024**2
        # max_memory given: the cderi blocks' plan does not release the pool
        rho, blocks = mod.cderi_fit(twin, dms, pairs, max_memory=2 * 1024**3)
    assert cached and cached[0] >= 64 * 1024**2
    np.testing.assert_allclose(rho.get(), ref_rho.get(), rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(blocks[0].get(), ref_blocks[0].get(), rtol=0.0, atol=1e-13)


def test_cderi_fit_without_room_raises(diamond, tmp_path, monkeypatch):
    import lib_pprpa.gpu_gdf as mod

    _, twin = _tiered_twin(diamond, tmp_path, ndev=40, nhost=70)
    dms, pairs = _fit_inputs(diamond)
    monkeypatch.setattr(mod, 'free_bytes', lambda: 1)
    with pytest.raises(MemoryError, match='fit blocks'):
        mod.cderi_fit(twin, dms, pairs)
