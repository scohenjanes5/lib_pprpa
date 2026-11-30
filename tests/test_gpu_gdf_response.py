"""The fused GDF response (fxc on the grid, J and K from one cderi pass) against gpu4pyscf's
KRKS.gen_response on a GDF reference: stacks, the occupied ket, the CPHF cross form and its kept
rows, LDA, PBE, PBE0 and PBE0 with ewald; stock and tiered cderi."""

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


def _diamond(xc, exxdiv):
    from pyscf.pbc import df, dft, gto

    a = 3.567 / 0.52917721092
    frac = np.array([[0, 0, 0], [.25, .25, .25], [0, .5, .5], [.25, .75, .75],
                     [.5, 0, .5], [.75, .25, .75], [.5, .5, 0], [.75, .75, .25]])
    shift = 0.02 * np.array([[1, -2, 3]]) * (np.arange(8)[:, None] % 3)
    cell = gto.M(atom=[("C", x) for x in frac * a + shift], a=np.eye(3) * a, unit="Bohr",
                 basis="gth-szv", pseudo="gth-pbe", mesh=[15] * 3, precision=1e-8, verbose=0)
    mf = dft.RKS(cell, xc=xc)
    mf.exxdiv = exxdiv
    mf.grids.mesh = cell.mesh
    mf.with_df = df.GDF(cell, kpts=np.zeros((1, 3)))
    mf.with_df.auxbasis = "weigend"
    mf.with_df.linear_dep_threshold = 1e-10
    mf.with_df.build(j_only=False, with_j3c=False)
    # orthonormal (Lowdin) orbitals with a closed-shell occupation: no SCF needed
    s_e, s_u = np.linalg.eigh(mf.get_ovlp())
    mf.mo_coeff = s_u / np.sqrt(s_e)[None, :]
    mf.mo_energy = np.arange(cell.nao, dtype=float)
    mf.mo_occ = np.zeros(cell.nao)
    mf.mo_occ[:cell.nelectron // 2] = 2.0
    mf.e_tot = 0.0
    mf.converged = True
    return mf


def _densities(mf):
    rng = np.random.default_rng(3)
    nao = mf.cell.nao
    occ = mf.mo_occ > 0
    o, v = mf.mo_coeff[:, occ], mf.mo_coeff[:, ~occ]
    sym = rng.standard_normal((2, nao, nao))
    sym = sym + sym.transpose(0, 2, 1)
    cross = v @ rng.standard_normal((v.shape[1], o.shape[1]))
    return o, sym, cross, cross @ o.T + o @ cross.T


def _check(got, ref):
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-10 * np.abs(ref).max())


class _CountedRows:
    """A host cderi that records the row slices read."""

    def __init__(self, a):
        self.a, self.shape, self.reads = a, a.shape, []

    def __getitem__(self, key):
        self.reads.append(key.indices(self.shape[0])[:2])
        return self.a[key]


@pytest.mark.parametrize("xc, exxdiv", [("lda,vwn", None), ("pbe", None), ("pbe0", None),
                                        ("pbe0", "ewald")])
def test_gdf_response_matches_gen_response(xc, exxdiv):
    import cupy as cp
    from lib_pprpa.grad.pprpa_gamma_gdf_gpu import make_gpu_gdf_mf
    from lib_pprpa.grad.pprpa_gamma_gpu import _gdf_fused_applies, make_gpu_vresp

    mf = _diamond(xc, exxdiv)
    gpu_mf = make_gpu_gdf_mf(mf)
    o, sym, cross, cphf = _densities(mf)
    nao = mf.cell.nao
    vresp = make_gpu_vresp(mf.cell, mf, gpu_mf=gpu_mf, emulate=False)
    assert _gdf_fused_applies(gpu_mf)
    native = gpu_mf.gen_response(singlet=None, hermi=1)
    dms = np.concatenate([sym, cphf[None]])
    ref = cp.asnumpy(native(cp.asarray(dms).reshape(-1, 1, nao, nao))[:, 0])

    _check(vresp(sym), ref[:2])
    # the relaxed density's non-CPHF responses: one stacked call equals separate calls
    stack = vresp(dms, ket=o)
    for got, d in zip(stack, dms):
        _check(got, vresp(d, ket=o))
    _check(vresp(sym[0]), ref[0])
    _check(vresp(sym, ket=o), ref[:2] @ o)
    # the CPHF form twice: the first call with a ket keeps L_P ket, the next ones use it
    for _ in range(2):
        _check(vresp(cphf, ket=o, cross=cross), ref[2] @ o)
    _check(vresp(cp.asarray(cphf), ket=cp.asarray(o), cross=cp.asarray(cross)).get(),
           ref[2] @ o)


@pytest.mark.parametrize("xc", ["pbe", "pbe0"])
def test_gdf_response_tiered_cderi(xc, tmp_path):
    """Device, host and file rows: the CPHF calls read the device rows, keep the others."""
    import cupy as cp
    from lib_pprpa.gpu_gdf import build_tiered_gdf
    from lib_pprpa.grad.pprpa_gamma_gdf_gpu import make_gpu_gdf_mf
    from lib_pprpa.grad.pprpa_gamma_gpu import make_gpu_vresp

    mf = _diamond(xc, None)
    gpu_mf = make_gpu_gdf_mf(mf)
    o, sym, cross, cphf = _densities(mf)
    nao = mf.cell.nao
    native = gpu_mf.gen_response(singlet=None, hermi=1)
    dms = np.concatenate([sym, cphf[None]])
    ref = cp.asnumpy(native(cp.asarray(dms).reshape(-1, 1, nao, nao))[:, 0])
    npair = gpu_mf.with_df._cderi[0].shape[1]
    gpu_mf.with_df.reset()
    build_tiered_gdf(gpu_mf.with_df, device_bytes=40 * 8 * npair, host_bytes=70 * 8 * npair,
                     scratch_dir=str(tmp_path))
    vresp = make_gpu_vresp(mf.cell, mf, gpu_mf=gpu_mf, emulate=False)
    _check(vresp(sym, ket=o), ref[:2] @ o)
    for _ in range(2):
        _check(vresp(cphf, ket=o, cross=cross), ref[2] @ o)


def test_gdf_response_one_pass_per_call():
    """A stack takes one pass over the cderi; a pure functional's CPHF calls after the first
    call with a ket read no row that fits the device as L_P ket."""
    import cupy as cp
    from lib_pprpa.gpu_response import fused_response
    from lib_pprpa.gpu_gdf_response import gdf_jk
    from lib_pprpa.grad.pprpa_gamma_gdf_gpu import make_gpu_gdf_mf

    mf = _diamond("pbe", None)
    gpu_mf = make_gpu_gdf_mf(mf)
    o, sym, cross, cphf = _densities(mf)
    store = _CountedRows(gpu_mf.with_df._cderi[0])
    gpu_mf.with_df._cderi = {0: store}
    respond = fused_response(mf.cell, gpu_mf, jk=gdf_jk(gpu_mf))
    o, sym, cross, cphf = (cp.asarray(a) for a in (o, sym, cross, cphf))
    naux = store.shape[0]
    respond(sym, ket=o)
    assert sum(q1 - q0 for q0, q1 in store.reads) == naux
    store.reads.clear()
    respond(cphf, ket=o, cross=cross)
    assert store.reads == []
