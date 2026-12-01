"""The density-contracted GPU XC derivative against pyscf's CPU skeletons traced per atom:
get_vxc of D against 2 (D + P) and _contract_xc_kernel_krks of P against D; LDA and GGA, one
grid block and ragged blocks, libxc per block and the fused response's cached kernel; its FFTDF
J part against gpu4pyscf's jk_energy_per_atom."""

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


def _diamond(xc):
    from pyscf.pbc import dft, gto
    a0 = 3.370137329
    cell = gto.M(atom=[["C", [0., 0., 0.]], ["C", [a0 / 2 + .05, a0 / 2, a0 / 2 - .03]]],
                 a=np.array([[0, a0, a0], [a0, 0, a0], [a0, a0, 0]]),
                 unit="bohr", basis="gth-dzv", pseudo="gth-pade", mesh=[20] * 3, verbose=0)
    mf = dft.RKS(cell, xc=xc)
    mf.exxdiv = None
    mf.conv_tol = 1e-10
    mf.kernel()
    return cell, mf


def _reference(mf, D, P):
    from pyscf.pbc.grad.krks import get_vxc
    from lib_pprpa.grad.grad_utils import _contract_xc_kernel_krks
    from lib_pprpa.grad.pprpa_gamma import rhf_to_krhf
    cell = mf.cell
    nao = cell.nao
    kmf = rhf_to_krhf(mf)
    vxc = np.asarray(get_vxc(kmf._numint, cell, kmf.grids, mf.xc, D[None],
                             kmf.kpts)).reshape(3, nao, nao).real
    f1 = np.asarray(_contract_xc_kernel_krks(kmf, mf.xc, P)[0][1:]).reshape(3, nao, nao).real
    de = np.zeros((cell.natm, 3))
    for ia, (p0, p1) in enumerate(cell.aoslice_by_atom()[:, 2:]):
        de[ia] = (2 * np.einsum('xij,ij->x', vxc[:, p0:p1], (D + P)[p0:p1])
                  + np.einsum('xij,ij->x', f1[:, p0:p1], D[p0:p1]))
    return de


@pytest.mark.parametrize("cached", (False, True))
@pytest.mark.parametrize("blksize", (None, 768))
@pytest.mark.parametrize("xc", ("pbe", "lda,vwn"))
def test_xc_deriv_contracted_matches_skeletons(xc, blksize, cached):
    import cupy as cp
    from gpu4pyscf.pbc import dft as gdft
    from lib_pprpa.gpu_response import fused_response
    from lib_pprpa.grad.xc_deriv_gpu import xc_deriv_contracted
    cell, mf = _diamond(xc)
    occ = mf.mo_occ
    o, v = mf.mo_coeff[:, occ > 0], mf.mo_coeff[:, occ == 0]
    t = np.random.default_rng(1).standard_normal((v.shape[1], o.shape[1])) * .1
    P = v @ t @ o.T
    P = P + P.T + .05 * o @ o.T
    D = mf.make_rdm1()
    ref = _reference(mf, D, P)

    kmf = gdft.KRKS(cell, kpts=np.zeros((1, 3)), xc=xc)
    kmf.mo_coeff = cp.asarray(mf.mo_coeff)[None]
    kmf.mo_energy = cp.asarray(mf.mo_energy)[None]
    kmf.mo_occ = cp.asarray(mf.mo_occ)[None]
    kmf.grids.build()
    xc_kernel = fused_response(cell, kmf).reference_xc if cached else None
    got = xc_deriv_contracted(kmf, D, P, xc_kernel=xc_kernel, blksize=blksize)
    assert got.shape == (cell.natm, 3)
    got = cp.asnumpy(got)
    assert np.abs(got - ref).max() < 1e-10 * np.abs(ref).max()


@pytest.mark.parametrize("cached", (False, True))
@pytest.mark.parametrize("blksize", (None, 768))
@pytest.mark.parametrize("xc", ("pbe", "lda,vwn"))
def test_coulomb_matches_jk_energy_per_atom(xc, blksize, cached):
    """The J part of the pass, Q(D + P) - Q(P), against gpu4pyscf's FFTDF jk_energy_per_atom."""
    import cupy as cp
    from gpu4pyscf.pbc import dft as gdft
    from gpu4pyscf.pbc.grad import krhf as krhf_g
    from lib_pprpa.gpu_response import fused_response
    from lib_pprpa.grad.xc_deriv_gpu import xc_deriv_contracted
    cell, mf = _diamond(xc)
    occ = mf.mo_occ
    o, v = mf.mo_coeff[:, occ > 0], mf.mo_coeff[:, occ == 0]
    t = np.random.default_rng(3).standard_normal((v.shape[1], o.shape[1])) * .1
    P = v @ t @ o.T
    P = P + P.T + .05 * o @ o.T
    D = mf.make_rdm1()
    kpts = np.zeros((1, 3))
    kmf = gdft.KRKS(cell, kpts=kpts, xc=xc)
    kmf.exxdiv = None
    kmf.mo_coeff = cp.asarray(mf.mo_coeff)[None]
    kmf.mo_energy = cp.asarray(mf.mo_energy)[None]
    kmf.mo_occ = cp.asarray(mf.mo_occ)[None]
    kmf.grids.build()
    eJ = cp.asnumpy(krhf_g.jk_energy_per_atom(
        kmf, cp.asarray(np.stack([D + P, P]))[:, None], kpts, j_factor=1.0,
        sr_factor=0.0, lr_factor=0.0, omega=0.0, exxdiv=None))
    ref = eJ[0] - eJ[1]
    xc_kernel = fused_response(cell, kmf).reference_xc if cached else None
    got = cp.asnumpy(
        xc_deriv_contracted(kmf, D, P, xc_kernel=xc_kernel, coulomb=True, blksize=blksize)
        - xc_deriv_contracted(kmf, D, P, xc_kernel=xc_kernel, blksize=blksize))
    assert np.abs(got - ref).max() < 1e-10 * np.abs(ref).max()
