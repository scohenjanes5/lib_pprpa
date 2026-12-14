"""GPU (gpu4pyscf) pp-RPA Gamma-point nuclear gradient, the counterpart of ``grad.pprpa_gamma``.

The relaxed density is ``make_rdm1_relaxed_rhf_pprpa``'s with the GPU CPHF response of
``make_gpu_vresp``.  Terms (D reference, P relaxed correction, T = D + P, W energy-weighted):
hcore ``hcore_deriv_contracted(T)``; J with Vxc and fxc ``xc_deriv_contracted`` (KS), or
``jk_energy_per_atom`` Q(T) - Q(P) (RHF); hybrid K ``reference_exchange_force``; pairing K
``pairing_k_force_lowrank``; overlap and nonlocal PP ``overlap_ppnl_force(W, T)``.
Gamma point, RKS or RHF reference, LDA/GGA and (range-separated) hybrids.
"""
import numpy as np
import cupy as cp
from scipy.linalg import block_diag
from pyscf.grad import rhf as rhf_grad
from gpu4pyscf.pbc import dft as gdft, scf as gscf
from gpu4pyscf.pbc.df.df import GDF
from gpu4pyscf.pbc.df.fft import FFTDF
from gpu4pyscf.pbc.dft.gen_grid import UniformGrids
from gpu4pyscf.pbc.dft.numint import KNumInt
from gpu4pyscf.pbc.grad import krhf as krhf_g
from gpu4pyscf.pbc.grad.pp import vppnl_nuc_grad
from gpu4pyscf.pbc.gto import int1e

from lib_pprpa.grad.pprpa import make_rdm1_relaxed_warm
from lib_pprpa.grad import pprpa_gamma as _cpu
from lib_pprpa.grad.grad_utils import get_xy_full
from lib_pprpa.gpu_coulomb import ao_project, exchange_coulG
from lib_pprpa.gpu_emulation import emulation_available, fp64_emulation
from lib_pprpa.gpu_exchange import reference_exchange_force
from lib_pprpa.gpu_gdf_response import gdf_jk
from lib_pprpa.gpu_mem import pooled
from lib_pprpa.gpu_pairing_force import pair_potential_lowrank, pairing_k_force_lowrank
from lib_pprpa.gpu_response import fused_response
from lib_pprpa.grad.hcore_contracted import hcore_deriv_contracted
from lib_pprpa.grad.xc_deriv_gpu import xc_deriv_contracted

__all__ = ['Grad', 'Gradients', 'ao_densities', 'grad_elec', 'make_gpu_vresp',
           'overlap_ppnl_force']


def _fused_applies(kmf):
    '''``gpu_response.fused_response`` covers this KRKS: KNumInt on its uniform grids, FFTDF J
    and K, LDA/GGA (hybrid or not).'''
    ni = kmf._numint
    return (type(ni) is KNumInt and type(kmf.with_df) is FFTDF
            and kmf.j_engine is None and kmf.rsjk is None
            and ni._xc_type(kmf.xc) in ('LDA', 'GGA'))


def _gdf_fused_applies(kmf):
    '''``fused_response`` with ``gpu_gdf_response.gdf_jk`` covers this KRKS: KNumInt on uniform
    grids, a Gamma GDF with its cderi, LDA/GGA and their global hybrids.'''
    ni = kmf._numint
    return (type(ni) is KNumInt and isinstance(kmf.grids, UniformGrids)
            and type(kmf.with_df) is GDF and kmf.with_df._cderi is not None
            and kmf.j_engine is None and kmf.rsjk is None
            and ni._xc_type(kmf.xc) in ('LDA', 'GGA')
            and abs(ni.rsh_and_hybrid_coeff(kmf.xc)[0]) < 1e-12)


def _gpu_reference(cell, mf):
    '''The gpu4pyscf Gamma KRKS (KRHF without ``xc``) of the CPU reference mf: functional,
    exxdiv, max_memory, verbose and MOs, FFTDF and uniform grids.'''
    kpts = np.asarray(mf.kpts).reshape(-1, 3)
    assert len(kpts) == 1 and abs(kpts).max() < 1e-9, "GPU pp-RPA gradient is Gamma-point only"
    if hasattr(mf, 'xc'):
        kmf = gdft.KRKS(cell, kpts=kpts, xc=mf.xc)
    else:
        kmf = gscf.KRHF(cell, kpts=kpts)
    kmf.exxdiv = mf.exxdiv
    kmf.max_memory = mf.max_memory
    kmf.verbose = mf.verbose
    kmf.mo_coeff = cp.asarray(mf.mo_coeff)[None]
    kmf.mo_energy = cp.asarray(mf.mo_energy)[None]
    kmf.mo_occ = cp.asarray(mf.mo_occ)[None]
    return kmf


def make_gpu_vresp(cell, mf, gpu_mf=None, emulate=True):
    """GPU CPHF response (``singlet=None, hermi=1``) for Gamma KS.

    ``gpu_mf`` is the gpu4pyscf Gamma KRKS of mf (functional, exxdiv, MOs) whose grids and
    with_df the response uses; without it one with FFTDF and uniform grids is built from mf.
    LDA/GGA (and their hybrids) on the uniform-grid KNumInt with FFTDF run as
    ``gpu_response.fused_response`` (J inside the fxc pass, exact exchange from the MO factors
    of D, and with ``ket`` only V @ ket, the columns the CPHF iterations use); with a Gamma GDF
    (and its global hybrids) J and K come from one pass over its cderi per call
    (``gpu_gdf_response.gdf_jk``); everything else (MGGA, RSJK, other integrators) runs
    gpu4pyscf's ``KRKS.gen_response``.  Both cache the XC kernel once.

    ``vresp(dm, ket=None, cross=None)``, dm (nao, nao) or a stack (n, nao, nao): NumPy in ->
    NumPy out, CuPy in -> CuPy out.  ``vresp.reference_xc`` is the fused response's
    (rho, vxc, fxc) of the reference density (``xc_deriv_contracted``), else None.  With
    ``emulate`` the response runs under cuBLAS's ``performant`` fp64 emulation where the device
    gains from it (``gpu_emulation``).
    """
    kmf = _gpu_reference(cell, mf) if gpu_mf is None else gpu_mf
    if kmf.grids.coords is None:
        kmf.grids.build()

    nao = cell.nao
    strategy = 'performant' if emulate and emulation_available('performant') else None
    if _fused_applies(kmf):
        respond = fused_response(cell, kmf)
        reference_xc = respond.reference_xc
    elif _gdf_fused_applies(kmf):
        respond = fused_response(cell, kmf, jk=gdf_jk(kmf))
        reference_xc = respond.reference_xc
    else:
        reference_xc = None
        native_vresp = kmf.gen_response(singlet=None, hermi=1)

        def respond(dmg, ket=None, cross=None):
            v = native_vresp(dmg.reshape(-1, 1, nao, nao))[:, 0].reshape(dmg.shape)
            return v if ket is None else v @ ket

    def vresp(dm, ket=None, cross=None):
        want_device = isinstance(dm, cp.ndarray)
        dmg = cp.asarray(dm)
        if dmg.shape[-2:] != (nao, nao) or dmg.ndim not in (2, 3):
            raise ValueError(
                f"Gamma CPHF response expects ({nao}, {nao}) or a stack; got {dmg.shape}")
        with fp64_emulation(strategy):
            v = respond(dmg, None if ket is None else cp.asarray(ket),
                        None if cross is None else cp.asarray(cross))
        return v if want_device else cp.asnumpy(v)

    vresp.accepts_device_arrays = True
    vresp.accepts_ket = True
    vresp.accepts_cross = True
    vresp.accepts_stack = True
    vresp.reference_xc = reference_xc
    return vresp


def ao_densities(pprpa_grad, mf, p_mo, w_mo):
    '''AO densities (D, P, W) of the pp-RPA gradient, NumPy (nao, nao): the reference D, the
    relaxed correction P = C p_mo C^T, also stored as ``pprpa_grad.rdm1e``, and
    W = C w_mo C^T minus the reference's energy-weighted density (``pyscf.grad.rhf.make_rdm1e``).'''
    mo = np.asarray(mf.mo_coeff)
    d = np.asarray(mf.make_rdm1())
    p = mo @ p_mo @ mo.T
    w = mo @ w_mo @ mo.T - rhf_grad.make_rdm1e(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
    pprpa_grad.rdm1e = p
    return d, p, w


def overlap_ppnl_force(cell, kpts, w, t):
    '''(natm, 3) NumPy: the overlap term of the energy-weighted density w, with
    ``gpu4pyscf.pbc.grad.krhf``'s S^x = -int1e_ipovlp, plus the nonlocal pseudopotential term
    of the total density t, both (nao, nao) at Gamma.'''
    s1 = -int1e.int1e_ipovlp(cell, kpts)
    de = krhf_g.contract_h1e_dm(cell, s1, cp.asarray(w)[None], hermi=1)
    de += vppnl_nuc_grad(cell, np.asarray(t)[None], kpts=kpts)
    return de


def grad_elec(pprpa_grad, xy, mult, atmlst=None):
    mf = pprpa_grad.mf
    pprpa = pprpa_grad.base
    cell = mf.mol
    is_ks = hasattr(mf, "xc")
    kpts = mf.kpts
    if atmlst is None:
        atmlst = range(cell.natm)
    assert mult in ("t", "s"), "invalid mult %r" % mult

    nocc_all = cell.nelectron // 2
    nocc, nvir = pprpa.nocc, pprpa.nvir
    nfo = nocc_all - nocc
    mo = mf.mo_coeff

    kmf = _gpu_reference(cell, mf)
    vresp = make_gpu_vresp(cell, mf, gpu_mf=kmf) if is_ks else None
    # X + Y = orbp diag(y, x) orbp^T has rank <= the active space: the potential grids
    # of its codensities, built once, give both its exchange K[X + Y] @ orbp for the
    # relaxed density and the pp-RPA pairing exchange force
    # 2 sum_{i in A} sum_l (d_x K[X])_il X_il (exact for a general X)
    orbp = mo[:, nfo:nfo + nocc + nvir]
    occ_y, vir_x = get_xy_full(
        xy, pprpa.oo_dim, mult, nocc=nocc, nvir=nvir)
    Mp = block_diag(occ_y, vir_x)
    Wp = pair_potential_lowrank(cell, cell.mesh, orbp, Mp, devices=pprpa_grad.devices)
    pair_k = ao_project(cell, cell.mesh, Wp).get()
    de_pairing = pairing_k_force_lowrank(cell, cell.mesh, orbp, Mp, W=Wp)
    Wp = None
    P_mo, W_mo = make_rdm1_relaxed_warm(pprpa_grad, mf, xy, mult, vresp=vresp, pair_k=pair_k)
    xc_kernel = vresp.reference_xc if is_ks else None
    vresp = None
    D, P, W = ao_densities(pprpa_grad, mf, P_mo, W_mo)
    T = D + P

    # exchange factors as gpu4pyscf.pbc.grad.krks: hyb short range, alpha long range
    if is_ks:
        omega, alpha, hyb = kmf._numint.rsh_and_hybrid_coeff(mf.xc)
    else:
        omega, alpha, hyb = 0.0, 1.0, 1.0

    Dg, Pg, Tg = (cp.asarray(a) for a in (D, P, T))
    de = cp.zeros((cell.natm, 3))
    de += cp.asarray(hcore_deriv_contracted(cell, kpts, T))

    if not is_ks:
        # J reference via the polarization identity Q(D+P)-Q(P), batched (FFTDF); KS takes it
        # in the XC pass below
        eJ = krhf_g.jk_energy_per_atom(
            kmf, cp.stack([Tg, Pg])[:, None], kpts, j_factor=1.0,
            sr_factor=0.0, lr_factor=0.0, omega=0.0, exxdiv=None)
        de += cp.asarray(eJ[0] - eJ[1])

    if abs(hyb) > 1e-12 or abs(alpha) > 1e-12:
        # hybrid reference exchange via the same polarization identity, on the SCF's mesh
        coulG = exchange_coulG(cell, cell.mesh, omega, alpha, hyb, mf.exxdiv)
        de += cp.asarray(reference_exchange_force(cell, cell.mesh, mo, mf.mo_occ, coulG, P=P_mo))

    de += cp.asarray(de_pairing)

    # Vxc + v_H of D traced with 2T, fxc[P] + v_H[P] traced with D, on the response's kernel
    if is_ks:
        de += xc_deriv_contracted(kmf, Dg, Pg, xc_kernel=xc_kernel, coulomb=True)
    xc_kernel = None

    de = de.get() + overlap_ppnl_force(cell, kpts, W, T)
    return de[list(atmlst)] if not isinstance(atmlst, range) else de


class Gradients(_cpu.Gradients):
    """GPU pp-RPA Gamma-point gradient (see module docstring)."""

    def __init__(self, pprpa, mf, mult="t", state=0):
        super().__init__(pprpa, mf, mult=mult, state=state)
        # CUDA devices the pair-potential FFT pass (relaxed-density exchange and
        # pairing force) is dispatched over; None is the current device.
        self.devices = None

    def grad_elec(self, xy, mult, atmlst):
        # the grid passes (CPHF response, hcore, Vxc) and the FFT batches allocate blocks
        # over gpu4pyscf's cudaMalloc threshold every iteration: pool them
        with pooled():
            return grad_elec(self, xy, mult, atmlst)


Grad = Gradients
