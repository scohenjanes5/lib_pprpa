"""GPU pp-RPA nuclear gradient of a Gamma-point 3D cell with Gaussian density fitting.

One integral approximation throughout: the CPU reference's ``pyscf.pbc.df.GDF``, the Davidson
operator of :func:`lib_pprpa.pbc_gdf.make_pprpa_gdf` from its factors, and every Coulomb and
exchange derivative (reference, pp-RPA pair density, CPHF response) from gpu4pyscf's GDF with
the same auxiliary basis.  Restricted real Gamma-point HF and LDA/GGA/global-hybrid KS
references; range-separated functionals are rejected (their long-range term would need AFT).
"""

from __future__ import annotations

import copy

import cupy as cp
import numpy as np
from scipy.linalg import block_diag
from pyscf.lib import logger
from pyscf.pbc.dft.gen_grid import BeckeGrids as CPUBeckeGrids
from gpu4pyscf.pbc import dft as gdft, scf as gscf
from gpu4pyscf.pbc.df.df import GDF as GPU_GDF
from gpu4pyscf.pbc.df.int3c2e import SRInt3c2eOpt
from gpu4pyscf.pbc.df.rsdf_builder import _guess_omega
from gpu4pyscf.pbc.dft import BeckeGrids as GPUBeckeGrids
from gpu4pyscf.pbc.dft.gen_grid import UniformGrids

from lib_pprpa.grad import pprpa_gamma as _cpu
from lib_pprpa.grad.gdf_jk_deriv import ejk_derivatives
from lib_pprpa.grad.grad_utils import get_xy_full
from lib_pprpa.grad.hcore_contracted import hcore_deriv_contracted
from lib_pprpa.grad.pbc_xc_response import relaxed_xc_gradient_becke
from lib_pprpa.grad.pprpa import make_rdm1_relaxed_warm
from lib_pprpa.grad.pprpa_gamma_gpu import ao_densities, make_gpu_vresp, overlap_ppnl_force
from lib_pprpa.grad.xc_deriv_gpu import xc_deriv_contracted
from lib_pprpa.gpu_gdf import build_tiered_gdf, cderi_metric_factor, cderi_pair_exchange
from lib_pprpa.gpu_mem import pooled
from lib_pprpa.pbc_gdf import validate_gdf_context, validate_gdf_mf


def _hybrid_fraction(mf, gpu_mf):
    """The global exact-exchange fraction of mf (1 for HF); LDA/GGA, no range separation."""
    if not hasattr(mf, "xc"):
        return 1.0
    xc_type = gpu_mf._numint._xc_type(mf.xc)
    if xc_type not in ("LDA", "GGA"):
        raise NotImplementedError(
            "GDF ppRPA gradients currently support LDA and GGA functionals only")
    omega, _, hybrid = gpu_mf._numint.rsh_and_hybrid_coeff(mf.xc)
    if abs(omega) > 1e-12:
        raise NotImplementedError(
            "range-separated GDF ppRPA gradients are not implemented; "
            "using AFT for the long-range term would mix integral backends")
    return float(hybrid)


def make_gpu_gdf_mf(mf, gpu_df=None, gpu_grids=None):
    """Mirror a converged CPU Gamma GDF reference on GPU without changing it.

    The already-built CPU auxiliary basis (after any exponent pruning) is
    copied exactly.  The GPU metric threshold and reciprocal mesh are then set
    to the CPU values.
    """
    cpu_df = validate_gdf_mf(mf)
    if cpu_df.auxcell is None:
        cpu_df.build(j_only=False)

    cell = mf.cell
    kpts = np.asarray(mf.kpts).reshape(-1, 3)
    if hasattr(mf, "xc"):
        gpu_mf = gdft.KRKS(cell, kpts=kpts, xc=mf.xc)
        source_grids = getattr(mf, "grids", None)
        if gpu_grids is not None:
            gpu_mf.grids = gpu_grids
        elif isinstance(source_grids, CPUBeckeGrids):
            gpu_mf.grids = GPUBeckeGrids(cell)
            gpu_mf.grids.level = source_grids.level
            gpu_mf.grids.atom_grid = copy.deepcopy(source_grids.atom_grid)
            gpu_mf.grids.radi_method = source_grids.radi_method
            gpu_mf.grids.prune = source_grids.prune
        # an explicitly selected uniform mesh defines the XC energy and response
        elif getattr(source_grids, "mesh", None) is not None:
            gpu_mf.grids.mesh = np.asarray(mf.grids.mesh, dtype=int)
    else:
        gpu_mf = gscf.KRHF(cell, kpts=kpts)

    mesh = cpu_df.mesh if cpu_df.mesh is not None else cell.mesh
    if gpu_df is None:
        gpu_df = GPU_GDF(cell, kpts)
        # the auxiliary basis that generated the CPU cderi, after any pruning
        gpu_df.auxbasis = copy.deepcopy(cpu_df.auxcell.basis)
        gpu_df.exp_to_discard = None
        gpu_df.linear_dep_threshold = cpu_df.linear_dep_threshold
        gpu_df.mesh = np.asarray(mesh, dtype=int)
        gpu_df.is_gamma_point = True
        # all rows in host memory, in a store that keeps the metric factor of the fit
        build_tiered_gdf(gpu_df, host_bytes=np.inf)
    elif (not np.array_equal(np.asarray(gpu_df.mesh, dtype=int), np.asarray(mesh, dtype=int))
            or gpu_df.linear_dep_threshold != cpu_df.linear_dep_threshold):
        raise ValueError("supplied gpu_df does not match the CPU GDF "
                         "(mesh or linear_dep_threshold differ)")

    gpu_mf.with_df = gpu_df
    gpu_mf.rsjk = None
    gpu_mf.exxdiv = mf.exxdiv
    gpu_mf.max_memory = mf.max_memory
    gpu_mf.verbose = mf.verbose
    gpu_mf.mo_coeff = cp.asarray(mf.mo_coeff)[None]
    gpu_mf.mo_energy = cp.asarray(mf.mo_energy)[None]
    gpu_mf.mo_occ = cp.asarray(mf.mo_occ)[None]
    gpu_mf.e_tot = mf.e_tot
    gpu_mf.converged = mf.converged
    return gpu_mf


class _GDFDerivativeEngine:
    """One reusable GPU4PySCF three-center derivative engine (Gamma point)."""

    def __init__(self, gpu_mf):
        self.gpu_mf = gpu_mf
        self.kpts = np.asarray(gpu_mf.kpts).reshape(-1, 3)
        if len(self.kpts) != 1 or abs(self.kpts).max() > 0:
            raise NotImplementedError("the GDF derivative engine is Gamma-point only")
        with_df = gpu_mf.with_df
        cell = gpu_mf.cell
        self.opt = SRInt3c2eOpt(
            cell, with_df.auxcell, _guess_omega(cell), np.ones(3, dtype=int)).build()
        self.linear_dep_threshold = with_df.linear_dep_threshold

    def jk_sum(self, terms, cross_terms=(), release_cderi=False):
        """Derivative of ``sum weight*(j_factor*E_J - k_factor/2*E_K)`` per atom over
        ``terms`` of (dm, hermi, j_factor, k_factor, exxdiv, weight), dm (nao, nao) symmetric
        for hermi=1 or antisymmetric for hermi=2 (no Coulomb part), plus the exchange cross
        parts ``weight*(-k_factor/2) Tr[dm K(dm2)]`` of ``cross_terms`` (dm, dm2, k_factor,
        exxdiv, weight) with a low-rank dm, with one pass of every integral
        (``gdf_jk_deriv.ejk_derivatives``), the densities' fit read from the reference's
        cderi.  ``release_cderi`` frees the cderi's device rows once that fit is read."""
        nao = self.gpu_mf.cell.nao
        for dm, hermi, j_factor, *_ in terms:
            if hermi not in (1, 2):
                raise ValueError("the periodic GDF derivative supports hermi=1 or 2")
            if hermi == 2 and abs(j_factor) > 1e-15:
                raise ValueError("an antisymmetric density has no Coulomb contribution")
            if dm.shape != (nao, nao):
                raise ValueError(f"GDF derivative density must be ({nao}, {nao})")
        for dm, dm2, *_ in cross_terms:
            if dm.shape != (nao, nao) or dm2.shape != (nao, nao):
                raise ValueError(f"GDF derivative densities must be ({nao}, {nao})")
        return np.asarray(ejk_derivatives(
            self.opt, terms, cross_terms, linear_dep_threshold=self.linear_dep_threshold,
            with_df=self.gpu_mf.with_df, release_cderi=release_cderi)[0])


def grad_elec(pprpa_grad, xy, mult, atmlst=None):
    """Evaluate the electronic GDF ppRPA gradient."""
    mf = pprpa_grad.mf
    pprpa = pprpa_grad.base
    validate_gdf_context(pprpa, mf)

    cell = mf.cell
    if atmlst is None:
        atmlst = range(cell.natm)
    if mult not in ("s", "t"):
        raise ValueError(f"invalid multiplicity {mult!r}")
    log = logger.new_logger(mf)
    t0 = log.init_timer()

    is_ks = hasattr(mf, "xc")
    nocc_all = cell.nelectron // 2
    nocc, nvir = pprpa.nocc, pprpa.nvir
    nfo = nocc_all - nocc
    mo = np.asarray(mf.mo_coeff)

    gpu_mf = make_gpu_gdf_mf(mf, gpu_df=pprpa_grad.gpu_df, gpu_grids=pprpa_grad.gpu_grids)
    hybrid = _hybrid_fraction(mf, gpu_mf)
    gdf_deriv = _GDFDerivativeEngine(gpu_mf)
    vresp = make_gpu_vresp(cell, mf, gpu_mf=gpu_mf) if is_ks else None

    # The exchange K[X + Y] @ orbp of the active pair density X + Y = orbp M orbp^T, M =
    # diag(y, x), from one pass over the GPU GDF cderi with L_P orbp: no nao^2 K.
    occ_y, vir_x = get_xy_full(
        xy, pprpa.oo_dim, mult, nocc=nocc, nvir=nvir)
    orbp = mo[:, nfo:nfo + nocc + nvir]
    pair_k = cderi_pair_exchange(gpu_mf.with_df, orbp, block_diag(occ_y, vir_x)).get()
    t0 = log.timer("pp-RPA GDF gradient: pair exchange", *t0)

    p_mo, w_mo = make_rdm1_relaxed_warm(pprpa_grad, mf, xy, mult, vresp=vresp,
                                        pair_k=pair_k)
    xc_kernel = vresp.reference_xc if is_ks else None
    vresp = pair_k = None
    d, p, w = ao_densities(pprpa_grad, mf, p_mo, w_mo)
    total = d + p

    cocc = mo[:, nfo:nfo + nocc]
    cvir = mo[:, nfo + nocc:nfo + nocc + nvir]
    pair = cvir @ vir_x @ cvir.T + cocc @ occ_y @ cocc.T

    dg, pg, tg, xg = (cp.asarray(a) for a in (d, p, total, pair))
    de = np.zeros((cell.natm, 3))

    t0 = log.init_timer()
    de += hcore_deriv_contracted(cell, gpu_mf.kpts, tg)
    t0 = log.timer("pp-RPA GDF gradient: hcore derivative", *t0)

    # E_xc[D] + dE_xc/dD[P]; no Coulomb or exchange term, those are all GDF below.  It runs
    # before the GDF pass, which may release the cderi's device rows, while the response's
    # cached XC kernel is still held.
    if is_ks:
        if isinstance(gpu_mf.grids, UniformGrids):
            de += cp.asnumpy(xc_deriv_contracted(gpu_mf, dg, pg, xc_kernel=xc_kernel))
        else:
            de += relaxed_xc_gradient_becke(gpu_mf, dg, pg, pprpa_grad.xc_density_epsilon)
        t0 = log.timer("pp-RPA GDF gradient: XC derivative", *t0)
    xc_kernel = None

    # J(D+P)-J(P) isolates J(D) + the D/P cross derivative; the hybrid exchange K(D+P)-K(P)
    # is K(D) plus the D/P cross term, so no exchange term carries P on both sides.
    terms = [(tg, 1, 1.0, 0.0, None, 1.0),
             (pg, 1, 1.0, 0.0, None, -1.0)]
    cross_terms = []
    if hybrid != 0:
        terms.append((dg, 1, 0.0, hybrid, mf.exxdiv, 1.0))
        cross_terms.append((dg, pg, hybrid, mf.exxdiv, 1.0))

    # GPU4PySCF's GDF derivative is that of -(k_factor/4) Tr[D K(D)]: k_factor=2 has the
    # ppRPA magnitude; the antisymmetric (triplet) and symmetric (singlet) parts of the pair
    # density enter with opposite signs under the ppRPA metric.
    xa = (xg - xg.T) * 0.5
    xs = (xg + xg.T) * 0.5
    if float(cp.max(cp.abs(xa))) > 1e-10:
        terms.append((xa, 2, 0.0, 2.0, None, 1.0))
    if float(cp.max(cp.abs(xs))) > 1e-10:
        terms.append((xs, 1, 0.0, 2.0, None, -1.0))
    de += gdf_deriv.jk_sum(terms, cross_terms, release_cderi=pprpa_grad.release_cderi_device)
    t0 = log.timer("pp-RPA GDF gradient: GDF Coulomb and exchange derivatives", *t0)

    de += overlap_ppnl_force(cell, gpu_mf.kpts, w, total)
    log.timer("pp-RPA GDF gradient: overlap and nonlocal PP derivatives", *t0)
    return de[list(atmlst)]


class Gradients(_cpu.Gradients):
    """Consistent periodic GDF ppRPA gradient driver."""

    def __init__(self, pprpa, mf, mult="t", state=0, gpu_df=None, gpu_grids=None):
        validate_gdf_context(pprpa, mf)
        self.mf = mf
        # Optional pre-built GPU GDF and grids, reused across evaluations.  The gradient's fit
        # reads gpu_df's cderi with the metric factor it was fitted with: checked here, before
        # the CPHF solve.
        if gpu_df is not None:
            cderi_metric_factor(gpu_df)
        self.gpu_df = gpu_df
        self.gpu_grids = gpu_grids
        # The GDF derivative pass frees a tiered gpu_df's device rows once the densities' fit
        # has read them; a caller reusing gpu_df for another gradient sets this False.
        self.release_cderi_device = True
        # step of the central density difference of the Becke-grid XC response
        self.xc_density_epsilon = 1e-3
        self.base = pprpa
        self.mol = mf.cell
        self.cell = mf.cell
        self.state = state
        self.verbose = self.mol.verbose
        self.mult = mult
        self.rdm1e = None
        self.atmlst = None
        self.de = None

    def grad_elec(self, xy, mult, atmlst):
        # the grid passes (CPHF response, hcore, Vxc) allocate blocks over gpu4pyscf's
        # cudaMalloc threshold every iteration: pool them
        with pooled():
            return grad_elec(self, xy, mult, atmlst)


Grad = Gradients


__all__ = ["Grad", "Gradients", "grad_elec", "make_gpu_gdf_mf"]
