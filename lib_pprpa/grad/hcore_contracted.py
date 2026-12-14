"""Density-contracted one-electron nuclear derivative at the Gamma point.

The kinetic + local-potential derivative of ``gpu4pyscf.pbc.grad.krhf.hcore_generator`` traced
with a symmetric density for all atoms at once: the density goes on the uniform mesh once and
each atom's local-potential term is a reciprocal-space dot product (Parseval).  The AO-centre
terms are the kinetic ``int1e_ipkin`` contraction (``contract_h1e_dm``) and the local
potential's, traced in the same AO pass.  Local pseudopotentials use gpu4pyscf's
``eval_vpplocG`` / ``_pploc_derivatives``; all-electron cells ``eval_nucG`` and a plane-wave
blocked nuclear Coulomb force.  Gamma point only.
"""

import numpy as np
import cupy as cp
from gpu4pyscf.lib.cupy_helper import contract
from gpu4pyscf.pbc import tools
from gpu4pyscf.pbc.dft import numint as pbc_numint
from gpu4pyscf.pbc.dft.gen_grid import UniformGrids
from gpu4pyscf.pbc.dft.multigrid import eval_nucG, eval_vpplocG
from gpu4pyscf.pbc.dft.multigrid_v3 import _get_Gv_bases, _pploc_derivatives
from gpu4pyscf.pbc.grad.rhf import contract_h1e_dm
from gpu4pyscf.pbc.gto import int1e
from gpu4pyscf.pbc.tools.pbc import get_coulG

from lib_pprpa.gpu_mem import free_bytes, plan_budget

__all__ = ['hcore_deriv_contracted']


def hcore_deriv_contracted(cell, kpts, dm):
    '''sum_ia einsum('kxij,kji->x', hcore_deriv(ia), dm) for all atoms at once.

    dm : (nao, nao) real symmetric AO density at Gamma.
    Returns (natm, 3) NumPy, the per-atom loop's value up to summation order.
    '''
    kpts = np.asarray(kpts).reshape(-1, 3)
    if len(kpts) != 1 or abs(kpts).max() > 0:
        raise NotImplementedError("hcore_deriv_contracted is Gamma-point only")
    nao = cell.nao
    mesh = cell.mesh
    ngrids = int(np.prod(mesh))
    dm = cp.asarray(dm)

    # --- total local potential, then on the grid in block_loop(sort_grids=True) order
    ni = pbc_numint.KNumInt()
    grids = UniformGrids(cell)
    order = cp.asarray(grids.argsort())
    if cell._pseudo:
        vG = eval_vpplocG(cell, mesh)
    else:
        vG = eval_nucG(cell, mesh)                      # -sum_a Z_a SI_a coulG
    vlocR = tools.ifft(vG, mesh).real[order]

    # --- one AO pass: the density, and the AO-centre local-potential term without its
    # (3, nao, nao) matrix: for symmetric dm the two slices of
    # h1_loc[x, i, j] = sum_g d_x ao_i ao_j vloc trace to 2 sum_{i in A} q[x, i],
    # q[x, i] = sum_g d_x ao_i (dm ao)_i vloc
    rho = cp.empty(ngrids, dtype=cp.float64)
    q = cp.zeros((3, nao))
    g0 = g1 = 0
    for ao_ks, weight, coords in ni.block_loop(cell, grids, 1, kpts, sort_grids=True):
        aoT = ao_ks[0].transpose(0, 2, 1)             # (4, nao, blk), contiguous
        g0, g1 = g1, g1 + len(weight)
        z = dm @ aoT[0]
        contract('ig,ig->g', aoT[0], z, out=rho[g0:g1])
        z *= vlocR[g0:g1]
        contract('xig,ig->xi', aoT[1:], z, beta=1, out=q)
        aoT = z = None
    assert g1 == ngrids
    # block_loop(sort_grids=True) delivered points in argsort order; undo it
    rho_unsorted = cp.empty_like(rho)
    rho_unsorted[order] = rho
    rho_G = tools.fft(rho_unsorted, mesh)            # unnormalised, as numpy

    # --- per-atom reciprocal-space dot: sum_g vloc_R rho = (1/N) Re sum_G vloc_g^* rho_G
    if cell._pseudo:
        # _pploc_derivatives takes rho(G) scaled to the cell volume and returns the (natm, 3)
        # atom gradient and the strain
        Gv_bases = _get_Gv_bases(mesh, cell.reciprocal_vectors())
        de = _pploc_derivatives(cell, rho_G * (cell.vol / ngrids), Gv_bases)[0]
    else:
        de = _nuclear_coulomb_force(cell, mesh, rho_G)
    de = cp.asnumpy(de)

    # --- AO-centre terms: the kinetic one as gpu4pyscf.pbc.grad.krhf.grad_elec (hcore_generator
    # subtracts h1 on both AO indices), and the local potential's -2 sum_{i in A} q[x, i]
    de -= contract_h1e_dm(cell, int1e.int1e_ipkin(cell, kpts), dm[None], hermi=1)
    q = cp.asnumpy(q)
    for ia, (p0, p1) in enumerate(cell.aoslice_by_atom()[:, 2:]):
        de[ia] -= 2 * q[:, p0:p1].sum(axis=1)
    return de


def _nuclear_coulomb_force(cell, mesh, rho_G):
    '''All-electron analogue of ``_pploc_derivatives``: the (natm, 3) gradient of the nuclear
    potential -sum_a Z_a SI_a coulG against the unnormalised ``rho_G``.

    Blocked over plane waves: the unblocked form holds several (natm, nG) complex arrays at
    once.  Blocking changes no arithmetic and no reduction order per element.
    '''
    natm = cell.natm
    ngrids = int(np.prod(mesh))
    Gv = cp.asarray(cell.get_Gv(mesh))                 # (nG, 3)
    atom_coords = cp.asarray(cell.atom_coords())       # (natm, 3)
    Z = cp.asarray(cell.atom_charges(), dtype=cp.float64)
    # get_coulG zeroes the first G it is given as G = 0, so it takes the whole mesh
    coulG = get_coulG(cell, mesh=mesh, Gv=Gv)
    # at most 6 (natm, blk) complex arrays live at once (SI_b, coef_b and the
    # temporaries of its product with rho_G)
    blk = int(max(1, min(ngrids, plan_budget(free_bytes()) // max(1, natm * 16 * 6))))
    de = cp.zeros((natm, 3))
    for g0 in range(0, ngrids, blk):
        g1 = min(g0 + blk, ngrids)
        Gv_b = Gv[g0:g1]
        # SI[a,g] = exp(-i G_g . R_a), same convention as aft.get_SI
        SI_b = cp.exp(-1j * (atom_coords @ Gv_b.T))   # (natm, blk)
        coef_b = 1j * Z[:, None] * SI_b * coulG[g0:g1]
        # vloc_g[A,x,G] = Gv[G,x] * coef[A,G]
        de += cp.einsum('gx,ag->ax', Gv_b, (coef_b.conj() * rho_G[g0:g1])).real
        SI_b = coef_b = None
    return de / ngrids
