'''Shared pieces of the batched-FFT Coulomb kernels on the uniform grid (Gamma point).

For a batch of real codensities rho_P(g) = A[a_P](g) B[b_P](g) the kernels form
vR = ifft(w(G) fft(rho)), w = (vol / ngrid) 4 pi / |G|^2, and contract vR with other
codensities.  The transform runs real-to-complex on the half mesh with the kernel
symmetrised, (w(G) + w(-G)) / 2: C2R assumes a Hermitian spectrum and pyscf's
``ifft(...).real`` only sees the even part of w, which differs from w on the Nyquist
planes of an even mesh in a non-orthogonal cell.
'''

import threading

import numpy as np
import cupy as cp
import cupyx.scipy.fft as cufft
from pyscf import lib
from gpu4pyscf.pbc import tools as gtools
from gpu4pyscf.pbc.df.fft import FFTDF
from gpu4pyscf.pbc.dft import numint as gnumint

from lib_pprpa.gpu_mem import free_bytes, plan_budget

__all__ = ['mo_on_grid', 'codensity', 'half_kernel', 'coulomb_potential', 'hartree_sorted',
           'exchange_coulG', 'ao_project', 'ao_force']

_KPTS0 = np.zeros((1, 3))
_GRID_BLK_MIN = 4096
# Device bytes per (component, AO, grid point) of eval_ao_kpts: its output, no transient.
_AO_BYTES = 8
# AO-grid passes are serialised across device threads (gpu_multi).
_AO_GRID_LOCK = threading.RLock()
# batch shape whose cuFFT plans this thread's plan cache holds (coulomb_potential)
_PLAN_SHAPE = threading.local()


def _ao_loop(cell, mesh, deriv=0, extra_per_point=0):
    '''AO values on the uniform grid in chunks, so the (ngrid, nao) array is never resident.

    Yields (g0, g1, aoT) with aoT (nao, g1-g0), real at Gamma, for ``deriv=0``;
    with ``deriv=1`` the raw (4, g1-g0, nao) values and gradients.
    ``extra_per_point`` is what the caller holds per grid point besides the AO
    block and its evaluation transient.  The caller's loop variable keeps the
    previous chunk (and its per-point arrays) alive while the next one is
    evaluated, so the plan holds two of each.
    '''
    coords = cell.gen_uniform_grids(mesh)
    ngrid = len(coords)
    ncomp = 1 + 3 * deriv
    blksize = plan_budget(free_bytes()) // (2 * (_AO_BYTES * ncomp * cell.nao
                                                  + int(extra_per_point)))
    blksize = max(1, min(ngrid, max(_GRID_BLK_MIN, blksize)))
    with _AO_GRID_LOCK:
        try:
            for g0, g1 in lib.prange(0, ngrid, blksize):
                ao = cp.asarray(
                    gnumint.eval_ao_kpts(cell, coords[g0:g1], kpts=_KPTS0, deriv=deriv)[0])
                yield g0, g1, (ao.T if deriv == 0 else ao)
        finally:
            cp.cuda.Device().synchronize()


def mo_on_grid(cell, mo_coeffs, mesh):
    '''MO values on the uniform grid, one (nmo, ngrid) CuPy array per coefficient set;
    one AO evaluation serves every set.'''
    ngrid = int(np.prod(mesh))
    with _AO_GRID_LOCK:
        mos = [cp.asarray(m, dtype=np.float64) for m in mo_coeffs]
        outs = [cp.empty((m.shape[1], ngrid)) for m in mos]
        extra = 8 * sum(m.shape[1] for m in mos)
        for g0, g1, aoT in _ao_loop(cell, mesh, extra_per_point=extra):
            for out, m in zip(outs, mos):
                out[:, g0:g1] = m.T @ aoT
    return outs


# rho[P, g] = A[aidx[P], g] * B[bidx[P], g] in one pass: two reads and one
# write per element, no gathered temporaries.
_CODENSITY = cp.ElementwiseKernel(
    'raw float64 A, raw float64 B, raw int32 aidx, raw int32 bidx, int64 ngrid, int64 P0',
    'float64 rho',
    '''
    const long long row = i / ngrid;
    const long long g = i - row * ngrid;
    const long long P = P0 + row;
    rho = A[(long long)aidx[P] * ngrid + g] * B[(long long)bidx[P] * ngrid + g];
    ''',
    'pprpa_codensity')


def codensity(A, B, aidx, bidx, P0, P1, out=None):
    '''Codensities of pairs [P0, P1) as (P1-P0, ngrid); A, B are (n, ngrid) grids
    and aidx, bidx int32 device arrays mapping a pair to its rows.'''
    if out is None:
        out = cp.empty((P1 - P0, A.shape[1]))
    _CODENSITY(A, B, aidx, bidx, A.shape[1], P0, out)
    return out


def exchange_coulG(cell, mesh, omega, alpha, hyb, exxdiv):
    '''Kernel hyb * SR(omega) + alpha * LR(omega) of a hybrid's exact exchange (gpu4pyscf's
    ``weighted_coulG`` with lr_factor=alpha, sr_factor=hyb; the same kernel KRKS._get_jk
    applies), in ``get_coulG``'s normalisation: weighted_coulG carries the FFT weight kws.'''
    kws = cp.asarray(cell.get_Gv_weights(mesh)[2])
    return FFTDF(cell).weighted_coulG(np.zeros(3), exxdiv, mesh, omega,
                                      lr_factor=alpha, sr_factor=hyb) / kws


def half_kernel(w_flat, mesh):
    '''The kernel w(G) symmetrised and cut to the R2C half mesh (nx, ny, nz//2 + 1).'''
    nx, ny, nz = (int(m) for m in mesh)
    w = cp.asarray(w_flat).reshape(nx, ny, nz)
    ix, iy, iz = (cp.asarray((-np.arange(n)) % n) for n in (nx, ny, nz))   # G -> -G
    ws = 0.5 * (w + w[ix][:, iy][:, :, iz])
    return cp.ascontiguousarray(ws[:, :, :nz // 2 + 1])


def coulomb_potential(rho, mesh, w_half):
    '''ifft(fft(rho) * w) for a batch of real functions, (f, ngrid) -> (f, ngrid),
    through the real-to-complex half mesh with the symmetrised kernel.

    The cuFFT plans of one batch shape stay cached per thread; a new shape (the
    short last batch of a loop) clears them first, so the planners' bytes per
    transform hold: two shapes' work areas never coexist.
    '''
    nx, ny, nz = (int(m) for m in mesh)
    shape = (rho.shape[0], nx, ny, nz)
    if getattr(_PLAN_SHAPE, 'shape', None) != shape:
        cp.fft.config.get_plan_cache().clear()
        _PLAN_SHAPE.shape = shape
    vG = cufft.rfftn(rho.reshape(-1, nx, ny, nz), axes=(1, 2, 3))
    vG *= w_half
    vR = cufft.irfftn(vG, s=(nx, ny, nz), axes=(1, 2, 3), overwrite_x=True)
    return vR.reshape(rho.shape[0], -1)


def hartree_sorted(cell, mesh, rho, order, coulG=None):
    '''v_H[rho] = ifft(coulG fft(rho)).real, CuPy, for real densities rho (n, ngrid) or (ngrid,)
    whose grid points come in the order ``order`` (``grids.argsort``, as block_loop with
    sort_grids=True), returned in that order; coulG defaults to ``get_coulG`` on ``mesh``.'''
    if coulG is None:
        coulG = gtools.get_coulG(cell, mesh=mesh)
    order = cp.asarray(order)
    rho_g = cp.empty(rho.shape)
    rho_g[..., order] = rho                            # mesh order for the FFT
    v = gtools.ifft(coulG * gtools.fft(rho_g, mesh), mesh).real
    return v[..., order]


def ao_project(cell, mesh, W):
    '''(vol / ngrid) sum_g ao(g) W(g)^T, CuPy (nao, nket) on W's device: K C for the potential
    grids W (nket, ngrid) of an exchange K on the kets C.'''
    with W.device:
        K = cp.zeros((cell.nao, W.shape[0]))
        for g0, g1, aoT in _ao_loop(cell, mesh, extra_per_point=8 * W.shape[0]):
            K += aoT @ W[:, g0:g1].T
        return K * (cell.vol / W.shape[1])


def ao_force(cell, mesh, W, L):
    '''-2 sum_{i in A} sum_m L_im (vol / ngrid) sum_g d_x ao_i(g) W_m(g), NumPy (natm, 3): the
    exchange force (dE/dR) of the potential grids W (nket, ngrid) against L (nao, nket).  The
    sign: ``eval_ao(deriv=1)`` differentiates by the electron coordinate.'''
    with W.device:
        G = cp.zeros((3, cell.nao, W.shape[0]))
        for g0, g1, ao in _ao_loop(cell, mesh, deriv=1, extra_per_point=8 * W.shape[0]):
            Wc = cp.ascontiguousarray(W[:, g0:g1])
            for x in range(3):
                G[x] += ao[1 + x].T @ Wc.T
        t = cp.einsum('xim,im->xi', G, cp.asarray(L, dtype=np.float64)).get()
    t *= cell.vol / W.shape[1]
    de = np.zeros((cell.natm, 3))
    for ia, (_, _, p0, p1) in enumerate(cell.aoslice_by_atom()):
        de[ia] = -2.0 * t[:, p0:p1].sum(axis=1)
    return de
