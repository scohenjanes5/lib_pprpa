'''Density-contracted XC nuclear derivative of the pp-RPA gradient on the GPU (Gamma, KRKS).

The XC part of the gradient is the nuclear derivative of E_xc[D] + dE_xc/dD[P]: the Vxc
skeleton of the reference density D traced with 2 (D + P) and the fxc[P] skeleton traced with
D (``pyscf.pbc.grad.krks.get_vxc`` and ``grad_utils._contract_xc_kernel_krks``).  Both are sums
over grid points of AO derivatives times weighted AOs, so their traces only need the densities
on the grid: per block, z = [D; P] ao gives rho[D], rho[P] and the potential terms, and the
(3, nao, nao) skeletons are never formed (2 nao^2 x ngrid products for LDA, 4 for GGA).
Uniform grids, LDA and GGA; the reference vxc and fxc may come from the CPHF response's cache.

FFTDF J on the same mesh has the same two skeletons with the Hartree potential v_H[rho[D]] for
Vxc and the Hartree kernel v_H[2 rho[P]] for fxc (``coulomb``): its nuclear derivative, that of
Tr[(D + P) J[D + P]] / 2 - Tr[P J[P]] / 2, joins the pass after a value-only pass for rho[P].
'''

import numpy as np
import cupy as cp
from pyscf.lib import logger
from gpu4pyscf.dft.numint import _scale_ao
from gpu4pyscf.pbc import tools as gtools
from gpu4pyscf.pbc.df.fft import FFTDF
from gpu4pyscf.pbc.dft import numint as pbc_numint
from gpu4pyscf.pbc.dft.gen_grid import UniformGrids

from lib_pprpa.gpu_mem import free_bytes, plan_budget

__all__ = ['xc_deriv_contracted']

_KPTS0 = np.zeros((1, 3))
# grid blocks are multiples of this (gpu4pyscf numint's ALIGNED)
_BLK_ALIGN = 256
# elements of one AO block: gpu4pyscf's PBCeval_gto_deriv indexes it in int32
_AO_ELEMENTS_MAX = 2**31 - 1
# second-derivative AO components d_x d_c, c = x, y, z (XX XY XZ YY YZ ZZ = 4..9)
_D2 = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
# (nao, g) arrays a block holds besides its AO values: z (2), the weighted AOs (2), first,
# and the products and partial sums of the traces (3)
_EXTRA_PER_AO = 8

# out = sum over the reduced axis of a * b, no product temporary
_dot = cp.ReductionKernel('float64 a, float64 b', 'float64 y', 'a * b', 'a + b', 'y = a', '0',
                          'pprpa_xc_dot')


def xc_deriv_contracted(mf, dm0, dm1, xc_kernel=None, coulomb=False, blksize=None,
                        verbose=None):
    '''(natm, 3) CuPy: the nuclear derivative of E_xc[dm0] + dE_xc/dD[dm1] without grid
    response, i.e. for every atom a, sum over its AOs i and all j of
    2 Vxc'[x, i, j] (dm0 + dm1)[i, j] + fxc'[dm1][x, i, j] dm0[i, j].

    mf : gpu4pyscf Gamma-point KRKS on uniform grids (its grids and functional).
    dm0 : (nao, nao) real symmetric reference density (alpha + beta).
    dm1 : (nao, nao) real density response, symmetrised here.
    xc_kernel : (rho, vxc, fxc) of dm0 on ``mf.grids`` in ``block_loop(sort_grids=True)``
        order, as ``cache_xc_kernel1`` returns them (``fused_response``'s ``reference_xc``);
        else libxc runs per block.
    coulomb : also the FFTDF J derivative of Tr[(D + P) J[D + P]] / 2 - Tr[P J[P]] / 2;
        ``mf.with_df`` must be FFTDF on the mesh of ``mf.grids``.
    blksize : grid points per block, default from the free device memory.
    '''
    cell = mf.cell
    ni = mf._numint
    xc = mf.xc
    xctype = ni._xc_type(xc)
    if xctype not in ('LDA', 'GGA'):
        raise NotImplementedError(f'xc_deriv_contracted for {xctype} functionals')
    grids = mf.grids
    if not isinstance(grids, UniformGrids):
        raise NotImplementedError('xc_deriv_contracted needs uniform grids')
    if grids.coords is None:
        grids.build()
    log = logger.new_logger(mf, verbose)
    t0 = log.init_timer()
    gga = xctype == 'GGA'
    deriv = 2 if gga else 1
    ncomp = 4 if gga else 1
    nao = cell.nao
    ngrid = int(grids.size)

    dm0 = cp.asarray(dm0, dtype=np.float64)
    dm1 = cp.asarray(dm1, dtype=np.float64)
    # [D; P] for z = [D ao; P ao]; for GGA [2 (D + P), D] against the Vxc and fxc weighted AOs
    dms = cp.concatenate([dm0, (dm1 + dm1.T) * .5])
    if gga:
        dm_pot = cp.hstack([2 * (dms[:nao] + dms[nao:]), dms[:nao]])

    if xc_kernel is not None:
        rho_ref, vxc_all, fxc_all = xc_kernel
        if vxc_all.size != ncomp * ngrid or fxc_all.size != ncomp * ncomp * ngrid:
            raise ValueError(f'xc_kernel: vxc ({ncomp}, {ngrid}) and fxc '
                             f'({ncomp}, {ncomp}, {ngrid})')
        vxc_all = vxc_all.reshape(ncomp, ngrid)
        fxc_all = fxc_all.reshape(ncomp, ncomp, ngrid)

    ncomp_ao = (deriv + 1) * (deriv + 2) * (deriv + 3) // 6
    blk_max = _AO_ELEMENTS_MAX // (ncomp_ao * nao) // _BLK_ALIGN * _BLK_ALIGN
    if blksize is None:
        blksize = plan_budget(free_bytes()) // (8 * nao * (ncomp_ao + _EXTRA_PER_AO))
        blksize = blksize // _BLK_ALIGN * _BLK_ALIGN
    blksize = max(1, min(ngrid, blk_max, int(blksize)))
    log.debug('xc_deriv_contracted: %s, %d grid points in blocks of %d', xctype, ngrid, blksize)

    idx = grids.argsort(tile=8)                  # block_loop(sort_grids=True) order
    coords = grids.coords[idx]
    weights = grids.weights[idx]
    vh = None
    if coulomb:
        if type(mf.with_df) is not FFTDF or not np.array_equal(mf.with_df.mesh, grids.mesh):
            raise ValueError('coulomb: FFTDF J on the mesh of the XC grid')
        vh = _hartree(cell, grids, idx, coords, dms,
                      None if xc_kernel is None else rho_ref.reshape(-1, ngrid)[0], blksize)
    opt = pbc_numint._GTOvalOpt(cell, _KPTS0, deriv=deriv)
    q = cp.zeros((3, nao))
    for g0 in range(0, ngrid, blksize):
        g1 = min(g0 + blksize, ngrid)
        # (comp, nao, g) contiguous: eval_ao_kpts returns the transpose of that layout
        aoT = pbc_numint.eval_ao_kpts(cell, coords[g0:g1], _KPTS0, deriv=deriv,
                                      opt=opt)[0].transpose(0, 2, 1)
        z = (dms @ aoT[0]).reshape(2, nao, g1 - g0)
        # rho[D] and rho[P] (value, then gradient for GGA), D and P symmetric
        rho = cp.empty((2, ncomp, g1 - g0))
        rho[:, 0] = _dot(aoT[0], z, axis=1)
        for c in range(1, ncomp):
            rho[:, c] = 2 * _dot(aoT[c], z, axis=1)
        if xc_kernel is None:
            vxc, fxc = ni.eval_xc_eff(xc, rho[0], deriv=2, xctype=xctype)[1:3]
            vxc = vxc.reshape(ncomp, -1)
            fxc = fxc.reshape(ncomp, ncomp, -1)
        else:
            vxc, fxc = vxc_all[:, g0:g1], fxc_all[:, :, g0:g1]
        w = weights[g0:g1]
        # Vxc of D, and fxc of D times rho[P] (alpha + beta = 2 rho[P])
        wv = cp.stack([vxc * w, cp.einsum('yg,xyg->xg', 2 * rho[1], fxc) * w])
        if vh is not None:
            wv[:, 0] += vh[:, g0:g1] * w
        rho = None
        zd = z[0]                                # D ao
        zt = z[1]                                # 2 (D + P) ao
        zt += zd
        zt *= 2
        if gga:
            aow = cp.empty((2, nao, g1 - g0))
            _scale_ao(aoT[:4], wv[0], out=aow[0])
            _scale_ao(aoT[:4], wv[1], out=aow[1])
            first = dm_pot @ aow.reshape(2 * nao, g1 - g0)
            aow = None
        else:
            first = zt * wv[0, 0] + zd * wv[1, 0]
        for x in range(3):
            q[x] += _dot(aoT[x + 1], first, axis=1)
        first = None
        if gga:
            for c in range(3):
                s = zt * wv[0, c + 1] + zd * wv[1, c + 1]
                for x in range(3):
                    q[x] += _dot(aoT[_D2[x][c]], s, axis=1)
            s = None
        aoT = z = zt = zd = None

    aoslices = cell.aoslice_by_atom()
    de = cp.stack([-q[:, p0:p1].sum(axis=1) for p0, p1 in aoslices[:, 2:]])
    log.timer('xc_deriv_contracted', *t0)
    return de


def _hartree(cell, grids, idx, coords, dms, rho_d, blksize):
    '''(2, ngrid) v_H[rho[D]] and v_H[2 rho[P]] in block order; a value-only AO pass gives
    rho[P], and rho[D] unless ``rho_d`` holds it.'''
    nao = cell.nao
    ngrid = len(idx)
    need = dms if rho_d is None else dms[nao:]
    rho = cp.empty((2, ngrid))
    opt = pbc_numint._GTOvalOpt(cell, _KPTS0, deriv=0)
    for g0 in range(0, ngrid, blksize):
        g1 = min(g0 + blksize, ngrid)
        aoT = pbc_numint.eval_ao_kpts(cell, coords[g0:g1], _KPTS0, deriv=0, opt=opt)[0].T
        z = (need @ aoT).reshape(-1, nao, g1 - g0)
        rho[2 - len(z):, g0:g1] = _dot(aoT, z, axis=1)
        aoT = z = None
    if rho_d is not None:
        rho[0] = rho_d
    rho[1] *= 2
    mesh = np.asarray(grids.mesh)
    order = cp.asarray(idx)
    rho_g = cp.empty_like(rho)
    rho_g[:, order] = rho                              # mesh order for the FFT
    v = gtools.ifft(gtools.get_coulG(cell, mesh=mesh) * gtools.fft(rho_g, mesh), mesh).real
    return v[:, order]
