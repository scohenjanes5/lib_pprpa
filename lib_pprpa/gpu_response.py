'''Gamma-point KS response (J + fxc)[D] on the uniform grid in two AO passes, or one with a ``jk``.

gpu4pyscf's ``KRKS.gen_response`` builds fxc[D] (density and potential passes) and
J[D] (FFTDF ``get_j``: two more) apart: three passes, four nao^2 x ngrid products.
Here one density pass serves both (rho1[0] is J's density), J's potential joins the
fxc weights, and one potential pass builds the matrix: two passes, two products.  With
a ``ket`` (the occupied orbitals of a CPHF iteration) it returns V @ ket directly from
Z = ao0^T (aow ket) + aow^T (ao0 ket), 2 nk / nao of a nao^2 product.  A stack of
densities shares the AO evaluations of both passes.  A ``jk`` hook (another density fitting,
its exact exchange) takes J off the grid: the weights fxc rho1 are local, and one pass per AO
block builds rho1 and Z.  There the CPHF form D = c ket^T + ket c^T gives ao0 D from
ao0 [c | ket], nk-wide products in place of eval_rho's nao^2 one.  LDA/GGA, real symmetric
D (``hermi=1``); matches ``gen_response`` up to the summation order.  The reference density,
vxc and fxc stay on ``respond.reference_xc``.

Without a ``jk``, a hybrid's exchange -K[D]/2 comes from D over the MOs (``gpu_exchange``),
exact on the MO span: without a ket from D's eigen-factors on every MO (V P with P the
S-projector onto the MOs), on the ket (the occupied MOs) from D's occupied/virtual blocks or
factors, whichever takes fewer codensity pairs, and for the CPHF form D = cross ket^T +
ket cross^T from 1.5 nocc^2 pairs (``exchange_cross_ket``), not the nao^2 of FFTDF ``get_k``.
'''

import numpy as np
import cupy as cp
from gpu4pyscf.lib.cupy_helper import contract
from gpu4pyscf.pbc import tools as gtools
from gpu4pyscf.pbc.dft.numint import _scale_ao

from lib_pprpa.gpu_coulomb import exchange_coulG
from lib_pprpa.gpu_exchange import (exchange_cross_ket, exchange_ket, exchange_occ_ket, factor,
                                    projector)

__all__ = ['fused_response']

_KPTS0 = np.zeros((1, 3))


def _rho_cross(ao, kc, kc_swap, xctype):
    '''rho1 (ncomp, g) of D = c ket^T + ket c^T on an AO block and ao0 @ ket (g, nk), from
    ``kc`` = [c | ket] (nao, 2 nk) and ``kc_swap`` = [ket | c]^T (2 nk, nao): with
    aox = ao0 kc, rho1[0] = 2 (ao0 c).(ao0 ket) and ao0 D = aox kc_swap, the GGA
    rho1[1:] = 2 ao_x . (ao0 D) as ``eval_rho`` with hermi=1.
    '''
    nk = kc.shape[1] // 2
    ao0 = ao if xctype == 'LDA' else ao[0]
    aox = ao0 @ kc
    aok = aox[:, nk:]
    if xctype == 'LDA':
        return 2 * (aox[:, :nk] * aok).sum(axis=1)[None], aok
    rho = contract('xgi,gi->xg', ao, aox @ kc_swap)
    rho[1:] *= 2
    return rho, aok


def fused_response(cell, kmf, jk=None):
    '''``respond(dm, ket=None, cross=None)`` for the Gamma KRKS ``kmf`` (KNumInt on its uniform
    grids, LDA/GGA or their hybrids, ``kmf.mo_coeff`` set): (J + fxc - K/2)[dm] (nao, nao) for
    a real symmetric CuPy dm, or that matrix times ``ket`` (nao, nk), CuPy; without a ``jk``
    a hybrid's ket is the occupied columns of ``kmf.mo_coeff``.  dm may be a stack
    (n, nao, nao), the result then (n, ...).

    ``jk(dms, ket, cross)`` -> (J - hyb K/2)[dms] (n, nao, nao or nk) for the stack dms, times
    ket when given, replaces the FFTDF J (``gpu_gdf_response``).  ``cross`` (nao, nk) with a
    ket and one dm states dm = cross ket^T + ket cross^T; it goes to ``jk``, and with a ``jk``
    the grid builds the density from it.
    ``respond.reference_xc`` is (rho, vxc, fxc) of the reference density on the grid,
    as ``cache_xc_kernel1`` returns them.
    '''
    ni, grids, xc = kmf._numint, kmf.grids, kmf.xc
    if grids.coords is None:
        grids.build()
    xctype = ni._xc_type(xc)
    deriv = 0 if xctype == 'LDA' else 1
    ncomp = 1 + 3 * deriv
    ngrid = grids.coords.shape[0]
    weight = cell.vol / ngrid
    rho0, vxc, fxc = ni.cache_xc_kernel1(cell, grids, xc, kmf.make_rdm1(), 0, _KPTS0,
                                         is_rhf=True)
    order = cp.asarray(grids.argsort(tile=8))              # block_loop(sort_grids=True)
    if jk is None:
        mesh = np.asarray(cell.mesh)
        coulG = gtools.get_coulG(cell, mesh=mesh)

    def blocks():
        p0 = 0
        for ao_ks, w, _ in ni.block_loop(cell, grids, deriv, _KPTS0, sort_grids=True):
            p1 = p0 + w.size
            yield p0, p1, ao_ks
            p0 = p1

    def eval_rho(ao_ks, dms):
        return cp.stack([ni.eval_rho(cell, ao_ks, dm[None], xctype=xctype,
                                     hermi=1).real.reshape(ncomp, -1) for dm in dms])

    def fxc_weights(rho, p0, p1):
        return cp.einsum('nxg,xyg->nyg', rho, fxc[:, :, p0:p1]) * weight

    def potential_weights(dms):
        '''FFTDF: the weights on the whole grid (J needs the whole density).'''
        rho = cp.empty((len(dms), ncomp, ngrid))
        for p0, p1, ao_ks in blocks():
            rho[:, :, p0:p1] = eval_rho(ao_ks, dms)
        wv = fxc_weights(rho, 0, ngrid)
        rho_g = cp.empty((len(dms), ngrid))
        rho_g[:, order] = rho[:, 0]
        vj = gtools.ifft(coulG * gtools.fft(rho_g, mesh), mesh).real
        wv[:, 0] += vj[:, order] * weight
        wv[:, 0] *= .5                 # the matrix is Z + Z^T, as _vxc_mat with hermi=1
        return wv

    def scaled(ao, wv):
        return _scale_ao(ao, wv[0]) if xctype == 'LDA' else _scale_ao(ao[:4], wv)

    # without a jk, a hybrid's exchange on the FFT mesh (with one, jk's K)
    hybrid = jk is None and ni.libxc.is_hybrid_xc(xc)
    if hybrid:
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc)
        coulG_k = exchange_coulG(cell, mesh, omega, alpha, hyb, kmf.exxdiv)
        mo = cp.asarray(kmf.mo_coeff[0])
        occ = cp.asnumpy(cp.asarray(kmf.mo_occ[0])) > 0
        proj = projector(mo, cell.pbc_intor('int1e_ovlp', hermi=1))

    def exchange(dm, ket, cross):
        if cross is not None:
            return exchange_cross_ket(cell, mesh, ket, cross, coulG_k, verbose=kmf.verbose)
        M = proj @ dm @ proj.T
        if ket is not None:
            if ket.shape[1] != occ.sum():
                raise ValueError(f'ket: the {occ.sum()} occupied MOs, got {ket.shape[1]} columns')
            return exchange_occ_ket(cell, mesh, M, mo, occ, coulG_k, verbose=kmf.verbose)
        lam, U = factor(M, mo)
        return exchange_ket(cell, mesh, lam, U, mo, coulG_k, verbose=kmf.verbose) @ proj

    def add_products(Z, ao, wvs, ket, aok):
        '''Z[t] += the block's potential products for the weights wvs[t] (ncomp, g).'''
        ao0 = ao if xctype == 'LDA' else ao[0]
        for z, w in zip(Z, wvs):
            aow = scaled(ao, w)
            if ket is None:
                z += ao0.T @ aow
            else:
                z += ao0.T @ (aow @ ket)
                z += aow.T @ aok

    def respond(dm, ket=None, cross=None):
        dms = dm[None] if dm.ndim == 2 else dm
        nk = cell.nao if ket is None else ket.shape[1]
        Z = cp.zeros((len(dms), cell.nao, nk))
        if jk is None:
            if cross is not None and (ket is None or len(dms) != 1):
                raise ValueError('cross: one density and its ket')
            wv = potential_weights(dms)
            for p0, p1, ao_ks in blocks():
                ao = ao_ks[0]
                aok = None if ket is None else (ao if xctype == 'LDA' else ao[0]) @ ket
                add_products(Z, ao, wv[:, :, p0:p1], ket, aok)
        else:
            use_cross = cross is not None
            if use_cross:
                if ket is None or len(dms) != 1:
                    raise ValueError('cross: one density and its ket')
                kc = cp.hstack([cross, ket])
                kc_swap = cp.vstack([ket.T, cross.T])
            for p0, p1, ao_ks in blocks():
                ao = ao_ks[0]
                if use_cross:
                    rho, aok = _rho_cross(ao, kc, kc_swap, xctype)
                    rho = rho[None]
                else:
                    rho = eval_rho(ao_ks, dms)
                    aok = None if ket is None else (ao if xctype == 'LDA' else ao[0]) @ ket
                wv = fxc_weights(rho, p0, p1)
                wv[:, 0] *= .5
                add_products(Z, ao, wv, ket, aok)
        if ket is None:
            Z = Z + Z.transpose(0, 2, 1)
        if jk is not None:
            Z += jk(dms, ket, cross)
        if hybrid:
            for z, d in zip(Z, dms):
                z -= .5 * exchange(d, ket, cross)
        return Z[0] if dm.ndim == 2 else Z

    # the reference density, vxc and fxc, in block_loop(sort_grids=True) order, for the
    # gradient's XC and J derivative pass on the same grid (xc_deriv_gpu.xc_deriv_contracted)
    respond.reference_xc = (rho0, vxc, fxc)
    return respond
