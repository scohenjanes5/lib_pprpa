'''Gamma-point KS response (J + fxc)[D] on the uniform grid in two AO passes.

gpu4pyscf's ``KRKS.gen_response`` builds fxc[D] (density and potential passes) and
J[D] (FFTDF ``get_j``: two more) apart: three passes, four nao^2 x ngrid products.
Here one density pass serves both (rho1[0] is J's density), J's potential joins the
fxc weights, and one potential pass builds the matrix: two passes, two products.  With
a ``ket`` (the occupied orbitals of a CPHF iteration) it returns V @ ket directly from
Z = ao0^T (aow ket) + aow^T (ao0 ket), 2 nk / nao of a nao^2 product.  A stack of
densities shares the AO evaluations of both passes.  LDA/GGA, real symmetric D
(``hermi=1``), FFTDF J or a ``jk`` hook (another density fitting, its exact exchange);
matches ``gen_response`` up to the summation order.
'''

import numpy as np
import cupy as cp
from gpu4pyscf.pbc import tools as gtools
from gpu4pyscf.pbc.dft.numint import _scale_ao

__all__ = ['fused_response']

_KPTS0 = np.zeros((1, 3))


def fused_response(cell, kmf, jk=None):
    '''``respond(dm, ket=None, cross=None)`` for the Gamma KRKS ``kmf`` (KNumInt on its uniform
    grids, LDA/GGA): (J + fxc)[dm] (nao, nao) for a real symmetric CuPy dm, or that matrix
    times ``ket`` (nao, nk), CuPy.  dm may be a stack (n, nao, nao), the result then (n, ...).

    ``jk(dms, ket, cross)`` -> (J - hyb K/2)[dms] (n, nao, nao or nk) for the stack dms, times
    ket when given, replaces the FFTDF J (``gpu_gdf_response``).  ``cross`` (nao, nk) with a
    ket states dm = cross ket^T + ket cross^T and only goes to ``jk``.
    '''
    ni, grids, xc = kmf._numint, kmf.grids, kmf.xc
    if grids.coords is None:
        grids.build()
    xctype = ni._xc_type(xc)
    deriv = 0 if xctype == 'LDA' else 1
    ncomp = 1 + 3 * deriv
    ngrid = grids.coords.shape[0]
    weight = cell.vol / ngrid
    fxc = ni.cache_xc_kernel1(cell, grids, xc, kmf.make_rdm1(), 0, _KPTS0, is_rhf=True)[2]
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

    def potential_weights(dms):
        rho = cp.empty((len(dms), ncomp, ngrid))
        for p0, p1, ao_ks in blocks():
            for r, dm in zip(rho, dms):
                r[:, p0:p1] = ni.eval_rho(cell, ao_ks, dm[None], xctype=xctype,
                                          hermi=1).real.reshape(ncomp, -1)
        wv = cp.einsum('nxg,xyg->nyg', rho, fxc) * weight
        if jk is None:
            rho_g = cp.empty((len(dms), ngrid))
            rho_g[:, order] = rho[:, 0]
            vj = gtools.ifft(coulG * gtools.fft(rho_g, mesh), mesh).real
            wv[:, 0] += vj[:, order] * weight
        wv[:, 0] *= .5                 # the matrix is Z + Z^T, as _vxc_mat with hermi=1
        return wv

    def scaled(ao, wv):
        return _scale_ao(ao, wv[0]) if xctype == 'LDA' else _scale_ao(ao[:4], wv)

    def respond(dm, ket=None, cross=None):
        dms = dm[None] if dm.ndim == 2 else dm
        wv = potential_weights(dms)
        nk = cell.nao if ket is None else ket.shape[1]
        Z = cp.zeros((len(dms), cell.nao, nk))
        for p0, p1, ao_ks in blocks():
            ao = ao_ks[0]
            ao0 = ao if xctype == 'LDA' else ao[0]
            if ket is not None:
                aok = ao0 @ ket
            for z, w in zip(Z, wv):
                aow = scaled(ao, w[:, p0:p1])
                if ket is None:
                    z += ao0.T @ aow
                else:
                    z += ao0.T @ (aow @ ket)
                    z += aow.T @ aok
        if ket is None:
            Z = Z + Z.transpose(0, 2, 1)
        if jk is not None:
            Z += jk(dms, ket, cross)
        return Z[0] if dm.ndim == 2 else Z

    return respond
