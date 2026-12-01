'''(J - hyb K/2)[D] of a Gamma GDF mean field's responses from one pass over its cderi, the ``jk``
hook of ``gpu_response.fused_response``.

gpu4pyscf's GDF ``get_jk`` reads the compressed cderi L[P, pq] (``with_df._cderi[0]``, host rows
or a ``gpu_gdf.TieredCderi``) per density, and unpacked once more for K.  Here one pass serves a
stack: J[D] = sum_P L_P Tr[L_P D] on the packed rows, the hybrid K from each block unpacked, on
the ket as K[D] ket = sum_P L_P D L_P ket, for the CPHF form D = c ket^T + ket c^T as
sum_P L_P (c ket^T L_P ket + ket c^T L_P ket); exxdiv='ewald' adds m S D S as ``get_k``.  Without
exact exchange the CPHF J needs L_P ket only (Tr[L_P D] = 2 <L_P ket, c>): the first call with a
ket keeps it on the device for the rows past the cderi's device rows, as many as fit, and the
CPHF calls read only the other rows.  3D Gamma point, global hybrids, real symmetric D.
'''

import numpy as np
import cupy as cp
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import tools

from lib_pprpa.gpu_gdf import TieredCderi
from lib_pprpa.gpu_mem import free_bytes, plan_budget

__all__ = ['gdf_jk']

# Share of the free device memory the kept rows L_P ket may take.  The rest is left to the grid
# pass's AO blocks and densities and to the streamed cderi blocks.
_KEEP_SHARE = 0.8


def gdf_jk(kmf):
    '''``jk(dms, ket, cross)`` for ``gpu_response.fused_response`` from the cderi of the Gamma
    GDF KRKS ``kmf`` (``kmf.with_df`` built, ``kmf.mo_coeff`` set): (J - hyb K/2)[dms]
    (n, nao, nao) for real symmetric CuPy dms, or that times ``ket``, the occupied columns of
    ``kmf.mo_coeff`` (nao, nocc).  ``cross`` (nao, nocc) with a ket states dms[0] =
    cross ket^T + ket cross^T.
    '''
    cell = kmf.cell
    log = logger.new_logger(kmf)
    with_df = kmf.with_df
    cderi = None if with_df._cderi is None else with_df._cderi[0]
    if cderi is None:
        raise ValueError('kmf.with_df holds no cderi (with_df.build())')
    if cell.dimension != 3 or not with_df.is_gamma_point:
        raise NotImplementedError('gdf_jk supports 3D Gamma-point cells only')
    nao = cell.nao
    naux, npair = cderi.shape
    rows, cols = cp.divmod(cp.asarray(with_df._cderi_idx[0], dtype=np.int64), nao)
    diag = cp.asarray(with_df._cderi_idx[1])
    ni = kmf._numint
    omega, _, hyb = ni.rsh_and_hybrid_coeff(kmf.xc)
    if abs(omega) > 1e-12:
        raise NotImplementedError('gdf_jk: range-separated functionals are not implemented')
    exchange = ni.libxc.is_hybrid_xc(kmf.xc)
    if exchange and kmf.exxdiv not in (None, 'ewald'):
        raise NotImplementedError(f'GDF exchange with exxdiv={kmf.exxdiv!r}')
    ewald = exchange and kmf.exxdiv == 'ewald'
    if ewald:
        ovlp = cp.asarray(cell.pbc_intor('int1e_ovlp', hermi=1))
        madelung = tools.pbc.madelung(cell, np.zeros((1, 3)))
    nocc = int(np.count_nonzero(cp.asnumpy(cp.asarray(kmf.mo_occ[0])) > 0))
    if isinstance(cderi, TieredCderi):
        ndev = cderi.ndev
    elif isinstance(cderi, cp.ndarray):
        ndev = naux
    else:
        ndev = 0
    kept = {}

    def keep(ket):
        '''The kept rows [r0, naux) of L_P ket, allocated (filled by the pass).'''
        row = 8 * nao * nocc
        nkeep = min(naux - ndev, int(_KEEP_SHARE * plan_budget(free_bytes())) // row)
        kept.update(r0=naux - nkeep, ket=ket.copy(), lk=cp.empty((nkeep, nao, nocc)))
        log.info('GDF response: %d of %d cderi rows kept as L_P ket on the device (%.1f GB)',
                 nkeep, naux, nkeep * row * 1e-9)

    def blocks(q0, q1, unpack):
        '''(p0, p1, packed rows, unpacked slabs or None) over the cderi rows [q0, q1).'''
        # a host block is read while the caller still holds the last one: two packed blocks
        per_row = 8 * (2 * npair + 2 * nao * nao) if unpack else 16 * npair
        nb = min(q1 - q0, plan_budget(free_bytes()) // per_row)
        if q1 > q0 and nb < 1:
            raise MemoryError('GDF response: no room for one cderi row')
        log.debug1('GDF response: rows [%d, %d) in blocks of %d, unpacked %s', q0, q1, nb, unpack)
        slab = cp.zeros((nb, nao, nao)) if unpack else None    # zero off the stored pairs
        for p0, p1 in lib.prange(q0, q1, nb):
            blk = cp.asarray(cderi[p0:p1])
            if unpack:
                s = slab[:p1 - p0]
                s[:, rows, cols] = blk
                s[:, cols, rows] = blk
                yield p0, p1, blk, s
            else:
                yield p0, p1, blk, None

    def exchange_block(vk, s, dms, ket, cross):
        '''vk[t] += sum_P L_P dms[t] L_P (times ket) over the slabs s (nb, nao, nao).'''
        l2 = s.reshape(-1, nao)           # rows (P, r): L_P[r, :], L_P symmetric
        if ket is None:
            for v, dm in zip(vk, dms):
                v += l2.T @ cp.matmul(dm, s).reshape(-1, nao)
            return
        lk = cp.matmul(s, ket)
        if cross is not None:
            x = cp.matmul(cross, cp.matmul(ket.T, lk)) + cp.matmul(ket, cp.matmul(cross.T, lk))
            vk[0] += l2.T @ x.reshape(-1, ket.shape[1])
            return
        for v, dm in zip(vk, dms):
            v += l2.T @ cp.matmul(dm, lk).reshape(-1, ket.shape[1])

    def jk(dms, ket, cross):
        n = len(dms)
        if ket is not None and ket.shape[1] != nocc:
            raise ValueError(f'ket: the {nocc} occupied MOs, got {ket.shape[1]} columns')
        if cross is not None and n != 1:
            raise ValueError('cross: one density')
        # Tr[L_P D] on the packed pairs: off-diagonal pairs stand for both triangles
        dm_pair = dms[:, rows, cols] + dms[:, cols, rows]
        dm_pair[:, diag] *= .5
        vj = cp.zeros((n, npair))
        vk = cp.zeros((n, nao, nao if ket is None else nocc)) if exchange else None
        build = ket is not None and not exchange and 'lk' not in kept
        if build:
            keep(ket)
        use_kept = (cross is not None and not build and 'lk' in kept
                    and cp.array_equal(ket, kept['ket']))
        r0 = kept['r0'] if 'lk' in kept else naux
        segments = [(0, r0, exchange), (r0, naux, exchange or build)]
        if use_kept:
            segments = segments[:1]
        for q0, q1, unpack in segments:
            for p0, p1, blk, s in blocks(q0, q1, unpack):
                vj += (dm_pair @ blk.T) @ blk
                if build and p0 >= r0:
                    cp.matmul(s, ket, out=kept['lk'][p0 - r0:p1 - r0])
                if exchange:
                    exchange_block(vk, s, dms, ket, cross)
        v = cp.zeros((n, nao, nao))
        v[:, rows, cols] = vj
        v[:, cols, rows] = vj
        if ket is not None:
            v = v @ ket
        if use_kept:
            lk = kept['lk'].reshape(naux - r0, nao * nocc)
            rho = lk @ cross.ravel() * 2
            v[0] += (rho @ lk).reshape(nao, nocc)
        if exchange:
            if ewald:
                for k, dm in zip(vk, dms):
                    k += madelung * (ovlp @ dm @ ovlp if ket is None
                                     else ovlp @ (dm @ (ovlp @ ket)))
            v -= .5 * hyb * vk
        return v

    return jk
