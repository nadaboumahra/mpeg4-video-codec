# pframe.py — inter-frame coding with hierarchical block matching

import numpy as np
import cv2
from iframe import encode_channel, decode_channel, QUANT_LUMA, QUANT_CHROMA

MB = 16  # macroblock size


def _sad(a, b):
    return np.sum(np.abs(a.astype(np.int32) - b.astype(np.int32)))


def find_motion_vector(curr_mb, ref, r, c, search_win):
    """
    Hierarchical (coarse-to-fine) block matching across 3 pyramid levels.
    Much faster than full search — checks ~75 positions instead of ~1024.
    """
    h, w = ref.shape

    def pyramid(img):
        p = [img]
        p.append(cv2.pyrDown(p[0]))
        p.append(cv2.pyrDown(p[1]))
        return p  # [full, half, quarter]

    ref_pyr = pyramid(ref)
    best_mv = [0, 0]
    best_sad = float('inf')

    # level 2 — quarter resolution, coarse search
    s = 4
    sz = max(2, MB // s)
    ref2 = ref_pyr[2]
    blk2 = curr_mb[::s, ::s][:sz, :sz]
    r2, c2 = r // s, c // s
    for dr in range(-search_win//s, search_win//s + 1):
        for dc in range(-search_win//s, search_win//s + 1):
            nr, nc = r2+dr, c2+dc
            if nr < 0 or nc < 0 or nr+sz > ref2.shape[0] or nc+sz > ref2.shape[1]:
                continue
            v = _sad(blk2, ref2[nr:nr+sz, nc:nc+sz])
            if v < best_sad:
                best_sad = v
                best_mv = [dr*s, dc*s]

    # level 1 — half resolution, refine
    s = 2
    sz = max(2, MB // s)
    ref1 = ref_pyr[1]
    blk1 = curr_mb[::s, ::s][:sz, :sz]
    r1 = (r + best_mv[0]) // s
    c1 = (c + best_mv[1]) // s
    for dr in range(-4, 5):
        for dc in range(-4, 5):
            nr, nc = r1+dr, c1+dc
            if nr < 0 or nc < 0 or nr+sz > ref1.shape[0] or nc+sz > ref1.shape[1]:
                continue
            v = _sad(blk1, ref1[nr:nr+sz, nc:nc+sz])
            if v < best_sad:
                best_sad = v
                best_mv = [(r1+dr)*s - r, (c1+dc)*s - c]

    # level 0 — full resolution, final refinement
    br = r + best_mv[0]
    bc = c + best_mv[1]
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            nr, nc = br+dr, bc+dc
            if nr < 0 or nc < 0 or nr+MB > h or nc+MB > w:
                continue
            v = _sad(curr_mb, ref[nr:nr+MB, nc:nc+MB])
            if v < best_sad:
                best_sad = v
                best_mv = [nr - r, nc - c]

    return best_mv[0], best_mv[1]


def encode_pframe(Y, Cb_ds, Cr_ds, ref_Y, ref_Cb_ds, ref_Cr_ds, qf, search_win=16):
    h, w = Y.shape
    mvs = []
    res_Y = np.zeros_like(Y)

    for r in range(0, h - MB + 1, MB):
        row_mvs = []
        for c in range(0, w - MB + 1, MB):
            mb = Y[r:r+MB, c:c+MB]
            dy, dx = find_motion_vector(mb, ref_Y, r, c, search_win)
            pr = int(np.clip(r + dy, 0, h - MB))
            pc = int(np.clip(c + dx, 0, w - MB))
            pred = ref_Y[pr:pr+MB, pc:pc+MB]
            res_Y[r:r+MB, c:c+MB] = mb.astype(np.float32) - pred.astype(np.float32)
            row_mvs.append((dy, dx))
        mvs.append(row_mvs)

    res_Cb = Cb_ds.astype(np.float32) - ref_Cb_ds.astype(np.float32)
    res_Cr = Cr_ds.astype(np.float32) - ref_Cr_ds.astype(np.float32)

    return {
        'type': 'P',
        'mvs': mvs,
        'RY':  encode_channel(res_Y  + 128, QUANT_LUMA,   qf),
        'RCb': encode_channel(res_Cb + 128, QUANT_CHROMA, qf),
        'RCr': encode_channel(res_Cr + 128, QUANT_CHROMA, qf),
    }


def decode_pframe(data, ref_Y, ref_Cb_ds, ref_Cr_ds, qf):
    res_Y  = decode_channel(*data['RY'],  QUANT_LUMA,   qf) - 128
    res_Cb = decode_channel(*data['RCb'], QUANT_CHROMA, qf) - 128
    res_Cr = decode_channel(*data['RCr'], QUANT_CHROMA, qf) - 128

    h, w = data['RY'][1], data['RY'][2]
    recon_Y = np.zeros((h, w), dtype=np.float32)

    for ri, row_mvs in enumerate(data['mvs']):
        for ci, (dy, dx) in enumerate(row_mvs):
            r, c = ri*MB, ci*MB
            if r+MB > h or c+MB > w:
                continue
            pr = int(np.clip(r+dy, 0, ref_Y.shape[0]-MB))
            pc = int(np.clip(c+dx, 0, ref_Y.shape[1]-MB))
            recon_Y[r:r+MB, c:c+MB] = ref_Y[pr:pr+MB, pc:pc+MB] + res_Y[r:r+MB, c:c+MB]

    return (
        np.clip(recon_Y, 0, 255),
        np.clip(ref_Cb_ds + res_Cb, 0, 255),
        np.clip(ref_Cr_ds + res_Cr, 0, 255),
    )