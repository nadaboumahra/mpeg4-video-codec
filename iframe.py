# iframe.py — DCT-based intra-frame coding

import numpy as np
import cv2

QUANT_LUMA = np.array([
    [16,11,10,16,24,40,51,61],
    [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56],
    [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77],
    [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],
    [72,92,95,98,112,100,103,99],
], dtype=np.float32)

QUANT_CHROMA = np.array([
    [17,18,24,47,99,99,99,99],
    [18,21,26,66,99,99,99,99],
    [24,26,56,99,99,99,99,99],
    [47,66,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],
], dtype=np.float32)


def _pad(channel):
    h, w = channel.shape
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    return np.pad(channel, ((0, ph), (0, pw)), mode='edge'), h, w


def encode_channel(channel, qmat, qf):
    padded, oh, ow = _pad(channel)
    h, w = padded.shape
    blocks = []
    for r in range(0, h, 8):
        row = []
        for c in range(0, w, 8):
            block = padded[r:r+8, c:c+8] - 128.0
            dct   = cv2.dct(block)
            quant = np.round(dct / (qmat * qf / 10)).astype(np.int16)
            row.append(quant)
        blocks.append(row)
    return blocks, oh, ow


def decode_channel(blocks, oh, ow, qmat, qf):
    rows, cols = len(blocks), len(blocks[0])
    out = np.zeros((rows*8, cols*8), dtype=np.float32)
    for r, row in enumerate(blocks):
        for c, qb in enumerate(row):
            dequant = (qb * (qmat * qf / 10)).astype(np.float32)
            out[r*8:(r+1)*8, c*8:(c+1)*8] = cv2.idct(dequant) + 128.0
    return np.clip(out[:oh, :ow], 0, 255)


def encode_iframe(Y, Cb_ds, Cr_ds, qf):
    return {
        'type': 'I',
        'Y':  encode_channel(Y,     QUANT_LUMA,   qf),
        'Cb': encode_channel(Cb_ds, QUANT_CHROMA, qf),
        'Cr': encode_channel(Cr_ds, QUANT_CHROMA, qf),
    }


def decode_iframe(data, qf):
    Y  = decode_channel(*data['Y'],  QUANT_LUMA,   qf)
    Cb = decode_channel(*data['Cb'], QUANT_CHROMA, qf)
    Cr = decode_channel(*data['Cr'], QUANT_CHROMA, qf)
    return Y, Cb, Cr