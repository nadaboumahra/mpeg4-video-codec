# preprocessing.py — color space conversion and chroma subsampling

import numpy as np
import cv2


def bgr_to_ycbcr(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    R, G, B = frame_rgb[:,:,0], frame_rgb[:,:,1], frame_rgb[:,:,2]
    Y  =  0.299*R  + 0.587*G  + 0.114*B
    Cb = -0.16875*R - 0.33126*G + 0.5*B   + 128
    Cr =  0.5*R    - 0.41869*G - 0.08131*B + 128
    return Y, Cb, Cr


def ycbcr_to_bgr(Y, Cb, Cr):
    Cb_ = Cb - 128
    Cr_ = Cr - 128
    R = Y + 1.402*Cr_
    G = Y - 0.34414*Cb_ - 0.71414*Cr_
    B = Y + 1.772*Cb_
    rgb = np.stack([R, G, B], axis=2)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def chroma_subsample(Cb, Cr):
    # 4:2:0 — keep one sample per 2x2 block
    return Cb[::2, ::2], Cr[::2, ::2]


def chroma_upsample(Cb_ds, Cr_ds, shape):
    Cb_up = cv2.resize(Cb_ds, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    Cr_up = cv2.resize(Cr_ds, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return Cb_up, Cr_up