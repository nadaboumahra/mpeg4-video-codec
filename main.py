# main.py — runs the full encoder/decoder pipeline

import os
import time
import numpy as np
import cv2

from preprocessing import bgr_to_ycbcr, ycbcr_to_bgr, chroma_subsample, chroma_upsample
from iframe import encode_iframe, decode_iframe
from pframe import encode_pframe, decode_pframe
from entropy import compress, decompress, save, load

QF       = 10   # quantisation factor
GOP      = 10   # I-frame every GOP frames
SEARCH   = 16   # motion search window ±pixels


def encode(frame_paths, out_bin):
    encoded = []
    ref_Y = ref_Cb = ref_Cr = None
    t0 = time.time()

    for i, path in enumerate(frame_paths):
        frame = cv2.imread(path)
        Y, Cb, Cr = bgr_to_ycbcr(frame)
        Cb_ds, Cr_ds = chroma_subsample(Cb, Cr)

        if i % GOP == 0:
            data = encode_iframe(Y, Cb_ds, Cr_ds, QF)
            ref_Y, ref_Cb, ref_Cr = Y, Cb_ds, Cr_ds
        else:
            data = encode_pframe(Y, Cb_ds, Cr_ds, ref_Y, ref_Cb, ref_Cr, QF, SEARCH)
            ref_Y, ref_Cb, ref_Cr = decode_pframe(data, ref_Y, ref_Cb, ref_Cr, QF)

        encoded.append(data)
        print(f"  frame {i+1}/{len(frame_paths)}  [{data['type']}]  {time.time()-t0:.1f}s")

    compressed = compress(encoded, QF, GOP)
    save(compressed, out_bin)
    print(f"\nencoded {len(frame_paths)} frames → {out_bin}  ({len(compressed)/1024:.1f} KB)")
    return encoded, compressed


def decode(in_bin, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    encoded, qf, gop = decompress(load(in_bin))

    frames = []
    ref_Y = ref_Cb = ref_Cr = None

    for i, data in enumerate(encoded):
        if data['type'] == 'I':
            Y, Cb_ds, Cr_ds = decode_iframe(data, qf)
        else:
            Y, Cb_ds, Cr_ds = decode_pframe(data, ref_Y, ref_Cb, ref_Cr, qf)

        ref_Y, ref_Cb, ref_Cr = Y, Cb_ds, Cr_ds
        Cb_up, Cr_up = chroma_upsample(Cb_ds, Cr_ds, Y.shape)
        frame = ycbcr_to_bgr(Y, Cb_up, Cr_up)
        frames.append(frame)
        cv2.imwrite(os.path.join(out_dir, f"frame_{i:04d}.png"), frame)

    print(f"decoded {len(frames)} frames → {out_dir}/")
    return frames


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64))**2)
    return float('inf') if mse == 0 else 10 * np.log10(255**2 / mse)


def metrics(original_paths, decoded_frames, compressed_bytes):
    orig_size = sum(os.path.getsize(p) for p in original_paths)
    comp_size = len(compressed_bytes)
    ratio     = orig_size / comp_size

    psnr_vals = []
    for i, path in enumerate(original_paths):
        orig  = cv2.imread(path)
        recon = decoded_frames[i]
        if orig.shape != recon.shape:
            recon = cv2.resize(recon, (orig.shape[1], orig.shape[0]))
        psnr_vals.append(psnr(orig, recon))

    print(f"\noriginal : {orig_size/1024:.1f} KB")
    print(f"compressed: {comp_size/1024:.1f} KB")
    print(f"ratio     : {ratio:.2f}x")
    print(f"mean PSNR : {np.mean(psnr_vals):.2f} dB")
    print(f"min  PSNR : {np.min(psnr_vals):.2f} dB")
    return ratio, psnr_vals


if __name__ == '__main__':
    frame_paths = sorted([
        os.path.join('frames', f)
        for f in os.listdir('frames')
        if f.endswith('.png')
    ])

    print(f"found {len(frame_paths)} frames\n")

    encoded_frames, compressed = encode(frame_paths, 'output.bin')
    decoded_frames = decode('output.bin', 'decoded_frames')
    ratio, psnr_vals = metrics(frame_paths, decoded_frames, compressed)