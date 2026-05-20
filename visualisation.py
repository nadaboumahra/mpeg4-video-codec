# visualisation.py — pipeline visualisation and experiments
# run this after main.py has finished

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

from preprocessing import bgr_to_ycbcr, chroma_subsample, chroma_upsample, ycbcr_to_bgr
from iframe import QUANT_LUMA, QUANT_CHROMA, encode_channel, decode_channel
from pframe import MB
from entropy import load, decompress
from main import psnr, QF, GOP


def show_pipeline(frame_paths, decoded_frames, encoded_frames):
    fig = plt.figure(figsize=(18, 20))
    fig.suptitle("MPEG-4 Encoder — Pipeline Visualisation", fontsize=15, fontweight='bold')

    # ── row 1: sample frames ──────────────────────────────────────
    picks = [0, 5, 10, 15, 20, 25]
    for i, fi in enumerate(picks):
        ax = fig.add_subplot(5, 6, i + 1)
        img = cv2.cvtColor(cv2.imread(frame_paths[fi]), cv2.COLOR_BGR2RGB)
        ftype = 'I' if fi % GOP == 0 else 'P'
        ax.imshow(img)
        ax.set_title(f"frame {fi} [{ftype}]", fontsize=8)
        ax.axis('off')

    # ── row 2: YCbCr channels ────────────────────────────────────
    f0 = cv2.imread(frame_paths[0])
    Y0, Cb0, Cr0 = bgr_to_ycbcr(f0)
    Cb_ds, Cr_ds = chroma_subsample(Cb0, Cr0)

    channel_plots = [
        (cv2.cvtColor(f0, cv2.COLOR_BGR2RGB), 'original', None),
        (Y0,    'Y (luma)',          'gray'),
        (Cb0,   'Cb (full)',         'Blues_r'),
        (Cr0,   'Cr (full)',         'Reds_r'),
        (Cb_ds, 'Cb (4:2:0)',        'Blues_r'),
        (Cr_ds, 'Cr (4:2:0)',        'Reds_r'),
    ]
    for i, (data, title, cmap) in enumerate(channel_plots):
        ax = fig.add_subplot(5, 6, 7 + i)
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=8)
        ax.axis('off')

    # ── row 3: DCT pipeline on one 8x8 block ─────────────────────
    raw   = Y0[80:88, 80:88].copy()
    dct   = cv2.dct(raw - 128)
    qmat  = QUANT_LUMA * QF / 10
    quant = np.round(dct / qmat).astype(np.int16)
    recon = cv2.idct(quant * qmat) + 128

    dct_plots = [
        (raw,             'raw 8x8',      'gray',   True),
        (np.abs(dct),     'DCT coeff.',   'hot',    False),
        (np.abs(quant),   'quantised',    'YlOrRd', False),
        (recon,           'reconstructed','gray',   True),
    ]
    for i, (data, title, cmap, vals) in enumerate(dct_plots):
        ax = fig.add_subplot(5, 6, 13 + i)
        ax.imshow(data, cmap=cmap, interpolation='nearest')
        ax.set_title(title, fontsize=8)
        if vals:
            for r in range(8):
                for c in range(8):
                    ax.text(c, r, str(int(data[r, c])), ha='center', va='center',
                            fontsize=4.5, color='white')
        ax.axis('off')

    # ── row 4: motion vectors + residual ─────────────────────────
    p_idx = next((i for i, e in enumerate(encoded_frames) if e['type'] == 'P'), None)

    if p_idx is not None:
        ax_mv = fig.add_subplot(5, 3, 10)
        p_img = cv2.cvtColor(decoded_frames[p_idx], cv2.COLOR_BGR2RGB)
        ax_mv.imshow(p_img)
        h_img, w_img = p_img.shape[:2]
        for ri, row_mvs in enumerate(encoded_frames[p_idx]['mvs']):
            for ci, (dy, dx) in enumerate(row_mvs):
                y0 = ri * MB + MB // 2
                x0 = ci * MB + MB // 2
                if y0 < h_img and x0 < w_img and (dy != 0 or dx != 0):
                    ax_mv.annotate('', xy=(x0+dx, y0+dy), xytext=(x0, y0),
                                   arrowprops=dict(arrowstyle='->', color='cyan', lw=1))
        ax_mv.set_title(f"motion vectors (P-frame {p_idx})", fontsize=8)
        ax_mv.axis('off')

        res_Y = decode_channel(*encoded_frames[p_idx]['RY'], QUANT_LUMA, QF) - 128
        ax_res = fig.add_subplot(5, 3, 11)
        ax_res.imshow(res_Y, cmap='RdBu_r', vmin=-50, vmax=50)
        ax_res.set_title("residual map (Y)", fontsize=8)
        ax_res.axis('off')

        ax_rc = fig.add_subplot(5, 3, 12)
        ax_rc.imshow(cv2.cvtColor(decoded_frames[p_idx], cv2.COLOR_BGR2RGB))
        ax_rc.set_title("reconstructed frame", fontsize=8)
        ax_rc.axis('off')

    # ── row 5: PSNR bars + frame type pie ────────────────────────
    psnr_vals = []
    for i, path in enumerate(frame_paths):
        orig  = cv2.imread(path)
        recon = decoded_frames[i]
        if orig.shape != recon.shape:
            recon = cv2.resize(recon, (orig.shape[1], orig.shape[0]))
        psnr_vals.append(psnr(orig, recon))

    ftypes = [e['type'] for e in encoded_frames]
    colors = ['#e74c3c' if t == 'I' else '#2ecc71' for t in ftypes]

    ax_psnr = fig.add_subplot(5, 2, 9)
    ax_psnr.bar(range(len(psnr_vals)), psnr_vals, color=colors, width=0.9)
    ax_psnr.axhline(np.mean(psnr_vals), color='orange', linestyle='--', lw=1.5,
                    label=f"mean {np.mean(psnr_vals):.1f} dB")
    ax_psnr.set_xlabel("frame index")
    ax_psnr.set_ylabel("PSNR (dB)")
    ax_psnr.set_title("PSNR per frame  (red=I, green=P)")
    ax_psnr.legend(fontsize=8)

    ax_pie = fig.add_subplot(5, 2, 10)
    ic, pc = ftypes.count('I'), ftypes.count('P')
    ax_pie.pie([ic, pc], labels=[f'I-frames ({ic})', f'P-frames ({pc})'],
               colors=['#e74c3c', '#2ecc71'], autopct='%1.0f%%', startangle=90)
    ax_pie.set_title("frame type breakdown")

    plt.tight_layout()
    plt.savefig('pipeline_visualisation.png', dpi=130, bbox_inches='tight')
    plt.show()   # <-- opens the window
    print("saved → pipeline_visualisation.png")


def show_experiments(frame_paths):
    # Q-factor sweep
    from main import encode, decode, metrics, QF, GOP

    q_vals   = [2, 5, 10, 20, 40]
    ratios_q = []
    psnrs_q  = []

    print("\n-- Q-factor experiment --")
    for q in q_vals:
        import main as m
        m.QF = q
        m.GOP = 5
        enc, comp = encode(frame_paths[:15], '_tmp.bin')

        dec = []
        from iframe import decode_iframe
        from pframe import decode_pframe
        from preprocessing import chroma_upsample, ycbcr_to_bgr
        ref_Y = ref_Cb = ref_Cr = None
        for data in enc:
            if data['type'] == 'I':
                Y, Cb_ds, Cr_ds = decode_iframe(data, q)
            else:
                Y, Cb_ds, Cr_ds = decode_pframe(data, ref_Y, ref_Cb, ref_Cr, q)
            ref_Y, ref_Cb, ref_Cr = Y, Cb_ds, Cr_ds
            Cb_up, Cr_up = chroma_upsample(Cb_ds, Cr_ds, Y.shape)
            dec.append(ycbcr_to_bgr(Y, Cb_up, Cr_up))

        orig_size = sum(os.path.getsize(p) for p in frame_paths[:15])
        ratios_q.append(orig_size / len(comp))
        psnrs_q.append(np.mean([psnr(cv2.imread(frame_paths[i]), dec[i]) for i in range(len(dec))]))
        print(f"  Q={q}  ratio={ratios_q[-1]:.2f}x  PSNR={psnrs_q[-1]:.2f} dB")

    m.QF = QF
    m.GOP = GOP

    # GOP sweep
    gop_vals   = [1, 3, 5, 10, 15]
    ratios_gop = []

    print("\n-- GOP experiment --")
    for g in gop_vals:
        m.QF = QF
        m.GOP = g
        _, comp = encode(frame_paths[:15], '_tmp.bin')
        orig_size = sum(os.path.getsize(p) for p in frame_paths[:15])
        ratios_gop.append(orig_size / len(comp))
        print(f"  GOP={g}  ratio={ratios_gop[-1]:.2f}x")

    m.QF = QF
    m.GOP = GOP

    # plot both
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(q_vals, ratios_q, 'o-', color='steelblue', lw=2, ms=7)
    axes[0].set_title("compression ratio vs Q-factor")
    axes[0].set_xlabel("Q-factor")
    axes[0].set_ylabel("compression ratio (x)")

    axes[1].plot(q_vals, psnrs_q, 's-', color='tomato', lw=2, ms=7)
    axes[1].set_title("PSNR vs Q-factor")
    axes[1].set_xlabel("Q-factor")
    axes[1].set_ylabel("mean PSNR (dB)")

    axes[2].plot(gop_vals, ratios_gop, 'D-', color='goldenrod', lw=2, ms=7)
    axes[2].set_title("compression ratio vs GOP size")
    axes[2].set_xlabel("GOP size")
    axes[2].set_ylabel("compression ratio (x)")

    plt.tight_layout()
    plt.savefig('experiments.png', dpi=130, bbox_inches='tight')
    plt.show()   # <-- opens the window
    print("saved → experiments.png")


if __name__ == '__main__':
    frame_paths = sorted([
        os.path.join('frames', f)
        for f in os.listdir('frames')
        if f.endswith('.png')
    ])

    # load already-encoded data
    encoded_frames, qf, gop = decompress(load('output.bin'))
    decoded_frames = [
        cv2.imread(os.path.join('decoded_frames', f))
        for f in sorted(os.listdir('decoded_frames'))
        if f.endswith('.png')
    ]

    show_pipeline(frame_paths, decoded_frames, encoded_frames)
    show_experiments(frame_paths)