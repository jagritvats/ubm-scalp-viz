"""Automated verification test proving the exported EEG-sliced ONNX model matches
the PyTorch reference implementation on real PhysioNet EEGBCI samples across
64ch, 19ch, 16ch, and 4ch Muse montages (CPU-only).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnxruntime as ort
import torch

from export_ubm_eeg_onnx import (
    CKPT_DIR,
    OUT_ONNX,
    OnnxUniversalBrainEegEncoder,
    ReferenceUniversalBrainEegEncoder,
    load_eeg_state_dict,
)
from prepare_eeg_samples import MONTAGES, OUT_DIR, cosine


def main() -> None:
    torch.set_num_threads(4)
    state = load_eeg_state_dict(CKPT_DIR)
    ref_model = ReferenceUniversalBrainEegEncoder(state).eval()
    exp_model = OnnxUniversalBrainEegEncoder(state).eval()
    sess = ort.InferenceSession(str(OUT_ONNX), providers=["CPUExecutionProvider"])

    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) >= 3, "Expected at least 3 EEG samples"

    worst_emb_diff = 0.0
    worst_attn_diff = 0.0

    for item in manifest:
        sig_path = OUT_DIR.parent / item["signalUrl"]
        signal = np.fromfile(sig_path, dtype=np.float32).reshape(item["nChannels"], item["nSamples"])
        positions = np.asarray(item["positionsMni"], dtype=np.float32)
        channels: list[str] = item["channels"]

        baseline_emb = None
        prev_cos = 1.01
        for m_id in ("cap64", "std19", "openbci16", "muse4"):
            m_chs = MONTAGES[m_id]
            idxs = list(range(len(channels))) if m_chs is None else [channels.index(c) for c in m_chs]

            x_np = np.ascontiguousarray(signal[idxs][None, :, :], dtype=np.float32)
            p_np = np.ascontiguousarray(positions[idxs][None, :, :], dtype=np.float32)

            with torch.no_grad():
                ref_emb, _ = ref_model(torch.from_numpy(x_np), torch.from_numpy(p_np))
                exp_emb, exp_pa, exp_ra, exp_ca, exp_hpa = exp_model(torch.from_numpy(x_np), torch.from_numpy(p_np))

            ort_emb, ort_pa, ort_ra, ort_ca, ort_hpa = sess.run(
                None, {"x": x_np, "channel_positions": p_np}
            )

            emb_diff = float(np.max(np.abs(ref_emb.numpy() - ort_emb)))
            pa_diff = float(np.max(np.abs(exp_pa.numpy() - ort_pa)))
            ra_diff = float(np.max(np.abs(exp_ra.numpy() - ort_ra)))
            ca_diff = float(np.max(np.abs(exp_ca.numpy() - ort_ca)))
            hpa_diff = float(np.max(np.abs(exp_hpa.numpy() - ort_hpa)))

            worst_emb_diff = max(worst_emb_diff, emb_diff)
            worst_attn_diff = max(worst_attn_diff, pa_diff, ra_diff, ca_diff, hpa_diff)

            assert np.all(np.isfinite(ort_emb))
            assert np.all(np.isfinite(ort_pa)) and float(ort_pa.min()) >= 0.0
            assert np.all(np.isfinite(ort_ra)) and float(ort_ra.min()) >= 0.0
            assert np.all(np.isfinite(ort_ca)) and float(ort_ca.min()) >= 0.0
            assert emb_diff < 1e-4, f"Embedding parity fail: {item['id']} {m_id} diff={emb_diff}"
            assert pa_diff < 1e-5 and ra_diff < 1e-5 and ca_diff < 1e-5

            if baseline_emb is None:
                baseline_emb = ort_emb
            cos_val = cosine(ort_emb, baseline_emb)
            assert cos_val <= prev_cos + 1e-6, f"Expected drift on dropout: {cos_val} > {prev_cos}"
            prev_cos = cos_val

    print(
        f"PASS: Verified {len(manifest)} real EEG windows x 4 montages ({len(manifest) * 4} runs). "
        f"Worst embedding max_abs_diff={worst_emb_diff:.2e}, worst attention max_abs_diff={worst_attn_diff:.2e}"
    )


if __name__ == "__main__":
    main()
