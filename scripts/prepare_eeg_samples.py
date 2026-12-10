"""Prepare real public PhysioNet EEGBCI 8s EEG windows preprocessed identically to
Meta FAIR's Universal Brain Model EegExtractor, and run offline ONNX verification
across 64ch, 19ch, 16ch, and 4ch Muse montages.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MNE_DATA = Path(os.environ.get("MNE_DATA", REPO_ROOT / "mne-data"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MNE_DATA", str(MNE_DATA))

import mne
import numpy as np
import onnxruntime as ort
from sklearn.preprocessing import RobustScaler

OUT_DIR = REPO_ROOT / "public" / "samples"
ONNX_PATH = REPO_ROOT / "public" / "models" / "ubm-xtiny-eeg.onnx"

MONTAGES: dict[str, list[str] | None] = {
    "cap64": None,
    "std19": [
        "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
        "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8",
        "O1", "O2",
    ],
    "openbci16": [
        "Fp1", "Fp2", "F7", "F3", "F4", "F8",
        "C3", "C4", "T7", "T8",
        "P7", "P3", "P4", "P8",
        "O1", "O2",
    ],
    # PhysioNet EEGBCI 64ch 10-10 cap carries T9/T10 (mastoid/ear-adjacent temporal sites,
    # directly adjacent to Muse's TP9/TP10 ear sensors) alongside AF7/AF8.
    "muse4": ["AF7", "AF8", "T9", "T10"],
}


def fsaverage_head_to_mni() -> np.ndarray:
    """Exact transform from neuralset/extractors/channels.py (MNE head -> MNI305, meters)."""
    path = Path(mne.__file__).parent / "data" / "fsaverage" / "fsaverage-trans.fif"
    return np.array(mne.read_trans(path)["trans"], dtype=np.float64)


def get_mni305_positions(ch_names: list[str]) -> np.ndarray:
    montage = mne.channels.make_standard_montage("standard_1005")
    trans = fsaverage_head_to_mni() @ mne.channels.compute_native_head_t(montage)["trans"]
    ch_pos = montage.get_positions()["ch_pos"]
    coords = []
    for name in ch_names:
        pos = ch_pos[name]
        mni = mne.transforms.apply_trans(trans, pos)
        coords.append(mni.tolist())
    return np.asarray(coords, dtype=np.float32)


def preprocess_raw_ubm(edf_path: str) -> tuple[np.ndarray, list[str], np.ndarray, list[tuple[float, str]]]:
    """Preprocess raw EDF identically to Universal Brain EegExtractor:
    resample 200Hz, notch 50/60Hz, bandpass 0.1-75Hz FIR, per-channel RobustScaler, clamp +-20.
    """
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    mne.datasets.eegbci.standardize(raw)
    raw.set_montage("standard_1005")
    raw.pick("eeg")

    # Collect annotations (onset seconds, description) before resampling
    annots = [(float(a["onset"]), str(a["description"])) for a in raw.annotations]

    # Resample to 200Hz first (native EEGBCI is 160Hz, where 75Hz FIR hits 80Hz Nyquist)
    raw.resample(200.0, verbose=False)
    raw.notch_filter(freqs=[50.0, 60.0], picks="all", verbose=False)
    raw.filter(l_freq=0.1, h_freq=75.0, method="fir", picks="all", verbose=False)

    data = raw.get_data()  # (C, N)
    scaler = RobustScaler()
    data = scaler.fit_transform(data.T).T
    data = np.clip(data, -20.0, 20.0).astype(np.float32)

    positions = get_mni305_positions(raw.ch_names)
    return data, list(raw.ch_names), positions, annots


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel()
    b = b.ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = mne.datasets.eegbci.load_data(
        subjects=1, runs=[1, 2, 4], path=str(MNE_DATA), update_path=False
    )
    edf_r01, edf_r02, edf_r04 = files[0], files[1], files[2]

    print("Preprocessing PhysioNet EEGBCI Subject S001 recordings...")
    data_r01, ch_r01, pos_r01, _ = preprocess_raw_ubm(edf_r01)
    data_r02, ch_r02, pos_r02, _ = preprocess_raw_ubm(edf_r02)
    data_r04, ch_r04, pos_r04, ann_r04 = preprocess_raw_ubm(edf_r04)
    assert ch_r01 == ch_r02 == ch_r04

    # Locate clean T1 (left fist imagery) and T2 (right fist imagery) onsets in Run 4
    t1_onsets = [onset for onset, desc in ann_r04 if desc == "T1" and onset >= 8.0]
    t2_onsets = [onset for onset, desc in ann_r04 if desc == "T2" and onset >= 8.0]
    print(f"Run 4 events -> T1 (left imagery) first={t1_onsets[0]:.2f}s, T2 (right imagery) first={t2_onsets[0]:.2f}s")

    # Select 3 clean 8-second windows (1600 samples at 200Hz), away from recording edges
    specs = [
        {
            "id": "resting_eyes_closed",
            "title": "Resting State (Eyes Closed)",
            "shortTitle": "Eyes Closed",
            "condition": "Posterior alpha baseline, 8s resting window",
            "dataset": "PhysioNet EEGBCI (Schalk et al., 2004)",
            "subject": "S001",
            "run": "R02",
            "startSec": 16.0,
            "data": data_r02,
            "channels": ch_r02,
            "positions": pos_r02,
        },
        {
            "id": "motor_imagery_left",
            "title": "Motor Imagery (Left Fist)",
            "shortTitle": "Left Motor Imagery",
            "condition": "Cue-anchored left-hand motor imagery (T1)",
            "dataset": "PhysioNet EEGBCI (Schalk et al., 2004)",
            "subject": "S001",
            "run": "R04",
            "startSec": float(t1_onsets[0]),
            "data": data_r04,
            "channels": ch_r04,
            "positions": pos_r04,
        },
        {
            "id": "motor_imagery_right",
            "title": "Motor Imagery (Right Fist)",
            "shortTitle": "Right Motor Imagery",
            "condition": "Cue-anchored right-hand motor imagery (T2)",
            "dataset": "PhysioNet EEGBCI (Schalk et al., 2004)",
            "subject": "S001",
            "run": "R04",
            "startSec": float(t2_onsets[0]),
            "data": data_r04,
            "channels": ch_r04,
            "positions": pos_r04,
        },
        {
            "id": "resting_eyes_open",
            "title": "Resting State (Eyes Open)",
            "shortTitle": "Eyes Open",
            "condition": "Visual fixation baseline, attenuated alpha",
            "dataset": "PhysioNet EEGBCI (Schalk et al., 2004)",
            "subject": "S001",
            "run": "R01",
            "startSec": 16.0,
            "data": data_r01,
            "channels": ch_r01,
            "positions": pos_r01,
        },
    ]

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    manifest = []

    for spec in specs:
        start_idx = int(round(spec["startSec"] * 200))
        window = np.ascontiguousarray(spec["data"][:, start_idx : start_idx + 1600], dtype=np.float32)
        assert window.shape == (64, 1600), f"Bad window shape: {window.shape}"

        bin_name = f"{spec['id']}.f32.bin"
        bin_path = OUT_DIR / bin_name
        window.tofile(bin_path)

        # Verify ONNX inference across all 4 montages and record exact cosine drift
        ch_list: list[str] = spec["channels"]
        pos_arr: np.ndarray = spec["positions"]

        embs: dict[str, np.ndarray] = {}
        cos_map: dict[str, float] = {}
        print(f"\n=== Sample: {spec['id']} ({spec['title']}, {spec['run']} @{spec['startSec']:.1f}s) ===")
        for m_id, m_channels in MONTAGES.items():
            if m_channels is None:
                idxs = list(range(len(ch_list)))
            else:
                idxs = [ch_list.index(c) for c in m_channels]
            sub_x = window[idxs][None, :, :]
            sub_pos = pos_arr[idxs][None, :, :]
            emb, patch_attn, reg_attn, ch_attn_t, _ = sess.run(
                None, {"x": sub_x, "channel_positions": sub_pos}
            )
            embs[m_id] = emb
            cos_val = cosine(emb, embs["cap64"])
            cos_map[m_id] = round(cos_val, 6)

            # Top-5 electrodes by mean patch attention and register attention
            pa_ch = patch_attn[0].mean(axis=1)
            ra_ch = reg_attn[0].mean(axis=1)
            top_pa = [ch_list[idxs[i]] for i in np.argsort(pa_ch)[::-1][:5]]
            top_ra = [ch_list[idxs[i]] for i in np.argsort(ra_ch)[::-1][:5]]
            print(
                f"  {m_id:10s} ({len(idxs):2d}ch) | cos_vs_64ch={cos_val:.4f} | "
                f"top_patch={top_pa} | top_reg={top_ra}"
            )

        manifest.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "shortTitle": spec["shortTitle"],
                "condition": spec["condition"],
                "dataset": spec["dataset"],
                "subject": spec["subject"],
                "run": spec["run"],
                "startSec": spec["startSec"],
                "durationSec": 8.0,
                "sampleRateHz": 200,
                "nChannels": 64,
                "nSamples": 1600,
                "channels": ch_list,
                "positionsMni": [[round(float(v), 5) for v in row] for row in pos_arr],
                "signalUrl": f"samples/{bin_name}",
                "preprocessing": "200 Hz, 50/60 Hz notch, 0.1-75 Hz FIR bandpass, per-channel RobustScaler, clip +-20",
                "verifiedCosineVs64ch": cos_map,
            }
        )

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote {len(manifest)} real EEG samples + manifest to {manifest_path}")


if __name__ == "__main__":
    main()
