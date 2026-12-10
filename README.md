# ubm-scalp-viz

Live demo: https://jagritvats.github.io/ubm-scalp-viz/

In-browser 3D EEG scalp-attention visualizer and montage dropout simulator running Meta FAIR's `facebook/universal-brain-xtiny` encoder directly in WebGPU / WASM via `onnxruntime-web`.

No server, no fake animations, and no precomputed attention maps. Clicking a montage preset or switching EEG recordings runs a real forward pass of the sliced Universal Brain EEG encoder inside the browser and renders the last-layer self-attention weights and global embedding drift live.

## What this is (and is not)

Universal Brain Model is a self-supervised foundation encoder pretrained on 113k hours of brain recordings across EEG, MEG, iEEG, fMRI, and fNIRS to map raw windows into general-purpose representations. It is not a clinical diagnostic tool and it is not a mind-reading decoder. This app inspects what the pretrained EEG encoder attends to across electrodes and 0.5s time patches, and how much its global representation drifts when you drop from a 64-channel clinical cap down to consumer hardware.

## Model slicing and ONNX parity

The full `facebook/universal-brain-xtiny` checkpoint on Hugging Face is 184.5 MB (46,131,310 parameters), because 43.7M parameters belong to the fMRI surface input projection alone.

`scripts/export_ubm_eeg_onnx.py` slices out only the EEG `ConvStackPatchCnn` input tokenizer, Fourier 3D MNI305 channel positional embeddings, fixed `TimeInSeconds` embeddings, modality embedding, 4 register tokens, and the shared 6-layer `TitanTransformer` encoder (width 128, 2 heads, SwiGLU FFN, RMSNorm):

| Metric | Value |
| :--- | :--- |
| Source checkpoint | `facebook/universal-brain-xtiny` (Meta FAIR) |
| Full multimodal parameters | 46,131,310 (184.5 MB FP32) |
| Sliced EEG encoder parameters | 1,823,872 (96.0% smaller) |
| Exported ONNX file size | 7.42 MB (`7.07 MiB`, unquantized FP32) |
| Input signature | `x: (1, C, 1600)` @ 200 Hz, `channel_positions: (1, C, 3)` MNI305 meters |
| Outputs | `global_embedding`, `patch_attention`, `register_attention`, `channel_attention_by_time`, `head_patch_attention` |
| Worst PyTorch vs ONNX parity (16 real EEG runs) | `max_abs_diff = 1.43e-06` (embeddings), `9.24e-07` (attention) |

Dynamic channel axis `C` lets the same 7.42 MB ONNX graph run live on 64ch, 19ch, 16ch, and 4ch montages without reloading.

## Real EEG samples and 64ch to 4ch Muse drift

The 4 bundled 8-second recordings in `public/samples/` come from the public PhysioNet EEGBCI dataset (Subject S001, Schalk et al. 2004), preprocessed identically to Meta's `EegExtractor`: resampled to 200 Hz, 50/60 Hz notch filtered, 0.1-75 Hz FIR bandpass filtered, per-channel `RobustScaler`, clipped at +/-20, with exact MNI305 coordinates via MNE's `fsaverage-trans.fif`.

PhysioNet EEGBCI's 64ch 10-10 cap uses `T9`/`T10` as the mastoid/ear-adjacent temporal sites nearest to Muse's `TP9`/`TP10`, so the 4ch Muse preset selects `AF7, AF8, T9, T10`.

Measured cosine similarity of the 128-dim mean-pooled embedding against the 64ch clinical cap baseline (`scripts/verify_onnx_parity.py`):

| PhysioNet S001 Window (8s @ 200 Hz) | 64ch Clinical Cap | 19ch Standard 10-20 | 16ch OpenBCI | 4ch Consumer Muse |
| :--- | :---: | :---: | :---: | :---: |
| Resting State (Eyes Closed, R02 @ 16.0s) | 1.0000 | 0.9370 | 0.8975 | 0.6078 |
| Motor Imagery (Left Fist T1, R04 @ 12.5s) | 1.0000 | 0.9327 | 0.8994 | 0.5970 |
| Motor Imagery (Right Fist T2, R04 @ 29.1s) | 1.0000 | 0.9411 | 0.9069 | 0.6112 |
| Resting State (Eyes Open, R01 @ 16.0s) | 1.0000 | 0.9370 | 0.9071 | 0.6250 |

Dropping from 64ch to 19ch preserves ~93.7% cosine alignment; dropping midline sites (16ch OpenBCI) brings it to ~90.3%; dropping to 4ch Muse causes ~38-40% embedding drift (`~0.60-0.63` cosine similarity).

## Quickstart

```bash
npm install
npm run dev
```

`npm install` runs `scripts/sync-ort-wasm.mjs` automatically to copy the local `onnxruntime-web` WASM/JSEP runtime binaries into `public/ort/`.

For a production build and local preview:

```bash
npm run build
npm run preview
```

## Features

1. Interactive 3D head and cortex shell with exact MNI305 electrode placement, live spherical-interpolated scalp attention heatmap, and glowing top-K cross-electrode attention arcs.
2. One-click Montage Dropout Simulator (`64ch Clinical Cap`, `19ch Standard 10-20`, `16ch OpenBCI`, `4ch Consumer Muse`) showing live WebGPU/WASM inference latency, active backend, dropped electrode locations, and real-time cosine similarity + 128-dim embedding comparison against the 64ch baseline.
3. Layer-6 attention lens switcher (`All-Patch`, `Registers`, `Head 0`, `Head 1`) and click-to-inspect electrode HUD with MNI305 coordinates in millimeters.
4. Synchronized 8-second multi-channel preprocessed EEG waveform strip with an interactive 16 x 0.5s patch attention scrubber and 0.5s playback sweep.

## Reproducing the ONNX export and verification (CPU-only)

The export and sample preparation scripts in `scripts/` run strictly on CPU (`CUDA_VISIBLE_DEVICES=""`):

```bash
python scripts/export_ubm_eeg_onnx.py
python scripts/prepare_eeg_samples.py
python scripts/verify_onnx_parity.py
```

## License and attribution

- Application, visualization, and export scripts: MIT License (see `LICENSE`).
- Model weights (`public/models/ubm-xtiny-eeg.onnx`): derived from Meta FAIR's [`facebook/universal-brain-xtiny`](https://huggingface.co/facebook/universal-brain-xtiny) (`facebookresearch/universal-brain`), licensed under [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use).
- Sample EEG recordings (`public/samples/`): derived from the PhysioNet EEG Motor Movement/Imagery Dataset (Schalk et al., 2004, ODC-By 1.0).
