export type MontageId = 'cap64' | 'std19' | 'openbci16' | 'muse4';

export type AttentionMode = 'patch' | 'register' | 'head0' | 'head1';

export type BackendKind = 'webgpu' | 'wasm';

export interface MontagePreset {
  id: MontageId;
  label: string;
  shortLabel: string;
  channelCount: number;
  description: string;
  /** Exact channel names to select from the 64ch recording (null = all 64). */
  channels: string[] | null;
  /** Optional display alias for electrodes (e.g., T9 -> TP9(T9) if fallback needed). */
  note?: string;
}

export interface SampleManifestItem {
  id: string;
  title: string;
  shortTitle: string;
  condition: string;
  dataset: string;
  subject: string;
  run: string;
  startSec: number;
  durationSec: number;
  sampleRateHz: number;
  nChannels: number;
  nSamples: number;
  channels: string[];
  /** Exact 3D MNI305 coordinates in meters (x=Right, y=Anterior, z=Superior). */
  positionsMni: [number, number, number][];
  /** Relative URL to Float32Array binary of shape (nChannels, nSamples), row-major. */
  signalUrl: string;
  /** Preprocessing summary for display. */
  preprocessing: string;
  /** Reference cosine similarities verified offline in Python ONNX Runtime. */
  verifiedCosineVs64ch?: Record<MontageId, number>;
}

export interface LoadedSample extends SampleManifestItem {
  /** Preprocessed EEG signal: Float32Array of length nChannels * nSamples. */
  signal: Float32Array;
}

export interface InferenceResult {
  sampleId: string;
  montageId: MontageId;
  activeIndices: number[];
  activeChannels: string[];
  activePositions: [number, number, number][];
  /** (128,) */
  globalEmbedding: Float32Array;
  /** (C, 16) */
  patchAttention: Float32Array;
  /** (C, 16) */
  registerAttention: Float32Array;
  /** (2, C, 16) */
  headPatchAttention: Float32Array;
  /** (16, C, C) */
  channelAttentionByTime: Float32Array;
  inferenceMs: number;
  backend: BackendKind;
  cosineVs64ch: number;
  tokenCount: number;
}

export interface ModelMeta {
  source_checkpoint: string;
  license_weights: string;
  license_code: string;
  encoder_layers: number;
  encoder_dim: number;
  encoder_heads: number;
  n_register_tokens: number;
  sample_rate_hz: number;
  window_seconds: number;
  patch_seconds: number;
  n_time_patches: number;
  sliced_parameters: number;
  onnx_bytes: number;
  onnx_mb: number;
  parity: Record<
    string,
    {
      max_abs_diff_embedding: number;
      max_abs_diff_patch_attn: number;
      max_abs_diff_register_attn: number;
      max_abs_diff_channel_attn: number;
      cosine_similarity_vs_pytorch: number;
    }
  >;
}
