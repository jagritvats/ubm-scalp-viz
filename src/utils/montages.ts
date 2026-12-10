import type { AttentionMode, InferenceResult, MontageId, MontagePreset } from '../types';

export const MONTAGE_PRESETS: MontagePreset[] = [
  {
    id: 'cap64',
    label: '64ch Clinical Cap',
    shortLabel: '64ch Cap',
    channelCount: 64,
    description: 'Full PhysioNet 10-10 clinical scalp array (baseline reference)',
    channels: null,
  },
  {
    id: 'std19',
    label: '19ch Standard 10-20',
    shortLabel: '19ch 10-20',
    channelCount: 19,
    description: 'Classic clinical 10-20 montage (Fp1/2, F7/3/z/4/8, T7/8, C3/z/4, P7/3/z/4/8, O1/2)',
    channels: [
      'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8',
      'T7', 'C3', 'Cz', 'C4', 'T8',
      'P7', 'P3', 'Pz', 'P4', 'P8',
      'O1', 'O2',
    ],
  },
  {
    id: 'openbci16',
    label: '16ch OpenBCI',
    shortLabel: '16ch OpenBCI',
    channelCount: 16,
    description: 'OpenBCI Ultracortex 16ch lateral array (no midline Fz/Cz/Pz)',
    channels: [
      'Fp1', 'Fp2', 'F7', 'F3', 'F4', 'F8',
      'C3', 'C4', 'T7', 'T8',
      'P7', 'P3', 'P4', 'P8',
      'O1', 'O2',
    ],
  },
  {
    id: 'muse4',
    label: '4ch Consumer Muse',
    shortLabel: '4ch Muse',
    channelCount: 4,
    description: 'Forehead + ear-adjacent temporal sites: AF7, AF8, T9 (~TP9), T10 (~TP10)',
    channels: ['AF7', 'AF8', 'T9', 'T10'],
    note: 'PhysioNet EEGBCI uses T9/T10 as the mastoid/ear-adjacent sites nearest to Muse TP9/TP10.',
  },
];

export function resolveMontageIndices(
  allChannels: string[],
  montageId: MontageId,
): number[] {
  const preset = MONTAGE_PRESETS.find((m) => m.id === montageId);
  if (!preset || preset.channels === null) {
    return allChannels.map((_, i) => i);
  }
  const indices: number[] = [];
  for (const name of preset.channels) {
    const idx = allChannels.indexOf(name);
    if (idx !== -1) {
      indices.push(idx);
    }
  }
  return indices;
}

export function getElectrodeDisplayName(name: string, montageId: MontageId): string {
  if (montageId === 'muse4') {
    if (name === 'T9') return 'T9/TP9';
    if (name === 'T10') return 'T10/TP10';
  }
  return name;
}

export function getLobeTag(channel: string): string {
  if (channel.startsWith('Fp') || channel.startsWith('AF') || channel.startsWith('F')) {
    if (channel.startsWith('FC')) return 'Frontocentral';
    if (channel.startsWith('FT')) return 'Frontotemporal';
    return 'Frontal';
  }
  if (channel.startsWith('C')) {
    if (channel.startsWith('CP')) return 'Centroparietal';
    return 'Sensorimotor';
  }
  if (channel.startsWith('T')) {
    if (channel.startsWith('TP')) return 'Temporoparietal';
    return 'Temporal';
  }
  if (channel.startsWith('PO') || channel.startsWith('O') || channel === 'Iz') {
    return 'Occipital';
  }
  if (channel.startsWith('P')) {
    return 'Parietal';
  }
  return 'Scalp';
}

/**
 * Convert MNI305 coordinates (meters: x=Right, y=Anterior, z=Superior)
 * into centered Three.js world space (x=Right, y=Superior, z=Anterior, radius ~1.0).
 */
export function mniToScene(pos: [number, number, number]): [number, number, number] {
  return [
    pos[0] * 10.0,
    (pos[2] - 0.005) * 10.0,
    (pos[1] + 0.015) * 10.0,
  ];
}

/**
 * Scientific restrained palette: obsidian slate -> deep cerulean -> crisp cyan -> warm amber-gold.
 * Returns normalized [r, g, b] in [0, 1].
 */
export function attentionToRgb(tRaw: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, tRaw));
  const stops: [number, [number, number, number]][] = [
    [0.0, [0.07, 0.11, 0.18]],
    [0.32, [0.09, 0.28, 0.44]],
    [0.62, [0.14, 0.62, 0.76]],
    [0.84, [0.85, 0.78, 0.48]],
    [1.0, [0.98, 0.56, 0.18]],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (t <= t1) {
      const u = (t - t0) / (t1 - t0);
      return [
        c0[0] + (c1[0] - c0[0]) * u,
        c0[1] + (c1[1] - c0[1]) * u,
        c0[2] + (c1[2] - c0[2]) * u,
      ];
    }
  }
  return stops[stops.length - 1][1];
}

export function attentionToHex(t: number): string {
  const [r, g, b] = attentionToRgb(t);
  const toByte = (v: number) => Math.round(v * 255).toString(16).padStart(2, '0');
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
}

/**
 * Extracts raw attention values (C, 16) for the chosen attention lens.
 */
export function getAttentionMatrix(
  result: InferenceResult,
  mode: AttentionMode,
): Float32Array {
  const c = result.activeChannels.length;
  const stride = c * 16;
  if (mode === 'patch') return result.patchAttention;
  if (mode === 'register') return result.registerAttention;
  if (mode === 'head0') return result.headPatchAttention.subarray(0, stride);
  return result.headPatchAttention.subarray(stride, stride * 2);
}

export interface ChannelSalience {
  rawValues: Float32Array;
  normalized: Float32Array;
  min: number;
  max: number;
  /** Per-0.5s time window total attention (length 16). */
  timeProfile: Float32Array;
}

/**
 * Computes per-channel attention for either the full 8s window (timePatch === null)
 * or a specific 0.5s patch (0..15), plus the 16-bin temporal attention profile.
 */
export function computeChannelSalience(
  result: InferenceResult,
  mode: AttentionMode,
  timePatch: number | null,
): ChannelSalience {
  const mat = getAttentionMatrix(result, mode);
  const c = result.activeChannels.length;
  const tCount = 16;
  const rawValues = new Float32Array(c);
  const timeProfile = new Float32Array(tCount);

  for (let ch = 0; ch < c; ch++) {
    let chSum = 0;
    for (let t = 0; t < tCount; t++) {
      const v = mat[ch * tCount + t];
      timeProfile[t] += v;
      if (timePatch === null) {
        chSum += v;
      } else if (t === timePatch) {
        chSum = v;
      }
    }
    rawValues[ch] = timePatch === null ? chSum / tCount : chSum;
  }

  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < c; i++) {
    if (rawValues[i] < min) min = rawValues[i];
    if (rawValues[i] > max) max = rawValues[i];
  }
  const span = max - min;
  const normalized = new Float32Array(c);
  for (let i = 0; i < c; i++) {
    normalized[i] = span > 1e-12 ? (rawValues[i] - min) / span : 0.5;
  }

  return { rawValues, normalized, min, max, timeProfile };
}

export interface AttentionArc {
  fromIdx: number;
  toIdx: number;
  fromName: string;
  toName: string;
  weight: number;
  normalized: number;
}

/**
 * Extracts top-K symmetric cross-electrode attention arcs from real ONNX
 * channel_attention_by_time (16, C, C).
 */
export function extractTopAttentionArcs(
  result: InferenceResult,
  timePatch: number | null,
  topK: number,
  focusChannelIdx: number | null = null,
): AttentionArc[] {
  const c = result.activeChannels.length;
  if (c < 2 || topK <= 0) return [];

  const tensor = result.channelAttentionByTime; // (16, C, C)
  const cc = c * c;
  const mat = new Float32Array(cc);

  if (timePatch !== null) {
    const offset = timePatch * cc;
    mat.set(tensor.subarray(offset, offset + cc));
  } else {
    for (let t = 0; t < 16; t++) {
      const offset = t * cc;
      for (let i = 0; i < cc; i++) {
        mat[i] += tensor[offset + i];
      }
    }
    for (let i = 0; i < cc; i++) {
      mat[i] /= 16;
    }
  }

  const pairs: { i: number; j: number; w: number }[] = [];
  for (let i = 0; i < c; i++) {
    for (let j = i + 1; j < c; j++) {
      if (focusChannelIdx !== null && i !== focusChannelIdx && j !== focusChannelIdx) {
        continue;
      }
      // Symmetrize directional attention between electrodes i and j
      const w = 0.5 * (mat[i * c + j] + mat[j * c + i]);
      pairs.push({ i, j, w });
    }
  }

  pairs.sort((a, b) => b.w - a.w);
  const kept = pairs.slice(0, Math.min(topK, pairs.length));
  if (kept.length === 0) return [];

  const maxW = kept[0].w;
  const minW = kept[kept.length - 1].w;
  const span = maxW - minW;

  return kept.map((p) => ({
    fromIdx: p.i,
    toIdx: p.j,
    fromName: result.activeChannels[p.i],
    toName: result.activeChannels[p.j],
    weight: p.w,
    normalized: span > 1e-12 ? 0.25 + 0.75 * ((p.w - minW) / span) : 1.0,
  }));
}
