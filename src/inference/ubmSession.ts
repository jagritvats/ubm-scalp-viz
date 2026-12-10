import * as ort from 'onnxruntime-web';
import type { BackendKind, InferenceResult, LoadedSample, MontageId } from '../types';

export interface EngineStatus {
  ready: boolean;
  backend: BackendKind;
  loadMs: number;
  modelBytes: number;
  fallbackReason?: string;
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

/**
 * Manages the real ONNX Runtime Web session (WebGPU preferred, automatic WASM fallback)
 * for Meta FAIR's sliced facebook/universal-brain-xtiny EEG encoder.
 */
export class UbmOnnxEngine {
  private session: ort.InferenceSession | null = null;
  private backend: BackendKind = 'wasm';
  private modelBytes = 0;
  private modelUrl = '';
  private loadMs = 0;
  private fallbackReason?: string;

  async init(modelUrl: string): Promise<EngineStatus> {
    const t0 = performance.now();
    this.modelUrl = modelUrl;
    const base = import.meta.env.BASE_URL || './';
    ort.env.wasm.wasmPaths =
      typeof document !== 'undefined'
        ? new URL('ort/', new URL(base, document.baseURI)).href
        : `${base}ort/`;
    const canUseThreads =
      typeof self !== 'undefined' &&
      Boolean(self.crossOriginIsolated) &&
      typeof SharedArrayBuffer !== 'undefined';
    ort.env.wasm.numThreads = canUseThreads ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;

    const resp = await fetch(modelUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch ONNX model (${resp.status} ${resp.statusText}): ${modelUrl}`);
    }
    const modelBytes = new Uint8Array(await resp.arrayBuffer());
    this.modelBytes = modelBytes.byteLength;

    // Try WebGPU first if navigator.gpu is available, with automatic fallback to WASM
    const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean((navigator as Navigator & { gpu?: unknown }).gpu);
    if (hasWebGpu) {
      try {
        const adapter = await (navigator as Navigator & { gpu: { requestAdapter: () => Promise<unknown> } }).gpu.requestAdapter();
        if (adapter) {
          this.session = await ort.InferenceSession.create(modelBytes.slice(), {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all',
          });
          this.backend = 'webgpu';
        } else {
          this.fallbackReason = 'No WebGPU adapter available';
        }
      } catch (err) {
        this.fallbackReason = err instanceof Error ? err.message : String(err);
        this.session = null;
      }
    } else {
      this.fallbackReason = 'WebGPU unavailable in this browser';
    }

    if (!this.session) {
      this.session = await ort.InferenceSession.create(modelBytes.slice(), {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      this.backend = 'wasm';
    }

    this.loadMs = performance.now() - t0;
    return {
      ready: true,
      backend: this.backend,
      loadMs: this.loadMs,
      modelBytes: this.modelBytes,
      fallbackReason: this.fallbackReason,
    };
  }

  getBackend(): BackendKind {
    return this.backend;
  }

  async run(
    sample: LoadedSample,
    montageId: MontageId,
    activeIndices: number[],
    baseline64Embedding?: Float32Array,
  ): Promise<InferenceResult> {
    if (!this.session) {
      throw new Error('ONNX session not initialized');
    }

    const c = activeIndices.length;
    const nSamples = sample.nSamples;
    const xData = new Float32Array(c * nSamples);
    const posData = new Float32Array(c * 3);
    const activeChannels: string[] = [];
    const activePositions: [number, number, number][] = [];

    for (let i = 0; i < c; i++) {
      const srcCh = activeIndices[i];
      activeChannels.push(sample.channels[srcCh]);
      const pos = sample.positionsMni[srcCh];
      activePositions.push(pos);
      posData[i * 3] = pos[0];
      posData[i * 3 + 1] = pos[1];
      posData[i * 3 + 2] = pos[2];

      const srcOffset = srcCh * nSamples;
      xData.set(sample.signal.subarray(srcOffset, srcOffset + nSamples), i * nSamples);
    }

    const xTensor = new ort.Tensor('float32', xData, [1, c, nSamples]);
    const posTensor = new ort.Tensor('float32', posData, [1, c, 3]);

    const t0 = performance.now();
    let outputs: ort.InferenceSession.OnnxValueMapType;
    try {
      outputs = await this.session.run({
        x: xTensor,
        channel_positions: posTensor,
      });
    } catch (err) {
      // If WebGPU fails at runtime on a dynamic shape, transparently fall back to WASM
      if (this.backend === 'webgpu') {
        const base = import.meta.env.BASE_URL || './';
        const resp = await fetch(this.modelUrl || `${base}models/ubm-xtiny-eeg.onnx`);
        const buf = new Uint8Array(await resp.arrayBuffer());
        this.session = await ort.InferenceSession.create(buf, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        this.backend = 'wasm';
        this.fallbackReason = err instanceof Error ? err.message : String(err);
        outputs = await this.session.run({
          x: xTensor,
          channel_positions: posTensor,
        });
      } else {
        throw err;
      }
    }
    const inferenceMs = performance.now() - t0;

    const globalEmbedding = new Float32Array(outputs.global_embedding.data as Float32Array);
    const patchAttention = new Float32Array(outputs.patch_attention.data as Float32Array);
    const registerAttention = new Float32Array(outputs.register_attention.data as Float32Array);
    const channelAttentionByTime = new Float32Array(outputs.channel_attention_by_time.data as Float32Array);
    const headPatchAttention = new Float32Array(outputs.head_patch_attention.data as Float32Array);

    xTensor.dispose();
    posTensor.dispose();
    for (const val of Object.values(outputs)) {
      val.dispose();
    }

    const cosineVs64ch = baseline64Embedding
      ? cosineSimilarity(globalEmbedding, baseline64Embedding)
      : 1.0;

    return {
      sampleId: sample.id,
      montageId,
      activeIndices,
      activeChannels,
      activePositions,
      globalEmbedding,
      patchAttention,
      registerAttention,
      headPatchAttention,
      channelAttentionByTime,
      inferenceMs,
      backend: this.backend,
      cosineVs64ch,
      tokenCount: c * 16 + 4,
    };
  }
}
