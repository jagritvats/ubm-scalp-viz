import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, Cpu, Eye, Layers, Radio, RefreshCw, Sliders } from 'lucide-react';
import { EmbeddingDriftCard } from './components/EmbeddingDriftCard';
import { ScalpScene3D } from './components/ScalpScene3D';
import { WaveformTimeline } from './components/WaveformTimeline';
import { UbmOnnxEngine, type EngineStatus } from './inference/ubmSession';
import type {
  AttentionMode,
  InferenceResult,
  LoadedSample,
  ModelMeta,
  MontageId,
  SampleManifestItem,
} from './types';
import {
  MONTAGE_PRESETS,
  attentionToHex,
  computeChannelSalience,
  getElectrodeDisplayName,
  getLobeTag,
  resolveMontageIndices,
} from './utils/montages';

export const App: React.FC = () => {
  const engineRef = useRef<UbmOnnxEngine | null>(null);
  const sampleCacheRef = useRef<Map<string, LoadedSample>>(new Map());
  const baselineEmbCacheRef = useRef<Map<string, Float32Array>>(new Map());
  const runSeqRef = useRef(0);

  const [engineStatus, setEngineStatus] = useState<EngineStatus | null>(null);
  const [modelMeta, setModelMeta] = useState<ModelMeta | null>(null);
  const [manifest, setManifest] = useState<SampleManifestItem[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string>('');
  const [loadedSample, setLoadedSample] = useState<LoadedSample | null>(null);
  const [montageId, setMontageId] = useState<MontageId>('cap64');
  const [attentionMode, setAttentionMode] = useState<AttentionMode>('patch');
  const [timePatch, setTimePatch] = useState<number | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [topKArcs, setTopKArcs] = useState(12);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showDropped, setShowDropped] = useState(true);
  const [autoOrbit, setAutoOrbit] = useState(false);
  const [selectedChannelIdx, setSelectedChannelIdx] = useState<number | null>(null);

  const [result, setResult] = useState<InferenceResult | null>(null);
  const [baselineEmb, setBaselineEmb] = useState<Float32Array | null>(null);
  const [isInferring, setIsInferring] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [bootMessage, setBootMessage] = useState('Initializing ONNX Runtime (WebGPU / WASM)...');

  // Boot: load manifest, metadata, and ONNX session
  useEffect(() => {
    let cancelled = false;
    const base = import.meta.env.BASE_URL || '/';

    async function boot() {
      try {
        setBootMessage('Fetching model metadata and PhysioNet EEG manifest...');
        const [metaRes, manRes] = await Promise.all([
          fetch(`${base}models/ubm-xtiny-eeg.meta.json`),
          fetch(`${base}samples/manifest.json`),
        ]);
        if (!metaRes.ok || !manRes.ok) {
          throw new Error('Failed to load model metadata or sample manifest');
        }
        const metaJson = (await metaRes.json()) as ModelMeta;
        const manJson = (await manRes.json()) as SampleManifestItem[];
        if (cancelled) return;
        setModelMeta(metaJson);
        setManifest(manJson);

        setBootMessage(`Loading real Universal Brain xtiny EEG encoder (${metaJson.onnx_mb.toFixed(1)} MB FP32)...`);
        const engine = new UbmOnnxEngine();
        const status = await engine.init(`${base}models/ubm-xtiny-eeg.onnx`);
        if (cancelled) return;
        engineRef.current = engine;
        setEngineStatus(status);

        if (manJson.length > 0) {
          setSelectedSampleId(manJson[0].id);
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      }
    }

    boot();
    return () => {
      cancelled = true;
    };
  }, []);

  // Load sample binary when selectedSampleId changes
  useEffect(() => {
    if (!selectedSampleId || manifest.length === 0) return;
    let cancelled = false;
    const base = import.meta.env.BASE_URL || '/';

    async function loadSample() {
      const cached = sampleCacheRef.current.get(selectedSampleId);
      if (cached) {
        setLoadedSample(cached);
        return;
      }
      const item = manifest.find((m) => m.id === selectedSampleId);
      if (!item) return;
      try {
        const res = await fetch(`${base}${item.signalUrl}`);
        if (!res.ok) throw new Error(`Failed to fetch EEG binary: ${item.signalUrl}`);
        const buf = await res.arrayBuffer();
        const loaded: LoadedSample = { ...item, signal: new Float32Array(buf) };
        sampleCacheRef.current.set(selectedSampleId, loaded);
        if (!cancelled) {
          setLoadedSample(loaded);
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      }
    }

    loadSample();
    return () => {
      cancelled = true;
    };
  }, [selectedSampleId, manifest]);

  // Run real ONNX inference whenever sample or montage changes
  const runInference = useCallback(async (sample: LoadedSample, mId: MontageId) => {
    const engine = engineRef.current;
    if (!engine) return;
    const seq = ++runSeqRef.current;
    setIsInferring(true);
    setErrorMsg(null);

    try {
      // Ensure 64ch baseline embedding is computed live for this recording
      let base64 = baselineEmbCacheRef.current.get(sample.id);
      if (!base64) {
        const allIdx = resolveMontageIndices(sample.channels, 'cap64');
        const baseRes = await engine.run(sample, 'cap64', allIdx);
        if (seq !== runSeqRef.current) return;
        base64 = baseRes.globalEmbedding;
        baselineEmbCacheRef.current.set(sample.id, base64);
        if (mId === 'cap64') {
          setBaselineEmb(base64);
          setResult(baseRes);
          setSelectedChannelIdx(null);
          setIsInferring(false);
          return;
        }
      }

      const activeIndices = resolveMontageIndices(sample.channels, mId);
      const out = await engine.run(sample, mId, activeIndices, base64);
      if (seq !== runSeqRef.current) return;
      setBaselineEmb(base64);
      setResult(out);
      setSelectedChannelIdx(null);
    } catch (err) {
      if (seq === runSeqRef.current) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (seq === runSeqRef.current) {
        setIsInferring(false);
      }
    }
  }, []);

  useEffect(() => {
    if (loadedSample && engineStatus?.ready) {
      runInference(loadedSample, montageId);
    }
  }, [loadedSample, montageId, engineStatus?.ready, runInference]);

  // 0.5s patch sweep playback timer
  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      setTimePatch((prev) => (prev === null ? 0 : (prev + 1) % 16));
    }, 620);
    return () => window.clearInterval(id);
  }, [isPlaying]);

  const activePreset = useMemo(
    () => MONTAGE_PRESETS.find((m) => m.id === montageId) ?? MONTAGE_PRESETS[0],
    [montageId],
  );

  // Top 6 attended electrodes table
  const topElectrodes = useMemo(() => {
    if (!result) return [];
    const sal = computeChannelSalience(result, attentionMode, timePatch);
    const total = sal.rawValues.reduce((acc, v) => acc + v, 0) || 1;
    return result.activeChannels
      .map((name, idx) => ({
        idx,
        name,
        displayName: getElectrodeDisplayName(name, result.montageId),
        lobe: getLobeTag(name),
        raw: sal.rawValues[idx],
        sharePct: (sal.rawValues[idx] / total) * 100,
        norm: sal.normalized[idx],
      }))
      .sort((a, b) => b.raw - a.raw)
      .slice(0, 6);
  }, [result, attentionMode, timePatch]);

  // Top attended 0.5s time windows
  const topTimeWindows = useMemo(() => {
    if (!result) return [];
    const sal = computeChannelSalience(result, attentionMode, null);
    return Array.from(sal.timeProfile)
      .map((v, idx) => ({ idx, val: v }))
      .sort((a, b) => b.val - a.val)
      .slice(0, 3);
  }, [result, attentionMode]);

  const handleSelectTimePatch = useCallback((patch: number | null) => {
    setIsPlaying(false);
    setTimePatch(patch);
  }, []);

  return (
    <div className="app-shell">
      {/* Top Instrument Status Bar */}
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark">
            <Radio size={15} className="text-cyan" />
            <span className="brand-title mono">UNIVERSAL BRAIN // SCALP ATTENTION</span>
          </div>
          <span className="model-tag mono">
            facebook/universal-brain-xtiny ·{' '}
            {modelMeta ? `${modelMeta.onnx_mb.toFixed(1)} MB FP32` : 'EEG slice'}
          </span>
        </div>

        <div className="topbar-metrics mono">
          <div className={`metric-pill ${result?.backend === 'webgpu' ? 'pill-webgpu' : 'pill-wasm'}`}>
            <Cpu size={12} />
            <span>{(result?.backend ?? engineStatus?.backend ?? 'INIT').toUpperCase()}</span>
          </div>
          <div className="metric-pill">
            <Activity size={12} />
            <span>{result ? `${result.inferenceMs.toFixed(1)} ms` : '-- ms'}</span>
          </div>
          <div className="metric-pill">
            <Layers size={12} />
            <span>{result ? `${result.activeChannels.length}ch · ${result.tokenCount} tok` : '-- tok'}</span>
          </div>
          <div className="metric-pill pill-cos">
            <span>COS vs 64ch</span>
            <strong className={result && result.cosineVs64ch < 0.85 ? 'text-amber' : 'text-cyan'}>
              {result ? result.cosineVs64ch.toFixed(4) : '----'}
            </strong>
          </div>
        </div>
      </header>

      {/* Main Split Workbench */}
      <div className="workspace-grid">
        {/* Left/Center: 3D Scalp Viewport + Bottom Waveform Dock */}
        <main className="stage-column">
          <div className="canvas-stage">
            <ScalpScene3D
              sample={loadedSample}
              result={result}
              attentionMode={attentionMode}
              timePatch={timePatch}
              topKArcs={topKArcs}
              showHeatmap={showHeatmap}
              showLabels={showLabels}
              showDropped={showDropped}
              autoOrbit={autoOrbit}
              selectedChannelIdx={selectedChannelIdx}
              onSelectChannel={setSelectedChannelIdx}
            />

            {/* Loading / Inference Overlay */}
            {(!engineStatus?.ready || !result) && !errorMsg && (
              <div className="boot-overlay">
                <RefreshCw size={20} className="spin text-cyan" />
                <div className="mono">{bootMessage}</div>
              </div>
            )}

            {isInferring && result && (
              <div className="infer-badge mono">
                <RefreshCw size={12} className="spin" />
                <span>Running ONNX ({montageId})...</span>
              </div>
            )}

            {errorMsg && (
              <div className="error-banner mono">
                <strong>Runtime Error:</strong> {errorMsg}
              </div>
            )}
          </div>

          <WaveformTimeline
            sample={loadedSample}
            result={result}
            attentionMode={attentionMode}
            timePatch={timePatch}
            isPlaying={isPlaying}
            selectedChannelIdx={selectedChannelIdx}
            onSelectTimePatch={handleSelectTimePatch}
            onTogglePlay={() => setIsPlaying((p) => !p)}
            onSelectChannel={setSelectedChannelIdx}
          />
        </main>

        {/* Right Telemetry & Controls Sidebar */}
        <aside className="sidebar">
          {/* 1. Montage Dropout Simulator */}
          <section className="panel-section">
            <div className="section-header">
              <span className="section-kicker mono">MONTAGE DROPOUT SIMULATOR</span>
              <span className="section-sub mono">LIVE ONNX RE-INFERENCE</span>
            </div>
            <div className="montage-grid">
              {MONTAGE_PRESETS.map((preset) => {
                const active = preset.id === montageId;
                const refCos = loadedSample?.verifiedCosineVs64ch?.[preset.id];
                return (
                  <button
                    key={preset.id}
                    type="button"
                    disabled={!engineStatus?.ready || isInferring}
                    className={`montage-btn ${active ? 'active' : ''}`}
                    onClick={() => setMontageId(preset.id)}
                  >
                    <div className="montage-btn-top">
                      <span className="montage-name">{preset.shortLabel}</span>
                      <span className="montage-count mono">{preset.channelCount}ch</span>
                    </div>
                    <div className="montage-btn-sub mono">
                      {preset.id === 'cap64'
                        ? 'baseline 1.000'
                        : refCos !== undefined
                          ? `ref cos ${refCos.toFixed(3)}`
                          : 'subset'}
                    </div>
                  </button>
                );
              })}
            </div>
            <p className="panel-note">{activePreset.description}</p>

            <EmbeddingDriftCard
              baselineEmbedding={baselineEmb}
              currentEmbedding={result?.globalEmbedding ?? null}
              cosineSimilarity={result?.cosineVs64ch ?? 1}
              montageLabel={activePreset.label}
            />
          </section>

          {/* 2. Real Public EEG Recordings */}
          <section className="panel-section">
            <div className="section-header">
              <span className="section-kicker mono">REAL EEG RECORDINGS</span>
              <span className="section-sub mono">PHYSIONET EEGBCI</span>
            </div>
            <div className="sample-list">
              {manifest.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  disabled={!engineStatus?.ready || isInferring}
                  className={`sample-btn ${item.id === selectedSampleId ? 'active' : ''}`}
                  onClick={() => {
                    setTimePatch(null);
                    setIsPlaying(false);
                    setSelectedSampleId(item.id);
                  }}
                >
                  <div className="sample-btn-title">{item.title}</div>
                  <div className="sample-btn-meta mono">
                    {item.subject} {item.run} · {item.startSec.toFixed(1)}s-{(item.startSec + item.durationSec).toFixed(1)}s · 200Hz
                  </div>
                </button>
              ))}
            </div>
          </section>

          {/* 3. Attention Lens & Scene Controls */}
          <section className="panel-section">
            <div className="section-header">
              <span className="section-kicker mono">
                <Sliders size={11} /> ATTENTION LENS (LAYER 6)
              </span>
            </div>
            <div className="lens-tabs mono">
              {(
                [
                  ['patch', 'All-Patch'],
                  ['register', 'Registers'],
                  ['head0', 'Head 0'],
                  ['head1', 'Head 1'],
                ] as [AttentionMode, string][]
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  className={`lens-btn ${attentionMode === mode ? 'active' : ''}`}
                  onClick={() => setAttentionMode(mode)}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="slider-row">
              <label htmlFor="arcs-slider" className="mono">
                Top-K Attention Arcs
              </label>
              <span className="mono text-cyan">{topKArcs}</span>
            </div>
            <input
              id="arcs-slider"
              type="range"
              min={0}
              max={24}
              step={2}
              value={topKArcs}
              onChange={(e) => setTopKArcs(Number(e.target.value))}
              className="range-input"
            />

            <div className="toggle-grid">
              <label className="toggle-item">
                <input
                  type="checkbox"
                  checked={showHeatmap}
                  onChange={(e) => setShowHeatmap(e.target.checked)}
                />
                <span>Scalp Heatmap</span>
              </label>
              <label className="toggle-item">
                <input
                  type="checkbox"
                  checked={showLabels}
                  onChange={(e) => setShowLabels(e.target.checked)}
                />
                <span>Labels</span>
              </label>
              <label className="toggle-item">
                <input
                  type="checkbox"
                  checked={showDropped}
                  onChange={(e) => setShowDropped(e.target.checked)}
                />
                <span>Dropped Sites</span>
              </label>
              <label className="toggle-item">
                <input
                  type="checkbox"
                  checked={autoOrbit}
                  onChange={(e) => setAutoOrbit(e.target.checked)}
                />
                <span>Auto-Orbit</span>
              </label>
            </div>
          </section>

          {/* 4. Top Attended Electrodes & Time Windows */}
          <section className="panel-section">
            <div className="section-header">
              <span className="section-kicker mono">
                <Eye size={11} /> TOP ATTENDED SITES
              </span>
              {selectedChannelIdx !== null && (
                <button
                  type="button"
                  className="clear-link mono"
                  onClick={() => setSelectedChannelIdx(null)}
                >
                  clear filter
                </button>
              )}
            </div>
            <div className="rank-list">
              {topElectrodes.map((el) => {
                const isSelected = selectedChannelIdx === el.idx;
                return (
                  <button
                    key={el.name}
                    type="button"
                    className={`rank-row ${isSelected ? 'selected' : ''}`}
                    onClick={() => setSelectedChannelIdx(isSelected ? null : el.idx)}
                  >
                    <span className="rank-ch mono">{el.displayName}</span>
                    <span className="rank-lobe">{el.lobe}</span>
                    <div className="rank-bar-wrap">
                      <div
                        className="rank-bar"
                        style={{
                          width: `${Math.max(10, el.norm * 100)}%`,
                          backgroundColor: attentionToHex(0.35 + 0.65 * el.norm),
                        }}
                      />
                    </div>
                    <span className="rank-pct mono">{el.sharePct.toFixed(1)}%</span>
                  </button>
                );
              })}
            </div>

            {topTimeWindows.length > 0 && (
              <div className="peak-windows">
                <span className="peak-label mono">PEAK 0.5s PATCHES</span>
                <div className="peak-chips mono">
                  {topTimeWindows.map((w) => (
                    <button
                      key={w.idx}
                      type="button"
                      className={`peak-chip ${timePatch === w.idx ? 'active' : ''}`}
                      onClick={() => handleSelectTimePatch(w.idx)}
                    >
                      {(w.idx * 0.5).toFixed(1)}-{((w.idx + 1) * 0.5).toFixed(1)}s
                    </button>
                  ))}
                </div>
              </div>
            )}
          </section>

          {/* Honest Scientific Attribution Footer */}
          <footer className="sidebar-footer">
            <p>
              Real in-browser ONNX inference on Meta FAIR{' '}
              <code>facebook/universal-brain-xtiny</code> (weights CC-BY-NC-4.0, code MIT).
              Universal Brain is a self-supervised representation encoder, not a clinical or
              mind-reading decoder.
            </p>
            {modelMeta && (
              <p className="mono footer-parity">
                PyTorch parity max_abs_diff:{' '}
                {modelMeta.parity['64ch']?.max_abs_diff_embedding.toExponential(2)} (64ch) ·{' '}
                {engineStatus?.fallbackReason && engineStatus.backend === 'wasm'
                  ? 'WASM active'
                  : 'WebGPU ready'}
              </p>
            )}
          </footer>
        </aside>
      </div>
    </div>
  );
};

export default App;
