import React, { useEffect, useMemo, useRef } from 'react';
import { Pause, Play, Layers } from 'lucide-react';
import type { AttentionMode, InferenceResult, LoadedSample } from '../types';
import {
  attentionToHex,
  computeChannelSalience,
  getElectrodeDisplayName,
} from '../utils/montages';

interface WaveformTimelineProps {
  sample: LoadedSample | null;
  result: InferenceResult | null;
  attentionMode: AttentionMode;
  timePatch: number | null;
  isPlaying: boolean;
  selectedChannelIdx: number | null;
  onSelectTimePatch: (patch: number | null) => void;
  onTogglePlay: () => void;
  onSelectChannel: (idx: number | null) => void;
}

export const WaveformTimeline: React.FC<WaveformTimelineProps> = ({
  sample,
  result,
  attentionMode,
  timePatch,
  isPlaying,
  selectedChannelIdx,
  onSelectTimePatch,
  onTogglePlay,
  onSelectChannel,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  const salience = useMemo(() => {
    if (!result) return null;
    return computeChannelSalience(result, attentionMode, timePatch);
  }, [result, attentionMode, timePatch]);

  // Display top 6 most-attended active channels (always including selected channel if any)
  const displayedChannels = useMemo(() => {
    if (!result || !salience) return [];
    const c = result.activeChannels.length;
    const ranked = Array.from({ length: c }, (_, i) => i).sort(
      (a, b) => salience.rawValues[b] - salience.rawValues[a],
    );
    const picked = ranked.slice(0, Math.min(6, c));
    if (selectedChannelIdx !== null && selectedChannelIdx < c && !picked.includes(selectedChannelIdx)) {
      picked[picked.length - 1] = selectedChannelIdx;
    }
    return picked;
  }, [result, salience, selectedChannelIdx]);

  // Normalized 16-bin temporal attention profile
  const normTimeProfile = useMemo(() => {
    if (!salience) return new Float32Array(16);
    const tp = salience.timeProfile;
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < tp.length; i++) {
      if (tp[i] < min) min = tp[i];
      if (tp[i] > max) max = tp[i];
    }
    const span = max - min;
    const out = new Float32Array(tp.length);
    for (let i = 0; i < tp.length; i++) {
      out[i] = span > 1e-12 ? (tp[i] - min) / span : 0.5;
    }
    return out;
  }, [salience]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !sample || !result || !salience) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w === 0 || h === 0) return;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const leftPad = 62;
    const rightPad = 10;
    const plotW = Math.max(10, w - leftPad - rightPad);
    const patchStripH = 26;
    const traceAreaH = Math.max(40, h - patchStripH - 18);
    const nPatches = 16;
    const patchW = plotW / nPatches;

    // 1. Subtle 0.5s patch grid & active patch highlight column
    for (let t = 0; t < nPatches; t++) {
      const x = leftPad + t * patchW;
      const isSelected = timePatch === t;
      if (isSelected) {
        ctx.fillStyle = 'rgba(34, 211, 238, 0.12)';
        ctx.fillRect(x, 0, patchW, traceAreaH + patchStripH);
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.65)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, 0.5, patchW - 1, traceAreaH + patchStripH - 1);
      } else if (t > 0) {
        ctx.strokeStyle = t % 2 === 0 ? 'rgba(148, 163, 184, 0.11)' : 'rgba(148, 163, 184, 0.05)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, traceAreaH);
        ctx.stroke();
      }
    }

    // 2. Multi-channel preprocessed EEG traces
    const rows = displayedChannels.length;
    const rowH = traceAreaH / Math.max(1, rows);
    const nSamples = sample.nSamples;

    for (let r = 0; r < rows; r++) {
      const activeIdx = displayedChannels[r];
      const srcCh = result.activeIndices[activeIdx];
      const chName = getElectrodeDisplayName(result.activeChannels[activeIdx], result.montageId);
      const isFocus = activeIdx === selectedChannelIdx;
      const centerY = r * rowH + rowH * 0.5;

      // Label
      ctx.font = isFocus
        ? '700 10px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '500 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = isFocus ? '#fef08a' : '#94a3b8';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(chName, leftPad - 8, centerY);

      // Baseline
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(leftPad, centerY);
      ctx.lineTo(leftPad + plotW, centerY);
      ctx.stroke();

      // Trace (RobustScaler normalized units, clip +-20; typical range +-3.5)
      const offset = srcCh * nSamples;
      const traceColor = isFocus
        ? '#fde047'
        : attentionToHex(0.45 + 0.55 * salience.normalized[activeIdx]);
      ctx.strokeStyle = traceColor;
      ctx.lineWidth = isFocus ? 1.45 : 1.05;
      ctx.beginPath();
      const stride = Math.max(1, Math.floor(nSamples / plotW));
      const ampScale = (rowH * 0.42) / 3.8;
      for (let s = 0; s < nSamples; s += stride) {
        const x = leftPad + (s / (nSamples - 1)) * plotW;
        const val = Math.max(-4.2, Math.min(4.2, sample.signal[offset + s]));
        const y = centerY - val * ampScale;
        if (s === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // 3. Synchronized 16 x 0.5s patch attention bar strip
    const barTop = traceAreaH + 4;
    ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#64748b';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText('ATTN', leftPad - 8, barTop + patchStripH * 0.5);

    for (let t = 0; t < nPatches; t++) {
      const x = leftPad + t * patchW + 2;
      const bw = Math.max(2, patchW - 4);
      const norm = normTimeProfile[t];
      const bh = Math.max(3, norm * (patchStripH - 4));
      const by = barTop + (patchStripH - bh);
      ctx.fillStyle = attentionToHex(0.28 + 0.72 * norm);
      ctx.globalAlpha = timePatch === null || timePatch === t ? 0.92 : 0.35;
      ctx.fillRect(x, by, bw, bh);
    }
    ctx.globalAlpha = 1;

    // 4. Time axis labels (0s .. 8s)
    const axisY = barTop + patchStripH + 8;
    ctx.font = '500 9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#64748b';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let sec = 0; sec <= 8; sec++) {
      const x = leftPad + (sec / 8) * plotW;
      ctx.fillText(`${sec}s`, x, axisY);
    }
  }, [sample, result, salience, displayedChannels, normTimeProfile, timePatch, selectedChannelIdx]);

  const patchFromPointerEvent = (ev: React.PointerEvent<HTMLCanvasElement>): number | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const leftPad = 62;
    const rightPad = 10;
    const plotW = rect.width - leftPad - rightPad;
    if (x < leftPad || x > leftPad + plotW) return null;
    const idx = Math.floor(((x - leftPad) / plotW) * 16);
    return Math.max(0, Math.min(15, idx));
  };

  const handlePointerDown = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    const patch = patchFromPointerEvent(ev);
    if (patch !== null) {
      draggingRef.current = true;
      onSelectTimePatch(patch);
      ev.currentTarget.setPointerCapture(ev.pointerId);
    } else if (ev.clientX - ev.currentTarget.getBoundingClientRect().left < 62 && result) {
      // Clicking left channel label area toggles channel focus
      const rect = ev.currentTarget.getBoundingClientRect();
      const y = ev.clientY - rect.top;
      const traceAreaH = rect.height - 44;
      const row = Math.floor((y / traceAreaH) * displayedChannels.length);
      if (row >= 0 && row < displayedChannels.length) {
        const chIdx = displayedChannels[row];
        onSelectChannel(selectedChannelIdx === chIdx ? null : chIdx);
      }
    }
  };

  const handlePointerMove = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    if (!draggingRef.current) return;
    const patch = patchFromPointerEvent(ev);
    if (patch !== null) {
      onSelectTimePatch(patch);
    }
  };

  const handlePointerUp = () => {
    draggingRef.current = false;
  };

  return (
    <div className="timeline-dock">
      <div className="timeline-header">
        <div className="timeline-title-group">
          <span className="section-kicker mono">EEG TRACES + 16 x 0.5s PATCH ATTENTION</span>
          <span className="timeline-hint">
            Click or drag across the 8s strip to inspect any 0.5s transformer token window
          </span>
        </div>
        <div className="timeline-actions">
          <button
            type="button"
            className={`mini-btn ${timePatch === null ? 'active' : ''}`}
            onClick={() => onSelectTimePatch(null)}
          >
            <Layers size={13} />
            Full 8s Avg
          </button>
          <button
            type="button"
            className={`mini-btn ${isPlaying ? 'active' : ''}`}
            onClick={onTogglePlay}
          >
            {isPlaying ? <Pause size={13} /> : <Play size={13} />}
            {isPlaying ? 'Pause' : 'Sweep 0.5s'}
          </button>
        </div>
      </div>
      <canvas
        ref={canvasRef}
        className="waveform-canvas"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      />
    </div>
  );
};
