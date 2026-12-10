import React, { useEffect, useRef } from 'react';

interface EmbeddingDriftCardProps {
  baselineEmbedding: Float32Array | null;
  currentEmbedding: Float32Array | null;
  cosineSimilarity: number;
  montageLabel: string;
}

export const EmbeddingDriftCard: React.FC<EmbeddingDriftCardProps> = ({
  baselineEmbedding,
  currentEmbedding,
  cosineSimilarity,
  montageLabel,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !baselineEmbedding || !currentEmbedding) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w === 0 || h === 0) return;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.scale(dpr, dpr);

    ctx.clearRect(0, 0, w, h);

    // Compute common amplitude scale across the 128 dims
    let maxAbs = 0.01;
    for (let i = 0; i < baselineEmbedding.length; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(baselineEmbedding[i]), Math.abs(currentEmbedding[i]));
    }

    const midY = h * 0.5;
    // Zero baseline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    const n = baselineEmbedding.length;
    const stepX = w / (n - 1);

    // Draw 64ch baseline vector (muted slate)
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.5)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = i * stepX;
      const y = midY - (baselineEmbedding[i] / maxAbs) * (h * 0.42);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Draw active montage vector (cyan or amber if drifted)
    const drifted = cosineSimilarity < 0.85;
    ctx.strokeStyle = drifted ? '#f59e0b' : '#22d3ee';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = i * stepX;
      const y = midY - (currentEmbedding[i] / maxAbs) * (h * 0.42);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }, [baselineEmbedding, currentEmbedding, cosineSimilarity]);

  const driftPct = Math.max(0, (1 - cosineSimilarity) * 100);
  const barPct = Math.max(0, Math.min(100, cosineSimilarity * 100));
  const statusColor =
    cosineSimilarity >= 0.92
      ? 'text-cyan'
      : cosineSimilarity >= 0.8
        ? 'text-sky'
        : 'text-amber';

  return (
    <div className="drift-card">
      <div className="drift-header">
        <span className="drift-title">Cosine Similarity vs 64ch Baseline</span>
        <span className={`drift-value mono ${statusColor}`}>
          {cosineSimilarity.toFixed(4)}
        </span>
      </div>
      <div className="drift-bar-track">
        <div
          className="drift-bar-fill"
          style={{
            width: `${barPct}%`,
            background:
              cosineSimilarity >= 0.88
                ? 'linear-gradient(90deg, #0ea5e9, #22d3ee)'
                : 'linear-gradient(90deg, #d97706, #f59e0b)',
          }}
        />
      </div>
      <div className="drift-subrow mono">
        <span>{montageLabel}</span>
        <span>drift {driftPct.toFixed(1)}%</span>
      </div>
      <canvas ref={canvasRef} className="drift-sparkline" />
      <div className="drift-legend">
        <span><i className="dot dot-slate" /> 64ch ref (128d)</span>
        <span>
          <i className={`dot ${cosineSimilarity < 0.85 ? 'dot-amber' : 'dot-cyan'}`} /> active embedding
        </span>
      </div>
    </div>
  );
};
