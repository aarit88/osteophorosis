import React, { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Columns2,
  Eye,
  ShieldAlert,
  Sliders,
} from 'lucide-react';
import type { AnalyzeResponse } from '../api/types';
import { resolveApiAssetUrl } from '../api/client';
import {
  buildHealthyComparisonInsights,
  getModalitySpec,
  getPathologyProfile,
  type HealthyDeltaSeverity,
} from '../utils/pathologyCatalog';

interface HealthyReferenceCompareProps {
  result: AnalyzeResponse;
}

const SEVERITY_BADGE: Record<HealthyDeltaSeverity, string> = {
  major: 'border-rose-600/70 bg-rose-950/60 text-rose-200',
  minor: 'border-amber-600/70 bg-amber-950/60 text-amber-200',
  aligned: 'border-emerald-600/70 bg-emerald-950/60 text-emerald-200',
};

const SEVERITY_ICON: Record<HealthyDeltaSeverity, React.ComponentType<{ className?: string }>> = {
  major: ShieldAlert,
  minor: AlertTriangle,
  aligned: CheckCircle2,
};

export const HealthyReferenceCompare: React.FC<HealthyReferenceCompareProps> = ({ result }) => {
  const [compareMode, setCompareMode] = useState<'parallel' | 'split'>('parallel');
  const [showHeatmapOverlay, setShowHeatmapOverlay] = useState<boolean>(false);
  const [splitPercent, setSplitPercent] = useState<number>(50);

  const insights = buildHealthyComparisonInsights(result);
  const modalitySpec = getModalitySpec(result.modality);
  const predictedProfile = getPathologyProfile(result.prediction.topClass);

  const uploadedScanUrl = resolveApiAssetUrl(result.imageUrl);
  const gradcamUrl = resolveApiAssetUrl(result.gradcamUrl);
  const healthyRefUrl = insights.referenceAsset.imagePath;

  const OverallIcon = SEVERITY_ICON[insights.overallDeltaSeverity];
  const confidencePct = Number.isFinite(result.prediction.confidence)
    ? (result.prediction.confidence * 100).toFixed(1)
    : '0.0';

  return (
    <section
      className="rounded-3xl border border-emerald-900/60 bg-slate-900/85 p-5 shadow-xl sm:p-6 space-y-5"
      aria-labelledby="healthy-compare-title"
    >
      {/* Header & Controls */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Columns2 className="h-5 w-5 text-emerald-400" aria-hidden="true" />
            <h2 id="healthy-compare-title" className="text-lg font-bold text-white sm:text-xl">
              Parallel Healthy Bone Reference Comparison
            </h2>
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase ${SEVERITY_BADGE[insights.overallDeltaSeverity]}`}
            >
              <OverallIcon className="h-3 w-3" />
              {insights.overallDeltaLabel}
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Side-by-side visual &amp; theoretical comparison showing your uploaded {modalitySpec.shortLabel} scan alongside a normal healthy bone exemplar to highlight minor and major structural changes.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {result.gradcamUrl && (
            <button
              type="button"
              onClick={() => setShowHeatmapOverlay((prev) => !prev)}
              aria-pressed={showHeatmapOverlay}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
                showHeatmapOverlay
                  ? 'border-rose-500/50 bg-rose-950/60 text-rose-200'
                  : 'border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-600 hover:text-white'
              }`}
            >
              <Eye className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{showHeatmapOverlay ? 'Hide Lesion Heatmap' : 'Overlay Lesion Heatmap'}</span>
            </button>
          )}

          <div className="flex items-center rounded-xl border border-slate-800 bg-slate-950 p-1 text-xs">
            <button
              type="button"
              onClick={() => setCompareMode('parallel')}
              className={`rounded-lg px-2.5 py-1 font-semibold transition cursor-pointer ${
                compareMode === 'parallel'
                  ? 'border border-emerald-500/40 bg-emerald-500/20 text-emerald-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Side-by-Side
            </button>
            <button
              type="button"
              onClick={() => setCompareMode('split')}
              className={`rounded-lg px-2.5 py-1 font-semibold transition cursor-pointer ${
                compareMode === 'split'
                  ? 'border border-emerald-500/40 bg-emerald-500/20 text-emerald-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Split Overlay
            </button>
          </div>
        </div>
      </div>

      {/* Side-by-Side Visual Comparison Stage */}
      {compareMode === 'parallel' ? (
        <div className="grid gap-4 md:grid-cols-2">
          {/* Left: Uploaded Scan */}
          <article className="flex flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-950">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2.5">
              <div>
                <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-cyan-300">
                  Uploaded Patient Scan ({modalitySpec.shortLabel})
                </span>
                <p className="text-xs font-bold text-white">
                  {predictedProfile.shortTitle} · {confidencePct}%
                </p>
              </div>
              <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[10px] font-semibold text-slate-200">
                Fracture Index: {result.fractureRisk.percent}%
              </span>
            </div>

            <div className="relative flex h-[300px] items-center justify-center bg-black/90 p-2 sm:h-[340px]">
              {uploadedScanUrl ? (
                <>
                  <img
                    src={uploadedScanUrl}
                    alt={`Uploaded ${modalitySpec.shortLabel} scan classified as ${predictedProfile.title}`}
                    className="h-full w-full object-contain"
                  />
                  {showHeatmapOverlay && gradcamUrl && (
                    <img
                      src={gradcamUrl}
                      alt="Grad-CAM lesion attention overlay on uploaded scan"
                      className="pointer-events-none absolute inset-0 h-full w-full object-contain p-2 opacity-75 mix-blend-screen"
                    />
                  )}
                </>
              ) : (
                <p className="text-xs text-slate-500">Uploaded scan preview unavailable.</p>
              )}
            </div>

            <div className="border-t border-slate-800 bg-slate-900/60 px-4 py-2.5 text-[11px] leading-5 text-slate-300">
              <strong className="text-white">Observed Profile:</strong> {predictedProfile.subtitle}
            </div>
          </article>

          {/* Right: Healthy Bone Reference */}
          <article className="flex flex-col overflow-hidden rounded-2xl border border-emerald-800/60 bg-slate-950">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-emerald-900/50 bg-emerald-950/20 px-4 py-2.5">
              <div>
                <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-emerald-300">
                  Healthy Bone Baseline ({modalitySpec.shortLabel})
                </span>
                <p className="text-xs font-bold text-white">{insights.referenceAsset.title}</p>
              </div>
              <span className="rounded-md border border-emerald-700/70 bg-emerald-950/70 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-200">
                Baseline Risk: {insights.referenceAsset.baselineFractureRange}
              </span>
            </div>

            <div className="relative flex h-[300px] items-center justify-center bg-black/90 p-2 sm:h-[340px]">
              <img
                src={healthyRefUrl}
                alt={insights.referenceAsset.title}
                className="h-full w-full object-contain"
              />
              <span className="absolute bottom-2.5 left-2.5 rounded-md border border-emerald-700/60 bg-slate-950/85 px-2 py-0.5 font-mono text-[10px] text-emerald-200">
                {insights.referenceAsset.anatomy}
              </span>
            </div>

            <div className="border-t border-slate-800 bg-emerald-950/15 px-4 py-2.5 text-[11px] leading-5 text-slate-300">
              <strong className="text-emerald-200">If Healthy:</strong> {insights.referenceAsset.baselineNote}
            </div>
          </article>
        </div>
      ) : (
        /* Split-Swipe Overlay View */
        <div className="space-y-2">
          <div className="relative h-[340px] w-full select-none overflow-hidden rounded-2xl border border-slate-800 bg-black">
            {/* Base (Right side): Healthy Reference */}
            <img
              src={healthyRefUrl}
              alt={insights.referenceAsset.title}
              className="absolute inset-0 h-full w-full object-contain p-2"
            />

            {/* Clipped (Left side): Uploaded Scan */}
            <div
              className="absolute inset-0 overflow-hidden"
              style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
            >
              {uploadedScanUrl && (
                <img
                  src={uploadedScanUrl}
                  alt="Uploaded scan split view"
                  className="absolute inset-0 h-full w-full object-contain p-2"
                />
              )}
              {showHeatmapOverlay && gradcamUrl && (
                <img
                  src={gradcamUrl}
                  alt="Grad-CAM split overlay"
                  className="pointer-events-none absolute inset-0 h-full w-full object-contain p-2 opacity-75 mix-blend-screen"
                />
              )}
            </div>

            {/* Divider line */}
            <div
              className="absolute bottom-0 top-0 flex w-1 cursor-ew-resize items-center justify-center bg-emerald-400 shadow-lg"
              style={{ left: `${splitPercent}%` }}
            >
              <div className="flex h-7 w-7 items-center justify-center rounded-full border-2 border-emerald-400 bg-slate-950 text-emerald-300 shadow">
                <Sliders className="h-3.5 w-3.5 rotate-90" />
              </div>
            </div>

            <span className="absolute left-3 top-3 rounded-md bg-black/80 px-2 py-0.5 font-mono text-[10px] font-bold text-cyan-300">
              Uploaded: {predictedProfile.shortTitle}
            </span>
            <span className="absolute right-3 top-3 rounded-md bg-black/80 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
              Healthy Control Reference
            </span>

            <input
              type="range"
              min="0"
              max="100"
              value={splitPercent}
              onChange={(e) => setSplitPercent(Number(e.target.value))}
              className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
              aria-label="Uploaded scan versus healthy bone reference split slider"
            />
          </div>
          <p className="text-center font-mono text-[11px] text-slate-400">
            Drag the vertical divider left or right to visually compare uploaded bone anatomy against the healthy baseline.
          </p>
        </div>
      )}

      {/* Theoretical Explanation Banner */}
      <div className="rounded-2xl border border-cyan-900/60 bg-slate-950/85 p-4 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-300">
            <BookOpen className="h-4 w-4" aria-hidden="true" />
            <span>Theoretical Explanation — Minor &amp; Major Structural Changes vs. Healthy Bone</span>
          </div>
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
            <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-slate-200">
              Healthy Score: <strong className="text-emerald-300">{insights.healthyProbabilityPercent}%</strong>
            </span>
            <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-slate-200">
              Fracture Δ vs. Healthy:{' '}
              <strong className={insights.fractureBaselineDeltaPercent > 15 ? 'text-rose-300' : 'text-emerald-300'}>
                {insights.fractureBaselineDeltaPercent >= 0
                  ? `+${insights.fractureBaselineDeltaPercent}%`
                  : `${insights.fractureBaselineDeltaPercent}%`}
              </strong>
            </span>
          </div>
        </div>
        <p className="text-xs leading-6 text-slate-300 sm:text-sm">{insights.theoreticalOverview}</p>
      </div>

      {/* Structural & Radiomic Delta Breakdown Grid */}
      <div className="grid gap-3 md:grid-cols-2">
        {insights.structuralChanges.map((item) => {
          const ItemIcon = SEVERITY_ICON[item.severity];
          return (
            <article
              key={item.dimension}
              className="rounded-2xl border border-slate-800 bg-slate-950/75 p-4 space-y-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <h3 className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-white sm:text-sm">
                  <Activity className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                  {item.dimension}
                </h3>
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${SEVERITY_BADGE[item.severity]}`}
                >
                  <ItemIcon className="h-3 w-3" />
                  {item.severityLabel}
                </span>
              </div>

              <div className="grid gap-2 text-xs sm:grid-cols-2">
                <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 p-2.5">
                  <span className="block font-mono text-[10px] font-bold uppercase text-cyan-300">
                    Uploaded Scan
                  </span>
                  <p className="mt-1 leading-5 text-slate-200">{item.uploadedFinding}</p>
                </div>
                <div className="rounded-xl border border-emerald-900/40 bg-emerald-950/15 p-2.5">
                  <span className="block font-mono text-[10px] font-bold uppercase text-emerald-300">
                    If Healthy Bone
                  </span>
                  <p className="mt-1 leading-5 text-slate-300">{item.healthyExpectation}</p>
                </div>
              </div>

              <p className="border-t border-slate-800/80 pt-2 text-[11px] leading-5 text-slate-400">
                <strong className="text-slate-300">Pathophysiological Mechanism:</strong> {item.theoreticalMechanism}
              </p>
            </article>
          );
        })}
      </div>

      <p className="text-[11px] leading-4 text-slate-400">
        Reference exemplar notice: The healthy bone image is a modality-matched skeletal control exemplar for visual and theoretical structural comparison (not a synthetic patient-specific reconstruction); Track D clinical deployment gates remain separate.
      </p>
    </section>
  );
};
