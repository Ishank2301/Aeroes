import { ArrowUpDown, Download } from 'lucide-react';
import { useMemo, useState } from 'react';
import { MODEL_BENCHMARKS } from '../data/benchmarks';
import type { EpochPoint, ModelArchitectureId, ModelBenchmark } from '../types/aerial';
import { computeBinaryMetrics } from '../utils/metrics';

type SortKey = 'accuracy' | 'macroF1' | 'trainingMinutes' | 'inferenceMsCpu' | 'parametersMillions';

function LearningCurveChart({
  title,
  history,
  metricKey,
  valKey,
  earlyStoppingEpoch,
  yMin,
  yMax,
  formatVal,
}: {
  title: string;
  history: EpochPoint[];
  metricKey: 'trainAcc' | 'trainLoss';
  valKey: 'valAcc' | 'valLoss';
  earlyStoppingEpoch: number;
  yMin: number;
  yMax: number;
  formatVal: (v: number) => string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 520;
  const height = 220;
  const pad = { top: 18, right: 20, bottom: 32, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxEpoch = Math.max(...history.map((h) => h.epoch), 1);
  const minEpoch = Math.min(...history.map((h) => h.epoch), 1);
  const xSpan = Math.max(1, maxEpoch - minEpoch);
  const ySpan = Math.max(0.001, yMax - yMin);

  const toX = (epoch: number) => pad.left + ((epoch - minEpoch) / xSpan) * plotW;
  const toY = (val: number) => pad.top + (1 - (val - yMin) / ySpan) * plotH;

  const trainPath = history
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(pt.epoch).toFixed(1)} ${toY(pt[metricKey]).toFixed(1)}`)
    .join(' ');
  const valPath = history
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(pt.epoch).toFixed(1)} ${toY(pt[valKey]).toFixed(1)}`)
    .join(' ');

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => yMin + t * ySpan);
  const activePoint = hoverIdx !== null ? history[hoverIdx] : history[history.length - 1];

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <div className="flex items-center gap-4 text-xs font-mono tabular-nums">
          <span className="inline-flex items-center gap-1.5 text-slate-700">
            <span className="w-3 h-0.5 bg-blue-700 inline-block" aria-hidden="true" />
            Train: {formatVal(activePoint[metricKey])}
          </span>
          <span className="inline-flex items-center gap-1.5 text-slate-700">
            <span
              className="w-3 h-0.5 border-t-2 border-dashed border-amber-600 inline-block"
              aria-hidden="true"
            />
            Val: {formatVal(activePoint[valKey])}
          </span>
          <span className="text-slate-500">Ep {activePoint.epoch}</span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={title}
        className="w-full h-auto overflow-visible"
      >
        {/* Horizontal grid lines */}
        {yTicks.map((tick, idx) => {
          const y = toY(tick);
          return (
            <g key={idx}>
              <line
                x1={pad.left}
                x2={width - pad.right}
                y1={y}
                y2={y}
                stroke="#E2E8F0"
                strokeWidth={1}
              />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono"
              >
                {formatVal(tick)}
              </text>
            </g>
          );
        })}

        {/* EarlyStopping marker */}
        <line
          x1={toX(earlyStoppingEpoch)}
          x2={toX(earlyStoppingEpoch)}
          y1={pad.top}
          y2={height - pad.bottom}
          stroke="#94A3B8"
          strokeDasharray="3 3"
          strokeWidth={1}
        />

        {/* Curves */}
        <path d={trainPath} fill="none" stroke="#1D4ED8" strokeWidth={2.25} />
        <path d={valPath} fill="none" stroke="#D97706" strokeWidth={2.25} strokeDasharray="5 4" />

        {/* Interactive data points */}
        {history.map((pt, idx) => {
          const cx = toX(pt.epoch);
          return (
            <g
              key={pt.epoch}
              onMouseEnter={() => setHoverIdx(idx)}
              onMouseLeave={() => setHoverIdx(null)}
              className="cursor-pointer"
            >
              <rect
                x={cx - 16}
                y={pad.top}
                width={32}
                height={plotH}
                fill="transparent"
              />
              <circle cx={cx} cy={toY(pt[metricKey])} r={hoverIdx === idx ? 4.5 : 3} fill="#1D4ED8" />
              <circle cx={cx} cy={toY(pt[valKey])} r={hoverIdx === idx ? 4.5 : 3} fill="#D97706" />
              <text
                x={cx}
                y={height - 10}
                textAnchor="middle"
                className="fill-slate-400 text-[10px] font-mono"
              >
                {pt.epoch}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function BenchmarksWorkspace() {
  const [selectedId, setSelectedId] = useState<ModelArchitectureId>('efficientnet_b0');
  const [sortKey, setSortKey] = useState<SortKey>('accuracy');
  const [sortDesc, setSortDesc] = useState(true);

  const enrichedModels = useMemo(
    () =>
      MODEL_BENCHMARKS.map((model) => ({
        model,
        metrics: computeBinaryMetrics(model.confusionMatrix),
      })),
    [],
  );

  const sortedModels = useMemo(() => {
    return [...enrichedModels].sort((a, b) => {
      const valA =
        sortKey === 'accuracy'
          ? a.metrics.accuracy
          : sortKey === 'macroF1'
            ? a.metrics.macroF1
            : a.model[sortKey];
      const valB =
        sortKey === 'accuracy'
          ? b.metrics.accuracy
          : sortKey === 'macroF1'
            ? b.metrics.macroF1
            : b.model[sortKey];
      return sortDesc ? valB - valA : valA - valB;
    });
  }, [enrichedModels, sortKey, sortDesc]);

  const activeEntry = useMemo(
    () => enrichedModels.find((e) => e.model.id === selectedId) ?? enrichedModels[0],
    [enrichedModels, selectedId],
  );

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDesc((d) => !d);
    } else {
      setSortKey(key);
      setSortDesc(key === 'accuracy' || key === 'macroF1');
    }
  };

  const handleDownloadCsv = () => {
    const header = [
      'Model',
      'Family',
      'Test Accuracy (%)',
      'Macro Precision (%)',
      'Macro Recall (%)',
      'Macro F1 (%)',
      'Training Time (min)',
      'CPU Latency (ms)',
      'Parameters (M)',
    ];
    const rows = sortedModels.map(({ model, metrics }) => [
      model.name,
      model.family,
      (metrics.accuracy * 100).toFixed(2),
      (metrics.macroPrecision * 100).toFixed(2),
      (metrics.macroRecall * 100).toFixed(2),
      (metrics.macroF1 * 100).toFixed(2),
      model.trainingMinutes.toFixed(1),
      model.inferenceMsCpu.toFixed(1),
      model.parametersMillions.toFixed(2),
    ]);
    const csv = [header.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'aerial_model_comparison_report.csv';
    link.click();
    URL.revokeObjectURL(url);
  };

  const activeModel: ModelBenchmark = activeEntry.model;
  const activeMetrics = activeEntry.metrics;
  const cm = activeModel.confusionMatrix;
  const maxLoss = Math.max(...activeModel.history.map((p) => Math.max(p.trainLoss, p.valLoss)), 0.7);

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-6 border-b border-slate-200">
        <div className="space-y-1.5 max-w-2xl">
          <p className="text-xs font-medium text-slate-500">
            Test Split Evaluation (n = 215 · 121 Bird / 94 Drone) · EarlyStopping &amp; ModelCheckpoint
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Model Evaluation &amp; Architecture Comparison
          </h1>
          <p className="text-sm text-slate-600 leading-relaxed">
            Compare the Custom CNN baseline, Transfer Learning backbones (EfficientNetB0, ResNet50,
            MobileNetV2), and YOLOv8n across accuracy, F1-score, training duration, and confusion
            matrices.
          </p>
        </div>

        <button
          type="button"
          onClick={handleDownloadCsv}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap self-start md:self-auto"
        >
          <Download className="w-4 h-4" aria-hidden="true" />
          <span>Download CSV Report</span>
        </button>
      </div>

      {/* Model Comparison Table */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">
            Architecture Benchmark Matrix (click a row to inspect curves &amp; confusion matrix)
          </h2>
          <span className="text-xs font-mono text-slate-500">5 architectures evaluated</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-3 px-5 font-medium">Architecture</th>
                <th className="py-3 px-4 font-medium">Family</th>
                <th className="py-3 px-4 font-medium text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('accuracy')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>Test Acc</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
                <th className="py-3 px-4 font-medium text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('macroF1')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>Macro F1</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
                <th className="py-3 px-4 font-medium text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('trainingMinutes')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>Train Time</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
                <th className="py-3 px-4 font-medium text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('inferenceMsCpu')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>CPU Latency</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
                <th className="py-3 px-5 font-medium text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('parametersMillions')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>Params</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sortedModels.map(({ model, metrics }) => {
                const isSelected = model.id === activeModel.id;
                return (
                  <tr
                    key={model.id}
                    onClick={() => setSelectedId(model.id)}
                    className={`cursor-pointer ${
                      isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50/80 transition-colors'
                    }`}
                  >
                    <td className="py-3 px-5">
                      <button
                        type="button"
                        onClick={() => setSelectedId(model.id)}
                        className="text-left font-semibold text-slate-900 hover:text-blue-700 cursor-pointer"
                      >
                        {model.name}
                      </button>
                      {model.recommendedForDeployment && (
                        <span className="ml-2 text-[11px] font-medium text-blue-700">
                          · Selected for deployment
                        </span>
                      )}
                    </td>
                    <td className="py-3 px-4 text-slate-600 whitespace-nowrap">{model.family}</td>
                    <td className="py-3 px-4 font-mono tabular-nums text-right font-semibold text-slate-900">
                      {(metrics.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-800">
                      {(metrics.macroF1 * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-700">
                      {model.trainingMinutes.toFixed(1)} min
                    </td>
                    <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-700">
                      {model.inferenceMsCpu.toFixed(1)} ms
                    </td>
                    <td className="py-3 px-5 font-mono tabular-nums text-right text-slate-700">
                      {model.parametersMillions.toFixed(2)} M
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Selected Model Deep-Dive Header */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="space-y-1">
          <p className="text-xs text-slate-500">
            {activeModel.framework} · Input {activeModel.inputSize} · EarlyStopping at epoch{' '}
            {activeModel.earlyStoppingEpoch}/{activeModel.totalEpochsConfigured}
          </p>
          <h2
            data-testid="selected-benchmark-title"
            className="text-lg font-bold text-slate-900"
          >
            {activeModel.name} — Detailed Test Evaluation
          </h2>
          <p className="text-xs text-slate-600 max-w-3xl">{activeModel.summary}</p>
        </div>

        {activeModel.detectionMetrics && (
          <div className="flex items-center gap-6 shrink-0 border-t lg:border-t-0 lg:border-l border-slate-200 pt-3 lg:pt-0 lg:pl-6">
            <div>
              <p className="text-xs text-slate-500">mAP@0.5</p>
              <p className="text-xl font-mono font-semibold tabular-nums text-blue-700">
                {(activeModel.detectionMetrics.map50 * 100).toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-xs text-slate-500">mAP@0.5:0.95</p>
              <p className="text-xl font-mono font-semibold tabular-nums text-slate-900">
                {(activeModel.detectionMetrics.map5095 * 100).toFixed(1)}%
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Learning Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <LearningCurveChart
          title={`${activeModel.name} — Training vs. Validation Accuracy`}
          history={activeModel.history}
          metricKey="trainAcc"
          valKey="valAcc"
          earlyStoppingEpoch={activeModel.earlyStoppingEpoch}
          yMin={0.6}
          yMax={1.0}
          formatVal={(v) => `${(v * 100).toFixed(0)}%`}
        />
        <LearningCurveChart
          title={`${activeModel.name} — Training vs. Validation Loss`}
          history={activeModel.history}
          metricKey="trainLoss"
          valKey="valLoss"
          earlyStoppingEpoch={activeModel.earlyStoppingEpoch}
          yMin={0}
          yMax={Number((maxLoss * 1.08).toFixed(2))}
          formatVal={(v) => v.toFixed(3)}
        />
      </div>

      {/* Confusion Matrix + Classification Report */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        {/* 2x2 Confusion Matrix Heatmap */}
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Test Confusion Matrix</h3>
            <span className="text-xs font-mono tabular-nums text-slate-500">
              n = {activeMetrics.totalSamples}
            </span>
          </div>

          <div className="grid grid-cols-[88px_1fr_1fr] gap-1.5 text-center text-xs">
            <div />
            <div className="py-1.5 font-medium text-slate-600">Pred Bird</div>
            <div className="py-1.5 font-medium text-slate-600">Pred Drone</div>

            <div className="flex items-center justify-end pr-2 font-medium text-slate-600">
              Actual Bird
            </div>
            <div
              data-testid="cm-bb"
              className="p-4 rounded bg-blue-700 text-white flex flex-col items-center justify-center"
            >
              <span className="text-2xl font-mono font-bold tabular-nums">
                {cm.trueBirdPredBird}
              </span>
              <span className="text-[11px] text-blue-100 mt-0.5">True Bird</span>
            </div>
            <div
              data-testid="cm-bd"
              className="p-4 rounded bg-rose-50 border border-rose-200 text-rose-900 flex flex-col items-center justify-center"
            >
              <span className="text-2xl font-mono font-bold tabular-nums">
                {cm.trueBirdPredDrone}
              </span>
              <span className="text-[11px] text-rose-700 mt-0.5">False Drone</span>
            </div>

            <div className="flex items-center justify-end pr-2 font-medium text-slate-600">
              Actual Drone
            </div>
            <div
              data-testid="cm-db"
              className="p-4 rounded bg-rose-50 border border-rose-200 text-rose-900 flex flex-col items-center justify-center"
            >
              <span className="text-2xl font-mono font-bold tabular-nums">
                {cm.trueDronePredBird}
              </span>
              <span className="text-[11px] text-rose-700 mt-0.5">Missed Drone</span>
            </div>
            <div
              data-testid="cm-dd"
              className="p-4 rounded bg-blue-700 text-white flex flex-col items-center justify-center"
            >
              <span className="text-2xl font-mono font-bold tabular-nums">
                {cm.trueDronePredDrone}
              </span>
              <span className="text-[11px] text-blue-100 mt-0.5">True Drone</span>
            </div>
          </div>
        </div>

        {/* Classification Report */}
        <div className="lg:col-span-3 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Classification Report</h3>
            <span className="text-xs font-mono tabular-nums text-slate-500">
              Accuracy {(activeMetrics.accuracy * 100).toFixed(2)}%
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="py-3 px-5 font-medium">Class / Average</th>
                  <th className="py-3 px-4 font-medium text-right">Precision</th>
                  <th className="py-3 px-4 font-medium text-right">Recall</th>
                  <th className="py-3 px-4 font-medium text-right">F1-Score</th>
                  <th className="py-3 px-5 font-medium text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                <tr>
                  <td className="py-3 px-5 font-sans font-medium text-teal-800">Bird (Class 0)</td>
                  <td className="py-3 px-4 text-right">{activeMetrics.birdPrecision.toFixed(4)}</td>
                  <td className="py-3 px-4 text-right">{activeMetrics.birdRecall.toFixed(4)}</td>
                  <td className="py-3 px-4 text-right font-semibold text-slate-900">
                    {activeMetrics.birdF1.toFixed(4)}
                  </td>
                  <td className="py-3 px-5 text-right text-slate-600">{activeMetrics.birdSupport}</td>
                </tr>
                <tr>
                  <td className="py-3 px-5 font-sans font-medium text-amber-800">Drone (Class 1)</td>
                  <td className="py-3 px-4 text-right">{activeMetrics.dronePrecision.toFixed(4)}</td>
                  <td className="py-3 px-4 text-right">{activeMetrics.droneRecall.toFixed(4)}</td>
                  <td className="py-3 px-4 text-right font-semibold text-slate-900">
                    {activeMetrics.droneF1.toFixed(4)}
                  </td>
                  <td className="py-3 px-5 text-right text-slate-600">{activeMetrics.droneSupport}</td>
                </tr>
                <tr className="bg-slate-50/70">
                  <td className="py-3 px-5 font-sans font-medium text-slate-800">Macro Average</td>
                  <td className="py-3 px-4 text-right">{activeMetrics.macroPrecision.toFixed(4)}</td>
                  <td className="py-3 px-4 text-right">{activeMetrics.macroRecall.toFixed(4)}</td>
                  <td className="py-3 px-4 text-right font-semibold text-slate-900">
                    {activeMetrics.macroF1.toFixed(4)}
                  </td>
                  <td className="py-3 px-5 text-right text-slate-600">
                    {activeMetrics.totalSamples}
                  </td>
                </tr>
                <tr className="bg-slate-50/70">
                  <td className="py-3 px-5 font-sans font-medium text-slate-800">Weighted Average</td>
                  <td className="py-3 px-4 text-right text-slate-500">—</td>
                  <td className="py-3 px-4 text-right">{activeMetrics.accuracy.toFixed(4)}</td>
                  <td className="py-3 px-4 text-right font-semibold text-slate-900">
                    {activeMetrics.weightedF1.toFixed(4)}
                  </td>
                  <td className="py-3 px-5 text-right text-slate-600">
                    {activeMetrics.totalSamples}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
