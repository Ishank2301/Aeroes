import { useMemo, useState } from 'react';
import {
  BUSINESS_USE_CASES,
  DATASET_METADATA,
  DATASET_SPLITS,
} from '../data/benchmarks';
import { AERIAL_SAMPLES } from '../data/samples';
import type { AerialClass, AerialSample } from '../types/aerial';
import { computeClassWeights, formatYoloLine } from '../utils/metrics';

interface DatasetWorkspaceProps {
  onOpenSampleInInspector: (sample: AerialSample) => void;
}

type SplitFilter = 'all' | 'train' | 'valid' | 'test';
type ClassFilter = 'all' | AerialClass;

export function DatasetWorkspace({ onOpenSampleInInspector }: DatasetWorkspaceProps) {
  const [splitFilter, setSplitFilter] = useState<SplitFilter>('all');
  const [classFilter, setClassFilter] = useState<ClassFilter>('all');

  const activeCounts = useMemo(() => {
    if (splitFilter === 'all') {
      return {
        label: 'All Splits Combined',
        birdCount: DATASET_METADATA.totalBirds,
        droneCount: DATASET_METADATA.totalDrones,
        total: DATASET_METADATA.totalImages,
      };
    }
    const found = DATASET_SPLITS.find((s) => s.split === splitFilter) ?? DATASET_SPLITS[0];
    return {
      label: found.label,
      birdCount: found.birdCount,
      droneCount: found.droneCount,
      total: found.total,
    };
  }, [splitFilter]);

  const classWeights = useMemo(
    () => computeClassWeights(activeCounts.birdCount, activeCounts.droneCount),
    [activeCounts.birdCount, activeCounts.droneCount],
  );

  const filteredSamples = useMemo(
    () =>
      AERIAL_SAMPLES.filter((sample) => {
        if (classFilter !== 'all' && sample.groundTruth !== classFilter) return false;
        if (splitFilter !== 'all' && sample.split !== splitFilter) return false;
        return true;
      }),
    [classFilter, splitFilter],
  );

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-6 border-b border-slate-200">
        <div className="space-y-1.5 max-w-2xl">
          <p className="text-xs font-medium text-slate-500">
            classification_dataset · object_detection_Dataset
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Dataset Audit &amp; Class Distribution
          </h1>
          <p className="text-sm text-slate-600 leading-relaxed">
            Inspection of 3,319 RGB aerial images across binary classification splits and paired
            YOLOv8 bounding-box annotations, including balanced class weights for training.
          </p>
        </div>

        {/* Split Filter */}
        <div
          role="group"
          aria-label="Filter dataset split"
          className="inline-flex items-center p-1 bg-slate-100 border border-slate-200 rounded-lg self-start md:self-auto"
        >
          {(
            [
              { id: 'all', label: 'All (3,319)' },
              { id: 'train', label: 'Train (2,662)' },
              { id: 'valid', label: 'Valid (442)' },
              { id: 'test', label: 'Test (215)' },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setSplitFilter(item.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                splitFilter === item.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Key Metrics Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs text-slate-500">{activeCounts.label}</p>
          <p
            data-testid="dataset-total-count"
            className="text-3xl font-mono font-semibold tabular-nums text-slate-900 mt-1"
          >
            {activeCounts.total.toLocaleString()}
          </p>
          <p className="text-xs text-slate-500 mt-1">RGB .jpg · YOLOv8 .txt paired</p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs text-slate-500">Class 0 — Bird</p>
          <p
            data-testid="dataset-bird-count"
            className="text-3xl font-mono font-semibold tabular-nums text-teal-700 mt-1"
          >
            {activeCounts.birdCount.toLocaleString()}
          </p>
          <p className="text-xs font-mono tabular-nums text-slate-500 mt-1">
            {(classWeights.birdRatio * 100).toFixed(2)}% of split · weight{' '}
            {classWeights.birdWeight.toFixed(3)}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs text-slate-500">Class 1 — Drone</p>
          <p
            data-testid="dataset-drone-count"
            className="text-3xl font-mono font-semibold tabular-nums text-amber-700 mt-1"
          >
            {activeCounts.droneCount.toLocaleString()}
          </p>
          <p className="text-xs font-mono tabular-nums text-slate-500 mt-1">
            {(classWeights.droneRatio * 100).toFixed(2)}% of split · weight{' '}
            {classWeights.droneWeight.toFixed(3)}
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs text-slate-500">Class Balance Audit</p>
          <p className="text-3xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
            {classWeights.imbalanceRatio.toFixed(2)}
            <span className="text-sm font-normal text-slate-500 ml-1">: 1</span>
          </p>
          <p className="text-xs text-slate-600 mt-1">{classWeights.severity} (handled via class_weight)</p>
        </div>
      </div>

      {/* Split Breakdown Table & Visual Proportion Bars */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        <div className="lg:col-span-3 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200">
            <h2 className="text-sm font-semibold text-slate-900">
              Classification &amp; Object Detection Split Inventory
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                  <th className="py-3 px-5 font-medium">Split</th>
                  <th className="py-3 px-4 font-medium text-right">Bird (0)</th>
                  <th className="py-3 px-4 font-medium text-right">Drone (1)</th>
                  <th className="py-3 px-4 font-medium text-right">Total</th>
                  <th className="py-3 px-5 font-medium">Class Share</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {DATASET_SPLITS.map((row) => {
                  const birdPct = (row.birdCount / row.total) * 100;
                  const dronePct = (row.droneCount / row.total) * 100;
                  return (
                    <tr
                      key={row.split}
                      className={splitFilter === row.split ? 'bg-blue-50/50' : 'hover:bg-slate-50/70'}
                    >
                      <td className="py-3 px-5 font-medium text-slate-900">{row.label}</td>
                      <td className="py-3 px-4 font-mono tabular-nums text-right text-teal-800">
                        {row.birdCount.toLocaleString()}
                      </td>
                      <td className="py-3 px-4 font-mono tabular-nums text-right text-amber-800">
                        {row.droneCount.toLocaleString()}
                      </td>
                      <td className="py-3 px-4 font-mono tabular-nums text-right font-semibold text-slate-900">
                        {row.total.toLocaleString()}
                      </td>
                      <td className="py-3 px-5 w-44">
                        <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden flex">
                          <div
                            className="h-full bg-teal-600"
                            style={{ width: `${birdPct}%` }}
                            title={`Bird ${birdPct.toFixed(1)}%`}
                          />
                          <div
                            className="h-full bg-amber-500"
                            style={{ width: `${dronePct}%` }}
                            title={`Drone ${dronePct.toFixed(1)}%`}
                          />
                        </div>
                      </td>
                    </tr>
                  );
                })}
                <tr className="bg-slate-50 font-semibold text-slate-900">
                  <td className="py-3 px-5">Combined Dataset</td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right">1,752</td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right">1,567</td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right">3,319</td>
                  <td className="py-3 px-5 font-mono text-[11px] text-slate-500">
                    52.8% Bird / 47.2% Drone
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Directory & YOLOv8 Annotation Specification */}
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <h2 className="text-sm font-semibold text-slate-900">
            Folder Structure &amp; YOLOv8 Schema
          </h2>
          <pre className="p-3.5 bg-slate-50 border border-slate-200 rounded text-[11px] font-mono leading-relaxed text-slate-800 overflow-x-auto">
{`classification_dataset/
├── train/  (bird: 1414 | drone: 1248)
├── valid/  (bird:  217 | drone:  225)
└── test/   (bird:  121 | drone:   94)

object_detection_Dataset/  (3,319 frames)
├── train/images & labels  (2,662 pairs)
├── valid/images & labels  (  442 pairs)
└── test/images  & labels  (  215 pairs)`}
          </pre>
          <div className="text-xs text-slate-600 space-y-1.5">
            <p className="font-medium text-slate-900">YOLOv8 Annotation Line Format</p>
            <code className="block px-3 py-2 bg-slate-50 border border-slate-200 rounded font-mono text-[11px] text-slate-800">
              &lt;class_id&gt; &lt;x_center&gt; &lt;y_center&gt; &lt;width&gt; &lt;height&gt;
            </code>
            <p>
              Coordinates are normalized to <span className="font-mono">[0.0, 1.0]</span> relative to
              frame width and height (<span className="font-mono">0 = bird</span>,{' '}
              <span className="font-mono">1 = drone</span>).
            </p>
          </div>
        </div>
      </div>

      {/* Annotated Sample Gallery */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Sample Frame Gallery</h2>
            <p className="text-xs text-slate-500">
              Representative aerial samples with paired YOLO label coordinates. Click any frame to
              open in the Inspector.
            </p>
          </div>

          <div
            role="group"
            aria-label="Filter samples by class"
            className="inline-flex items-center p-1 bg-slate-100 border border-slate-200 rounded-lg"
          >
            {(
              [
                { id: 'all', label: 'All Classes' },
                { id: 'bird', label: 'Bird (0)' },
                { id: 'drone', label: 'Drone (1)' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setClassFilter(opt.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  classFilter === opt.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {filteredSamples.length === 0 ? (
          <div className="bg-white border border-slate-200 rounded-lg p-8 text-center space-y-2">
            <p className="text-sm font-medium text-slate-900">
              No preview frames match this split and class combination.
            </p>
            <button
              type="button"
              onClick={() => {
                setSplitFilter('all');
                setClassFilter('all');
              }}
              className="px-3.5 py-1.5 text-xs font-medium text-blue-700 bg-blue-50 rounded-md hover:bg-blue-100 cursor-pointer"
            >
              Reset Filters
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
            {filteredSamples.map((sample) => (
              <article
                key={sample.id}
                className="bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col"
              >
                <div className="aspect-[4/3] bg-slate-100 overflow-hidden">
                  <img
                    src={sample.imageUrl}
                    alt={sample.title}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover"
                  />
                </div>
                <div className="p-4 flex-1 flex flex-col justify-between gap-3">
                  <div className="space-y-1.5">
                    <p className="text-xs text-slate-500">
                      <span
                        className={
                          sample.groundTruth === 'drone'
                            ? 'font-medium text-amber-700'
                            : 'font-medium text-teal-700'
                        }
                      >
                        {sample.groundTruth === 'drone' ? 'Drone (1)' : 'Bird (0)'}
                      </span>
                      <span aria-hidden="true"> · </span>
                      <span className="capitalize">{sample.split} split</span>
                      <span aria-hidden="true"> · </span>
                      <span className="font-mono">{sample.resolution}</span>
                    </p>
                    <h3 className="text-sm font-semibold text-slate-900">{sample.title}</h3>
                    <p className="text-xs text-slate-600 leading-relaxed">{sample.description}</p>
                  </div>

                  <div className="space-y-2.5 pt-2 border-t border-slate-100">
                    <code className="block px-2.5 py-1.5 bg-slate-50 border border-slate-200 rounded text-[11px] font-mono tabular-nums text-slate-700 truncate">
                      {formatYoloLine(sample.baselineResult.detections[0])}
                    </code>
                    <button
                      type="button"
                      onClick={() => onOpenSampleInInspector(sample)}
                      className="w-full px-3 py-1.5 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer"
                    >
                      Open in Inspector
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </div>

      {/* Real-Time Business Use Cases */}
      <div className="space-y-4 pt-4 border-t border-slate-200">
        <h2 className="text-base font-semibold text-slate-900">Real-Time Operational Use Cases</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          {BUSINESS_USE_CASES.map((item) => (
            <div key={item.id} className="bg-white border border-slate-200 rounded-lg p-5 space-y-2">
              <p className="text-xs text-slate-500">{item.domain}</p>
              <h3 className="text-sm font-semibold text-slate-900">{item.title}</h3>
              <p className="text-xs text-slate-600 leading-relaxed">{item.objective}</p>
              <p className="text-xs text-slate-500 pt-2 border-t border-slate-100">{item.signal}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
