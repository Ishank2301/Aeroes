import {
  AlertTriangle,
  Check,
  Copy,
  Crosshair,
  Eye,
  Grid3x3,
  Loader2,
  Scan,
  ShieldAlert,
  Upload,
} from 'lucide-react';
import {
  type ChangeEvent,
  type DragEvent,
  type MouseEvent,
  type RefObject,
  useMemo,
  useEffect,
  useState,
} from 'react';
import { AERIAL_SAMPLES } from '../data/samples';
import { MODEL_BENCHMARKS } from '../data/benchmarks';
import type {
  AerialSample,
  ClassificationResult,
  InferenceMode,
  InspectionLogEntry,
  ModelArchitectureId,
  UseCasePolicy,
} from '../types/aerial';
import {
  evaluateAirspaceAdvisory,
  filterDetectionsByConfidence,
  formatYoloLine,
  validateImageFile,
  yoloToBoxCorners,
} from '../utils/metrics';

interface InspectorWorkspaceProps {
  fileInputRef: RefObject<HTMLInputElement | null>;
  activeSampleId: string | null;
  activeImageUrl: string;
  activeFilename: string;
  activeResult: ClassificationResult;
  inspectionLog: InspectionLogEntry[];
  onSelectSample: (sample: AerialSample) => void;
  onImageAnalyzed: (entry: InspectionLogEntry) => void;
  onReopenLogEntry: (entry: InspectionLogEntry) => void;
}

const POLICY_OPTIONS: Array<{ id: UseCasePolicy; label: string }> = [
  { id: 'security', label: 'Security & Defense' },
  { id: 'airport', label: 'Airport Runway' },
  { id: 'windfarm', label: 'Wind Farm Wildlife' },
  { id: 'environmental', label: 'Environmental Survey' },
];

const MODE_OPTIONS: Array<{ id: InferenceMode; label: string }> = [
  { id: 'dual', label: 'Dual Pipeline' },
  { id: 'classification', label: 'Classification' },
  { id: 'detection', label: 'YOLOv8 Boxes' },
];

async function imageUrlToBase64(imageUrl: string): Promise<{ base64: string; mimeType: string }> {
  const response = await fetch(imageUrl);
  if (!response.ok) {
    throw new Error('Could not load selected image for live vision analysis.');
  }
  const blob = await response.blob();
  const mimeType = blob.type || 'image/jpeg';
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== 'string') {
        reject(new Error('Failed to encode image payload.'));
        return;
      }
      resolve({ base64: reader.result, mimeType });
    };
    reader.onerror = () => reject(new Error('File reader error while encoding image.'));
    reader.readAsDataURL(blob);
  });
}

export function InspectorWorkspace({
  fileInputRef,
  activeSampleId,
  activeImageUrl,
  activeFilename,
  activeResult,
  inspectionLog,
  onSelectSample,
  onImageAnalyzed,
  onReopenLogEntry,
}: InspectorWorkspaceProps) {
  const demo = import.meta.env.MODE === 'demo';
  const [owner, setOwner] = useState('');
  const [availability, setAvailability] = useState<'checking' | 'offline' | 'measure' | 'vision'>('checking');
  const [classify, setClassify] = useState(false);
  const [measurement, setMeasurement] = useState<{
    preview: string; width: number; height: number; rgb: number[]; entropy: number; measurements: number;
  } | null>(null);

  useEffect(() => {
    if (demo) return;
    const controller = new AbortController();
    fetch('/api/health', { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error();
        const health = await response.json();
        setAvailability(health.visionConfigured ? 'vision' : 'measure');
      })
      .catch(() => { if (!controller.signal.aborted) setAvailability('offline'); });
    return () => controller.abort();
  }, [demo]);

  const [mode, setMode] = useState<InferenceMode>('dual');
  const [selectedModel, setSelectedModel] = useState<ModelArchitectureId>('efficientnet_b0');
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.45);
  const [policy, setPolicy] = useState<UseCasePolicy>('security');
  const [showBoxes, setShowBoxes] = useState(true);
  const [showGrid, setShowGrid] = useState(false);
  const [showCropGuide, setShowCropGuide] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [imageLoadError, setImageLoadError] = useState(false);
  const [copiedYolo, setCopiedYolo] = useState(false);
  const [cursorCoords, setCursorCoords] = useState<{ x: number; y: number } | null>(null);

  const selectedModelMeta = useMemo(
    () => MODEL_BENCHMARKS.find((m) => m.id === selectedModel) ?? MODEL_BENCHMARKS[0],
    [selectedModel],
  );

  const filteredDetections = useMemo(
    () => filterDetectionsByConfidence(activeResult.detections, confidenceThreshold),
    [activeResult.detections, confidenceThreshold],
  );

  const advisory = useMemo(
    () =>
      evaluateAirspaceAdvisory(
        policy,
        filteredDetections,
        activeResult.predictedClass,
        activeResult.confidence,
      ),
    [policy, filteredDetections, activeResult.predictedClass, activeResult.confidence],
  );

  const yoloExportText = useMemo(() => {
    if (filteredDetections.length === 0) {
      return '# No detections above active confidence threshold';
    }
    return filteredDetections.map(formatYoloLine).join('\n');
  }, [filteredDetections]);

  const runLiveVisionInference = async (
    base64DataUrl: string,
    mimeType: string,
    filename: string,
    previewUrl: string,
  ) => {
    if (isAnalyzing) return;
    if (!owner.trim()) {
      setErrorMessage('Enter your owner key before uploading an image.');
      return;
    }
    setMeasurement(null);
    setIsAnalyzing(true);
    setErrorMessage(null);
    setImageLoadError(false);

    try {
      const options = {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + owner.trim() },
        body: JSON.stringify({ imageBase64: base64DataUrl, mimeType }),
      };
      const stats = await fetch('/api/measure', options);
      const reading = await stats.json();
      if (!stats.ok) throw new Error(reading.error || 'Image analysis failed.');
      setMeasurement({ ...reading, preview: previewUrl });
      if (availability !== 'vision' || !classify) return;
      const response = await fetch('/api/analyze', options);

      const payload = (await response.json()) as ClassificationResult & { error?: string; retryAt?: string };
      if (!response.ok) {
        if (payload.retryAt) {
          throw new Error('Daily classification limit reached. Retry at ' + new Date(payload.retryAt).toLocaleString() + '.');
        }
        throw new Error(payload.error || `Server returned status ${response.status}.`);
      }

      const logEntry: InspectionLogEntry = {
        id: `log-${Date.now()}`,
        timestamp: new Date().toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        }),
        filename,
        predictedClass: payload.predictedClass,
        confidence: payload.confidence,
        detectionCount: payload.detections.length,
        source: payload.source,
        imageUrl: previewUrl,
        result: payload,
      };
      onImageAnalyzed(logEntry);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : 'Unable to complete live vision analysis.',
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleFileSelected = async (file: File) => {
    setErrorMessage(null);
    const validation = validateImageFile({
      name: file.name,
      type: file.type,
      size: file.size,
    });
    if (!validation.valid) {
      setErrorMessage(validation.error ?? 'Invalid image file.');
      return;
    }

    const reader = new FileReader();
    reader.onload = async () => {
      if (typeof reader.result !== 'string') {
        setErrorMessage('Failed to read uploaded image.');
        return;
      }
      await runLiveVisionInference(reader.result, file.type, file.name, reader.result);
    };
    reader.onerror = () => setErrorMessage('Unable to read the selected file.');
    reader.readAsDataURL(file);
  };

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      void handleFileSelected(file);
    }
    event.target.value = '';
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void handleFileSelected(file);
    }
  };

  const handleAnalyzeActiveFrame = async () => {
    setErrorMessage(null);
    try {
      const { base64, mimeType } = await imageUrlToBase64(activeImageUrl);
      await runLiveVisionInference(base64, mimeType, activeFilename, activeImageUrl);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to prepare active image.');
    }
  };

  const handleCopyYolo = async () => {
    try {
      await navigator.clipboard.writeText(yoloExportText);
      setCopiedYolo(true);
      setTimeout(() => setCopiedYolo(false), 1800);
    } catch {
      setErrorMessage('Clipboard access was denied by the browser.');
    }
  };

  const handleStageMouseMove = (event: MouseEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
    setCursorCoords({ x, y });
  };

  const birdPct = (activeResult.probabilities.bird * 100).toFixed(1);
  const dronePct = (activeResult.probabilities.drone * 100).toFixed(1);
  const showBoundingBoxes = showBoxes && mode !== 'classification';

  return (
    <div className="space-y-8">
      {/* Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-6 border-b border-slate-200">
        <div className="space-y-1.5 max-w-2xl">
          <p className="text-xs font-medium text-slate-500">
            Aerial Surveillance · Wildlife Monitoring · Airspace Safety
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Aerial Object Classification &amp; Detection
          </h1>
          <p className="text-sm text-slate-600 leading-relaxed">
            Inspect aerial scenes with 224×224 Bird vs. Drone classification and YOLOv8 bounding-box
            localization. {demo ? 'Explore the bundled labels and adjust thresholds. Uploads and live inference require the local server.' : 'Measure image quality on the server or explore the annotated references below.'}
          </p>
        </div>

        {/* Segmented Mode Control */}
        <div
          role="group"
          aria-label="Pipeline inference mode"
          className="inline-flex flex-wrap max-w-full items-center p-1 bg-slate-100 border border-slate-200 rounded-lg self-start lg:self-auto"
        >
          {MODE_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setMode(opt.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                mode === opt.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Main Asymmetric Split Console */}
      <div className="grid grid-cols-1 lg:grid-cols-[320px_minmax(0,1fr)] gap-6 items-start">
        {/* Left Control & Parameter Column */}
        <aside className="bg-white border border-slate-200 rounded-lg p-5 space-y-6">
          {demo ? (
            <p className="rounded-md bg-blue-50 p-3 text-sm text-blue-900">
              Explore the six sample scenes below. The annotations and model benchmarks are reference data.
            </p>
          ) : <>
          <section className="space-y-3 text-sm">
            <h2 className="font-semibold">Private image analysis</h2>
            <p className="text-xs text-slate-600" role="status">
              {availability === 'checking' ? 'Checking service…' : availability === 'offline'
                ? 'Service unavailable. Reload to retry.'
                : 'Database connected. Only daily counts are stored.'}
            </p>
            <label className="block text-xs font-medium">
              Owner key
              <input type="password" autoComplete="off" value={owner}
                onChange={e => setOwner(e.target.value)} disabled={isAnalyzing}
                className="block w-full mt-1 rounded border border-slate-300 p-2" />
            </label>
            {availability === 'vision' ?
              <label className="flex items-start gap-2 text-xs">
                <input type="checkbox" checked={classify} disabled={isAnalyzing}
                  onChange={e => setClassify(e.target.checked)} />
                Send a resized copy to Gemini for bird or drone classification. Failed attempts also use daily quota.
              </label> : availability === 'measure' &&
                <p className="text-xs text-slate-600">Image measurements are available. Gemini classification is disabled.</p>}
            {measurement && <div data-testid="measurement" className="rounded bg-blue-50 p-3 space-y-2 text-blue-950 text-xs" aria-live="polite">
              <strong>Server measurements</strong>
              <img src={measurement.preview} className="w-full max-h-36 object-contain" alt="Measured image" />
              <p>{measurement.width} × {measurement.height} px · Mean RGB {measurement.rgb.join(', ')}</p>
              <p>Entropy {measurement.entropy.toFixed(2)} bits · {measurement.measurements} measured today (UTC)</p>
              <button type="button" className="underline" onClick={() => setMeasurement(null)}>Clear preview</button>
            </div>}
          </section>
          {/* Hidden file input triggered by TopBar CTA or Dropzone */}
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={handleInputChange}
            className="sr-only"
            aria-label="Upload aerial image file"
          />

          {/* Dropzone */}
          <div className="space-y-2">
            <h2 className="text-sm font-semibold text-slate-900">01. Aerial Image Input</h2>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              className={`border border-dashed rounded-md p-4 text-center transition-colors ${
                isDragging
                  ? 'border-blue-600 bg-blue-50/70'
                  : 'border-slate-300 bg-slate-50/60 hover:border-slate-400'
              }`}
            >
              <Upload className="w-5 h-5 mx-auto text-slate-500 mb-2" aria-hidden="true" />
              <p className="text-xs font-medium text-slate-800">
                Drop JPG, PNG, or WebP frame
              </p>
              <p className="text-xs text-slate-500 mt-0.5">Up to 3 MB · 16 megapixels</p>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="mt-3 px-3.5 py-1.5 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer"
              >
                Choose File
              </button>
            </div>

            {errorMessage && (
              <div
                role="alert"
                className="flex items-start gap-2 p-3 text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded-md"
              >
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600" aria-hidden="true" />
                <span>{errorMessage}</span>
              </div>
            )}
          </div>

          </>}

          {/* Model Profile & Parameters */}
          <div className="space-y-4 pt-4 border-t border-slate-200">
            <h2 className="text-sm font-semibold text-slate-900">02. Detector Parameters</h2>

            <div className="space-y-1.5">
              <label htmlFor="model-select" className="block text-xs font-medium text-slate-700">
                Reference backbone
              </label>
              <select
                id="model-select"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value as ModelArchitectureId)}
                className="w-full px-3 py-2 text-xs text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
              >
                {MODEL_BENCHMARKS.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name} ({model.family})
                  </option>
                ))}
              </select>
              <p className="text-xs text-slate-500 font-mono tabular-nums">
                Input: {selectedModelMeta.inputSize} · CPU: {selectedModelMeta.inferenceMsCpu} ms
              </p>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="conf-slider" className="font-medium text-slate-700">
                  Confidence Threshold
                </label>
                <span className="font-mono tabular-nums text-slate-900 font-medium">
                  {confidenceThreshold.toFixed(2)}
                </span>
              </div>
              <input
                id="conf-slider"
                type="range"
                min={0.25}
                max={0.98}
                step={0.01}
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                className="w-full accent-blue-700 cursor-pointer"
              />
              <div className="flex justify-between text-[11px] font-mono tabular-nums text-slate-400">
                <span>0.25</span>
                <span>0.60</span>
                <span>0.98</span>
              </div>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="policy-select" className="block text-xs font-medium text-slate-700">
                Operational Alert Policy
              </label>
              <select
                id="policy-select"
                value={policy}
                onChange={(e) => setPolicy(e.target.value as UseCasePolicy)}
                className="w-full px-3 py-2 text-xs text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
              >
                {POLICY_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            {!demo && <button
              type="button"
              disabled={isAnalyzing || !owner.trim() || availability === 'offline' || availability === 'checking'}
              onClick={() => void handleAnalyzeActiveFrame()}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:bg-slate-400 rounded-md transition-colors cursor-pointer"
            >
              {isAnalyzing ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                  <span>Analyzing Frame...</span>
                </>
              ) : (
                <>
                  <Scan className="w-4 h-4" aria-hidden="true" />
                  <span>{classify ? 'Measure and classify' : 'Measure active image'}</span>
                </>
              )}
            </button>}
          </div>

          {/* Curated Dataset Samples */}
          <div className="space-y-2.5 pt-4 border-t border-slate-200">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">03. Sample Aerial Scenes</h2>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                {AERIAL_SAMPLES.length} frames
              </span>
            </div>
            <div className="space-y-1.5">
              {AERIAL_SAMPLES.map((sample) => {
                const isSelected = activeSampleId === sample.id;
                return (
                  <button
                    key={sample.id}
                    type="button"
                    onClick={() => {
                      setErrorMessage(null);
                      setImageLoadError(false);
                      onSelectSample(sample);
                    }}
                    className={`w-full text-left flex items-center gap-3 p-2 rounded-md border transition-colors cursor-pointer ${
                      isSelected
                        ? 'border-blue-600 bg-blue-50/50'
                        : 'border-slate-200 bg-white hover:bg-slate-50'
                    }`}
                  >
                    <img
                      src={sample.imageUrl}
                      alt={sample.title}
                      referrerPolicy="no-referrer"
                      className="w-12 h-9 rounded object-cover shrink-0 bg-slate-200"
                    />
                    <div className="min-w-0 flex-1">
                      <p className="text-xs font-medium text-slate-900 truncate">{sample.title}</p>
                      <p className="text-[11px] text-slate-500 font-mono">
                        {sample.groundTruth === 'drone' ? 'Drone' : 'Bird'} · {sample.split}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </aside>

        {/* Main Viewport Stage & Telemetry Output */}
        <section className="space-y-6 min-w-0">
          {/* Viewport Card */}
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            {/* Viewport Toolbar */}
            <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-xs text-slate-600 min-w-0">
                <span className="font-mono font-medium text-slate-900 truncate">
                  {activeFilename}
                </span>
                <span aria-hidden="true">·</span>
                <span className="whitespace-nowrap">
                  {activeResult.source === 'live-vision' ? 'Live Vision Inference' : 'Baseline Reference'}
                </span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums whitespace-nowrap">
                  {activeResult.inferenceMs.toFixed(1)} ms
                </span>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowBoxes((v) => !v)}
                  aria-pressed={showBoxes}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded border transition-colors cursor-pointer whitespace-nowrap ${
                    showBoxes
                      ? 'border-blue-600 bg-blue-50 text-blue-800'
                      : 'border-slate-200 bg-white text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Boxes</span>
                </button>
                <button
                  type="button"
                  onClick={() => setShowGrid((v) => !v)}
                  aria-pressed={showGrid}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded border transition-colors cursor-pointer whitespace-nowrap ${
                    showGrid
                      ? 'border-blue-600 bg-blue-50 text-blue-800'
                      : 'border-slate-200 bg-white text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <Grid3x3 className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>YOLO Grid</span>
                </button>
                <button
                  type="button"
                  onClick={() => setShowCropGuide((v) => !v)}
                  aria-pressed={showCropGuide}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded border transition-colors cursor-pointer whitespace-nowrap ${
                    showCropGuide
                      ? 'border-blue-600 bg-blue-50 text-blue-800'
                      : 'border-slate-200 bg-white text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <Crosshair className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>224×224 Frame</span>
                </button>
              </div>
            </div>

            {/* Interactive Image Stage with Crosshair + SVG Detections */}
            <div className="bg-slate-950 flex items-center justify-center">
              <div
                data-testid="aerial-stage"
                onMouseMove={handleStageMouseMove}
                onMouseLeave={() => setCursorCoords(null)}
                className="relative w-full max-w-[660px] aspect-[4/3] bg-slate-900 overflow-hidden cursor-crosshair select-none"
              >
                {!imageLoadError ? (
                  <img
                    src={activeImageUrl}
                    alt={`Aerial surveillance frame ${activeFilename}`}
                    referrerPolicy="no-referrer"
                    onError={() => setImageLoadError(true)}
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <div className="w-full h-full flex flex-col items-center justify-center text-slate-300 bg-slate-900 p-6 text-center">
                    <Scan className="w-8 h-8 mb-2 text-slate-400" aria-hidden="true" />
                    <p className="text-sm font-medium">{activeFilename}</p>
                    <p className="text-xs text-slate-400 mt-1">
                      Preview image unavailable. Upload another aerial frame or select a sample.
                    </p>
                  </div>
                )}

                {/* Optional 3x3 Spatial Reference Grid */}
                {showGrid && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 grid grid-cols-3 grid-rows-3"
                  >
                    {Array.from({ length: 9 }).map((_, idx) => (
                      <div key={idx} className="border border-white/25" />
                    ))}
                  </div>
                )}

                {/* Optional Centered 224x224 Square Classifier Crop Frame */}
                {showCropGuide && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 flex items-center justify-center"
                  >
                    <div className="h-[82%] aspect-square border-2 border-dashed border-sky-300/90 bg-sky-500/5 relative">
                      <span className="absolute top-2 left-2 px-1.5 py-0.5 text-[11px] font-mono bg-slate-950/80 text-sky-200 rounded">
                        224×224 Tensor ROI
                      </span>
                    </div>
                  </div>
                )}

                {/* Bounding Boxes Overlay */}
                {showBoundingBoxes &&
                  filteredDetections.map((det) => {
                    const box = yoloToBoxCorners(det.bbox);
                    const isDrone = det.label === 'drone';
                    const borderColor = isDrone ? 'border-amber-400' : 'border-teal-400';
                    const tagBg = isDrone ? 'bg-amber-600 text-white' : 'bg-teal-700 text-white';

                    return (
                      <div
                        key={det.id}
                        data-testid="detection-box"
                        style={{
                          left: `${box.leftPct}%`,
                          top: `${box.topPct}%`,
                          width: `${box.widthPct}%`,
                          height: `${box.heightPct}%`,
                        }}
                        className={`pointer-events-none absolute border-2 ${borderColor} transition-opacity duration-150`}
                      >
                        <div
                          className={`absolute -top-6 left-0 px-2 py-0.5 text-[11px] font-mono font-medium whitespace-nowrap ${tagBg} rounded-t`}
                        >
                          {isDrone ? 'Drone' : 'Bird'} {(det.confidence * 100).toFixed(1)}%
                        </div>
                      </div>
                    );
                  })}

                {/* Loading Overlay */}
                {isAnalyzing && (
                  <div className="absolute inset-0 bg-slate-950/55 flex items-center justify-center">
                    <div className="bg-white text-slate-900 px-5 py-3.5 rounded-md border border-slate-200 flex items-center gap-3">
                      <Loader2 className="w-4 h-4 animate-spin text-blue-700" aria-hidden="true" />
                      <span className="text-sm font-medium">
                        Running classification &amp; bounding-box inference...
                      </span>
                    </div>
                  </div>
                )}

                {/* Live Normalized Cursor Probe */}
                <div className="pointer-events-none absolute bottom-3 right-3 px-2.5 py-1 bg-slate-950/80 text-slate-100 text-[11px] font-mono tabular-nums rounded">
                  {cursorCoords
                    ? `x: ${cursorCoords.x.toFixed(3)}  y: ${cursorCoords.y.toFixed(3)}`
                    : `Targets: ${filteredDetections.length}  ·  Thr: ${confidenceThreshold.toFixed(2)}`}
                </div>
              </div>
            </div>
          </div>

          {/* Quantitative Classification Readout & Operational Advisory */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Classification Probabilities */}
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex items-baseline justify-between gap-4">
                <div>
                  <p className="text-xs font-medium text-slate-500">Primary Classification</p>
                  <p
                    data-testid="predicted-class"
                    className={`text-2xl font-bold mt-0.5 ${
                      activeResult.predictedClass === 'drone'
                        ? 'text-amber-700'
                        : 'text-teal-700'
                    }`}
                  >
                    {activeResult.predictedClass === 'drone' ? 'Drone (UAV)' : 'Bird (Avian)'}
                  </p>
                </div>
                <div className="text-right">
                  <p className="text-xs text-slate-500">Confidence</p>
                  <p className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {(activeResult.confidence * 100).toFixed(1)}
                    <span className="text-xs font-normal text-slate-500 ml-1">%</span>
                  </p>
                </div>
              </div>

              <div className="space-y-3 pt-2 border-t border-slate-100">
                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-slate-700">Class 0 — Bird</span>
                    <span className="font-mono tabular-nums text-slate-900">{birdPct}%</span>
                  </div>
                  <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-teal-600 transition-all duration-200"
                      style={{ width: `${birdPct}%` }}
                    />
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-slate-700">Class 1 — Drone</span>
                    <span className="font-mono tabular-nums text-slate-900">{dronePct}%</span>
                  </div>
                  <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-amber-600 transition-all duration-200"
                      style={{ width: `${dronePct}%` }}
                    />
                  </div>
                </div>
              </div>

              <p className="text-xs text-slate-600 leading-relaxed pt-2 border-t border-slate-100">
                {activeResult.sceneSummary}
              </p>
            </div>

            {/* Domain Operational Advisory + YOLO Label Output */}
            <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between gap-4">
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <p className="text-xs font-medium text-slate-500">{advisory.policyLabel}</p>
                  <span
                    data-testid="advisory-level"
                    className={`inline-flex items-center gap-1 text-xs font-semibold ${
                      advisory.level === 'Alert'
                        ? 'text-rose-700'
                        : advisory.level === 'Caution'
                          ? 'text-amber-700'
                          : 'text-emerald-700'
                    }`}
                  >
                    <ShieldAlert className="w-3.5 h-3.5" aria-hidden="true" />
                    {advisory.level}
                  </span>
                </div>
                <p className="text-sm font-semibold text-slate-900">{advisory.headline}</p>
                <p className="text-xs text-slate-600 leading-relaxed">{advisory.action}</p>
              </div>

              <div className="pt-3 border-t border-slate-100 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-700">
                    YOLOv8 Label Output ({filteredDetections.length} box
                    {filteredDetections.length === 1 ? '' : 'es'})
                  </span>
                  <button
                    type="button"
                    onClick={() => void handleCopyYolo()}
                    className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:text-blue-800 cursor-pointer"
                  >
                    {copiedYolo ? (
                      <>
                        <Check className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Copy .txt</span>
                      </>
                    )}
                  </button>
                </div>
                <pre
                  data-testid="yolo-output"
                  className="p-2.5 bg-slate-50 border border-slate-200 rounded text-[11px] font-mono tabular-nums text-slate-800 overflow-x-auto"
                >
                  {yoloExportText}
                </pre>
              </div>
            </div>
          </div>

          {/* Session Inspection History Table */}
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">Session Inspection Log</h2>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                {inspectionLog.length} recorded
              </span>
            </div>

            {inspectionLog.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">
                {demo ? 'Live inspections are available with the local Express server.' : 'Only successful Gemini classifications appear here. Reload to clear this session.'}
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                      <th className="py-2.5 px-4 font-medium">Time</th>
                      <th className="py-2.5 px-4 font-medium">Filename</th>
                      <th className="py-2.5 px-4 font-medium">Prediction</th>
                      <th className="py-2.5 px-4 font-medium text-right">Confidence</th>
                      <th className="py-2.5 px-4 font-medium text-right">Boxes</th>
                      <th className="py-2.5 px-4 font-medium text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {inspectionLog.map((entry) => (
                      <tr key={entry.id} className="hover:bg-slate-50/70">
                        <td className="py-2.5 px-4 font-mono tabular-nums text-slate-500 whitespace-nowrap">
                          {entry.timestamp}
                        </td>
                        <td className="py-2.5 px-4 font-mono text-slate-900 max-w-[200px] truncate">
                          {entry.filename}
                        </td>
                        <td className="py-2.5 px-4 font-medium">
                          <span
                            className={
                              entry.predictedClass === 'drone' ? 'text-amber-700' : 'text-teal-700'
                            }
                          >
                            {entry.predictedClass === 'drone' ? 'Drone' : 'Bird'}
                          </span>
                        </td>
                        <td className="py-2.5 px-4 font-mono tabular-nums text-right text-slate-900">
                          {(entry.confidence * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-4 font-mono tabular-nums text-right text-slate-700">
                          {entry.detectionCount}
                        </td>
                        <td className="py-2.5 px-4 text-right">
                          <button
                            type="button"
                            onClick={() => onReopenLogEntry(entry)}
                            className="text-blue-700 hover:underline font-medium cursor-pointer"
                          >
                            Inspect
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
