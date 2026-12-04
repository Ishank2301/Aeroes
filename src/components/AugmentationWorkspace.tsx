import { Check, Copy, RotateCcw, Shuffle } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { AERIAL_SAMPLES } from '../data/samples';
import type { AugmentationConfig } from '../types/aerial';
import { generateAugmentationCode } from '../utils/metrics';

interface ChannelStats {
  rMean: number;
  gMean: number;
  bMean: number;
  rStd: number;
  gStd: number;
  bStd: number;
  outputWidth: number;
  outputHeight: number;
}

const DEFAULT_CONFIG: AugmentationConfig = {
  resize224: true,
  normalize01: true,
  rotationDeg: 12,
  flipHorizontal: false,
  flipVertical: false,
  zoom: 1.12,
  brightnessPct: 8,
  cropPct: 8,
};

export function AugmentationWorkspace() {
  const [selectedSampleId, setSelectedSampleId] = useState(AERIAL_SAMPLES[0].id);
  const [config, setConfig] = useState<AugmentationConfig>(DEFAULT_CONFIG);
  const [channelStats, setChannelStats] = useState<ChannelStats>({
    rMean: 0,
    gMean: 0,
    bMean: 0,
    rStd: 0,
    gStd: 0,
    bStd: 0,
    outputWidth: 224,
    outputHeight: 224,
  });
  const [copiedCode, setCopiedCode] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const selectedSample = useMemo(
    () => AERIAL_SAMPLES.find((s) => s.id === selectedSampleId) ?? AERIAL_SAMPLES[0],
    [selectedSampleId],
  );

  const pythonCode = useMemo(() => generateAugmentationCode(config), [config]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = selectedSample.imageUrl;

    img.onload = () => {
      if (cancelled) return;
      const outW = config.resize224 ? 224 : 480;
      const outH = config.resize224 ? 224 : 360;
      canvas.width = outW;
      canvas.height = outH;

      ctx.save();
      ctx.fillStyle = '#0F172A';
      ctx.fillRect(0, 0, outW, outH);

      // Center origin for rotation, flip, zoom, and brightness
      ctx.translate(outW / 2, outH / 2);
      ctx.rotate((config.rotationDeg * Math.PI) / 180);
      ctx.scale(
        (config.flipHorizontal ? -1 : 1) * config.zoom,
        (config.flipVertical ? -1 : 1) * config.zoom,
      );
      ctx.filter = `brightness(${100 + config.brightnessPct}%)`;

      const cropFrac = Math.max(0.5, 1 - config.cropPct / 100);
      const srcW = img.naturalWidth * cropFrac;
      const srcH = img.naturalHeight * cropFrac;
      const srcX = (img.naturalWidth - srcW) / 2;
      const srcY = (img.naturalHeight - srcH) / 2;

      ctx.drawImage(img, srcX, srcY, srcW, srcH, -outW / 2, -outH / 2, outW, outH);
      ctx.restore();

      // Compute real pixel RGB channel statistics from rendered tensor
      const { data } = ctx.getImageData(0, 0, outW, outH);
      const pixelCount = outW * outH;
      const scale = config.normalize01 ? 1 / 255 : 1;

      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      for (let i = 0; i < data.length; i += 4) {
        rSum += data[i] * scale;
        gSum += data[i + 1] * scale;
        bSum += data[i + 2] * scale;
      }
      const rMean = rSum / pixelCount;
      const gMean = gSum / pixelCount;
      const bMean = bSum / pixelCount;

      let rVar = 0;
      let gVar = 0;
      let bVar = 0;
      for (let i = 0; i < data.length; i += 4) {
        rVar += (data[i] * scale - rMean) ** 2;
        gVar += (data[i + 1] * scale - gMean) ** 2;
        bVar += (data[i + 2] * scale - bMean) ** 2;
      }

      setChannelStats({
        rMean,
        gMean,
        bMean,
        rStd: Math.sqrt(rVar / pixelCount),
        gStd: Math.sqrt(gVar / pixelCount),
        bStd: Math.sqrt(bVar / pixelCount),
        outputWidth: outW,
        outputHeight: outH,
      });
    };

    return () => {
      cancelled = true;
    };
  }, [selectedSample.imageUrl, config]);

  const handleRandomize = () => {
    setConfig((prev) => ({
      ...prev,
      rotationDeg: Math.round((Math.random() * 60 - 30) / 2) * 2,
      flipHorizontal: Math.random() > 0.5,
      flipVertical: Math.random() > 0.8,
      zoom: Number((1 + Math.random() * 0.45).toFixed(2)),
      brightnessPct: Math.round(Math.random() * 50 - 25),
      cropPct: Math.round(Math.random() * 20),
    }));
  };

  const handleReset = () => {
    setConfig({
      resize224: true,
      normalize01: true,
      rotationDeg: 0,
      flipHorizontal: false,
      flipVertical: false,
      zoom: 1.0,
      brightnessPct: 0,
      cropPct: 0,
    });
  };

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(pythonCode);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 1800);
    } catch {
      // Clipboard blocked
    }
  };

  const precision = config.normalize01 ? 4 : 1;

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-6 border-b border-slate-200">
        <div className="space-y-1.5 max-w-2xl">
          <p className="text-xs font-medium text-slate-500">
            Preprocessing (224×224, [0, 1]) · Real-Time Tensor Augmentation
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Data Preprocessing &amp; Augmentation Lab
          </h1>
          <p className="text-sm text-slate-600 leading-relaxed">
            Preview image resizing, pixel scaling, rotation, flipping, zoom, brightness shifts, and
            cropping on real aerial frames while inspecting live RGB tensor statistics.
          </p>
        </div>

        <div className="flex items-center gap-2 self-start md:self-auto">
          <button
            type="button"
            onClick={handleRandomize}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap"
          >
            <Shuffle className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Randomize Batch</span>
          </button>
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap"
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {/* Main Split Lab */}
      <div className="grid grid-cols-1 lg:grid-cols-[340px_minmax(0,1fr)] gap-6 items-start">
        {/* Controls Column */}
        <aside className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <div className="space-y-1.5">
            <label htmlFor="aug-sample" className="block text-xs font-medium text-slate-700">
              Source Aerial Frame
            </label>
            <select
              id="aug-sample"
              value={selectedSampleId}
              onChange={(e) => setSelectedSampleId(e.target.value)}
              className="w-full px-3 py-2 text-xs text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:border-blue-600"
            >
              {AERIAL_SAMPLES.map((sample) => (
                <option key={sample.id} value={sample.id}>
                  {sample.title} ({sample.groundTruth})
                </option>
              ))}
            </select>
          </div>

          {/* Preprocessing Checkboxes */}
          <div className="space-y-2.5 pt-4 border-t border-slate-200">
            <h2 className="text-xs font-semibold text-slate-900">Preprocessing Steps</h2>
            <label className="flex items-center justify-between text-xs text-slate-700 cursor-pointer">
              <span>Resize to 224×224 tensor</span>
              <input
                type="checkbox"
                checked={config.resize224}
                onChange={(e) => setConfig((c) => ({ ...c, resize224: e.target.checked }))}
                className="w-4 h-4 accent-blue-700"
              />
            </label>
            <label className="flex items-center justify-between text-xs text-slate-700 cursor-pointer">
              <span>Normalize pixels to [0.0, 1.0]</span>
              <input
                type="checkbox"
                checked={config.normalize01}
                onChange={(e) => setConfig((c) => ({ ...c, normalize01: e.target.checked }))}
                className="w-4 h-4 accent-blue-700"
              />
            </label>
          </div>

          {/* Augmentation Sliders */}
          <div className="space-y-4 pt-4 border-t border-slate-200">
            <h2 className="text-xs font-semibold text-slate-900">Augmentation Transforms</h2>

            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <label htmlFor="rot-slider" className="text-slate-700">
                  Rotation
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {config.rotationDeg}°
                </span>
              </div>
              <input
                id="rot-slider"
                type="range"
                min={-45}
                max={45}
                step={1}
                value={config.rotationDeg}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, rotationDeg: Number(e.target.value) }))
                }
                className="w-full accent-blue-700 cursor-pointer"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <label htmlFor="zoom-slider" className="text-slate-700">
                  Zoom Factor
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {config.zoom.toFixed(2)}×
                </span>
              </div>
              <input
                id="zoom-slider"
                type="range"
                min={1}
                max={1.8}
                step={0.02}
                value={config.zoom}
                onChange={(e) => setConfig((c) => ({ ...c, zoom: Number(e.target.value) }))}
                className="w-full accent-blue-700 cursor-pointer"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <label htmlFor="bright-slider" className="text-slate-700">
                  Brightness Shift
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {config.brightnessPct >= 0 ? `+${config.brightnessPct}%` : `${config.brightnessPct}%`}
                </span>
              </div>
              <input
                id="bright-slider"
                type="range"
                min={-40}
                max={40}
                step={1}
                value={config.brightnessPct}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, brightnessPct: Number(e.target.value) }))
                }
                className="w-full accent-blue-700 cursor-pointer"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <label htmlFor="crop-slider" className="text-slate-700">
                  Center Crop Margin
                </label>
                <span className="font-mono tabular-nums text-slate-900">{config.cropPct}%</span>
              </div>
              <input
                id="crop-slider"
                type="range"
                min={0}
                max={30}
                step={1}
                value={config.cropPct}
                onChange={(e) => setConfig((c) => ({ ...c, cropPct: Number(e.target.value) }))}
                className="w-full accent-blue-700 cursor-pointer"
              />
            </div>

            <div className="grid grid-cols-2 gap-3 pt-1">
              <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={config.flipHorizontal}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, flipHorizontal: e.target.checked }))
                  }
                  className="w-4 h-4 accent-blue-700"
                />
                <span>Horizontal Flip</span>
              </label>
              <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={config.flipVertical}
                  onChange={(e) => setConfig((c) => ({ ...c, flipVertical: e.target.checked }))}
                  className="w-4 h-4 accent-blue-700"
                />
                <span>Vertical Flip</span>
              </label>
            </div>
          </div>
        </aside>

        {/* Preview Stage & Live Tensor Telemetry */}
        <section className="space-y-6 min-w-0">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Original Input */}
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-900">Raw Source Image</span>
                <span className="font-mono text-slate-500">{selectedSample.resolution} · uint8</span>
              </div>
              <div className="p-4 bg-slate-50 flex items-center justify-center min-h-[280px]">
                <img
                  src={selectedSample.imageUrl}
                  alt={`Raw source ${selectedSample.title}`}
                  referrerPolicy="no-referrer"
                  className="max-h-[256px] w-auto rounded border border-slate-200 object-contain"
                />
              </div>
            </div>

            {/* Live Transformed Tensor */}
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-900">Augmented Model Tensor</span>
                <span
                  data-testid="tensor-shape"
                  className="font-mono tabular-nums text-blue-700"
                >
                  {channelStats.outputWidth}×{channelStats.outputHeight}×3 ·{' '}
                  {config.normalize01 ? 'float32 [0, 1]' : 'uint8 [0, 255]'}
                </span>
              </div>
              <div className="p-4 bg-slate-50 flex items-center justify-center min-h-[280px]">
                <canvas
                  ref={canvasRef}
                  data-testid="augmentation-canvas"
                  aria-label="Live augmented aerial tensor preview"
                  className="max-h-[256px] w-auto rounded border border-slate-300 bg-slate-900"
                />
              </div>
            </div>
          </div>

          {/* Live RGB Channel Normalization Stats */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-900">
                Live Pixel Tensor Statistics ({config.normalize01 ? 'Normalized [0.0, 1.0]' : 'Raw [0, 255]'})
              </h2>
              <span className="text-xs font-mono text-slate-500">
                Computed directly from rendered canvas pixels
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md">
                <p className="text-xs text-slate-500">Red Channel (R)</p>
                <p
                  data-testid="stat-r-mean"
                  className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-1"
                >
                  μ {channelStats.rMean.toFixed(precision)}
                </p>
                <p className="text-xs font-mono tabular-nums text-slate-500 mt-0.5">
                  σ {channelStats.rStd.toFixed(precision)}
                </p>
              </div>
              <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md">
                <p className="text-xs text-slate-500">Green Channel (G)</p>
                <p className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                  μ {channelStats.gMean.toFixed(precision)}
                </p>
                <p className="text-xs font-mono tabular-nums text-slate-500 mt-0.5">
                  σ {channelStats.gStd.toFixed(precision)}
                </p>
              </div>
              <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md">
                <p className="text-xs text-slate-500">Blue Channel (B)</p>
                <p className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
                  μ {channelStats.bMean.toFixed(precision)}
                </p>
                <p className="text-xs font-mono tabular-nums text-slate-500 mt-0.5">
                  σ {channelStats.bStd.toFixed(precision)}
                </p>
              </div>
            </div>
          </div>

          {/* Synchronized Keras Python Snippet */}
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3 border-b border-slate-200 flex items-center justify-between">
              <h2 className="text-xs font-semibold text-slate-900">
                Synchronized TensorFlow / Keras Augmentation Pipeline
              </h2>
              <button
                type="button"
                onClick={() => void handleCopyCode()}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:text-blue-800 cursor-pointer"
              >
                {copiedCode ? (
                  <>
                    <Check className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Copy Python</span>
                  </>
                )}
              </button>
            </div>
            <pre
              data-testid="augmentation-code"
              className="p-4 bg-slate-50 text-xs font-mono leading-relaxed text-slate-800 overflow-x-auto"
            >
              {pythonCode}
            </pre>
          </div>
        </section>
      </div>
    </div>
  );
}
