import { Check, Copy, Download, FileCode2, Loader2, Terminal } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import type { PythonDeliverableFile } from '../types/aerial';

const SETUP_COMMANDS = `# 1. Install Python ML, YOLOv8, and Streamlit dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r ml_pipeline/requirements.txt

# 2. Audit dataset splits & class imbalance weights
python ml_pipeline/preprocessing.py --data_dir ./classification_dataset

# 3. Train Custom CNN + Transfer Learning models
python ml_pipeline/train_custom_cnn.py --data_dir ./classification_dataset --epochs 30
python ml_pipeline/train_transfer.py --backbone efficientnet_b0 --data_dir ./classification_dataset

# 4. Evaluate on test set (n=215) & export comparison report
python ml_pipeline/evaluate.py --data_dir ./classification_dataset --models_dir ./artifacts/models

# 5. Optional: Train YOLOv8 detector & launch Streamlit app
python ml_pipeline/train_yolo.py --mode train --data ml_pipeline/data.yaml --epochs 50
streamlit run ml_pipeline/streamlit_app.py`;

export function PythonKitWorkspace() {
  const [files, setFiles] = useState<PythonDeliverableFile[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [copiedFile, setCopiedFile] = useState(false);
  const [copiedCommands, setCopiedCommands] = useState(false);

  useEffect(() => {
    let active = true;
    const loadDeliverables = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(import.meta.env.MODE === 'demo' ? './kit.json' : '/api/deliverables');
        if (!res.ok) {
          throw new Error(`Unable to fetch deliverables (HTTP ${res.status}).`);
        }
        const data = (await res.json()) as { files: PythonDeliverableFile[] };
        if (active) {
          setFiles(data.files);
          if (data.files.length > 0) {
            setSelectedPath(data.files[0].path);
          }
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : 'Failed to load Python project files.');
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    };
    void loadDeliverables();
    return () => {
      active = false;
    };
  }, []);

  const activeFile = useMemo(
    () => files.find((f) => f.path === selectedPath) ?? files[0] ?? null,
    [files, selectedPath],
  );

  const handleCopyFile = async () => {
    if (!activeFile) return;
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopiedFile(true);
      setTimeout(() => setCopiedFile(false), 1800);
    } catch {
      // Clipboard blocked
    }
  };

  const handleDownloadFile = () => {
    if (!activeFile) return;
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = activeFile.title;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyCommands = async () => {
    try {
      await navigator.clipboard.writeText(SETUP_COMMANDS);
      setCopiedCommands(true);
      setTimeout(() => setCopiedCommands(false), 1800);
    } catch {
      // Clipboard blocked
    }
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="pb-6 border-b border-slate-200 space-y-1.5 max-w-3xl">
        <p className="text-xs font-medium text-slate-500">
          TensorFlow / Keras · Ultralytics YOLOv8 · Streamlit Deployment
        </p>
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
          Python Training Scripts &amp; Streamlit Deliverables
        </h1>
        <p className="text-sm text-slate-600 leading-relaxed">
          Every production training, evaluation, YOLOv8, and Streamlit deployment file in{' '}
          <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">ml_pipeline/</code>{' '}
          is live-loaded directly from the repository for review, copying, or download.
        </p>
      </div>

      {/* Loading / Error / File Browser */}
      {loading ? (
        <div className="bg-white border border-slate-200 rounded-lg p-12 flex items-center justify-center gap-3 text-sm text-slate-600">
          <Loader2 className="w-4 h-4 animate-spin text-blue-700" aria-hidden="true" />
          <span>Loading Python ML deliverables...</span>
        </div>
      ) : error ? (
        <div
          role="alert"
          className="bg-rose-50 border border-rose-200 rounded-lg p-6 text-sm text-rose-800"
        >
          {error}
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-[290px_minmax(0,1fr)] gap-6 items-start">
          {/* File Tree Sidebar */}
          <aside className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
              <h2 className="text-xs font-semibold text-slate-900">ml_pipeline/</h2>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                {files.length} files
              </span>
            </div>
            <div className="divide-y divide-slate-100">
              {files.map((file) => {
                const isActive = activeFile?.path === file.path;
                return (
                  <button
                    key={file.path}
                    type="button"
                    onClick={() => setSelectedPath(file.path)}
                    className={`w-full text-left px-4 py-3 flex items-start gap-2.5 transition-colors cursor-pointer ${
                      isActive ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                    }`}
                  >
                    <FileCode2
                      className={`w-4 h-4 mt-0.5 shrink-0 ${
                        isActive ? 'text-blue-700' : 'text-slate-400'
                      }`}
                      aria-hidden="true"
                    />
                    <div className="min-w-0">
                      <p
                        className={`text-xs font-mono font-medium truncate ${
                          isActive ? 'text-blue-800' : 'text-slate-900'
                        }`}
                      >
                        {file.title}
                      </p>
                      <p className="text-[11px] text-slate-500 mt-0.5">{file.category}</p>
                    </div>
                  </button>
                );
              })}
            </div>
          </aside>

          {/* Source Code Viewer */}
          {activeFile && (
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden min-w-0">
              <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <p
                    data-testid="active-deliverable-path"
                    className="text-xs font-mono font-semibold text-slate-900"
                  >
                    {activeFile.path}
                  </p>
                  <p className="text-xs text-slate-500 mt-0.5">{activeFile.description}</p>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => void handleCopyFile()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-md hover:bg-slate-50 cursor-pointer whitespace-nowrap"
                  >
                    {copiedFile ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Copy File</span>
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={handleDownloadFile}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md cursor-pointer whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Download</span>
                  </button>
                </div>
              </div>

              <div className="max-h-[540px] overflow-auto bg-slate-950 text-slate-100 p-4">
                <pre className="text-xs font-mono leading-relaxed">
                  {activeFile.content.split('\n').map((line, index) => (
                    <div key={index} className="table-row">
                      <span className="table-cell select-none pr-4 text-right text-slate-500 tabular-nums w-10">
                        {index + 1}
                      </span>
                      <span className="table-cell whitespace-pre">{line}</span>
                    </div>
                  ))}
                </pre>
              </div>
            </section>
          )}
        </div>
      )}

      {/* Local Execution Commands */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-slate-500" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-slate-900">
              Local Training &amp; Streamlit Runbook
            </h2>
          </div>
          <button
            type="button"
            onClick={() => void handleCopyCommands()}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:text-blue-800 cursor-pointer"
          >
            {copiedCommands ? (
              <>
                <Check className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Copy Commands</span>
              </>
            )}
          </button>
        </div>
        <pre className="p-4 bg-slate-50 text-xs font-mono leading-relaxed text-slate-800 overflow-x-auto">
          {SETUP_COMMANDS}
        </pre>
      </div>
    </div>
  );
}
