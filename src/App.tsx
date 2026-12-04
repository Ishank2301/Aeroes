import { useRef, useState } from 'react';
import { AugmentationWorkspace } from './components/AugmentationWorkspace';
import { BenchmarksWorkspace } from './components/BenchmarksWorkspace';
import { DatasetWorkspace } from './components/DatasetWorkspace';
import { InspectorWorkspace } from './components/InspectorWorkspace';
import { PythonKitWorkspace } from './components/PythonKitWorkspace';
import { TopBar } from './components/TopBar';
import { AERIAL_SAMPLES } from './data/samples';
import type {
  AerialSample,
  ClassificationResult,
  InspectionLogEntry,
  WorkspaceTab,
} from './types/aerial';

function getInitialTab(): WorkspaceTab {
  if (typeof window === 'undefined') return 'inspector';
  const param = new URLSearchParams(window.location.search).get('tab');
  if (
    param === 'inspector' ||
    param === 'dataset' ||
    param === 'augmentation' ||
    param === 'benchmarks' ||
    param === 'python-kit'
  ) {
    return param;
  }
  return 'inspector';
}

export function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>(getInitialTab);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(AERIAL_SAMPLES[0].id);
  const [activeImageUrl, setActiveImageUrl] = useState<string>(AERIAL_SAMPLES[0].imageUrl);
  const [activeFilename, setActiveFilename] = useState<string>(AERIAL_SAMPLES[0].filename);
  const [activeResult, setActiveResult] = useState<ClassificationResult>(
    AERIAL_SAMPLES[0].baselineResult,
  );
  const [inspectionLog, setInspectionLog] = useState<InspectionLogEntry[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleSelectSample = (sample: AerialSample) => {
    setActiveSampleId(sample.id);
    setActiveImageUrl(sample.imageUrl);
    setActiveFilename(sample.filename);
    setActiveResult(sample.baselineResult);
  };

  const handleOpenSampleFromDataset = (sample: AerialSample) => {
    handleSelectSample(sample);
    setActiveTab('inspector');
  };

  const handleImageAnalyzed = (entry: InspectionLogEntry) => {
    setActiveSampleId(null);
    setActiveImageUrl(entry.imageUrl);
    setActiveFilename(entry.filename);
    setActiveResult(entry.result);
    setInspectionLog((prev) => [entry, ...prev].slice(0, 12));
  };

  const handleReopenLogEntry = (entry: InspectionLogEntry) => {
    setActiveSampleId(null);
    setActiveImageUrl(entry.imageUrl);
    setActiveFilename(entry.filename);
    setActiveResult(entry.result);
  };

  const handleTriggerUpload = () => {
    if (activeTab !== 'inspector') {
      setActiveTab('inspector');
      setTimeout(() => fileInputRef.current?.click(), 50);
    } else {
      fileInputRef.current?.click();
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-slate-900">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onTriggerUpload={handleTriggerUpload}
      />

      <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-6 py-8">
        {activeTab === 'inspector' && (
          <InspectorWorkspace
            fileInputRef={fileInputRef}
            activeSampleId={activeSampleId}
            activeImageUrl={activeImageUrl}
            activeFilename={activeFilename}
            activeResult={activeResult}
            inspectionLog={inspectionLog}
            onSelectSample={handleSelectSample}
            onImageAnalyzed={handleImageAnalyzed}
            onReopenLogEntry={handleReopenLogEntry}
          />
        )}
        {activeTab === 'dataset' && (
          <DatasetWorkspace onOpenSampleInInspector={handleOpenSampleFromDataset} />
        )}
        {activeTab === 'augmentation' && <AugmentationWorkspace />}
        {activeTab === 'benchmarks' && <BenchmarksWorkspace />}
        {activeTab === 'python-kit' && <PythonKitWorkspace />}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>Aerial Object Classification &amp; Detection · Bird vs. Drone Computer Vision Suite</span>
          <span>Custom CNN · Transfer Learning · YOLOv8 · Streamlit</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
