import React, { useCallback, useEffect, useState } from 'react';
import { Activity, Brain, Home, Info, Layers, Settings } from 'lucide-react';
import { AboutPage } from './pages/AboutPage';
import { HomePage } from './pages/HomePage';
import { ModelsPage } from './pages/ModelsPage';
import { SettingsPage } from './pages/SettingsPage';
import { api } from './services/api';
import type { AgentRunResult, ApplianceState, DatasetSample, ModelInfo, RuntimeSettings } from './types';

type Page = 'home' | 'models' | 'about' | 'settings';

export function App() {
  const [page, setPage] = useState<Page>('home');
  const [backendConnected, setBackendConnected] = useState(false);
  const [runtime, setRuntime] = useState<Record<string, unknown> | null>(null);
  const [selectedAppliance, setSelectedAppliance] = useState('Doorlock');
  const [selectedModel, setSelectedModel] = useState('eegnet');

  const [appliances, setAppliances] = useState<ApplianceState[]>([]);
  const [samples, setSamples] = useState<Record<string, DatasetSample[]>>({});
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [datasetSummary, setDatasetSummary] = useState<Record<string, unknown> | null>(null);
  const [experiments, setExperiments] = useState<Record<string, unknown>[]>([]);
  const [settings, setSettings] = useState<RuntimeSettings | null>(null);

  const [agentResult, setAgentResult] = useState<AgentRunResult | null>(null);
  const [loadingPrediction, setLoadingPrediction] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [trainingProgress, setTrainingProgress] = useState<{ active: boolean; progress: number; message: string } | null>(null);
  const [scanningDataset, setScanningDataset] = useState(false);
  const [runningExperiment, setRunningExperiment] = useState(false);
  const [experimentMessage, setExperimentMessage] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const h = await api.health();
      setBackendConnected(h.status === 'ok');
      setRuntime(h.runtime);

      const [appRes, modRes, sampRes, setRes, dsRes, expRes] = await Promise.all([
        api.appliances(),
        api.models(),
        api.datasetSamples(),
        api.getSettings(),
        api.datasetSummary(),
        api.experiments(),
      ]);
      setAppliances(appRes.appliances);
      setModels(modRes.models);
      setSamples(sampRes.samples);
      setSettings(setRes);
      setSelectedModel(setRes.selected_model || 'eegnet');
      setDatasetSummary(dsRes);
      setExperiments(expRes.experiments);
    } catch {
      setBackendConnected(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
    const timer = setInterval(async () => {
      try {
        const h = await api.health();
        setBackendConnected(h.status === 'ok');
      } catch {
        setBackendConnected(false);
      }
    }, 10000);
    return () => clearInterval(timer);
  }, [loadAll]);

  const pollJob = async (
    jobId: string,
    onProgress: (p: number, msg: string) => void,
    onDone: () => Promise<void>,
    onFail: (err: string) => void,
  ) => {
    const interval = setInterval(async () => {
      try {
        const j = await api.jobStatus(jobId);
        onProgress(j.progress, j.message);
        if (j.status === 'completed') {
          clearInterval(interval);
          await onDone();
        } else if (j.status === 'failed') {
          clearInterval(interval);
          onFail(j.error || j.message);
        }
      } catch (err) {
        clearInterval(interval);
        onFail(err instanceof Error ? err.message : 'Job polling error');
      }
    }, 1000);
  };

  const handleRunPrediction = async (opts: { file?: File | null; samplePath?: string | null; userConfirmed?: boolean }) => {
    setLoadingPrediction(true);
    setErrorMsg(null);
    setProgressPct(25);
    try {
      setProgressPct(55);
      const res = await api.runAgent({
        appliance: selectedAppliance,
        model_name: selectedModel,
        file: opts.file,
        sample_file_path: opts.samplePath,
        user_confirmed: opts.userConfirmed,
      });
      setProgressPct(100);
      setAgentResult(res);
      if (res.appliances) setAppliances(res.appliances);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Prediction failed');
      setProgressPct(0);
    } finally {
      setLoadingPrediction(false);
    }
  };

  const handleTrain = async (opts: { appliance: string; modelName?: string; epochs: number; debugMode: boolean }) => {
    setTrainingProgress({ active: true, progress: 0.05, message: 'Starting training...' });
    try {
      const { job_id } = await api.trainModel({
        appliance: opts.appliance,
        model_name: opts.modelName,
        epochs: opts.epochs,
        debug_mode: opts.debugMode,
      });
      pollJob(
        job_id,
        (p, msg) => setTrainingProgress({ active: true, progress: p, message: msg }),
        async () => {
          setTrainingProgress({ active: false, progress: 1, message: 'Training complete!' });
          await loadAll();
        },
        (err) => setTrainingProgress({ active: false, progress: 0, message: `Failed: ${err}` }),
      );
    } catch (err) {
      setTrainingProgress({ active: false, progress: 0, message: err instanceof Error ? err.message : 'Training failed' });
    }
  };

  const handleScanDataset = async () => {
    setScanningDataset(true);
    try {
      const rep = await api.scanDataset(true);
      setDatasetSummary(rep);
    } finally {
      setScanningDataset(false);
    }
  };

  const handleRunExperiments = async () => {
    setRunningExperiment(true);
    setExperimentMessage('Starting Experiments A-D...');
    try {
      const { job_id } = await api.runExperiments({ appliance: selectedAppliance, epochs: 8, debug_mode: true });
      pollJob(
        job_id,
        (p, msg) => setExperimentMessage(`${Math.round(p * 100)}% — ${msg}`),
        async () => {
          setRunningExperiment(false);
          setExperimentMessage('Experiments A-D completed.');
          await loadAll();
        },
        (err) => {
          setRunningExperiment(false);
          setExperimentMessage(`Failed: ${err}`);
        },
      );
    } catch (err) {
      setRunningExperiment(false);
      setExperimentMessage(err instanceof Error ? err.message : 'Experiment failed');
    }
  };

  const handleSaveSettings = async (patch: Partial<RuntimeSettings>) => {
    const updated = await api.updateSettings(patch);
    setSettings(updated);
    setSelectedModel(updated.selected_model);
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button type="button" className={`nav-btn ${page === 'home' ? 'active' : ''}`} onClick={() => setPage('home')}>
          <Home size={18} />
          Home
        </button>
        <button type="button" className={`nav-btn ${page === 'models' ? 'active' : ''}`} onClick={() => setPage('models')}>
          <Layers size={18} />
          Models
        </button>
        <button type="button" className={`nav-btn ${page === 'about' ? 'active' : ''}`} onClick={() => setPage('about')}>
          <Info size={18} />
          About
        </button>
        <button type="button" className={`nav-btn ${page === 'settings' ? 'active' : ''}`} onClick={() => setPage('settings')}>
          <Settings size={18} />
          Settings
        </button>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="brand-row">
            <div className="brand-icon">
              <Brain size={24} color="#ffffff" />
            </div>
            <div>
              <div style={{ fontSize: 20, fontWeight: 700, letterSpacing: -0.3 }}>NeuroHome</div>
              <div style={{ fontSize: 12, color: '#94a3b8' }}>EEG Based Smart Home Control</div>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <span className={`pill ${backendConnected ? 'pill-green' : 'pill-red'}`}>
              <Activity size={14} />
              {backendConnected ? 'Backend Connected' : 'Backend Disconnected'}
            </span>
          </div>
        </header>

        <main className="content-wrap">
          {page === 'home' && (
            <HomePage
              selectedAppliance={selectedAppliance}
              onSelectAppliance={(app) => {
                setSelectedAppliance(app);
                setAgentResult(null);
                setErrorMsg(null);
                setProgressPct(0);
              }}
              selectedModel={selectedModel}
              appliances={appliances}
              samples={samples}
              models={models}
              datasetSummary={datasetSummary}
              experiments={experiments}
              agentResult={agentResult}
              loadingPrediction={loadingPrediction}
              progressPct={progressPct}
              errorMsg={errorMsg}
              onRunPrediction={handleRunPrediction}
              onScanDataset={handleScanDataset}
              onRunExperiments={handleRunExperiments}
              scanningDataset={scanningDataset}
              runningExperiment={runningExperiment}
              experimentMessage={experimentMessage}
            />
          )}
          {page === 'models' && (
            <ModelsPage
              models={models}
              runtime={runtime}
              selectedAppliance={selectedAppliance}
              onSelectAppliance={setSelectedAppliance}
              selectedModel={selectedModel}
              onSelectModel={setSelectedModel}
              onTrain={handleTrain}
              trainingProgress={trainingProgress}
              datasetSummary={datasetSummary}
              onScanDataset={handleScanDataset}
              scanningDataset={scanningDataset}
            />
          )}
          {page === 'about' && <AboutPage />}
          {page === 'settings' && (
            <SettingsPage
              settings={settings}
              models={models}
              onSaveSettings={handleSaveSettings}
              backendConnected={backendConnected}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
