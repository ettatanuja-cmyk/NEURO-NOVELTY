import React, { useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  FileUp,
  Play,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
  XCircle,
} from 'lucide-react';
import { APPLIANCE_META, ApplianceArt } from '../components/ApplianceArt';
import { TechnicalDetails } from '../components/TechnicalDetails';
import type { AgentRunResult, ApplianceState, DatasetSample, ModelInfo } from '../types';

interface HomePageProps {
  selectedAppliance: string;
  onSelectAppliance: (app: string) => void;
  selectedModel: string;
  appliances: ApplianceState[];
  samples: Record<string, DatasetSample[]>;
  models: ModelInfo[];
  datasetSummary: Record<string, unknown> | null;
  experiments: Record<string, unknown>[];
  agentResult: AgentRunResult | null;
  loadingPrediction: boolean;
  progressPct: number;
  errorMsg: string | null;
  onRunPrediction: (opts: { file?: File | null; samplePath?: string | null; userConfirmed?: boolean }) => Promise<void>;
  onScanDataset: () => Promise<void>;
  onRunExperiments: () => Promise<void>;
  scanningDataset: boolean;
  runningExperiment: boolean;
  experimentMessage: string | null;
}

const APPLIANCE_ORDER = ['AirConditioner', 'BluetoothSpeaker', 'Doorlock', 'ElectricLight', 'TV'];

export const HomePage: React.FC<HomePageProps> = ({
  selectedAppliance,
  onSelectAppliance,
  selectedModel,
  appliances,
  samples,
  models,
  datasetSummary,
  experiments,
  agentResult,
  loadingPrediction,
  progressPct,
  errorMsg,
  onRunPrediction,
  onScanDataset,
  onRunExperiments,
  scanningDataset,
  runningExperiment,
  experimentMessage,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [selectedSample, setSelectedSample] = useState<DatasetSample | null>(null);
  const [showSamplePicker, setShowSamplePicker] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const appSamples = samples[selectedAppliance] ?? [];
  const activeFileName = uploadedFile?.name ?? selectedSample?.filename ?? null;
  const activeFileSize = uploadedFile
    ? `${(uploadedFile.size / 1024).toFixed(1)} KB`
    : selectedSample
      ? `${selectedSample.size_kb} KB (dataset sample)`
      : null;

  const handleFileSelect = (file: File | undefined | null) => {
    setLocalError(null);
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.mat')) {
      setLocalError('Please select a valid MATLAB (.mat) EEG file.');
      return;
    }
    setUploadedFile(file);
    setSelectedSample(null);
  };

  const handleUseSample = (sample?: DatasetSample) => {
    setLocalError(null);
    const chosen = sample ?? appSamples[0] ?? null;
    if (!chosen) {
      setLocalError(`No sample EEG files found for ${selectedAppliance}.`);
      return;
    }
    setSelectedSample(chosen);
    setUploadedFile(null);
    setShowSamplePicker(false);
  };

  const handleStart = async (userConfirmed = false) => {
    setLocalError(null);
    if (!uploadedFile && !selectedSample) {
      setLocalError('Please upload a .mat EEG file or choose Sample Data first.');
      return;
    }
    await onRunPrediction({
      file: uploadedFile,
      samplePath: selectedSample?.path ?? null,
      userConfirmed,
    });
  };

  const pred = agentResult?.prediction ?? null;
  const decision = agentResult?.agent_decision ?? null;
  const risk = agentResult?.risk_assessment ?? null;

  const selectedMeta = APPLIANCE_META[selectedAppliance];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      {/* 1. Appliance Selection */}
      <section className="card">
        <div className="card-title">1. Choose Smart Home Appliance</div>
        <div className="appliance-grid">
          {APPLIANCE_ORDER.map((appKey) => {
            const meta = APPLIANCE_META[appKey];
            const isSelected = selectedAppliance === appKey;
            return (
              <button
                key={appKey}
                type="button"
                onClick={() => {
                  onSelectAppliance(appKey);
                  setSelectedSample(null);
                  setUploadedFile(null);
                  setShowSamplePicker(false);
                  setLocalError(null);
                }}
                className={`appliance-card ${isSelected ? 'selected' : ''}`}
              >
                {isSelected && (
                  <span
                    className="pill pill-blue"
                    style={{ position: 'absolute', top: 10, right: 10, padding: '2px 8px', fontSize: 11 }}
                  >
                    Selected
                  </span>
                )}
                <div className="appliance-art">
                  <ApplianceArt appliance={appKey} active={isSelected} />
                </div>
                <div style={{ fontWeight: 600, fontSize: 15 }}>{meta.displayName}</div>
                <div style={{ fontSize: 12, color: '#94a3b8' }}>{meta.subtitle}</div>
              </button>
            );
          })}
        </div>
      </section>

      {/* 2. EEG Upload + Prediction / Agent Decision */}
      <section className="two-col">
        {/* Left: EEG Upload Card */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="card-title" style={{ marginBottom: 0 }}>
            <FileUp size={18} color="#38bdf8" />
            2. Upload EEG Recording ({selectedMeta.displayName})
            <span className="pill pill-grey" style={{ marginLeft: 'auto', fontSize: 11 }}>
              Offline EEG Replay
            </span>
          </div>

          <div
            className={`dropzone ${dragging ? 'dragging' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              handleFileSelect(e.dataTransfer.files?.[0]);
            }}
          >
            <Upload size={28} color="#38bdf8" style={{ marginBottom: 8 }} />
            <div style={{ fontSize: 14, fontWeight: 600, marginBottom: 4 }}>
              Drag & drop a MATLAB <code>.mat</code> EEG file here
            </div>
            <div style={{ fontSize: 12, color: '#94a3b8', marginBottom: 14 }}>
              Or upload from your computer / pick a verified dataset sample
            </div>

            <div style={{ display: 'flex', gap: 10, justifyContent: 'center', flexWrap: 'wrap' }}>
              <input
                ref={fileInputRef}
                type="file"
                accept=".mat"
                style={{ display: 'none' }}
                onChange={(e) => handleFileSelect(e.target.files?.[0])}
              />
              <button type="button" className="btn btn-secondary" onClick={() => fileInputRef.current?.click()}>
                <Upload size={15} />
                Upload File
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  if (!selectedSample) handleUseSample();
                  setShowSamplePicker((s) => !s);
                }}
              >
                <Sparkles size={15} />
                Sample Data
              </button>
            </div>
          </div>

          {showSamplePicker && appSamples.length > 0 && (
            <div style={{ background: '#0b1222', borderRadius: 12, padding: 12, border: '1px solid rgba(56,189,248,0.25)' }}>
              <div style={{ fontSize: 12, color: '#94a3b8', marginBottom: 8 }}>
                Select a dataset sample for {selectedMeta.displayName}:
              </div>
              <select
                className="select-field"
                value={selectedSample?.path ?? ''}
                onChange={(e) => {
                  const found = appSamples.find((s) => s.path === e.target.value);
                  if (found) handleUseSample(found);
                }}
              >
                <option value="">-- Choose sample .mat file --</option>
                {appSamples.map((s) => (
                  <option key={s.path} value={s.path}>
                    {s.subject_id} / {s.filename} ({s.size_kb} KB){s.true_command ? ` — Target: ${s.true_command}` : ''}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div
            style={{
              background: '#0b1222',
              borderRadius: 12,
              padding: '12px 14px',
              border: '1px solid rgba(148,163,184,0.16)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 10,
              fontSize: 13,
            }}
          >
            <div>
              <div style={{ color: '#94a3b8', fontSize: 11 }}>Selected File</div>
              <div style={{ fontWeight: 600 }}>{activeFileName ?? 'No file selected'}</div>
            </div>
            <div style={{ textAlign: 'right' }}>
              <div style={{ color: '#94a3b8', fontSize: 11 }}>File Size</div>
              <div style={{ fontWeight: 600 }}>{activeFileSize ?? '--'}</div>
            </div>
          </div>

          {(loadingPrediction || progressPct > 0) && (
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: '#94a3b8', marginBottom: 6 }}>
                <span>{loadingPrediction ? 'Processing EEG, Running Dynamic Stopping & Agent...' : 'Completed'}</span>
                <span>{Math.round(progressPct)}%</span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${progressPct}%` }} />
              </div>
            </div>
          )}

          {(localError || errorMsg) && (
            <div className="pill pill-red" style={{ borderRadius: 10, padding: '10px 12px', justifyContent: 'flex-start' }}>
              <AlertTriangle size={16} />
              <span>{localError ?? errorMsg}</span>
            </div>
          )}

          <button
            type="button"
            className="btn btn-primary"
            style={{ width: '100%', padding: '14px 18px', fontSize: 15, marginTop: 'auto' }}
            disabled={loadingPrediction}
            onClick={() => handleStart(false)}
          >
            <Play size={16} />
            {loadingPrediction ? 'Analyzing EEG Signal...' : 'Start Prediction'}
          </button>
        </div>

        {/* Right: Prediction Result + Agent Decision + Risk Indicator */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="card-title" style={{ marginBottom: 0 }}>
            3. Prediction & Agent Safety Decision — {selectedMeta.displayName}
          </div>

          {/* Large Predicted Command */}
          <div
            style={{
              background: '#0b1222',
              borderRadius: 14,
              padding: '18px 20px',
              border: '1px solid rgba(56,189,248,0.22)',
            }}
          >
            <div style={{ fontSize: 12, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: 0.5 }}>
              Predicted Command
            </div>
            <div style={{ fontSize: 28, fontWeight: 700, color: '#38bdf8', margin: '4px 0 8px' }}>
              {pred ? pred.predicted_label : 'Awaiting EEG Signal'}
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 10, fontSize: 13 }}>
              <div>
                <span style={{ color: '#94a3b8', display: 'block', fontSize: 11 }}>Confidence</span>
                <strong>{pred ? `${(pred.confidence * 100).toFixed(1)}% (${pred.confidence_category})` : '--'}</strong>
              </div>
              <div>
                <span style={{ color: '#94a3b8', display: 'block', fontSize: 11 }}>Trials Used</span>
                <strong>{pred ? `${pred.trials_used} / ${pred.max_trials_available}` : '--'}</strong>
              </div>
              <div>
                <span style={{ color: '#94a3b8', display: 'block', fontSize: 11 }}>Latency</span>
                <strong>{pred ? `${pred.latency_ms} ms` : '--'}</strong>
              </div>
              <div>
                <span style={{ color: '#94a3b8', display: 'block', fontSize: 11 }}>Prediction Status</span>
                <strong>{pred ? pred.prediction_status : '--'}</strong>
              </div>
              <div>
                <span style={{ color: '#94a3b8', display: 'block', fontSize: 11 }}>Entropy</span>
                <strong>{pred ? pred.entropy : '--'}</strong>
              </div>
              <div>
                <span style={{ color: '#94a3b8', display: 'block', fontSize: 11 }}>Conformal Set</span>
                <strong>{pred ? pred.conformal_set.join(', ') : '--'}</strong>
              </div>
            </div>

            {pred?.true_command && (
              <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid rgba(148,163,184,0.16)', fontSize: 13 }}>
                <span style={{ color: '#94a3b8' }}>True Command (from dataset trigger): </span>
                <strong style={{ color: pred.true_command === pred.predicted_command ? '#4ade80' : '#fbbf24' }}>
                  {pred.true_label ?? pred.true_command}
                </strong>
              </div>
            )}
          </div>

          {/* Agent Decision */}
          <div style={{ background: '#0b1222', borderRadius: 14, padding: '14px 16px', border: '1px solid rgba(148,163,184,0.16)' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
              <span style={{ fontSize: 12, color: '#94a3b8', textTransform: 'uppercase' }}>Agent Decision</span>
              <DecisionBadge decision={decision} />
            </div>
            <div style={{ fontSize: 13, color: '#cbd5e1', lineHeight: 1.45 }}>
              {agentResult ? agentResult.explanation : 'Upload or select an EEG sample and click Start Prediction.'}
            </div>

            {decision === 'NEED_CONFIRMATION' && pred && (
              <div style={{ display: 'flex', gap: 10, marginTop: 12 }}>
                <button
                  type="button"
                  className="btn btn-success"
                  disabled={loadingPrediction}
                  onClick={() => handleStart(true)}
                >
                  <CheckCircle2 size={15} />
                  Confirm & Execute ({pred.predicted_command})
                </button>
              </div>
            )}
          </div>

          {/* Risk Indicator */}
          <div style={{ background: '#0b1222', borderRadius: 14, padding: '14px 16px', border: '1px solid rgba(148,163,184,0.16)' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
              <span style={{ fontSize: 12, color: '#94a3b8', textTransform: 'uppercase' }}>Risk Indicator</span>
              <RiskBadge risk={risk?.risk_level ? `${risk.risk_level} RISK` : selectedMeta.risk} />
            </div>
            <div style={{ fontSize: 13, color: '#cbd5e1' }}>
              {risk?.explanation ??
                (selectedAppliance === 'Doorlock'
                  ? 'Door Lock requires higher confidence, stable trials, and explicit user confirmation.'
                  : `${selectedMeta.displayName} safety checks depend on calibrated EEG confidence and stability.`)}
            </div>
          </div>
        </div>
      </section>

      {/* 3. Appliance Status */}
      <section className="card">
        <div className="card-title">4. Simulated Smart Home Appliance Status</div>
        <div className="status-grid">
          {appliances.map((app) => {
            const indicator = app.status_indicator;
            const pillClass =
              indicator === 'active'
                ? 'pill-green'
                : indicator === 'needs_confirmation'
                  ? 'pill-amber'
                  : indicator === 'blocked'
                    ? 'pill-red'
                    : 'pill-grey';

            const statusLabel =
              indicator === 'active'
                ? app.current_state
                : indicator === 'needs_confirmation'
                  ? 'Needs Confirmation'
                  : indicator === 'blocked'
                    ? 'Safety Blocked'
                    : app.current_state;

            return (
              <div key={app.appliance} className="status-tile">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontWeight: 600, fontSize: 14 }}>{app.display_name}</span>
                  <ApplianceArt appliance={app.appliance} active={indicator === 'active'} />
                </div>
                <div>
                  <span className={`pill ${pillClass}`}>{statusLabel}</span>
                </div>
                <div style={{ fontSize: 12, color: '#94a3b8' }}>
                  Last cmd: <strong style={{ color: '#e2e8f0' }}>{app.last_command || 'NONE'}</strong>
                </div>
                {app.appliance === 'AirConditioner' && app.details?.temperature_c !== undefined && (
                  <div style={{ fontSize: 12, color: '#38bdf8' }}>Target Temp: {String(app.details.temperature_c)}°C</div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* 4. Expandable Technical Details (collapsed by default) */}
      <TechnicalDetails
        selectedAppliance={selectedAppliance}
        selectedModel={selectedModel}
        agentResult={agentResult}
        models={models}
        datasetSummary={datasetSummary}
        experiments={experiments}
        onScanDataset={onScanDataset}
        onRunExperiments={onRunExperiments}
        scanningDataset={scanningDataset}
        runningExperiment={runningExperiment}
        experimentMessage={experimentMessage}
      />
    </div>
  );
};

const DecisionBadge: React.FC<{ decision: string | null }> = ({ decision }) => {
  if (!decision) return <span className="pill pill-grey">IDLE</span>;
  if (decision === 'EXECUTE') {
    return (
      <span className="pill pill-green">
        <CheckCircle2 size={13} /> EXECUTE
      </span>
    );
  }
  if (decision === 'NEED_CONFIRMATION') {
    return (
      <span className="pill pill-amber">
        <ShieldAlert size={13} /> NEED CONFIRMATION
      </span>
    );
  }
  if (decision === 'REQUEST_MORE_DATA') {
    return <span className="pill pill-blue">REQUEST MORE DATA</span>;
  }
  return (
    <span className="pill pill-red">
      <XCircle size={13} /> REJECT
    </span>
  );
};

const RiskBadge: React.FC<{ risk: string }> = ({ risk }) => {
  if (risk.includes('HIGH')) {
    return (
      <span className="pill pill-red">
        <ShieldAlert size={13} /> HIGH RISK
      </span>
    );
  }
  if (risk.includes('MEDIUM')) {
    return (
      <span className="pill pill-amber">
        <AlertTriangle size={13} /> MEDIUM RISK
      </span>
    );
  }
  return (
    <span className="pill pill-green">
      <ShieldCheck size={13} /> LOW RISK
    </span>
  );
};
