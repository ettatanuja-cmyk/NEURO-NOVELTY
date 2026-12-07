import React, { useState } from 'react';
import { BrainCircuit, Database, Play, RefreshCw } from 'lucide-react';
import { APPLIANCE_META } from '../components/ApplianceArt';
import type { ModelInfo } from '../types';

interface Props {
  models: ModelInfo[];
  runtime: Record<string, unknown> | null;
  selectedAppliance: string;
  onSelectAppliance: (app: string) => void;
  selectedModel: string;
  onSelectModel: (m: string) => void;
  onTrain: (opts: { appliance: string; modelName?: string; epochs: number; debugMode: boolean }) => Promise<void>;
  trainingProgress: { active: boolean; progress: number; message: string } | null;
  datasetSummary: Record<string, unknown> | null;
  onScanDataset: () => Promise<void>;
  scanningDataset: boolean;
}

export const ModelsPage: React.FC<Props> = ({
  models,
  runtime,
  selectedAppliance,
  onSelectAppliance,
  selectedModel,
  onSelectModel,
  onTrain,
  trainingProgress,
  datasetSummary,
  onScanDataset,
  scanningDataset,
}) => {
  const [epochs, setEpochs] = useState(16);
  const [debugMode, setDebugMode] = useState(false);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="card">
        <div className="card-title">
          <BrainCircuit size={18} color="#38bdf8" />
          Deep Learning EEG Models & Training
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'flex-end' }}>
          <div style={{ minWidth: 200 }}>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>Appliance Dataset</label>
            <select className="select-field" value={selectedAppliance} onChange={(e) => onSelectAppliance(e.target.value)}>
              {Object.entries(APPLIANCE_META).map(([k, v]) => (
                <option key={k} value={k}>
                  {v.displayName}
                </option>
              ))}
            </select>
          </div>
          <div style={{ width: 110 }}>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>Epochs</label>
            <input
              type="number"
              className="input-field"
              min={1}
              max={100}
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value) || 8)}
            />
          </div>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, cursor: 'pointer', paddingBottom: 10 }}>
            <input type="checkbox" checked={debugMode} onChange={(e) => setDebugMode(e.target.checked)} />
            Fast Debug Mode (subset of subjects/files)
          </label>
          <button
            type="button"
            className="btn btn-primary"
            disabled={Boolean(trainingProgress?.active)}
            onClick={() => onTrain({ appliance: selectedAppliance, epochs, debugMode })}
          >
            <Play size={15} />
            Train All 5 Models ({APPLIANCE_META[selectedAppliance].displayName})
          </button>
        </div>

        {runtime && (
          <div style={{ marginTop: 12, fontSize: 12, color: '#94a3b8' }}>
            Runtime Engine: <strong style={{ color: '#38bdf8' }}>{String(runtime.runtime_engine)}</strong>
            {runtime.torch_error ? ` — Note: ${String(runtime.torch_error)}` : ''}
          </div>
        )}

        {trainingProgress && (
          <div style={{ marginTop: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: '#cbd5e1', marginBottom: 6 }}>
              <span>{trainingProgress.message}</span>
              <span>{Math.round(trainingProgress.progress * 100)}%</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${trainingProgress.progress * 100}%` }} />
            </div>
          </div>
        )}
      </div>

      {/* Model Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 16 }}>
        {models.map((m) => {
          const st = m.appliances?.[selectedAppliance];
          const isActive = selectedModel === m.model_name;
          return (
            <div
              key={m.model_name}
              className="card"
              style={{
                borderColor: isActive ? '#38bdf8' : 'rgba(59,130,246,0.18)',
                display: 'flex',
                flexDirection: 'column',
                gap: 10,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ fontSize: 16 }}>{m.display_name}</strong>
                <span className={`pill ${st?.trained ? 'pill-green' : 'pill-grey'}`}>
                  {st?.trained ? 'Trained' : 'Not Trained'}
                </span>
              </div>
              <div style={{ fontSize: 12, color: '#38bdf8' }}>{m.architecture}</div>
              <div style={{ fontSize: 13, color: '#94a3b8', lineHeight: 1.45 }}>{m.description}</div>

              {st?.metrics ? (
                <div style={{ background: '#0b1222', borderRadius: 10, padding: 10, fontSize: 12, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                  <div>Cmd Acc: <strong>{st.metrics.command_accuracy !== null ? `${(st.metrics.command_accuracy * 100).toFixed(1)}%` : 'N/A'}</strong></div>
                  <div>Cmd F1: <strong>{st.metrics.command_f1 !== null ? `${(st.metrics.command_f1 * 100).toFixed(1)}%` : 'N/A'}</strong></div>
                  <div>Epoch Acc: <strong>{st.metrics.epoch_accuracy !== null ? `${(st.metrics.epoch_accuracy * 100).toFixed(1)}%` : 'N/A'}</strong></div>
                  <div>Train Time: <strong>{st.metrics.training_time_sec ?? 'N/A'}s</strong></div>
                </div>
              ) : (
                <div style={{ fontSize: 12, color: '#64748b' }}>Metrics: Not available yet</div>
              )}

              <div style={{ display: 'flex', gap: 8, marginTop: 'auto', paddingTop: 6 }}>
                <button
                  type="button"
                  className={`btn ${isActive ? 'btn-primary' : 'btn-secondary'}`}
                  style={{ flex: 1, padding: '8px 12px', fontSize: 13 }}
                  onClick={() => onSelectModel(m.model_name)}
                >
                  {isActive ? 'Active Model' : 'Use Model'}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ padding: '8px 12px', fontSize: 13 }}
                  disabled={Boolean(trainingProgress?.active)}
                  onClick={() => onTrain({ appliance: selectedAppliance, modelName: m.model_name, epochs, debugMode })}
                >
                  Train
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {/* Model Comparison Table */}
      <div className="card">
        <div className="card-title">Model Comparison ({APPLIANCE_META[selectedAppliance].displayName})</div>
        <div style={{ overflowX: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Status</th>
                <th>Engine</th>
                <th>Command Acc</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>Inference (ms)</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const st = m.appliances?.[selectedAppliance];
                const met = st?.metrics;
                return (
                  <tr key={m.model_name}>
                    <td><strong>{m.display_name}</strong></td>
                    <td>{st?.trained ? (st.debug_mode ? 'Trained (Debug)' : 'Trained') : 'Not trained'}</td>
                    <td>{st?.runtime_engine ?? 'Not available'}</td>
                    <td>{met?.command_accuracy !== null && met?.command_accuracy !== undefined ? `${(met.command_accuracy * 100).toFixed(2)}%` : 'Not available'}</td>
                    <td>{met?.command_precision !== null && met?.command_precision !== undefined ? `${(met.command_precision * 100).toFixed(2)}%` : 'Not available'}</td>
                    <td>{met?.command_recall !== null && met?.command_recall !== undefined ? `${(met.command_recall * 100).toFixed(2)}%` : 'Not available'}</td>
                    <td>{met?.command_f1 !== null && met?.command_f1 !== undefined ? `${(met.command_f1 * 100).toFixed(2)}%` : 'Not available'}</td>
                    <td>{met?.inference_time_ms ?? 'Not available'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Dataset Summary */}
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
          <div className="card-title" style={{ margin: 0 }}>
            <Database size={18} color="#38bdf8" />
            Dataset Inspection Summary
          </div>
          <button type="button" className="btn btn-secondary" onClick={onScanDataset} disabled={scanningDataset}>
            <RefreshCw size={15} />
            {scanningDataset ? 'Scanning...' : 'Full Dataset Scan'}
          </button>
        </div>
        {datasetSummary ? (
          <div style={{ fontSize: 13, color: '#cbd5e1', lineHeight: 1.7 }}>
            <div>
              Total Participants: <strong>{String(datasetSummary.total_participants)}</strong> | Appliance Experiments:{' '}
              <strong>{String(datasetSummary.num_appliance_experiments)}</strong> | Total Files:{' '}
              <strong>{String(datasetSummary.total_files)}</strong> | Valid EEG Files:{' '}
              <strong>{String(datasetSummary.valid_eeg_files)}</strong> | Errors/Unsupported:{' '}
              <strong>{String(Number(datasetSummary.error_files_count ?? 0) + Number(datasetSummary.unsupported_files_count ?? 0))}</strong>
            </div>
            <div>
              Sampling Rate: <strong>{String(datasetSummary.sampling_frequency_hz)} Hz</strong> (Downsampled:{' '}
              <strong>{String(datasetSummary.downsampled_frequency_hz)} Hz</strong>) | Root: <code>{String(datasetSummary.dataset_root)}</code>
            </div>
          </div>
        ) : (
          <div style={{ color: '#94a3b8', fontSize: 13 }}>Not available</div>
        )}
      </div>
    </div>
  );
};
