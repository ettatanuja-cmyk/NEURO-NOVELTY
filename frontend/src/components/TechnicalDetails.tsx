import React, { useState } from 'react';
import { ChevronDown, ChevronRight, Database, FlaskConical, Play, RefreshCw } from 'lucide-react';
import type { AgentRunResult, ModelInfo } from '../types';

interface Props {
  selectedAppliance: string;
  selectedModel: string;
  agentResult: AgentRunResult | null;
  models: ModelInfo[];
  datasetSummary: Record<string, unknown> | null;
  experiments: Record<string, unknown>[];
  onScanDataset: () => Promise<void>;
  onRunExperiments: () => Promise<void>;
  scanningDataset: boolean;
  runningExperiment: boolean;
  experimentMessage: string | null;
}

const valOrNA = (v: unknown): string => {
  if (v === null || v === undefined || v === '') return 'Not available';
  if (typeof v === 'number') return Number.isFinite(v) ? String(v) : 'Not available';
  return String(v);
};

export const TechnicalDetails: React.FC<Props> = ({
  selectedAppliance,
  selectedModel,
  agentResult,
  models,
  datasetSummary,
  experiments,
  onScanDataset,
  onRunExperiments,
  scanningDataset,
  runningExperiment,
  experimentMessage,
}) => {
  const [expanded, setExpanded] = useState(false);
  const [activeTab, setActiveTab] = useState<'processing' | 'model' | 'prediction' | 'agent' | 'experiments' | 'dataset'>('processing');

  const modelObj = models.find((m) => m.model_name === selectedModel);
  const appModelStatus = modelObj?.appliances?.[selectedAppliance];
  const pred = agentResult?.prediction ?? null;
  const dsApp = (datasetSummary?.appliances as Record<string, Record<string, unknown>> | undefined)?.[selectedAppliance];

  return (
    <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        style={{
          width: '100%',
          background: 'transparent',
          border: 'none',
          color: '#f8fafc',
          padding: '18px 22px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          cursor: 'pointer',
          fontSize: 16,
          fontWeight: 600,
        }}
      >
        <span style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          {expanded ? <ChevronDown size={18} color="#38bdf8" /> : <ChevronRight size={18} color="#38bdf8" />}
          Technical Details
          <span style={{ fontSize: 12, color: '#94a3b8', fontWeight: 400 }}>
            (EEG Processing, Models, Dynamic Stopping, Agent Trace, Dataset & Experiments)
          </span>
        </span>
        <span className="pill pill-blue">{expanded ? 'Collapse' : 'Expand'}</span>
      </button>

      {expanded && (
        <div style={{ borderTop: '1px solid rgba(59,130,246,0.18)', padding: '18px 22px 24px' }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 18 }}>
            {[
              { id: 'processing', label: 'EEG Processing' },
              { id: 'model', label: 'Model Information' },
              { id: 'prediction', label: 'Prediction Analysis' },
              { id: 'agent', label: 'Agentic AI Information' },
              { id: 'experiments', label: 'Experimental Results' },
              { id: 'dataset', label: 'Dataset Report' },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setActiveTab(t.id as typeof activeTab)}
                className={`btn ${activeTab === t.id ? 'btn-primary' : 'btn-secondary'}`}
                style={{ padding: '8px 14px', fontSize: 13 }}
              >
                {t.label}
              </button>
            ))}
          </div>

          {activeTab === 'processing' && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 12 }}>
              <InfoItem label="Sampling Frequency" value={dsApp ? `${dsApp.sampling_frequency_hz} Hz (downsampled to ${dsApp.downsampled_frequency_hz} Hz)` : '500 Hz -> 125 Hz'} />
              <InfoItem label="EEG Channels" value={pred?.preprocessing_info?.channels ?? (dsApp ? JSON.stringify(dsApp.channels_observed) : 'Not available')} />
              <InfoItem label="Bandpass Filter" value={pred?.preprocessing_info?.bandpass_hz ? `${(pred.preprocessing_info.bandpass_hz as number[]).join(' - ')} Hz` : '1.0 - 15.0 Hz'} />
              <InfoItem label="Epoch Duration" value="800 ms (-200 ms baseline to +600 ms)" />
              <InfoItem label="Preprocessing Status" value={pred ? `Completed (${valOrNA(pred.preprocessing_info?.loader_used)})` : 'Not available'} />
              <InfoItem label="Input Mode" value={pred ? pred.input_mode : 'Offline EEG replay'} />
            </div>
          )}

          {activeTab === 'model' && (
            <div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12, marginBottom: 16 }}>
                <InfoItem label="Selected Model" value={modelObj?.display_name ?? selectedModel} />
                <InfoItem label="Training Status" value={appModelStatus?.trained ? `Trained (${appModelStatus.runtime_engine ?? 'unknown'})` : 'Not trained'} />
                <InfoItem label="Command Accuracy" value={appModelStatus?.metrics?.command_accuracy !== null && appModelStatus?.metrics?.command_accuracy !== undefined ? `${(appModelStatus.metrics.command_accuracy * 100).toFixed(2)}%` : 'Not available'} />
                <InfoItem label="Precision" value={appModelStatus?.metrics?.command_precision !== null && appModelStatus?.metrics?.command_precision !== undefined ? `${(appModelStatus.metrics.command_precision * 100).toFixed(2)}%` : 'Not available'} />
                <InfoItem label="Recall" value={appModelStatus?.metrics?.command_recall !== null && appModelStatus?.metrics?.command_recall !== undefined ? `${(appModelStatus.metrics.command_recall * 100).toFixed(2)}%` : 'Not available'} />
                <InfoItem label="F1-Score" value={appModelStatus?.metrics?.command_f1 !== null && appModelStatus?.metrics?.command_f1 !== undefined ? `${(appModelStatus.metrics.command_f1 * 100).toFixed(2)}%` : 'Not available'} />
              </div>
              {appModelStatus?.metrics?.confusion_matrix && (
                <div>
                  <div style={{ fontSize: 13, color: '#94a3b8', marginBottom: 8 }}>Confusion Matrix (Held-out Test Blocks)</div>
                  <div style={{ display: 'inline-block', background: '#0b1222', padding: 12, borderRadius: 10, border: '1px solid rgba(148,163,184,0.2)' }}>
                    {appModelStatus.metrics.confusion_matrix.map((row, ri) => (
                      <div key={ri} style={{ display: 'flex', gap: 8, marginBottom: 4 }}>
                        {row.map((cell, ci) => (
                          <span
                            key={ci}
                            style={{
                              minWidth: 38,
                              padding: '4px 6px',
                              textAlign: 'center',
                              borderRadius: 6,
                              background: ri === ci ? 'rgba(34,197,94,0.22)' : 'rgba(148,163,184,0.1)',
                              fontSize: 12,
                            }}
                          >
                            {cell}
                          </span>
                        ))}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {activeTab === 'prediction' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
                <InfoItem label="Predicted Class" value={pred ? pred.predicted_command : 'Not available'} />
                <InfoItem label="Calibrated Confidence" value={pred ? `${(pred.confidence * 100).toFixed(2)}% (${pred.confidence_category})` : 'Not available'} />
                <InfoItem label="Entropy" value={pred ? valOrNA(pred.entropy) : 'Not available'} />
                <InfoItem label="Conformal Prediction Set" value={pred ? pred.conformal_set.join(', ') : 'Not available'} />
                <InfoItem label="Prediction Stability" value={pred ? `${(pred.stability_score * 100).toFixed(1)}%` : 'Not available'} />
                <InfoItem label="Trials Used" value={pred ? `${pred.trials_used} / ${pred.max_trials_available}` : 'Not available'} />
                <InfoItem label="Prediction Latency" value={pred ? `${pred.latency_ms} ms` : 'Not available'} />
                <InfoItem label="Stopping Decision" value={pred ? pred.stopping_decision : 'Not available'} />
              </div>

              {pred?.trial_progression && pred.trial_progression.length > 0 && (
                <div style={{ overflowX: 'auto' }}>
                  <div style={{ fontSize: 13, color: '#94a3b8', marginBottom: 6 }}>Dynamic Stopping Trial Progression</div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Trial Group</th>
                        <th>Predicted Stimulus</th>
                        <th>Confidence</th>
                        <th>Stability</th>
                        <th>Decision</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pred.trial_progression.map((step) => (
                        <tr key={step.trial_group}>
                          <td>{step.trial_group}</td>
                          <td>Stimulus {step.predicted_stimulus}</td>
                          <td>{(step.confidence * 100).toFixed(2)}%</td>
                          <td>{(step.stability_score * 100).toFixed(1)}%</td>
                          <td>{step.decision}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {activeTab === 'agent' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 12 }}>
                <InfoItem label="Agent Status" value={agentResult ? `${agentResult.agent_status} (${agentResult.mode})` : 'Not available'} />
                <InfoItem label="Current Goal" value={agentResult ? agentResult.goal : 'Not available'} />
                <InfoItem label="Risk Assessment" value={agentResult ? `${agentResult.risk_assessment.risk_level} (score ${agentResult.risk_assessment.risk_score})` : 'Not available'} />
                <InfoItem label="Safety Validation" value={agentResult ? `${agentResult.safety_decision.decision} (approved=${String(agentResult.safety_decision.approved)})` : 'Not available'} />
                <InfoItem label="Execution Result" value={agentResult ? `executed=${String(Boolean(agentResult.execution_result?.executed))}` : 'Not available'} />
                <InfoItem label="Reflection Result" value={agentResult ? `${agentResult.reflection.reflection_status}: ${agentResult.reflection.lesson}` : 'Not available'} />
              </div>

              {agentResult?.tools_called && agentResult.tools_called.length > 0 && (
                <div style={{ overflowX: 'auto' }}>
                  <div style={{ fontSize: 13, color: '#94a3b8', marginBottom: 6 }}>Agent Tool Call Trace ({agentResult.tools_called.length} tools invoked)</div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Tool Name</th>
                        <th>Status</th>
                        <th>Result Summary</th>
                      </tr>
                    </thead>
                    <tbody>
                      {agentResult.tools_called.map((tc) => (
                        <tr key={tc.step_index}>
                          <td>{tc.step_index}</td>
                          <td style={{ fontFamily: 'monospace', color: '#38bdf8' }}>{tc.tool_name}</td>
                          <td>{tc.status}</td>
                          <td style={{ maxWidth: 520, wordBreak: 'break-word', color: '#cbd5e1' }}>{JSON.stringify(tc.result)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {activeTab === 'experiments' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12 }}>
                <div style={{ fontSize: 13, color: '#94a3b8' }}>
                  Run Experiments A (Baseline), B (Confidence Gating), C (Dynamic Stopping), and D (Complete NeuroHome) for <strong>{selectedAppliance}</strong>.
                </div>
                <button type="button" className="btn btn-primary" onClick={onRunExperiments} disabled={runningExperiment}>
                  <Play size={15} />
                  {runningExperiment ? 'Running Experiments...' : `Run Experiments A-D (${selectedAppliance})`}
                </button>
              </div>
              {experimentMessage && <div className="pill pill-blue">{experimentMessage}</div>}
              {experiments.length === 0 ? (
                <div style={{ color: '#94a3b8', fontSize: 14 }}>Not available — run experiments to populate comparison metrics.</div>
              ) : (
                <div style={{ overflowX: 'auto' }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Experiment</th>
                        <th>Appliance</th>
                        <th>Model</th>
                        <th>Mode</th>
                        <th>Metrics</th>
                      </tr>
                    </thead>
                    <tbody>
                      {experiments.slice(0, 20).map((ex, i) => (
                        <tr key={i}>
                          <td>{String(ex.experiment_name)}</td>
                          <td>{String(ex.appliance)}</td>
                          <td>{String(ex.model_name)}</td>
                          <td>{ex.debug_mode ? 'Debug' : 'Full'}</td>
                          <td style={{ fontFamily: 'monospace', fontSize: 12 }}>{JSON.stringify(ex.metrics)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {activeTab === 'dataset' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#cbd5e1', fontSize: 14 }}>
                  <Database size={16} color="#38bdf8" />
                  <span>Dataset Inspection Report</span>
                </div>
                <button type="button" className="btn btn-secondary" onClick={onScanDataset} disabled={scanningDataset}>
                  <RefreshCw size={15} />
                  {scanningDataset ? 'Scanning .mat files...' : 'Re-Scan Dataset'}
                </button>
              </div>

              {datasetSummary ? (
                <>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 12 }}>
                    <InfoItem label="Participants" value={valOrNA(datasetSummary.total_participants)} />
                    <InfoItem label="Appliance Experiments" value={valOrNA(datasetSummary.num_appliance_experiments)} />
                    <InfoItem label="Total Files" value={valOrNA(datasetSummary.total_files)} />
                    <InfoItem label="Valid EEG Files" value={valOrNA(datasetSummary.valid_eeg_files)} />
                    <InfoItem label="Unsupported / Errors" value={`${valOrNA(datasetSummary.unsupported_files_count)} / ${valOrNA(datasetSummary.error_files_count)}`} />
                    <InfoItem label="Sampling Rate" value={`${valOrNA(datasetSummary.sampling_frequency_hz)} Hz -> ${valOrNA(datasetSummary.downsampled_frequency_hz)} Hz`} />
                  </div>
                  {dsApp && (
                    <div style={{ background: '#0b1222', borderRadius: 12, padding: 14, border: '1px solid rgba(148,163,184,0.16)', fontSize: 13 }}>
                      <div style={{ fontWeight: 600, marginBottom: 6 }}>{selectedAppliance} Dataset Details</div>
                      <div>Participants: {String(dsApp.participants)} | Labeled Blocks: {String(dsApp.labeled_blocks)} | Unlabeled Blocks: {String(dsApp.unlabeled_blocks)}</div>
                      <div>Channels Observed: {JSON.stringify(dsApp.channels_observed)}</div>
                      <div>Trigger Codes Present: {JSON.stringify(dsApp.trigger_codes_present_in_files)}</div>
                      <div style={{ color: '#94a3b8', marginTop: 4 }}>{String(dsApp.paradigm_note)}</div>
                    </div>
                  )}
                </>
              ) : (
                <div style={{ color: '#94a3b8' }}>Not available</div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

const InfoItem: React.FC<{ label: string; value: unknown }> = ({ label, value }) => (
  <div style={{ background: '#0b1222', borderRadius: 12, padding: '12px 14px', border: '1px solid rgba(148,163,184,0.14)' }}>
    <div style={{ fontSize: 11, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: 0.4, marginBottom: 4 }}>{label}</div>
    <div style={{ fontSize: 13, fontWeight: 600, color: '#f1f5f9', wordBreak: 'break-word' }}>{valOrNA(value)}</div>
  </div>
);
