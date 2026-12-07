import React, { useState } from 'react';
import { Save, Settings as SettingsIcon } from 'lucide-react';
import { getBackendBaseUrl, setBackendBaseUrl } from '../services/api';
import type { ModelInfo, RuntimeSettings } from '../types';

interface Props {
  settings: RuntimeSettings | null;
  models: ModelInfo[];
  onSaveSettings: (patch: Partial<RuntimeSettings>) => Promise<void>;
  backendConnected: boolean;
}

export const SettingsPage: React.FC<Props> = ({ settings, models, onSaveSettings, backendConnected }) => {
  const [draft, setDraft] = useState<Partial<RuntimeSettings>>(settings ?? {});
  const [backendUrl, setBackendUrl] = useState<string>(getBackendBaseUrl() || 'http://localhost:8000');
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  React.useEffect(() => {
    if (settings) setDraft(settings);
  }, [settings]);

  const handleSave = async () => {
    setBackendBaseUrl(backendUrl === 'http://localhost:8000' ? '' : backendUrl);
    await onSaveSettings({
      confidence_high: Number(draft.confidence_high ?? 0.9),
      confidence_medium: Number(draft.confidence_medium ?? 0.7),
      min_trials: Number(draft.min_trials ?? 2),
      max_trials: Number(draft.max_trials ?? 10),
      selected_model: draft.selected_model ?? 'eegnet',
      high_risk_min_confidence: Number(draft.high_risk_min_confidence ?? 0.92),
      require_confirmation_for_high_risk: Boolean(draft.require_confirmation_for_high_risk ?? true),
      llm_enabled: Boolean(draft.llm_enabled ?? false),
      llm_provider: draft.llm_provider ?? 'none',
      llm_base_url: draft.llm_base_url ?? 'http://localhost:11434',
      llm_model: draft.llm_model ?? 'llama3.1',
    });
    setSavedMsg('Settings saved to backend.');
    setTimeout(() => setSavedMsg(null), 3000);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card">
        <div className="card-title">
          <SettingsIcon size={18} color="#38bdf8" />
          NeuroHome Configuration
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 16 }}>
          <div>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>
              High Confidence Threshold
            </label>
            <input
              type="number"
              step="0.01"
              min="0.5"
              max="0.99"
              className="input-field"
              value={draft.confidence_high ?? 0.9}
              onChange={(e) => setDraft({ ...draft, confidence_high: Number(e.target.value) })}
            />
          </div>

          <div>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>
              Medium Confidence Threshold
            </label>
            <input
              type="number"
              step="0.01"
              min="0.3"
              max="0.95"
              className="input-field"
              value={draft.confidence_medium ?? 0.7}
              onChange={(e) => setDraft({ ...draft, confidence_medium: Number(e.target.value) })}
            />
          </div>

          <div>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>Min Trials (Dynamic Stopping)</label>
            <input
              type="number"
              min="1"
              max="10"
              className="input-field"
              value={draft.min_trials ?? 2}
              onChange={(e) => setDraft({ ...draft, min_trials: Number(e.target.value) })}
            />
          </div>

          <div>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>Max Trials (Dynamic Stopping)</label>
            <input
              type="number"
              min="1"
              max="10"
              className="input-field"
              value={draft.max_trials ?? 10}
              onChange={(e) => setDraft({ ...draft, max_trials: Number(e.target.value) })}
            />
          </div>

          <div>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>High Risk Min Confidence (Door Lock)</label>
            <input
              type="number"
              step="0.01"
              min="0.7"
              max="0.99"
              className="input-field"
              value={draft.high_risk_min_confidence ?? 0.92}
              onChange={(e) => setDraft({ ...draft, high_risk_min_confidence: Number(e.target.value) })}
            />
          </div>

          <div>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>Default EEG Model</label>
            <select
              className="select-field"
              value={draft.selected_model ?? 'eegnet'}
              onChange={(e) => setDraft({ ...draft, selected_model: e.target.value })}
            >
              {models.map((m) => (
                <option key={m.model_name} value={m.model_name}>
                  {m.display_name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>
              Backend Connection ({backendConnected ? 'Connected' : 'Disconnected'})
            </label>
            <input
              type="text"
              className="input-field"
              value={backendUrl}
              onChange={(e) => setBackendUrl(e.target.value)}
            />
          </div>

          <div>
            <label style={{ fontSize: 12, color: '#94a3b8', display: 'block', marginBottom: 4 }}>
              Optional Local LLM Provider (no keys in frontend)
            </label>
            <select
              className="select-field"
              value={draft.llm_provider ?? 'none'}
              onChange={(e) => setDraft({ ...draft, llm_provider: e.target.value, llm_enabled: e.target.value !== 'none' })}
            >
              <option value="none">Offline Rule-Based Fallback</option>
              <option value="ollama">Local Ollama</option>
              <option value="openai_compatible">OpenAI-Compatible Local Server</option>
            </select>
          </div>
        </div>

        <label style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 16, fontSize: 13 }}>
          <input
            type="checkbox"
            checked={Boolean(draft.require_confirmation_for_high_risk ?? true)}
            onChange={(e) => setDraft({ ...draft, require_confirmation_for_high_risk: e.target.checked })}
          />
          Always require explicit user confirmation for High Risk appliances (Door Lock)
        </label>

        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginTop: 18 }}>
          <button type="button" className="btn btn-primary" onClick={handleSave}>
            <Save size={15} />
            Save Settings
          </button>
          {savedMsg && <span className="pill pill-green">{savedMsg}</span>}
        </div>
      </div>
    </div>
  );
};
