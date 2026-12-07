import type { AgentRunResult, ApplianceState, DatasetSample, ModelInfo, RuntimeSettings } from '../types';

const BASE_KEY = 'neurohome_backend_url';

export function getBackendBaseUrl(): string {
  const saved = localStorage.getItem(BASE_KEY);
  if (saved) return saved.replace(/\/+$/, '');
  return '';
}

export function setBackendBaseUrl(url: string): void {
  if (!url.trim()) {
    localStorage.removeItem(BASE_KEY);
  } else {
    localStorage.setItem(BASE_KEY, url.trim().replace(/\/+$/, ''));
  }
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const base = getBackendBaseUrl();
  const res = await fetch(`${base}${path}`, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => apiFetch<{ status: string; service: string; runtime: Record<string, unknown>; dataset_root: string; dataset_exists: boolean }>('/api/health'),
  datasetSummary: () => apiFetch<Record<string, unknown>>('/api/dataset/summary'),
  scanDataset: (verifyAll = false) =>
    apiFetch<Record<string, unknown>>('/api/dataset/scan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ verify_all_files: verifyAll }),
    }),
  datasetSamples: (appliance?: string) =>
    apiFetch<{ samples: Record<string, DatasetSample[]> }>(
      `/api/dataset/samples${appliance ? `?appliance=${encodeURIComponent(appliance)}` : ''}`,
    ),
  models: () => apiFetch<{ runtime: Record<string, unknown>; models: ModelInfo[] }>('/api/models'),
  trainModel: (payload: {
    appliance: string;
    model_name?: string;
    epochs: number;
    debug_mode: boolean;
    split_mode?: string;
  }) =>
    apiFetch<{ status: string; job_id: string }>('/api/models/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...payload, run_in_background: true }),
    }),
  jobStatus: (jobId: string) =>
    apiFetch<{ job_id: string; status: string; progress: number; message: string; result: unknown; error: string | null }>(
      `/api/jobs/${encodeURIComponent(jobId)}`,
    ),
  appliances: () => apiFetch<{ appliances: ApplianceState[]; command_history: Record<string, unknown>[] }>('/api/appliances'),
  manualCommand: (payload: {
    appliance: string;
    command_code: string;
    confidence: number;
    stability_score: number;
    user_confirmed: boolean;
  }) =>
    apiFetch<{ executed: boolean; reason: string; safety_decision: string; appliances: ApplianceState[] }>(
      '/api/appliances/command',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
    ),
  runAgent: async (opts: {
    appliance: string;
    model_name: string;
    file?: File | null;
    sample_file_path?: string | null;
    block_index?: number;
    user_confirmed?: boolean;
  }): Promise<AgentRunResult> => {
    const fd = new FormData();
    fd.append('appliance', opts.appliance);
    fd.append('model_name', opts.model_name);
    fd.append('block_index', String(opts.block_index ?? 0));
    fd.append('user_confirmed', String(Boolean(opts.user_confirmed)));
    if (opts.file) {
      fd.append('file', opts.file);
    } else if (opts.sample_file_path) {
      fd.append('sample_file_path', opts.sample_file_path);
    }
    return apiFetch<AgentRunResult>('/api/agent/run', { method: 'POST', body: fd });
  },
  experiments: () => apiFetch<{ experiments: Record<string, unknown>[] }>('/api/experiments'),
  runExperiments: (payload: { appliance: string; epochs: number; debug_mode: boolean }) =>
    apiFetch<{ status: string; job_id: string }>('/api/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...payload, run_in_background: true }),
    }),
  results: () => apiFetch<Record<string, unknown>>('/api/results'),
  getSettings: () => apiFetch<RuntimeSettings>('/api/settings'),
  updateSettings: (patch: Partial<RuntimeSettings>) =>
    apiFetch<RuntimeSettings>('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }),
};
