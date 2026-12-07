export interface ApplianceState {
  appliance: string;
  display_name: string;
  current_state: string;
  last_command: string;
  risk_level: string;
  status_indicator: 'active' | 'inactive' | 'blocked' | 'needs_confirmation' | string;
  updated_at: string;
  available_commands: Array<{ stimulus: number; code: string; label: string; target_state: string | null }>;
  possible_states: string[];
  details: Record<string, unknown>;
}

export interface DatasetSample {
  appliance: string;
  subject_id: string;
  filename: string;
  path: string;
  size_kb: string;
  true_stimulus?: number | null;
  true_command?: string | null;
  true_label?: string | null;
}

export interface PredictionData {
  prediction_id: number;
  appliance: string;
  model_name: string;
  runtime_engine: string;
  source_file: string;
  block_index: number;
  total_blocks_in_file: number;
  input_mode: string;
  predicted_stimulus: number;
  predicted_command: string;
  predicted_label: string;
  target_state: string | null;
  true_stimulus: number | null;
  true_command: string | null;
  true_label: string | null;
  confidence: number;
  confidence_category: string;
  prediction_status: string;
  confidence_reason: string;
  entropy: number;
  conformal_set: string[];
  trials_used: number;
  max_trials_available: number;
  stopped_early: boolean;
  stability_score: number;
  stopping_decision: string;
  stopping_reason: string;
  trial_progression: Array<{
    trial_group: number;
    predicted_stimulus: number;
    confidence: number;
    stability_score: number;
    probabilities: number[];
    decision: string;
  }>;
  latency_ms: number;
  probabilities: Record<string, number>;
  preprocessing_info: Record<string, unknown>;
}

export interface AgentRunResult {
  session_id: string;
  agent_status: string;
  mode: string;
  goal: string;
  plan: Array<{ step: string; action: string; rationale: string }>;
  active_tool: string | null;
  tools_called: Array<{
    step_index: number;
    tool_name: string;
    args: Record<string, unknown>;
    result: Record<string, unknown>;
    status: string;
    timestamp: string;
  }>;
  perception: Record<string, unknown>;
  prediction: PredictionData;
  risk_assessment: {
    risk_level: string;
    required_confidence: number;
    required_stability: number;
    requires_confirmation: boolean;
    is_dummy_stimulus: boolean;
    risk_score: number;
    factors: string[];
    explanation: string;
  };
  safety_decision: {
    approved: boolean;
    decision: 'EXECUTE' | 'REQUEST_MORE_DATA' | 'NEED_CONFIRMATION' | 'REJECT' | string;
    requires_confirmation: boolean;
    blocked_by_safety: boolean;
    reason: string;
  };
  execution_result: Record<string, unknown>;
  verification_result: Record<string, unknown>;
  reflection: {
    reflection_status: string;
    verified: boolean;
    should_retry: boolean;
    lesson: string;
    next_action: string;
  };
  agent_decision: 'EXECUTE' | 'REQUEST_MORE_DATA' | 'NEED_CONFIRMATION' | 'REJECT' | string;
  explanation: string;
  memory_context: Array<{ type: string; summary: string; created_at: string }>;
  appliances: ApplianceState[];
}

export interface ModelInfo {
  model_name: string;
  display_name: string;
  architecture: string;
  description: string;
  has_attention: boolean;
  appliances: Record<
    string,
    {
      trained: boolean;
      runtime_engine: string | null;
      debug_mode: boolean | null;
      metrics: {
        command_accuracy: number | null;
        command_precision: number | null;
        command_recall: number | null;
        command_f1: number | null;
        epoch_accuracy: number | null;
        epoch_f1: number | null;
        confusion_matrix: number[][] | null;
        training_time_sec: number | null;
        inference_time_ms: number | null;
      } | null;
    }
  >;
}

export interface RuntimeSettings {
  dataset_root: string;
  sampling_rate_hz: number;
  downsample_rate_hz: number;
  bandpass_low_hz: number;
  bandpass_high_hz: number;
  notch_freq_hz: number;
  apply_notch: boolean;
  baseline_sec: number;
  epoch_post_sec: number;
  artifact_z_threshold: number;
  confidence_high: number;
  confidence_medium: number;
  min_trials: number;
  max_trials: number;
  stability_window: number;
  selected_model: string;
  risk_levels: Record<string, string>;
  high_risk_min_confidence: number;
  medium_risk_min_confidence: number;
  low_risk_min_confidence: number;
  require_confirmation_for_high_risk: boolean;
  llm_provider: string;
  llm_base_url: string;
  llm_model: string;
  llm_enabled: boolean;
}
