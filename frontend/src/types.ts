export type SeverityLevel = "NORMAL" | "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";

export interface ScenarioInfo {
  scenario_id: string;
  instance_id: string;
  well_id: string;
  event_class: number;
  event_key: string;
  event_name_pt: string;
  severity: SeverityLevel;
  source: string;
  is_open_world_demo: boolean;
  badge: string;
}

export interface TelemetryPoint {
  timestamp: string;
  p_pdg_mpa: number | null;
  p_tpt_mpa: number | null;
  p_mon_ckp_mpa: number | null;
  t_tpt_c: number | null;
  t_ckp_c: number | null;
  aber_ckp_pct: number | null;
  qgl_m3s: number | null;
  estado_dhsv: number | null;
  is_transient?: boolean;
  alarm_confirmed?: boolean;
}

export interface SensorIntegrityStatus {
  frozen_continuous_sensors: string[];
  high_missing_sensors: string[];
  is_telemetry_reliable: boolean;
  notes: string;
}

export interface FeatureContribution {
  sensor: string;
  feature_name: string;
  shap_value: number;
  current_value: number | null;
  delta_in_window: number | null;
}

export interface DetectionResult {
  well_id: string;
  window_start: string;
  window_end: string;
  predicted_class: number;
  event_key: string;
  confidence: number;
  entropy: number;
  is_open_world_unknown: boolean;
  alarm_confirmed: boolean;
  sensor_integrity: SensorIntegrityStatus;
  top_drivers: FeatureContribution[];
}

export interface SOPCitation {
  doc_id: string;
  section: string;
  excerpt: string;
}

export interface CopilotDiagnosis {
  well_id: string;
  timestamp: string;
  event_class: number | null;
  event_name_pt: string;
  severity: SeverityLevel;
  instrumentation_valid: boolean;
  summary: string;
  supporting_variables: string[];
  recommended_actions: string[];
  safety_warnings: string[];
  citations: SOPCitation[];
}

export interface TickPayload {
  window_index: number;
  total_windows: number;
  instance_id: string;
  well_id: string;
  elapsed_sim_seconds: number;
  ground_truth: {
    raw_label: number | null;
    base_class: number | null;
    is_transient: boolean;
  };
  telemetry_point: TelemetryPoint;
  detection: DetectionResult;
  alarm_state: {
    is_alarm_active: boolean;
    alarm_confirmed: boolean;
    reason: string;
  };
  diagnosis: CopilotDiagnosis | null;
}

export interface SOPClause {
  section: string;
  section_title: string;
  excerpt: string;
  primary_tags: string[];
}

export interface SOPDetail {
  doc_id: string;
  event_class: number | null;
  event_key: string;
  domain: string;
  source_file: string;
  raw_markdown: string;
  clauses: SOPClause[];
}
