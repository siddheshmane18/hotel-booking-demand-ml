export interface BookingInput {
  hotel: "Resort Hotel" | "City Hotel";
  lead_time: number;
  arrival_date_month: string;
  stays_in_weekend_nights: number;
  stays_in_week_nights: number;
  adults: number;
  children: number;
  babies: number;
  meal: string;
  market_segment: string;
  distribution_channel: string;
  reserved_room_type: string;
}

export interface MetricSummary {
  mae?: number;
  rmse?: number;
  r2?: number;
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  roc_auc?: number;
  average_precision?: number;
  confusion_matrix?: number[][];
  silhouette_score?: number;
  davies_bouldin_score?: number;
}

export interface ModelDetail {
  model_name: string;
  task: "regression" | "classification" | "clustering";
  training_row_count: number;
  chosen_parameters: Record<string, any>;
  cv_mae_mean?: number;
  cv_mae_std?: number;
  cv_mean_ap?: number;
  cv_std_ap?: number;
  holdout_metrics: MetricSummary;
  training_time_sec: number;
  prediction_latency_ms: number;
  strengths: string;
  limitations: string;
  score_type?: string;
  no_tuning_grid_explanation?: string;
  gaussian_assumption_discussion?: string;
  scaling_considerations?: string;
  degree_comparison?: Record<string, { mean_mae: number; std_mae: number }>;
  cluster_sizes?: Record<string, { count: number; percentage: number }>;
  cluster_profiles?: Record<string, Record<string, number>>;
  cluster_names?: Record<string, string>;
  k_selection_curve?: Array<{
    k: number;
    silhouette_score: number;
    davies_bouldin_score: number;
    inertia: number;
  }>;
}

export interface MasterMetrics {
  metadata: {
    project_name: string;
    model_version: string;
    trained_at: string;
    random_seed: number;
    dataset_fingerprint_sha256: string;
    total_execution_time_sec: number;
    environment: {
      python_version: string;
      platform: string;
    };
  };
  validation_report: {
    dataset_fingerprint_sha256: string;
    row_count: number;
    column_count: number;
    columns: string[];
    missing_values: Record<string, number>;
    cancellation_distribution: Record<string, number>;
    cancellation_rate: number;
    hotel_distribution: Record<string, number>;
    duplicate_rows_count: number;
    duplicate_rows_explanation: string;
    adr_summary: {
      min: number;
      max: number;
      zero_adr_count: number;
      negative_adr_count: number;
      extreme_outlier_adr_count: number;
      handling: string;
    };
    two_hotel_scope: {
      "Resort Hotel": string;
      "City Hotel": string;
      observation: string;
    };
    row_representation: string;
  };
  eda_summary: Record<string, {
    mean: number;
    std: number;
    median: number;
    iqr: number;
    min: number;
    max: number;
  }>;
  cancellation_proportions: Record<string, Array<{
    total_count: number;
    cancellation_rate: number;
    [key: string]: any;
  }>>;
  eda_observations: string[];
  models: Record<string, ModelDetail>;
}

export interface ChartDataPayload {
  adr_actual_vs_predicted: {
    actual_adr: number[];
    predictions: Record<string, number[]>;
  };
  classification_curves: Record<string, {
    roc_curve: Array<{ x: number; y: number }>;
    pr_curve: Array<{ x: number; y: number }>;
  }>;
  clustering: {
    k_selection: Array<{
      k: number;
      silhouette_score: number;
      davies_bouldin_score: number;
      inertia: number;
    }>;
    cluster_profiles: Array<{
      cluster_id: number;
      name: string;
      size_count: number;
      size_pct: number;
      lead_time: number;
      total_nights: number;
      weekend_share: number;
      party_size: number;
    }>;
  };
}

export interface LivePredictionResponse {
  input_booking: BookingInput;
  adr_predictions: {
    predictions: Array<{
      model_id: string;
      model_name: string;
      predicted_adr: number;
      description: string;
    }>;
    baseline_median_adr: number;
  };
  cancellation_predictions: {
    predictions: Array<{
      model_id: string;
      model_name: string;
      predicted_class: number;
      predicted_label: string;
      score: number;
      score_type: "probability" | "decision_score";
      cancellation_risk: "Low" | "Moderate" | "High";
    }>;
  };
  segment_prediction: {
    cluster_id: number;
    cluster_name: string;
    cluster_share_pct: number;
    cluster_profile_medians: Record<string, number>;
    booking_features: Record<string, number>;
  };
  metadata: {
    model_version: string;
    dataset_fingerprint: string;
    prediction_timestamp: string;
  };
}
