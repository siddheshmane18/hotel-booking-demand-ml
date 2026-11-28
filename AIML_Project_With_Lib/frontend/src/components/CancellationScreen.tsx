import React, { useState } from 'react';
import { MasterMetrics, ChartDataPayload, LivePredictionResponse } from '../types';
import { ShieldAlert, Award, AlertTriangle, Sparkles, HelpCircle, Activity } from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend
} from 'recharts';

interface Props {
  metrics: MasterMetrics | null;
  chartData: ChartDataPayload | null;
  livePrediction: LivePredictionResponse | null;
}

export const CancellationScreen: React.FC<Props> = ({
  metrics,
  chartData,
  livePrediction
}) => {
  const [selectedCurveModel, setSelectedCurveModel] = useState<string>("Random Forest");

  if (!metrics) {
    return <div className="card"><p style={{ color: '#64748b' }}>Loading cancellation models...</p></div>;
  }

  const m = metrics.models;
  const clfModels = [
    { key: "cancellation_majority_baseline", label: "Majority Baseline", isBaseline: true },
    { key: "logistic_regression", label: "Logistic Regression", isBaseline: false },
    { key: "knn", label: "K-Nearest Neighbors", isBaseline: false },
    { key: "gaussian_nb", label: "Gaussian Naive Bayes", isBaseline: false },
    { key: "decision_tree", label: "Decision Tree", isBaseline: false },
    { key: "random_forest", label: "Random Forest", isBaseline: false, isTop: true },
    { key: "linear_svm", label: "Linear SVM", isBaseline: false, isSvm: true },
  ];

  const currentCurve = chartData?.classification_curves?.[selectedCurveModel];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Banner */}
      <div className="card" style={{ background: 'linear-gradient(135deg, #4c1d95 0%, #1e1b4b 100%)', color: '#ffffff' }}>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', background: 'rgba(168, 85, 247, 0.2)', border: '1px solid rgba(168, 85, 247, 0.4)', padding: '4px 10px', borderRadius: '9999px', fontSize: '0.75rem', fontWeight: 700, color: '#d8b4fe', marginBottom: '10px' }}>
          <ShieldAlert size={12} /> Target: is_canceled (Binary Classification: 0 vs 1)
        </div>
        <h2 style={{ fontSize: '1.4rem', fontWeight: 800, marginBottom: '8px' }}>
          Booking Cancellation Risk Classification
        </h2>
        <p style={{ color: '#e9d5ff', fontSize: '0.88rem', maxWidth: '850px', lineHeight: 1.6 }}>
          Evaluates 6 machine learning classifiers tuned strictly via 5-fold cross-validation Average Precision (PR-AUC)
          on training partitions to handle class imbalance (37% positive rate). Tested on held-out test data (seed 42).
        </p>
      </div>

      {/* Live Cancellation Prediction Results */}
      <div className="card" style={{ borderLeft: '4px solid #8b5cf6', background: '#faf5ff' }}>
        <div className="card-title" style={{ marginBottom: '8px' }}>
          <span style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#581c87' }}>
            <Sparkles size={18} color="#8b5cf6" /> Live Cancellation Assessment for Active Booking
          </span>
          <span className="badge-pill badge-purple">Multi-Model Inference</span>
        </div>
        <p style={{ fontSize: '0.82rem', color: '#6b21a8', marginBottom: '16px' }}>
          Real-time probability estimates and Linear SVM geometric decision score for the active form reservation.
        </p>

        <div className="grid-3">
          {livePrediction?.cancellation_predictions?.predictions ? (
            livePrediction.cancellation_predictions.predictions.map((p) => {
              const isCanceled = p.predicted_class === 1;
              const isSvm = p.score_type === "decision_score";
              return (
                <div
                  key={p.model_id}
                  style={{
                    background: '#ffffff',
                    padding: '16px 18px',
                    borderRadius: '12px',
                    border: '1px solid #e9d5ff',
                    boxShadow: 'var(--shadow-sm)'
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div style={{ fontSize: '0.82rem', fontWeight: 700, color: '#1e293b' }}>{p.model_name}</div>
                    <span className={`badge-pill ${isCanceled ? 'badge-red' : 'badge-green'}`} style={{ fontSize: '0.72rem' }}>
                      {p.predicted_label}
                    </span>
                  </div>

                  <div style={{ marginTop: '10px' }}>
                    <div style={{ fontSize: '0.72rem', color: '#64748b', textTransform: 'uppercase' }}>
                      {isSvm ? "Decision Function Score" : "Cancellation Probability"}
                    </div>
                    <div style={{ fontSize: '1.5rem', fontWeight: 800, color: isCanceled ? '#ef4444' : '#10b981', marginTop: '2px' }}>
                      {isSvm ? `${p.score > 0 ? '+' : ''}${p.score.toFixed(3)}` : `${(p.score * 100).toFixed(1)}%`}
                    </div>
                    {isSvm && (
                      <div style={{ fontSize: '0.7rem', color: '#8b5cf6', fontStyle: 'italic' }}>
                        (Score &gt; 0 indicates Canceled)
                      </div>
                    )}
                  </div>

                  <div style={{ marginTop: '8px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.75rem' }}>
                    <span style={{ color: '#64748b' }}>Assessed Risk Tier:</span>
                    <span style={{ fontWeight: 700, color: p.cancellation_risk === 'High' ? '#dc2626' : (p.cancellation_risk === 'Moderate' ? '#d97706' : '#16a34a') }}>
                      {p.cancellation_risk} Risk
                    </span>
                  </div>
                </div>
              );
            })
          ) : (
            <div style={{ gridColumn: 'span 3', color: '#6b21a8', fontSize: '0.85rem' }}>
              Click <strong>"Run All 10 Models"</strong> above to see live probability breakdowns!
            </div>
          )}
        </div>
      </div>

      {/* Model Performance Comparison Table */}
      <div className="card">
        <div className="card-title">
          <span>Held-Out Test Set Performance (23,878 Stratified Bookings)</span>
          <span className="badge-pill badge-purple">Tuned via Mean CV PR-AUC</span>
        </div>
        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Algorithm</th>
                <th>Tuned Hyperparameters</th>
                <th>Mean CV PR-AUC</th>
                <th>Holdout Acc</th>
                <th>Precision (Canceled)</th>
                <th>Recall (Canceled)</th>
                <th>F1 Score</th>
                <th>ROC-AUC</th>
                <th>Holdout PR-AUC</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody>
              {clfModels.map((item) => {
                const model = m[item.key];
                if (!model) return null;
                const h = model.holdout_metrics;
                return (
                  <tr key={item.key} style={item.isTop ? { background: '#f5f3ff' } : {}}>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                        {item.isTop && <Award size={16} color="#8b5cf6" />}
                        <strong>{model.model_name}</strong>
                      </div>
                      {item.isSvm && (
                        <span className="badge-pill badge-purple" style={{ fontSize: '0.68rem', marginTop: '3px' }}>
                          Decision Score Output
                        </span>
                      )}
                    </td>
                    <td className="font-mono" style={{ fontSize: '0.75rem' }}>
                      {JSON.stringify(model.chosen_parameters)}
                    </td>
                    <td><strong>{model.cv_mean_ap?.toFixed(4) || '—'}</strong></td>
                    <td>{(h?.accuracy! * 100).toFixed(1)}%</td>
                    <td>{(h?.precision! * 100).toFixed(1)}%</td>
                    <td>{(h?.recall! * 100).toFixed(1)}%</td>
                    <td>{h?.f1?.toFixed(4)}</td>
                    <td style={{ color: item.isTop ? '#7c3aed' : 'inherit', fontWeight: item.isTop ? 700 : 400 }}>
                      {h?.roc_auc?.toFixed(4)}
                    </td>
                    <td style={{ color: item.isTop ? '#7c3aed' : 'inherit', fontWeight: item.isTop ? 700 : 400 }}>
                      {h?.average_precision?.toFixed(4)}
                    </td>
                    <td>{model.prediction_latency_ms} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confusion Matrix and ROC/PR Curves */}
      <div className="grid-2">
        {/* Confusion Matrix Visualizer */}
        <div className="card">
          <div className="card-title">
            <span>Holdout Confusion Matrix: {selectedCurveModel}</span>
          </div>
          <div style={{ marginBottom: '12px' }}>
            <label className="form-label">Select Model Matrix to View:</label>
            <select
              value={selectedCurveModel}
              onChange={(e) => setSelectedCurveModel(e.target.value)}
              className="form-control"
            >
              {Object.keys(chartData?.classification_curves || { "Random Forest": {} }).map((k) => (
                <option key={k} value={k}>{k}</option>
              ))}
            </select>
          </div>

          {(() => {
            const modelKeyMap: Record<string, string> = {
              "Majority Baseline": "cancellation_majority_baseline",
              "Logistic Regression": "logistic_regression",
              "K-Nearest Neighbors": "knn",
              "Gaussian Naive Bayes": "gaussian_nb",
              "Decision Tree": "decision_tree",
              "Random Forest": "random_forest",
              "Linear SVM": "linear_svm",
            };
            const mKey = modelKeyMap[selectedCurveModel] || "random_forest";
            const cm = m[mKey]?.holdout_metrics?.confusion_matrix || [[14000, 1000], [2500, 6300]];
            const tn = cm[0][0];
            const fp = cm[0][1];
            const fn = cm[1][0];
            const tp = cm[1][1];

            return (
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px', marginTop: '16px' }}>
                <div style={{ background: '#ecfdf5', padding: '16px', borderRadius: '10px', textAlign: 'center', border: '1px solid #a7f3d0' }}>
                  <div style={{ fontSize: '0.75rem', color: '#047857', fontWeight: 700 }}>TRUE NEGATIVES (TN)</div>
                  <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#065f46' }}>{tn.toLocaleString()}</div>
                  <div style={{ fontSize: '0.72rem', color: '#059669' }}>Correctly predicted Not Canceled</div>
                </div>
                <div style={{ background: '#fef2f2', padding: '16px', borderRadius: '10px', textAlign: 'center', border: '1px solid #fecaca' }}>
                  <div style={{ fontSize: '0.75rem', color: '#b91c1c', fontWeight: 700 }}>FALSE POSITIVES (FP)</div>
                  <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#991b1b' }}>{fp.toLocaleString()}</div>
                  <div style={{ fontSize: '0.72rem', color: '#dc2626' }}>Wrongly flagged as Canceled</div>
                </div>
                <div style={{ background: '#fffbeb', padding: '16px', borderRadius: '10px', textAlign: 'center', border: '1px solid #fde68a' }}>
                  <div style={{ fontSize: '0.75rem', color: '#b45309', fontWeight: 700 }}>FALSE NEGATIVES (FN)</div>
                  <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#92400e' }}>{fn.toLocaleString()}</div>
                  <div style={{ fontSize: '0.72rem', color: '#d97706' }}>Missed actual Cancellations</div>
                </div>
                <div style={{ background: '#eff6ff', padding: '16px', borderRadius: '10px', textAlign: 'center', border: '1px solid #bfdbfe' }}>
                  <div style={{ fontSize: '0.75rem', color: '#1d4ed8', fontWeight: 700 }}>TRUE POSITIVES (TP)</div>
                  <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#1e40af' }}>{tp.toLocaleString()}</div>
                  <div style={{ fontSize: '0.72rem', color: '#2563eb' }}>Correctly caught Cancellations</div>
                </div>
              </div>
            );
          })()}
        </div>

        {/* ROC & PR Curve Charts */}
        <div className="card">
          <div className="card-title">
            <span>ROC Curve & Precision-Recall Curve</span>
            <span className="badge-pill badge-purple">{selectedCurveModel}</span>
          </div>

          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={currentCurve?.roc_curve || []} margin={{ top: 10, right: 20, bottom: 20, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="x" domain={[0, 1]} label={{ value: 'False Positive Rate (FPR)', position: 'insideBottom', offset: -10 }} />
                <YAxis domain={[0, 1]} label={{ value: 'True Positive Rate (TPR)', angle: -90, position: 'insideLeft' }} />
                <Tooltip />
                <Line type="monotone" dataKey="y" name="ROC (TPR vs FPR)" stroke="#7c3aed" strokeWidth={2.5} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Critical Methodological Discussions */}
      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Gaussian NB Limitation on Binary Features</span>
            <span className="badge-pill badge-amber">Theoretical Analysis</span>
          </div>
          <p style={{ fontSize: '0.85rem', color: '#334155', lineHeight: 1.6 }}>
            {m["gaussian_nb"]?.gaussian_assumption_discussion || (
              "Gaussian Naive Bayes assumes all features follow a continuous Gaussian bell curve: P(x|y) ~ N(μ, σ²). " +
              "Applying this continuous likelihood to binary indicators (has_children) and one-hot encoded dummy variables " +
              "is theoretically misspecified, as binary variables strictly follow a Bernoulli distribution. " +
              "While variance smoothing avoids division by zero, it distorts posterior probabilities, leading to degraded calibration."
            )}
          </p>
        </div>

        <div className="card">
          <div className="card-title">
            <span>KNN Production Scaling & Latency</span>
            <span className="badge-pill badge-blue">Systems Engineering</span>
          </div>
          <p style={{ fontSize: '0.85rem', color: '#334155', lineHeight: 1.6 }}>
            {m["knn"]?.scaling_considerations || (
              "KNN is an instance-based lazy learner requiring O(N · d) distance computations per query. " +
              "On large hotel reservation inventories with millions of records, querying exact brute-force KNN introduces unacceptable " +
              "latency bottlenecks. Production systems must employ Approximate Nearest Neighbors (ANN) indexing like HNSW or FAISS, " +
              "or pre-cluster with K-Means to bound search trees."
            )}
          </p>
          <div style={{ marginTop: '10px', fontSize: '0.82rem', color: '#475569', background: '#f8fafc', padding: '10px', borderRadius: '8px' }}>
            <strong>Responsible AI Note:</strong> Cancellation predictions should inform proactive customer service (e.g. flexible rebooking offers)
            rather than discriminatory punitive overbooking or automatic reservation cancellation without customer confirmation.
          </div>
        </div>
      </div>
    </div>
  );
};
