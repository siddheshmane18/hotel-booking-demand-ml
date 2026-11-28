import React from 'react';
import { MasterMetrics, ChartDataPayload, LivePredictionResponse } from '../types';
import { Users, Sparkles, Compass, PieChart as PieIcon, Layers, BarChart2 } from 'lucide-react';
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

export const SegmentsScreen: React.FC<Props> = ({
  metrics,
  chartData,
  livePrediction
}) => {
  if (!metrics) {
    return <div className="card"><p style={{ color: '#64748b' }}>Loading Segmentation models...</p></div>;
  }

  const kmeans = metrics.models["kmeans_clustering"];
  const kCurveData = chartData?.clustering?.k_selection || kmeans?.k_selection_curve || [];
  const profiles = chartData?.clustering?.cluster_profiles || [];

  const assignedSegment = livePrediction?.segment_prediction;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Banner */}
      <div className="card" style={{ background: 'linear-gradient(135deg, #065f46 0%, #064e3b 100%)', color: '#ffffff' }}>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', background: 'rgba(52, 211, 153, 0.2)', border: '1px solid rgba(52, 211, 153, 0.4)', padding: '4px 10px', borderRadius: '9999px', fontSize: '0.75rem', fontWeight: 700, color: '#6ee7b7', marginBottom: '10px' }}>
          <Users size={12} /> Unsupervised Task: K-Means Customer Clustering
        </div>
        <h2 style={{ fontSize: '1.4rem', fontWeight: 800, marginBottom: '8px' }}>
          Hospitality Booking Segmentation
        </h2>
        <p style={{ color: '#a7f3d0', fontSize: '0.88rem', maxWidth: '850px', lineHeight: 1.6 }}>
          Partitions reservations into natural behavioural cohorts using 4 key dimensions:
          <strong> lead_time</strong>, <strong>total_nights</strong>, <strong>weekend_share</strong>, and <strong>party_size</strong>.
          Evaluated across k ∈ [2..8] using Silhouette and Davies–Bouldin indices.
        </p>
      </div>

      {/* Live Booking Segment Assignment */}
      <div className="card" style={{ borderLeft: '4px solid #059669', background: '#ecfdf5' }}>
        <div className="card-title" style={{ marginBottom: '8px' }}>
          <span style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#065f46' }}>
            <Sparkles size={18} color="#059669" /> Live Segment Assignment for Active Booking
          </span>
          <span className="badge-pill badge-green">Nearest Centroid Mapping</span>
        </div>
        <p style={{ fontSize: '0.82rem', color: '#047857', marginBottom: '16px' }}>
          Maps the reservation to its closest multidimensional behavioral cluster in standardized Euclidean space.
        </p>

        {assignedSegment ? (
          <div style={{ background: '#ffffff', padding: '20px', borderRadius: '12px', border: '1px solid #a7f3d0' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
              <div>
                <div style={{ fontSize: '0.75rem', color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Assigned Cluster {assignedSegment.cluster_id}
                </div>
                <div style={{ fontSize: '1.5rem', fontWeight: 800, color: '#065f46', marginTop: '2px' }}>
                  {assignedSegment.cluster_name}
                </div>
                <div style={{ fontSize: '0.82rem', color: '#059669', marginTop: '4px' }}>
                  Represents ~{assignedSegment.cluster_share_pct}% of total historical hotel booking volume
                </div>
              </div>

              <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
                <div style={{ background: '#f0fdf4', padding: '10px 14px', borderRadius: '8px', border: '1px solid #bbf7d0' }}>
                  <div style={{ fontSize: '0.7rem', color: '#047857' }}>Lead Time</div>
                  <div style={{ fontWeight: 800, color: '#065f46' }}>{assignedSegment.booking_features.lead_time} days</div>
                </div>
                <div style={{ background: '#f0fdf4', padding: '10px 14px', borderRadius: '8px', border: '1px solid #bbf7d0' }}>
                  <div style={{ fontSize: '0.7rem', color: '#047857' }}>Total Nights</div>
                  <div style={{ fontWeight: 800, color: '#065f46' }}>{assignedSegment.booking_features.total_nights} nights</div>
                </div>
                <div style={{ background: '#f0fdf4', padding: '10px 14px', borderRadius: '8px', border: '1px solid #bbf7d0' }}>
                  <div style={{ fontSize: '0.7rem', color: '#047857' }}>Weekend Share</div>
                  <div style={{ fontWeight: 800, color: '#065f46' }}>{(assignedSegment.booking_features.weekend_share * 100).toFixed(1)}%</div>
                </div>
                <div style={{ background: '#f0fdf4', padding: '10px 14px', borderRadius: '8px', border: '1px solid #bbf7d0' }}>
                  <div style={{ fontSize: '0.7rem', color: '#047857' }}>Party Size</div>
                  <div style={{ fontWeight: 800, color: '#065f46' }}>{assignedSegment.booking_features.party_size} guests</div>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div style={{ color: '#047857', fontSize: '0.85rem' }}>
            Click <strong>"Run All 10 Models"</strong> above to classify the active reservation into its booking segment!
          </div>
        )}
      </div>

      {/* Cluster Profiles and Medians Table */}
      <div className="card">
        <div className="card-title">
          <span>Identified Cluster Profiles & Medians in Original Units</span>
          <span className="badge-pill badge-green">k = 4 Hospitality Clusters</span>
        </div>
        <p style={{ fontSize: '0.82rem', color: '#64748b', marginBottom: '16px' }}>
          Medians computed in natural non-scaled units (days, nights, percentages, guest counts) for clear business interpretation.
        </p>

        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Cluster ID</th>
                <th>Actionable Segment Name</th>
                <th>Volume Share (%)</th>
                <th>Median Lead Time</th>
                <th>Median Total Nights</th>
                <th>Median Weekend Share</th>
                <th>Median Party Size</th>
                <th>Primary Behavioral Profile</th>
              </tr>
            </thead>
            <tbody>
              {profiles.map((p) => {
                const isSelected = assignedSegment?.cluster_id === p.cluster_id;
                return (
                  <tr key={p.cluster_id} style={isSelected ? { background: '#ecfdf5', fontWeight: 600 } : {}}>
                    <td>
                      <span className="badge-pill badge-green" style={{ fontSize: '0.75rem' }}>
                        Cluster {p.cluster_id}
                      </span>
                    </td>
                    <td><strong>{p.name}</strong></td>
                    <td><strong>{p.size_pct}%</strong> ({p.size_count.toLocaleString()} bookings)</td>
                    <td>{p.lead_time} days</td>
                    <td>{p.total_nights} nights</td>
                    <td>{(p.weekend_share * 100).toFixed(1)}%</td>
                    <td>{p.party_size} guests</td>
                    <td style={{ fontSize: '0.78rem', color: '#475569' }}>
                      {p.name.includes("Weekend") && "High weekend ratio, short stays, couples escaping for Friday-Sunday leisure."}
                      {p.name.includes("Advance") && "Over 4 months horizon, early bookers securing peak holiday calendar slots."}
                      {p.name.includes("Family") && "Larger guest parties with children, longer stays, suite/multi-bed occupancy."}
                      {p.name.includes("Transient") && "Last-minute business travelers, weekday stays, low lead time, single or double."}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* K Selection Diagnostics & 2D Projection */}
      <div className="grid-2">
        {/* K Selection Curve Chart */}
        <div className="card">
          <div className="card-title">
            <span>K Selection Diagnostics (k = 2 to 8)</span>
            <span className="badge-pill badge-blue">Silhouette & Davies–Bouldin</span>
          </div>
          <p style={{ fontSize: '0.8rem', color: '#64748b', marginBottom: '12px' }}>
            Evaluated on a fixed reproducible sample of N = 5,000 bookings. Higher Silhouette (closer to +1)
            and lower Davies–Bouldin (closer to 0) indicate optimal clustering separation.
          </p>

          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={kCurveData} margin={{ top: 10, right: 20, bottom: 20, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="k" label={{ value: 'Number of Clusters (k)', position: 'insideBottom', offset: -10 }} />
                <YAxis yAxisId="left" domain={[0, 0.6]} label={{ value: 'Silhouette Score', angle: -90, position: 'insideLeft' }} />
                <YAxis yAxisId="right" orientation="right" domain={[0.5, 2.5]} label={{ value: 'Davies-Bouldin Index', angle: 90, position: 'insideRight' }} />
                <Tooltip />
                <Legend verticalAlign="top" height={36} />
                <Line yAxisId="left" type="monotone" dataKey="silhouette_score" name="Silhouette Score (Higher is better)" stroke="#059669" strokeWidth={2.5} />
                <Line yAxisId="right" type="monotone" dataKey="davies_bouldin_score" name="Davies-Bouldin (Lower is better)" stroke="#d97706" strokeWidth={2.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* 2D PCA Visualization */}
        <div className="card">
          <div className="card-title">
            <span>2D PCA Latent Space Projection</span>
            <span className="badge-pill badge-green">Artifact Plot</span>
          </div>
          <img
            src="/api/eda-plots/booking_segments_2d"
            alt="Booking Segments 2D Projection"
            className="plot-img"
            style={{ maxHeight: '320px', objectFit: 'contain' }}
          />
          <p style={{ fontSize: '0.78rem', color: '#64748b', marginTop: '10px' }}>
            First two Principal Components preserve ~74% of the combined variance across lead time, stay length, weekend proportion, and party size.
          </p>
        </div>
      </div>
    </div>
  );
};
