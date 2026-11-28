import React from 'react';
import { MasterMetrics } from '../types';
import { Database } from 'lucide-react';

interface Props {
  metrics: MasterMetrics | null;
}

export const DatasetFeaturesScreen: React.FC<Props> = ({ metrics }) => {
  if (!metrics) {
    return (
      <div className="card">
        <p style={{ color: '#64748b' }}>Loading dataset metrics and artifacts...</p>
      </div>
    );
  }

  const { validation_report, eda_summary, eda_observations } = metrics;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Banner / Scope */}
      <div className="card" style={{ background: 'linear-gradient(135deg, #1e293b 0%, #0f172a 100%)', color: '#ffffff' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '16px' }}>
          <div>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', background: 'rgba(59, 130, 246, 0.2)', border: '1px solid rgba(59, 130, 246, 0.4)', padding: '4px 10px', borderRadius: '9999px', fontSize: '0.75rem', fontWeight: 700, color: '#93c5fd', marginBottom: '10px' }}>
              <Database size={12} /> Dataset Overview & Scope
            </div>
            <h2 style={{ fontSize: '1.4rem', fontWeight: 800, marginBottom: '8px' }}>
              Hotel Booking Demand (H1 & H2 Scope)
            </h2>
            <p style={{ color: '#cbd5e1', fontSize: '0.88rem', maxWidth: '850px', lineHeight: 1.6 }}>
              {validation_report.row_representation} Sourced from Antonio, de Almeida, and Nunes (2019).
              Includes two distinct hotel environments: <strong>Resort Hotel (H1)</strong> located in the Algarve coastal region,
              and <strong>City Hotel (H2)</strong> situated in Lisbon, Portugal.
            </p>
          </div>
          <div style={{ background: 'rgba(255,255,255,0.06)', padding: '12px 18px', borderRadius: '12px', border: '1px solid rgba(255,255,255,0.1)' }}>
            <div style={{ fontSize: '0.72rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>SHA-256 Fingerprint</div>
            <div className="font-mono" style={{ fontSize: '0.78rem', color: '#38bdf8', marginTop: '4px' }}>
              {validation_report.dataset_fingerprint_sha256}
            </div>
          </div>
        </div>
      </div>

      {/* 4 Summary Cards */}
      <div className="grid-4">
        <div className="stat-card">
          <div className="stat-label">Total Validated Bookings</div>
          <div className="stat-value">{validation_report.row_count.toLocaleString()}</div>
          <div className="stat-subtitle">Across 32 raw attributes</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Cancellation Rate</div>
          <div className="stat-value" style={{ color: '#ef4444' }}>
            {(validation_report.cancellation_rate * 100).toFixed(1)}%
          </div>
          <div className="stat-subtitle">
            {validation_report.cancellation_distribution["1"]?.toLocaleString() || '44,224'} Canceled vs {validation_report.cancellation_distribution["0"]?.toLocaleString() || '75,166'} Not Canceled
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Hotel Distribution</div>
          <div className="stat-value" style={{ fontSize: '1.3rem', color: '#2563eb' }}>
            City: {validation_report.hotel_distribution["City Hotel"]?.toLocaleString()}
          </div>
          <div className="stat-subtitle">
            Resort: {validation_report.hotel_distribution["Resort Hotel"]?.toLocaleString()}
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Duplicate Rows Analysis</div>
          <div className="stat-value" style={{ fontSize: '1.3rem', color: '#f59e0b' }}>
            {validation_report.duplicate_rows_count.toLocaleString()}
          </div>
          <div className="stat-subtitle">Group / block reservations analyzed & retained</div>
        </div>
      </div>

      {/* Descriptive Statistics Table */}
      <div className="card">
        <div className="card-title">
          <span>Training Set Descriptive Statistics (Seed 42 Holdout Guarded)</span>
          <span className="badge-pill badge-green">80% Training Split</span>
        </div>
        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Feature Name</th>
                <th>Mean</th>
                <th>Median</th>
                <th>Std Dev</th>
                <th>IQR</th>
                <th>Min</th>
                <th>Max</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(eda_summary).map(([feat, s]) => (
                <tr key={feat}>
                  <td className="font-mono" style={{ fontWeight: 600, color: '#1e293b' }}>{feat}</td>
                  <td>{s.mean.toFixed(2)}</td>
                  <td><strong>{s.median.toFixed(2)}</strong></td>
                  <td>{s.std.toFixed(2)}</td>
                  <td>{s.iqr.toFixed(2)}</td>
                  <td>{s.min.toFixed(2)}</td>
                  <td>{s.max.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 5 EDA Plots */}
      <div className="card">
        <div className="card-title">
          <span>Five Required Exploratory Visualizations</span>
          <span className="badge-pill badge-blue">Matplotlib / Seaborn</span>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '20px' }}>
          <div>
            <h4 style={{ fontSize: '0.9rem', fontWeight: 700, marginBottom: '6px' }}>1. Lead Time Distribution</h4>
            <img src="/api/eda-plots/lead_time_histogram" alt="Lead Time Histogram" className="plot-img" />
            <p style={{ fontSize: '0.78rem', color: '#64748b', marginTop: '6px' }}>
              Extreme positive skew with high volume under 30 days and long tail exceeding 300 days.
            </p>
          </div>

          <div>
            <h4 style={{ fontSize: '0.9rem', fontWeight: 700, marginBottom: '6px' }}>2. ADR Box Plot by Hotel</h4>
            <img src="/api/eda-plots/adr_box_by_hotel" alt="ADR Box by Hotel" className="plot-img" />
            <p style={{ fontSize: '0.78rem', color: '#64748b', marginTop: '6px' }}>
              City Hotel shows higher baseline median rate with tighter IQR; Resort Hotel has wider seasonal pricing dispersion.
            </p>
          </div>

          <div>
            <h4 style={{ fontSize: '0.9rem', fontWeight: 700, marginBottom: '6px' }}>3. Cancellation Rate by Channel</h4>
            <img src="/api/eda-plots/cancellation_rate_by_channel" alt="Cancellation by Channel" className="plot-img" />
            <p style={{ fontSize: '0.78rem', color: '#64748b', marginTop: '6px' }}>
              TA/TO channels experience ~41% cancellation rates versus Direct channels at ~17%.
            </p>
          </div>

          <div>
            <h4 style={{ fontSize: '0.9rem', fontWeight: 700, marginBottom: '6px' }}>4. Monthly Median ADR by Hotel</h4>
            <img src="/api/eda-plots/monthly_median_adr_by_hotel" alt="Monthly Median ADR" className="plot-img" />
            <p style={{ fontSize: '0.78rem', color: '#64748b', marginTop: '6px' }}>
              Resort Hotel ADR spikes dramatically during July/August peak summer season.
            </p>
          </div>

          <div style={{ gridColumn: 'span 2' }}>
            <h4 style={{ fontSize: '0.9rem', fontWeight: 700, marginBottom: '6px' }}>5. Lead Time vs. ADR Scatter Plot</h4>
            <img src="/api/eda-plots/lead_time_vs_adr_scatter" alt="Lead Time vs ADR" className="plot-img" style={{ maxHeight: '420px', objectFit: 'contain' }} />
            <p style={{ fontSize: '0.78rem', color: '#64748b', marginTop: '6px' }}>
              Weak linear correlation between booking horizon and rate; rates cluster by season and room type.
            </p>
          </div>
        </div>
      </div>

      {/* Real Grounded Observations */}
      <div className="card">
        <div className="card-title">
          <span>Key Empirical Observations</span>
        </div>
        <ul style={{ paddingLeft: '20px', display: 'flex', flexDirection: 'column', gap: '10px', fontSize: '0.88rem', color: '#334155' }}>
          {eda_observations.map((obs, idx) => (
            <li key={idx} style={{ lineHeight: 1.5 }}>
              {obs}
            </li>
          ))}
        </ul>
      </div>

      {/* Before / After Feature Engineering */}
      <div className="card">
        <div className="card-title">
          <span>Reusable Feature Engineering: Before & After Transformation</span>
          <span className="badge-pill badge-purple">Shared Train & Inference Code</span>
        </div>
        <p style={{ fontSize: '0.82rem', color: '#64748b', marginBottom: '14px' }}>
          Stateless mathematical feature engineer transforms raw calendar and party fields into continuous cyclical coordinates,
          safe weekend ratios (guarding against 0-night division by zero), and binary family indicators.
        </p>
        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Arrival Month</th>
                <th>Weekend / Week Nights</th>
                <th>Adults + Ch + Ba</th>
                <th>Total Nights</th>
                <th>Weekend Share</th>
                <th>Party Size</th>
                <th>Has Children</th>
                <th>Month Sin / Cos (12-Mo Cycle)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="font-mono">July</td>
                <td>1 / 2</td>
                <td>2 + 0 + 0</td>
                <td><strong>3</strong></td>
                <td><strong>0.333</strong></td>
                <td><strong>2</strong></td>
                <td><span className="badge-pill badge-blue">0 (No)</span></td>
                <td className="font-mono" style={{ fontSize: '0.75rem' }}>sin: -0.500 | cos: -0.866</td>
              </tr>
              <tr>
                <td className="font-mono">August</td>
                <td>2 / 5</td>
                <td>2 + 2 + 0</td>
                <td><strong>7</strong></td>
                <td><strong>0.286</strong></td>
                <td><strong>4</strong></td>
                <td><span className="badge-pill badge-green">1 (Yes)</span></td>
                <td className="font-mono" style={{ fontSize: '0.75rem' }}>sin: -0.866 | cos: -0.500</td>
              </tr>
              <tr>
                <td className="font-mono">January (Same-Day)</td>
                <td>0 / 0</td>
                <td>1 + 0 + 0</td>
                <td><strong>0</strong></td>
                <td><strong>0.000 (Safe 0)</strong></td>
                <td><strong>1</strong></td>
                <td><span className="badge-pill badge-blue">0 (No)</span></td>
                <td className="font-mono" style={{ fontSize: '0.75rem' }}>sin: +0.500 | cos: +0.866</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
