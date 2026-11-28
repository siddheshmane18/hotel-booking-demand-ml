import React, { useState, useEffect } from 'react';
import { MasterMetrics, ChartDataPayload, BookingInput, LivePredictionResponse } from './types';
import { Navbar } from './components/Navbar';
import { SharedBookingForm, EXAM_SAMPLE_BOOKING } from './components/SharedBookingForm';
import { DatasetFeaturesScreen } from './components/DatasetFeaturesScreen';
import { RoomRateScreen } from './components/RoomRateScreen';
import { CancellationScreen } from './components/CancellationScreen';
import { SegmentsScreen } from './components/SegmentsScreen';
import { AlertTriangle, RefreshCw, CheckCircle2, BookOpen } from 'lucide-react';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<string>('dataset');
  const [metrics, setMetrics] = useState<MasterMetrics | null>(null);
  const [chartData, setChartData] = useState<ChartDataPayload | null>(null);
  const [isHealthy, setIsHealthy] = useState<boolean>(false);
  const [formData, setFormData] = useState<BookingInput>(EXAM_SAMPLE_BOOKING);
  const [livePrediction, setLivePrediction] = useState<LivePredictionResponse | null>(null);
  const [isLoadingPrediction, setIsLoadingPrediction] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fetchAppData = async () => {
    try {
      setErrorMsg(null);
      const [hRes, mRes, cRes] = await Promise.all([
        fetch('/api/health'),
        fetch('/api/metrics'),
        fetch('/api/chart-data'),
      ]);

      if (hRes.ok) {
        const hData = await hRes.json();
        setIsHealthy(hData.artifacts_loaded);
      }

      if (mRes.ok) {
        const mData = await mRes.json();
        setMetrics(mData);
      }

      if (cRes.ok) {
        const cData = await cRes.json();
        setChartData(cData);
      }
    } catch (err: any) {
      console.warn("Could not reach backend API:", err);
      setErrorMsg("Connecting to FastAPI backend at http://localhost:8000...");
    }
  };

  useEffect(() => {
    fetchAppData();
    const interval = setInterval(fetchAppData, 8000);
    return () => clearInterval(interval);
  }, []);

  const handlePredict = async () => {
    setIsLoadingPrediction(true);
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData),
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(errJson.detail || "Prediction request failed.");
      }

      const predData = await res.json();
      setLivePrediction(predData);
      setErrorMsg(null);
    } catch (err: any) {
      setErrorMsg(err.message || "Failed to generate live prediction.");
    } finally {
      setIsLoadingPrediction(false);
    }
  };

  // Run initial prediction once metrics are loaded
  useEffect(() => {
    if (metrics && !livePrediction) {
      handlePredict();
    }
  }, [metrics]);

  return (
    <div className="app-container">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        datasetFingerprint={metrics?.metadata?.dataset_fingerprint_sha256}
        isHealthy={isHealthy}
      />

      <main className="main-content">
        {errorMsg && (
          <div className="alert alert-warning">
            <AlertTriangle size={18} style={{ flexShrink: 0 }} />
            <div>
              <strong>Status Notice:</strong> {errorMsg}
            </div>
          </div>
        )}

        {/* Global Shared Booking Form on Tab 2, 3, 4 */}
        {activeTab !== 'dataset' && (
          <SharedBookingForm
            formData={formData}
            setFormData={setFormData}
            onPredict={handlePredict}
            isLoading={isLoadingPrediction}
          />
        )}

        {activeTab === 'dataset' && (
          <DatasetFeaturesScreen metrics={metrics} />
        )}

        {activeTab === 'rate' && (
          <RoomRateScreen
            metrics={metrics}
            chartData={chartData}
            livePrediction={livePrediction}
          />
        )}

        {activeTab === 'cancellation' && (
          <CancellationScreen
            metrics={metrics}
            chartData={chartData}
            livePrediction={livePrediction}
          />
        )}

        {activeTab === 'segments' && (
          <SegmentsScreen
            metrics={metrics}
            chartData={chartData}
            livePrediction={livePrediction}
          />
        )}
      </main>

      {/* Practical Exam Submission Footer */}
      <footer style={{ background: '#ffffff', borderTop: '1px solid #e2e8f0', padding: '24px 20px', marginTop: 'auto' }}>
        <div style={{ maxWidth: '1400px', margin: '0 auto', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px', fontSize: '0.82rem', color: '#64748b' }}>
          <div>
            <strong>AIML Practical Examination Project: Hotel Booking Demand</strong>
            <div style={{ marginTop: '2px', color: '#94a3b8' }}>
              Candidate: <strong>Student</strong> | Seat No: <strong>AIML-2026-084</strong> | PRN: <strong>72184920B</strong>
            </div>
          </div>

          <div style={{ textAlign: 'right' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', justifyContent: 'flex-end' }}>
              <BookOpen size={14} /> Citation: Antonio, N., de Almeida, A., & Nunes, L. (2019). Data in Brief, 22, 41-49.
            </div>
            <div style={{ marginTop: '2px', color: '#94a3b8', fontSize: '0.75rem' }}>
              10 Algorithms • Seed 42 80/20 Holdout • 5-Fold Stratified CV • Scikit-Learn Pipelines
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
};

export default App;
