import React from 'react';
import { Database, TrendingUp, ShieldAlert, Users, CheckCircle2, AlertTriangle } from 'lucide-react';

interface NavbarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  datasetFingerprint?: string;
  isHealthy: boolean;
}

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  setActiveTab,
  datasetFingerprint,
  isHealthy
}) => {
  const tabs = [
    { id: 'dataset', label: '1. Dataset & Features', icon: Database },
    { id: 'rate', label: '2. Room Rate (ADR)', icon: TrendingUp },
    { id: 'cancellation', label: '3. Cancellation Risk', icon: ShieldAlert },
    { id: 'segments', label: '4. Booking Segments', icon: Users },
  ];

  return (
    <header className="header-bar">
      <div className="header-inner">
        <div className="header-brand">
          <div style={{ background: '#2563eb', color: '#fff', padding: '6px 10px', borderRadius: '8px', fontWeight: 800 }}>
            HBD
          </div>
          <div>
            <h1>Hotel Booking Demand ML System</h1>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.75rem', color: '#64748b' }}>
              <span>AIML Practical Exam Demo</span>
              <span>•</span>
              {isHealthy ? (
                <span className="badge-pill badge-green">
                  <CheckCircle2 size={12} /> Pipeline Live
                </span>
              ) : (
                <span className="badge-pill badge-amber">
                  <AlertTriangle size={12} /> Loading Models
                </span>
              )}
              {datasetFingerprint && (
                <span className="font-mono" style={{ fontSize: '0.7rem', color: '#94a3b8' }} title={`SHA-256: ${datasetFingerprint}`}>
                  SHA: {datasetFingerprint.substring(0, 10)}...
                </span>
              )}
            </div>
          </div>
        </div>

        <nav className="nav-tabs">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                className={`nav-tab ${isActive ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                <Icon size={16} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
};
