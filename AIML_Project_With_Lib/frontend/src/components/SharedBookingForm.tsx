import React from 'react';
import { BookingInput } from '../types';
import { Sparkles, Play, RefreshCw } from 'lucide-react';

interface Props {
  formData: BookingInput;
  setFormData: React.Dispatch<React.SetStateAction<BookingInput>>;
  onPredict: () => void;
  isLoading: boolean;
}

export const EXAM_SAMPLE_BOOKING: BookingInput = {
  hotel: "City Hotel",
  lead_time: 45,
  arrival_date_month: "July",
  stays_in_weekend_nights: 1,
  stays_in_week_nights: 2,
  adults: 2,
  children: 0,
  babies: 0,
  meal: "BB",
  market_segment: "Online TA",
  distribution_channel: "TA/TO",
  reserved_room_type: "A"
};

export const RESORT_FAMILY_BOOKING: BookingInput = {
  hotel: "Resort Hotel",
  lead_time: 120,
  arrival_date_month: "August",
  stays_in_weekend_nights: 2,
  stays_in_week_nights: 5,
  adults: 2,
  children: 2,
  babies: 0,
  meal: "HB",
  market_segment: "Direct",
  distribution_channel: "Direct",
  reserved_room_type: "G"
};

export const SharedBookingForm: React.FC<Props> = ({
  formData,
  setFormData,
  onPredict,
  isLoading
}) => {
  const handleChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value, type } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: type === 'number' ? parseFloat(value) || 0 : value
    }));
  };

  const loadSample = (sample: BookingInput) => {
    setFormData(sample);
  };

  return (
    <div className="card" style={{ marginBottom: '24px', borderTop: '4px solid #2563eb' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px', flexWrap: 'wrap', gap: '10px' }}>
        <div>
          <h2 style={{ fontSize: '1.15rem', fontWeight: 800 }}>Shared Live Booking Predictor</h2>
          <p style={{ fontSize: '0.82rem', color: '#64748b' }}>
            Modify reservation inputs below to evaluate all 10 trained algorithms simultaneously.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <button
            type="button"
            className="btn btn-secondary"
            style={{ fontSize: '0.78rem', padding: '6px 12px' }}
            onClick={() => loadSample(EXAM_SAMPLE_BOOKING)}
          >
            <Sparkles size={14} color="#2563eb" /> Load Exam Sample
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            style={{ fontSize: '0.78rem', padding: '6px 12px' }}
            onClick={() => loadSample(RESORT_FAMILY_BOOKING)}
          >
            <RefreshCw size={14} color="#10b981" /> Load Resort Family
          </button>
          <button
            type="button"
            className="btn btn-primary"
            style={{ fontSize: '0.82rem', padding: '6px 16px' }}
            onClick={onPredict}
            disabled={isLoading}
          >
            <Play size={14} /> {isLoading ? "Predicting..." : "Run All 10 Models"}
          </button>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '14px' }}>
        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Hotel Type</label>
          <select
            name="hotel"
            value={formData.hotel}
            onChange={handleChange}
            className="form-control"
          >
            <option value="City Hotel">City Hotel (Lisbon)</option>
            <option value="Resort Hotel">Resort Hotel (Algarve)</option>
          </select>
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Lead Time (Days)</label>
          <input
            type="number"
            name="lead_time"
            min="0"
            max="1000"
            value={formData.lead_time}
            onChange={handleChange}
            className="form-control"
          />
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Arrival Month</label>
          <select
            name="arrival_date_month"
            value={formData.arrival_date_month}
            onChange={handleChange}
            className="form-control"
          >
            {["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"].map(m => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Weekend Nights</label>
          <input
            type="number"
            name="stays_in_weekend_nights"
            min="0"
            max="30"
            value={formData.stays_in_weekend_nights}
            onChange={handleChange}
            className="form-control"
          />
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Week Nights</label>
          <input
            type="number"
            name="stays_in_week_nights"
            min="0"
            max="30"
            value={formData.stays_in_week_nights}
            onChange={handleChange}
            className="form-control"
          />
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Adults / Children / Babies</label>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '4px' }}>
            <input
              type="number"
              name="adults"
              min="0"
              max="10"
              placeholder="Ad"
              value={formData.adults}
              onChange={handleChange}
              className="form-control"
              title="Adults"
            />
            <input
              type="number"
              name="children"
              min="0"
              max="10"
              placeholder="Ch"
              value={formData.children}
              onChange={handleChange}
              className="form-control"
              title="Children"
            />
            <input
              type="number"
              name="babies"
              min="0"
              max="5"
              placeholder="Ba"
              value={formData.babies}
              onChange={handleChange}
              className="form-control"
              title="Babies"
            />
          </div>
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Market Segment</label>
          <select
            name="market_segment"
            value={formData.market_segment}
            onChange={handleChange}
            className="form-control"
          >
            <option value="Online TA">Online TA</option>
            <option value="Offline TA/TO">Offline TA/TO</option>
            <option value="Direct">Direct</option>
            <option value="Corporate">Corporate</option>
            <option value="Groups">Groups</option>
            <option value="Complementary">Complementary</option>
            <option value="Aviation">Aviation</option>
          </select>
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Distribution Channel</label>
          <select
            name="distribution_channel"
            value={formData.distribution_channel}
            onChange={handleChange}
            className="form-control"
          >
            <option value="TA/TO">TA/TO</option>
            <option value="Direct">Direct</option>
            <option value="Corporate">Corporate</option>
            <option value="GDS">GDS</option>
          </select>
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Reserved Room Type</label>
          <select
            name="reserved_room_type"
            value={formData.reserved_room_type}
            onChange={handleChange}
            className="form-control"
          >
            {["A", "B", "C", "D", "E", "F", "G", "H", "L"].map(rt => (
              <option key={rt} value={rt}>Room {rt}</option>
            ))}
          </select>
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <label className="form-label">Meal Plan</label>
          <select
            name="meal"
            value={formData.meal}
            onChange={handleChange}
            className="form-control"
          >
            <option value="BB">BB (Bed & Breakfast)</option>
            <option value="HB">HB (Half Board)</option>
            <option value="FB">FB (Full Board)</option>
            <option value="SC">SC (Self-Catering)</option>
          </select>
        </div>
      </div>
    </div>
  );
};
