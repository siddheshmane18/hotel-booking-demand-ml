"""
Pydantic schemas and request/response models for Hotel Booking Demand API.
Strict type and range validations on all booking inputs.
"""
from typing import Optional, Dict, Any, List, Literal
from pydantic import BaseModel, Field, model_validator

class BookingInput(BaseModel):
    hotel: Literal["Resort Hotel", "City Hotel"] = Field(
        ...,
        description="Type of hotel",
        examples=["City Hotel"]
    )
    lead_time: int = Field(
        ...,
        ge=0,
        le=1000,
        description="Days between booking date and arrival date",
        examples=[45]
    )
    arrival_date_month: str = Field(
        ...,
        description="Month of arrival (e.g., July, August)",
        examples=["July"]
    )
    stays_in_weekend_nights: int = Field(
        ...,
        ge=0,
        le=50,
        description="Number of weekend nights (Saturday or Sunday) stayed or booked",
        examples=[1]
    )
    stays_in_week_nights: int = Field(
        ...,
        ge=0,
        le=50,
        description="Number of week nights (Monday through Friday) stayed or booked",
        examples=[2]
    )
    adults: int = Field(
        ...,
        ge=0,
        le=20,
        description="Number of adults",
        examples=[2]
    )
    children: float = Field(
        default=0.0,
        ge=0.0,
        le=20.0,
        description="Number of children",
        examples=[0.0]
    )
    babies: int = Field(
        default=0,
        ge=0,
        le=10,
        description="Number of babies",
        examples=[0]
    )
    meal: str = Field(
        default="BB",
        description="Type of meal booked (BB: Bed & Breakfast, HB: Half board, FB: Full board, SC: Self-catering)",
        examples=["BB"]
    )
    market_segment: str = Field(
        default="Online TA",
        description="Market segment designation",
        examples=["Online TA"]
    )
    distribution_channel: str = Field(
        default="TA/TO",
        description="Booking distribution channel",
        examples=["TA/TO"]
    )
    reserved_room_type: str = Field(
        default="A",
        description="Code of room type reserved",
        examples=["A"]
    )

    @model_validator(mode="after")
    def validate_total_guests(self):
        total_guests = self.adults + self.children + self.babies
        if total_guests <= 0:
            raise ValueError("Booking must have at least one guest (adults + children + babies > 0).")
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "hotel": "City Hotel",
                "lead_time": 45,
                "arrival_date_month": "July",
                "stays_in_weekend_nights": 1,
                "stays_in_week_nights": 2,
                "adults": 2,
                "children": 0.0,
                "babies": 0,
                "meal": "BB",
                "market_segment": "Online TA",
                "distribution_channel": "TA/TO",
                "reserved_room_type": "A"
            }
        }
    }


class ModelRatePrediction(BaseModel):
    model_id: str
    model_name: str
    predicted_adr: float
    description: str


class ADRPredictionResponse(BaseModel):
    predictions: List[ModelRatePrediction]
    baseline_median_adr: float


class ModelCancellationPrediction(BaseModel):
    model_id: str
    model_name: str
    predicted_class: int
    predicted_label: str  # "Canceled" or "Not Canceled"
    score: float
    score_type: Literal["probability", "decision_score"]
    cancellation_risk: str  # "Low", "Moderate", "High"


class CancellationPredictionResponse(BaseModel):
    predictions: List[ModelCancellationPrediction]


class SegmentPredictionResponse(BaseModel):
    cluster_id: int
    cluster_name: str
    cluster_share_pct: float
    cluster_profile_medians: Dict[str, float]
    booking_features: Dict[str, float]


class UnifiedPredictionResponse(BaseModel):
    input_booking: Dict[str, Any]
    adr_predictions: ADRPredictionResponse
    cancellation_predictions: CancellationPredictionResponse
    segment_prediction: SegmentPredictionResponse
    metadata: Dict[str, Any]


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    artifacts_loaded: bool
    model_version: str
    dataset_fingerprint: Optional[str]
    loaded_models: List[str]
    timestamp: str
