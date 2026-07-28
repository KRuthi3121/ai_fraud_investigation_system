from typing import List, Optional

from pydantic import BaseModel


class Application(BaseModel):
    income: float
    name_email_similarity: float
    prev_address_months_count: int
    current_address_months_count: int
    customer_age: int
    days_since_request: float
    intended_balcon_amount: float
    payment_type: str
    zip_count_4w: int
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: int
    date_of_birth_distinct_emails_4w: int
    employment_status: str
    credit_risk_score: int
    email_is_free: int
    housing_status: str
    phone_home_valid: int
    phone_mobile_valid: int
    bank_months_count: int
    has_other_cards: int
    proposed_credit_limit: float
    foreign_request: int
    source: str
    session_length_in_minutes: float
    device_os: str
    keep_alive_session: int
    device_distinct_emails_8w: int

    model_config = {
        "json_schema_extra": {
            "example": {
                "income": 0.9, "name_email_similarity": 0.15, "prev_address_months_count": -1,
                "current_address_months_count": 25, "customer_age": 40, "days_since_request": 0.006,
                "intended_balcon_amount": -1.5, "payment_type": "AA", "zip_count_4w": 1059,
                "velocity_6h": 5000.0, "velocity_24h": 4500.0, "velocity_4w": 4800.0,
                "bank_branch_count_8w": 0, "date_of_birth_distinct_emails_4w": 2,
                "employment_status": "CA", "credit_risk_score": 276, "email_is_free": 1,
                "housing_status": "BA", "phone_home_valid": 0, "phone_mobile_valid": 1,
                "bank_months_count": -1, "has_other_cards": 0, "proposed_credit_limit": 2000.0,
                "foreign_request": 1, "source": "INTERNET", "session_length_in_minutes": 16.2,
                "device_os": "windows", "keep_alive_session": 1, "device_distinct_emails_8w": 1,
            }
        }
    }


class FeatureContribution(BaseModel):
    feature: str
    value: float
    contribution: float


class PredictionResponse(BaseModel):
    fraud_probability: float
    top_features: Optional[List[FeatureContribution]] = None
    summary: Optional[str] = None
