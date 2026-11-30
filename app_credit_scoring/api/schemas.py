from pydantic import BaseModel, Field, ConfigDict
from typing import Any
class TrainRequest(BaseModel):
    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")
    model_type: str = "random_forest"
    params: dict[str,Any] = {}
    features: list[str] | None = None
class Applicant(BaseModel):
    model_config=ConfigDict(extra="allow")
    person_age: int = Field(gt=0,le=120)
    person_income: float = Field(gt=0)
    person_home_ownership: str
    person_emp_length: float | None = Field(default=None,ge=0,le=80)
    loan_intent: str
    loan_grade: str
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float | None = Field(default=None,ge=0)
    loan_percent_income: float = Field(ge=0)
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int = Field(ge=0)
class PredictRequest(BaseModel):
    model_name: str
    applicant: Applicant
    threshold: float = Field(default=.5,gt=0,lt=1)
class BatchRequest(BaseModel):
    model_name: str
    applicants: list[Applicant] = Field(min_length=1,max_length=5000)
    threshold: float = Field(default=.5,gt=0,lt=1)
class ThresholdRequest(BaseModel):
    model_name: str
    false_negative_cost: float = Field(default=10000,ge=0)
    false_positive_cost: float = Field(default=1500,ge=0)
class DeleteResponse(BaseModel):
    deleted: bool
