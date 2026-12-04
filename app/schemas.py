from typing import List, Optional
from pydantic import BaseModel, Field


class EnrollRequest(BaseModel):
    employeeId: str = Field(..., min_length=1, max_length=128)
    imageBase64: str = Field(..., min_length=32)


class CandidateEmbedding(BaseModel):
    employeeId: str = Field(..., min_length=1, max_length=128)
    embeddings: List[List[float]] = Field(..., min_length=1)


class RecognizeRequest(BaseModel):
    imageBase64: str = Field(..., min_length=32)
    candidates: List[CandidateEmbedding] = Field(..., min_length=1)
    threshold: Optional[float] = Field(default=None, ge=0.2, le=0.95)
    challengeVerified: bool = False


class QualityReport(BaseModel):
    faceCount: int
    faceWidthPx: int
    faceHeightPx: int
    brightness: float
    sharpness: float
    detScore: float
    passed: bool
    reason: Optional[str] = None


class PassiveLivenessReport(BaseModel):
    passed: bool
    score: float
    moireArtifactRatio: float
    skinColorSpread: float
    reason: Optional[str] = None
    disclaimer: str = (
        'Passive texture/frequency heuristics combined with active client landmark checks '
        'reduce basic photo/screen spoofs, but do not guarantee 100% presentation-attack immunity.'
    )


class EnrollResponse(BaseModel):
    success: bool
    employeeId: str
    embedding: List[float]
    embeddingDim: int
    modelName: str
    modelVersion: str
    quality: QualityReport
    liveness: PassiveLivenessReport


class RecognizeResponse(BaseModel):
    matched: bool
    employeeId: Optional[str] = None
    similarity: float = 0.0
    secondBestEmployeeId: Optional[str] = None
    secondBestSimilarity: Optional[float] = None
    margin: Optional[float] = None
    thresholdUsed: float
    rejectionReason: str
    modelName: str
    modelVersion: str
    quality: QualityReport
    liveness: PassiveLivenessReport
