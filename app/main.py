import asyncio
import hmac
import logging
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.recognizer import InsightFaceRecognizer
from app.schemas import EnrollRequest, EnrollResponse, RecognizeRequest, RecognizeResponse

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
logger = logging.getLogger('face-recognition-service')

settings = get_settings()
recognizer = InsightFaceRecognizer(settings)
inference_semaphore = asyncio.Semaphore(max(1, settings.max_concurrent_inferences))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        'Application startup complete: service="face-recognition-service" env=%s port=%d routes=[/health, /ready, /api/v1/enroll, /api/v1/recognize]',
        settings.environment,
        settings.port,
    )
    recognizer.startup_load()
    if recognizer.model_loaded:
        logger.info(
            'Recognition readiness: READY (model=%s v%s modelPath=%s detectorPath=%s embeddingDim=%s sha256Verified=%s license=%s)',
            settings.insightface_model_name,
            settings.insightface_model_version,
            recognizer.resolved_model_path,
            recognizer.resolved_detector_path,
            recognizer.embedding_dim,
            recognizer.sha256_verified,
            recognizer.license_summary,
        )
    else:
        logger.warning(
            'Recognition readiness: NOT READY (/health returns 200; /ready, /api/v1/enroll, /api/v1/recognize return HTTP 503). configuredModelPath=%s missingFiles=%s Error: %s',
            recognizer.resolved_model_path,
            recognizer.missing_files,
            recognizer.load_error,
        )
    yield


app = FastAPI(
    title='Shree Lakshmi Bhavan Private Face Recognition Service',
    version='1.0.0',
    lifespan=lifespan,
)

allowed_origins = [o.strip() for o in settings.allowed_origins.split(',') if o.strip()]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=['GET', 'POST'],
        allow_headers=['Content-Type', 'X-API-Key'],
    )


def verify_internal_api_key(
    x_api_key: str = Header(default='', alias='X-API-Key'),
    cfg: Settings = Depends(get_settings),
):
    expected = cfg.recognition_api_key.strip()
    if cfg.environment.lower() == 'production' and not expected:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='RECOGNITION_API_KEY is not configured on the recognition service.',
        )
    if expected and not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Unauthorized internal service request.',
        )


def _build_diagnostics_payload() -> dict:
    return {
        'modelLoaded': recognizer.model_loaded,
        'modelName': settings.insightface_model_name,
        'modelVersion': settings.insightface_model_version,
        'modelPath': recognizer.resolved_model_path,
        'modelExists': recognizer.model_file_exists,
        'modelReadable': recognizer.model_file_readable,
        'detectorPath': recognizer.resolved_detector_path,
        'detectorExists': recognizer.detector_file_exists,
        'detectorReadable': recognizer.detector_file_readable,
        'missingFiles': recognizer.missing_files,
        'detectorType': 'mediapipe_face_landmarker',
        'embeddingDim': recognizer.embedding_dim,
        'licenseVerified': recognizer.license_verified,
        'sha256Verified': recognizer.sha256_verified,
        'error': recognizer.load_error,
    }


@app.get('/health')
def health():
    return {
        'status': 'ok' if recognizer.model_loaded else 'degraded',
        **_build_diagnostics_payload(),
    }


@app.get('/ready')
def ready():
    payload = {
        'ready': recognizer.model_loaded,
        'status': 'ready' if recognizer.model_loaded else 'not_ready',
        **_build_diagnostics_payload(),
    }
    if not recognizer.model_loaded:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload)
    return payload


@app.post(
    '/api/v1/enroll',
    response_model=EnrollResponse,
    dependencies=[Depends(verify_internal_api_key)],
)
async def enroll_face(payload: EnrollRequest):
    if not recognizer.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=recognizer.load_error or 'Recognition model is not loaded.',
        )
    async with inference_semaphore:
        try:
            result = await run_in_threadpool(recognizer.enroll, payload.employeeId, payload.imageBase64)
            logger.info('Enrollment embedding generated for employeeId=%s dim=%d', payload.employeeId, result.embeddingDim)
            return result
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception('Unexpected enrollment error for employeeId=%s', payload.employeeId)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f'Recognition service error: {exc}',
            ) from exc


@app.post(
    '/api/v1/recognize',
    response_model=RecognizeResponse,
    dependencies=[Depends(verify_internal_api_key)],
)
async def recognize_face(payload: RecognizeRequest):
    if not recognizer.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=recognizer.load_error or 'Recognition model is not loaded.',
        )
    async with inference_semaphore:
        try:
            result = await run_in_threadpool(recognizer.recognize, payload)
            logger.info(
                'Recognition evaluated matched=%s employeeId=%s similarity=%.4f reason=%s',
                result.matched,
                result.employeeId or 'unknown',
                result.similarity,
                result.rejectionReason,
            )
            return result
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception('Unexpected recognition error')
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f'Recognition service error: {exc}',
            ) from exc
