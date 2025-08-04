from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel
import librosa
import numpy as np
from typing import List
import uuid
import base64
from datetime import datetime
import logging
import os
from cryptography.fernet import Fernet
import random
import string
import json
import io
import soundfile as sf  

app = FastAPI(title="Voice Authentication API")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


voiceprints = {}  
auth_logs = []    
students = {}    
admin_configs = {}  


key = Fernet.generate_key()
cipher = Fernet(key)


class Student(BaseModel):
    student_id: str
    name: str
    email: str
    course: str
    consent_given: bool

class VoiceSample(BaseModel):
    student_id: str
    audio_data: str  
    phrase: str

class AdminConfig(BaseModel):
    verification_threshold: float
    max_retries: int
    mfa_enabled: bool


def generate_random_phrase(length=5):
    words = ['apple', 'blue', 'cloud', 'dream', 'eagle', 'forest', 'green', 'happy', 'island', 'journey']
    return ' '.join(random.choice(words) for _ in range(length))

def extract_mfcc(audio_data: bytes, sample_rate=16000):
    try:
        y, sr = sf.read(io.BytesIO(audio_data), dtype='float32')
        if sr != sample_rate:
            y = librosa.resample(y, orig_sr=sr, target_sr=sample_rate)
        mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=13)
        return np.mean(mfcc.T, axis=0)
    except Exception as e:
        logger.error(f"MFCC extraction failed: {str(e)}")
        try:
            y, sr = librosa.load(io.BytesIO(audio_data), sr=sample_rate, mono=True)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            return np.mean(mfcc.T, axis=0)
        except Exception as e2:
            logger.error(f"MFCC extraction fallback failed: {str(e2)} with data length: {len(audio_data)}")
            raise HTTPException(status_code=400, detail="Invalid audio data: Format not recognized")


def compare_voiceprints(vp1: np.ndarray, vp2: np.ndarray, threshold=0.85):
    similarity = np.dot(vp1, vp2) / (np.linalg.norm(vp1) * np.linalg.norm(vp2))
    logger.info(f"Voiceprint similarity score: {similarity:.4f}")
    return similarity, similarity >= threshold


def detect_playback_attack(audio_data: bytes, sample_rate=16000, flatness_threshold=0.1):
    try:
        y, sr = sf.read(io.BytesIO(audio_data), dtype='float32')
        if sr != sample_rate:
            y = librosa.resample(y, orig_sr=sr, target_sr=sample_rate)
        flatness = librosa.feature.spectral_flatness(y=y)[0]
        mean_flatness = np.mean(flatness)
        logger.info(f"Spectral flatness: {mean_flatness:.4f}")
        return mean_flatness > flatness_threshold
    except Exception as e:
        logger.error(f"Playback detection failed: {str(e)}")
        return False


def detect_background_noise(audio_data: bytes, sample_rate=16000, zcr_threshold=0.2, energy_threshold=0.1):
    try:
        y, sr = sf.read(io.BytesIO(audio_data), dtype='float32')
        if sr != sample_rate:
            y = librosa.resample(y, orig_sr=sr, target_sr=sample_rate)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        energy = np.sum(y**2) / len(y)
        mean_zcr = np.mean(zcr)
        logger.info(f"Noise detection: ZCR={mean_zcr:.4f}, Energy={energy:.4f}")
        return mean_zcr > zcr_threshold or energy > energy_threshold
    except Exception as e:
        logger.error(f"Noise detection failed: {str(e)}")
        return False

# Register student
@app.post("/register_student")
async def register_student(student: Student):
    try:
        if not student.consent_given:
            raise HTTPException(status_code=400, detail="Consent not given")
        students[student.student_id] = student.dict()
        return {"message": "Student registered successfully"}
    except Exception as e:
        logger.error(f"Student registration failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Registration failed")

# Enroll voice sample
@app.post("/enroll_voice")
async def enroll_voice(sample: VoiceSample):
    try:
        audio_bytes = base64.b64decode(sample.audio_data)
        encrypted_audio = cipher.encrypt(audio_bytes)
        mfcc_features = extract_mfcc(audio_bytes)
        
        voiceprint_id = str(uuid.uuid4())
        if sample.student_id not in voiceprints:
            voiceprints[sample.student_id] = []
        voiceprints[sample.student_id].append({
            "voiceprint_id": voiceprint_id,
            "mfcc_features": mfcc_features.tolist(),
            "phrase": sample.phrase,
            "encrypted_audio": encrypted_audio.decode('utf-8'),
            "timestamp": datetime.utcnow()
        })
        
        return {"voiceprint_id": voiceprint_id}
    except Exception as e:
        logger.error(f"Voice enrollment failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Voice enrollment failed")

# Authenticate voice
@app.post("/authenticate_voice")
async def authenticate_voice(sample: VoiceSample, request: Request):
    try:
        audio_bytes = base64.b64decode(sample.audio_data)
        
        if detect_background_noise(audio_bytes):
            auth_logs.append({
                "student_id": sample.student_id,
                "status": "FAIL",
                "confidence_score": 0.0,
                "timestamp": datetime.utcnow(),
                "reason": "Background noise detected",
                "client_ip": request.client.host
            })
            raise HTTPException(status_code=401, detail="Background noise detected")
        
        if detect_playback_attack(audio_bytes):
            auth_logs.append({
                "student_id": sample.student_id,
                "status": "FAIL",
                "confidence_score": 0.0,
                "timestamp": datetime.utcnow(),
                "reason": "Suspected pre-recorded audio",
                "client_ip": request.client.host
            })
            raise HTTPException(status_code=401, detail="Suspected pre-recorded audio")
        
        new_mfcc = extract_mfcc(audio_bytes)
        if sample.student_id not in voiceprints or not voiceprints[sample.student_id]:
            raise HTTPException(status_code=404, detail="No voiceprints found")
        
        for stored_print in voiceprints[sample.student_id]:
            if sample.phrase != stored_print["phrase"]:
                auth_logs.append({
                    "student_id": sample.student_id,
                    "status": "FAIL",
                    "confidence_score": 0.0,
                    "timestamp": datetime.utcnow(),
                    "reason": "Incorrect phrase",
                    "client_ip": request.client.host
                })
                raise HTTPException(status_code=401, detail="Incorrect phrase")
            
            stored_mfcc = np.array(stored_print["mfcc_features"])
            similarity, is_match = compare_voiceprints(new_mfcc, stored_mfcc)
            if is_match:
                auth_logs.append({
                    "student_id": sample.student_id,
                    "status": "PASS",
                    "confidence_score": similarity,
                    "timestamp": datetime.utcnow(),
                    "reason": "Same speaker verified",
                    "client_ip": request.client.host
                })
                return {"status": "Authenticated", "confidence": similarity, "message": "Same speaker"}
        
        auth_logs.append({
            "student_id": sample.student_id,
            "status": "FAIL",
            "confidence_score": similarity,
            "timestamp": datetime.utcnow(),
            "reason": "Different speaker detected",
            "client_ip": request.client.host
        })
        raise HTTPException(status_code=401, detail="Different speaker detected")
    except Exception as e:
        logger.error(f"Voice authentication failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Authentication error: {str(e)}")

# Admin config
@app.post("/admin/config")
async def set_config(config: AdminConfig):
    try:
        admin_configs.update(config.dict())
        return {"message": "Configuration updated"}
    except Exception as e:
        logger.error(f"Config update failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Config update failed")

# Generate report 
@app.get("/report/{student_id}")
async def generate_report(student_id: str):
    try:
        logs = [log for log in auth_logs if log["student_id"] == student_id]
        return {"student_id": student_id, "logs": logs}
    except Exception as e:
        logger.error(f"Report generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Report generation failed")


@app.post("/proctor/flag/{student_id}")
async def flag_student(student_id: str):
    try:
        auth_logs.append({
            "student_id": student_id,
            "status": "FLAGGED",
            "timestamp": datetime.utcnow(),
            "reason": "Proctor flagged suspicious activity"
        })
        return {"message": f"Student {student_id} flagged"}
    except Exception as e:
        logger.error(f"Flagging failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Flagging failed")

# Frontend
@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    with open("static/index.html", "r") as f:
        return HTMLResponse(content=f.read())