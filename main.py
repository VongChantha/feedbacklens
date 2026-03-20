import os
import hmac
import hashlib
import json
import base64
import time
import re
import logging
from datetime import datetime, timezone
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import httpx
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, field_validator
from motor.motor_asyncio import AsyncIOMotorClient
from passlib.context import CryptContext
from starlette.middleware.base import BaseHTTPMiddleware

# ── ENV VARS ──────────────────────────────────────────────────────────────────
ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD")
JWT_SECRET     = os.environ.get("JWT_SECRET")
MONGODB_URI    = os.environ.get("MONGODB_URI")
HF_TOKEN       = os.environ.get("HF_TOKEN")
RAILWAY_URL    = os.environ.get("RAILWAY_PUBLIC_DOMAIN", "")
ENABLE_DOCS    = os.environ.get("ENABLE_DOCS", "false").lower() == "true"

for var, name in [
    (ADMIN_USERNAME, "ADMIN_USERNAME"),
    (ADMIN_PASSWORD, "ADMIN_PASSWORD"),
    (JWT_SECRET,     "JWT_SECRET"),
    (MONGODB_URI,    "MONGODB_URI"),
    (HF_TOKEN,       "HF_TOKEN"),
]:
    if not var:
        raise RuntimeError(f"Environment variable {name} is not set.")

HF_URL = "https://router.huggingface.co/hf-inference/models/cardiffnlp/twitter-roberta-base-sentiment-latest"

# ── APP ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FeedbackLens API",
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url=None,
)

# ── REQUEST SIZE LIMIT (10KB max) ─────────────────────────────────────────────
class LimitBodySize(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        content_length = int(request.headers.get("content-length", 0))
        if content_length > 10_000:
            raise HTTPException(status_code=413, detail="Request body too large.")
        return await call_next(request)

app.add_middleware(LimitBodySize)

# ── CORS ──────────────────────────────────────────────────────────────────────
allowed_origin = f"https://{RAILWAY_URL}" if RAILWAY_URL else "*"
app.add_middleware(
    CORSMiddleware,
    allow_origins=[allowed_origin],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# ── MONGODB ───────────────────────────────────────────────────────────────────
mongo_client    = AsyncIOMotorClient(MONGODB_URI)
db              = mongo_client["feedbacklens"]
users_col       = db["users"]
submissions_col = db["submissions"]
ratelimits_col  = db["ratelimits"]

# ── PASSWORD HASHING ──────────────────────────────────────────────────────────
pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ── JWT ───────────────────────────────────────────────────────────────────────
def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

def b64url_decode(s: str) -> bytes:
    padding = 4 - len(s) % 4
    return base64.urlsafe_b64decode(s + "=" * padding)

def sign_jwt(payload: dict) -> str:
    header = b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body   = b64url_encode(json.dumps({**payload, "iat": int(time.time()), "exp": int(time.time()) + 8 * 3600}).encode())
    sig    = b64url_encode(hmac.new(JWT_SECRET.encode(), f"{header}.{body}".encode(), hashlib.sha256).digest())
    return f"{header}.{body}.{sig}"

def verify_jwt(token: str) -> Optional[dict]:
    try:
        header, body, sig = token.split(".")
        expected = b64url_encode(hmac.new(JWT_SECRET.encode(), f"{header}.{body}".encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(expected, sig):
            return None
        payload = json.loads(b64url_decode(body))
        if payload["exp"] < time.time():
            return None
        return payload
    except Exception:
        return None

async def get_current_user(request: Request) -> dict:
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized — please log in.")
    payload = verify_jwt(auth[7:])
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")
    return payload

async def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access only.")
    return user

async def require_student(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "student":
        raise HTTPException(status_code=403, detail="Only students can submit feedback.")
    return user

# ── RATE LIMITING ─────────────────────────────────────────────────────────────
async def check_rate_limit(ip: str) -> dict:
    doc = await ratelimits_col.find_one({"ip": ip})
    if not doc:
        return {"allowed": True, "remaining": 3}
    now = time.time() * 1000
    if doc.get("lockedUntil") and doc["lockedUntil"] <= now:
        await ratelimits_col.delete_one({"ip": ip})
        return {"allowed": True, "remaining": 3}
    if doc.get("lockedUntil") and doc["lockedUntil"] > now:
        minutes_left = round((doc["lockedUntil"] - now) / 60000)
        return {"allowed": False, "remaining": 0, "minutesLeft": minutes_left}
    remaining = max(0, 3 - doc.get("attempts", 0))
    return {"allowed": remaining > 0, "remaining": remaining}

async def record_failed_attempt(ip: str):
    doc      = await ratelimits_col.find_one({"ip": ip})
    attempts = (doc.get("attempts", 0) if doc else 0) + 1
    locked_until = (time.time() * 1000 + 60 * 60 * 1000) if attempts >= 3 else None
    await ratelimits_col.update_one(
        {"ip": ip},
        {"$set": {"ip": ip, "attempts": attempts, "lockedUntil": locked_until, "updatedAt": datetime.now(timezone.utc)}},
        upsert=True
    )

async def reset_rate_limit(ip: str):
    await ratelimits_col.delete_one({"ip": ip})

# ── HUGGINGFACE ───────────────────────────────────────────────────────────────
async def call_huggingface(text: str) -> list:
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            HF_URL,
            headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"},
            json={"inputs": text}
        )
        data = response.json()
        if isinstance(data, dict) and "error" in data:
            raise HTTPException(status_code=502, detail=f"HuggingFace error: {data['error']}")
        return data[0] if isinstance(data[0], list) else data

def to_score(label: str, score: float) -> float:
    if label == "positive": return round(score, 4)
    if label == "negative": return -round(score, 4)
    return 0.0

async def analyse_sentences(text: str) -> list:
    sentences = (re.findall(r'[^.!?]+[.!?]+', text) or [text])[:10]
    results = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        r   = await call_huggingface(s)
        top = max(r, key=lambda x: x["score"])
        results.append({"text": s, "sentiment": top["label"], "score": to_score(top["label"], top["score"])})
    return results

# ── SCHEMAS ───────────────────────────────────────────────────────────────────
class LoginRequest(BaseModel):
    username: str
    password: str

    @field_validator("username")
    @classmethod
    def validate_username(cls, v):
        if len(v) > 50:
            raise ValueError("Username too long.")
        return v.strip()

class SubmitRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, v):
        v = v.strip()
        if len(v) < 10:
            raise ValueError("Feedback must be at least 10 characters.")
        if len(v) > 2000:
            raise ValueError("Feedback must be under 2,000 characters.")
        return v

class CreateUserRequest(BaseModel):
    username: str
    password: str

    @field_validator("username")
    @classmethod
    def validate_username(cls, v):
        if not re.match(r'^[a-zA-Z0-9_]{3,30}$', v):
            raise ValueError("Username must be 3-30 characters, letters, numbers and underscores only.")
        return v.lower()

    @field_validator("password")
    @classmethod
    def validate_password(cls, v):
        if len(v) < 6:
            raise ValueError("Password must be at least 6 characters.")
        return v

# ── ROUTES ────────────────────────────────────────────────────────────────────
@app.post("/login")
async def login(body: LoginRequest, request: Request):
    ip = request.client.host
    limit = await check_rate_limit(ip)
    if not limit["allowed"]:
        raise HTTPException(status_code=429, detail=f"Too many failed attempts. Try again in {limit['minutesLeft']} minute(s).")

    valid = False
    role  = None

    if body.username == ADMIN_USERNAME and hmac.compare_digest(body.password, ADMIN_PASSWORD):
        valid = True
        role  = "admin"

    if not valid:
        user = await users_col.find_one({"username": body.username})
        if user and pwd_ctx.verify(body.password, user["passwordHash"]):
            valid = True
            role  = user.get("role", "student")

    if not valid:
        await record_failed_attempt(ip)
        remaining = limit["remaining"] - 1
        msg = f"Invalid credentials. {remaining} attempt(s) remaining." if remaining > 0 else "Too many failed attempts. Locked for 60 minutes."
        raise HTTPException(status_code=401, detail=msg)

    await reset_rate_limit(ip)
    return {"token": sign_jwt({"username": body.username, "role": role}), "role": role, "username": body.username}

@app.post("/submit")
async def submit(body: SubmitRequest, user: dict = Depends(require_student)):
    start_of_day = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    count = await submissions_col.count_documents({
        "username": user["username"],
        "submittedAt": {"$gte": start_of_day}
    })
    if count >= 3:
        raise HTTPException(status_code=429, detail="Daily submission limit reached (3 per day).")

    results   = await call_huggingface(body.text)
    top       = max(results, key=lambda x: x["score"])
    sentiment = top["label"]
    score     = to_score(top["label"], top["score"])
    sentences = await analyse_sentences(body.text)

    doc = {
        "username": user["username"],
        "text": body.text,
        "sentiment": sentiment,
        "score": score,
        "confidence": round(top["score"], 4),
        "sentences": sentences,
        "submittedAt": datetime.now(timezone.utc),
    }

    result = await submissions_col.insert_one(doc)
    return {
        "id": str(result.inserted_id), 
        "sentiment": sentiment, 
        "score": score, 
        "confidence": doc["confidence"],
        "magnitude": abs(score),  # FIX: Added magnitude field
        "sentences": sentences
    }

@app.get("/dashboard")
async def dashboard(user: dict = Depends(require_admin)):
    docs = await submissions_col.find({}).sort("submittedAt", -1).to_list(1000)
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    total_score = 0.0
    for doc in docs:
        doc["id"] = str(doc.pop("_id"))
        doc["submittedAt"] = doc["submittedAt"].isoformat()
        if doc["sentiment"] in counts:
            counts[doc["sentiment"]] += 1
        total_score += doc["score"]
    avg_score = round(total_score / len(docs), 3) if docs else 0
    return {"submissions": docs, "counts": counts, "avgScore": avg_score, "total": len(docs)}

@app.post("/admin/create-user")
async def create_user(body: CreateUserRequest, user: dict = Depends(require_admin)):
    exists = await users_col.find_one({"username": body.username})
    if exists:
        raise HTTPException(status_code=409, detail="Username already exists.")

    await users_col.insert_one({
        "username": body.username,
        "passwordHash": pwd_ctx.hash(body.password),
        "role": "student",
        "createdAt": datetime.now(timezone.utc),
    })
    return {"message": f"User '{body.username}' created successfully."}

# ── SERVE HTML FILES ──────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/robots.txt")
async def robots():
    return FileResponse("static/robots.txt", media_type="text/plain")

@app.get("/")
async def root():
    return FileResponse("static/student.html")

@app.get("/student")
async def student_page():
    return FileResponse("static/student.html")

@app.get("/admin")
async def admin_page():
    return FileResponse("static/dashboard.html")
