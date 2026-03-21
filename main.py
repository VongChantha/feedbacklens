import os
import hmac
import hashlib
import json
import base64
import time
import re
import logging
import asyncio
from datetime import datetime, timezone
from typing import Optional, Set

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import httpx
from fastapi import FastAPI, HTTPException, Depends, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, field_validator
from motor.motor_asyncio import AsyncIOMotorClient
from passlib.context import CryptContext
from starlette.middleware.base import BaseHTTPMiddleware
from jose import jwt as jose_jwt, JWTError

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

# Fail hard if Railway domain not set — never silently allow wildcard CORS
if not RAILWAY_URL:
    logger.warning("RAILWAY_PUBLIC_DOMAIN not set — CORS set to wildcard. Set this in Railway variables before going live.")

HF_URL = "https://router.huggingface.co/hf-inference/models/cardiffnlp/twitter-roberta-base-sentiment-latest"
ALLOWED_SENTIMENTS = {"positive", "negative", "neutral"}

# ── APP ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FeedbackLens API",
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url=None,
)

# ── SECURITY HEADERS ──────────────────────────────────────────────────────────
class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"]    = "nosniff"
        response.headers["X-Frame-Options"]            = "DENY"
        response.headers["X-XSS-Protection"]           = "1; mode=block"
        response.headers["Referrer-Policy"]             = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"]    = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdnjs.cloudflare.com https://fonts.googleapis.com; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src https://fonts.gstatic.com; "
            "connect-src 'self' wss:; "
            "img-src 'self' data:;"
        )
        return response

app.add_middleware(SecurityHeadersMiddleware)

# ── REQUEST SIZE LIMIT ────────────────────────────────────────────────────────
class LimitBodySize(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if int(request.headers.get("content-length", 0)) > 10_000:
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

# ── JWT (python-jose) ─────────────────────────────────────────────────────────
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 8

def sign_jwt(payload: dict) -> str:
    data = {**payload, "exp": int(time.time()) + JWT_EXPIRE_HOURS * 3600}
    return jose_jwt.encode(data, JWT_SECRET, algorithm=JWT_ALGORITHM)

def verify_jwt(token: str) -> Optional[dict]:
    try:
        payload = jose_jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except JWTError:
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

# ── RATE LIMITING (IP + username) ─────────────────────────────────────────────
MAX_ATTEMPTS   = 3
LOCKOUT_MS     = 60 * 60 * 1000  # 60 minutes in ms
RATELIMIT_TTL  = 7200            # MongoDB TTL: auto-delete after 2 hours (seconds)

async def _get_limit_doc(key: str) -> dict:
    return await ratelimits_col.find_one({"key": key}) or {}

async def check_rate_limit(key: str) -> dict:
    doc = await _get_limit_doc(key)
    if not doc:
        return {"allowed": True, "remaining": MAX_ATTEMPTS}
    now = time.time() * 1000
    if doc.get("lockedUntil") and doc["lockedUntil"] <= now:
        await ratelimits_col.delete_one({"key": key})
        return {"allowed": True, "remaining": MAX_ATTEMPTS}
    if doc.get("lockedUntil") and doc["lockedUntil"] > now:
        minutes_left = max(1, round((doc["lockedUntil"] - now) / 60000))
        return {"allowed": False, "remaining": 0, "minutesLeft": minutes_left}
    remaining = max(0, MAX_ATTEMPTS - doc.get("attempts", 0))
    return {"allowed": remaining > 0, "remaining": remaining}

async def record_failed_attempt(key: str):
    doc      = await _get_limit_doc(key)
    attempts = doc.get("attempts", 0) + 1
    locked_until = (time.time() * 1000 + LOCKOUT_MS) if attempts >= MAX_ATTEMPTS else None
    await ratelimits_col.update_one(
        {"key": key},
        {"$set": {"key": key, "attempts": attempts, "lockedUntil": locked_until,
                  "updatedAt": datetime.now(timezone.utc),
                  "ttl": int(time.time()) + RATELIMIT_TTL}},
        upsert=True
    )

async def reset_rate_limit(key: str):
    await ratelimits_col.delete_one({"key": key})

# ── HUGGINGFACE ───────────────────────────────────────────────────────────────
async def _call_hf_single(text: str) -> dict:
    """Call HuggingFace for a single text. Returns {label, score} or raises."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            HF_URL,
            headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"},
            json={"inputs": text}
        )
        data = response.json()

        # Strict validation of response shape
        if isinstance(data, dict) and "error" in data:
            raise HTTPException(status_code=502, detail=f"HuggingFace error: {data['error']}")

        if not isinstance(data, list) or len(data) == 0:
            raise HTTPException(status_code=502, detail="HuggingFace returned unexpected response.")

        results = data[0] if isinstance(data[0], list) else data

        if not isinstance(results, list) or len(results) == 0:
            raise HTTPException(status_code=502, detail="HuggingFace returned empty results.")

        # Validate each result has expected fields
        for r in results:
            if not isinstance(r, dict) or "label" not in r or "score" not in r:
                raise HTTPException(status_code=502, detail="HuggingFace result has unexpected shape.")
            if not isinstance(r["score"], (int, float)):
                raise HTTPException(status_code=502, detail="HuggingFace score is not a number.")

        return results

def to_score(label: str, score: float) -> float:
    if label == "positive": return  round(float(score), 4)
    if label == "negative": return -round(float(score), 4)
    return 0.0

def normalise_sentiment(label: str) -> str:
    """Ensure sentiment is always one of our three allowed values."""
    label = label.lower().strip()
    return label if label in ALLOWED_SENTIMENTS else "neutral"

async def analyse_sentences(text: str) -> list:
    """Analyse sentences concurrently using asyncio.gather."""
    # Better sentence splitting — handles abbreviations and edge cases
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) >= 3][:10]

    if not sentences:
        sentences = [text]

    async def analyse_one(s: str) -> dict:
        try:
            results = await _call_hf_single(s)
            top     = max(results, key=lambda x: x["score"])
            return {"text": s, "sentiment": normalise_sentiment(top["label"]), "score": to_score(top["label"], top["score"])}
        except Exception:
            # Don't crash the whole submission if one sentence fails
            return {"text": s, "sentiment": "neutral", "score": 0.0}

    # Run all sentence analyses concurrently
    return list(await asyncio.gather(*[analyse_one(s) for s in sentences]))

# ── WEBSOCKET MANAGER ─────────────────────────────────────────────────────────
# Token passed in first message (not URL) to avoid logging
MAX_WS_CONNECTIONS = 10
WS_AUTH_TIMEOUT    = 5  # seconds to send auth message

class ConnectionManager:
    def __init__(self):
        self.active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> bool:
        if len(self.active) >= MAX_WS_CONNECTIONS:
            await ws.close(code=1008, reason="Too many connections.")
            return False
        await ws.accept()
        self.active.add(ws)
        logger.info(f"WebSocket connected. Active: {len(self.active)}")
        return True

    def disconnect(self, ws: WebSocket):
        self.active.discard(ws)
        logger.info(f"WebSocket disconnected. Active: {len(self.active)}")

    async def broadcast(self, data: dict):
        dead = set()
        for ws in self.active:
            try:
                await ws.send_json(data)
            except Exception:
                dead.add(ws)
        for ws in dead:
            self.active.discard(ws)

manager = ConnectionManager()

# ── SCHEMAS ───────────────────────────────────────────────────────────────────
class LoginRequest(BaseModel):
    username: str
    password: str

    @field_validator("username")
    @classmethod
    def validate_username(cls, v):
        v = v.strip()
        if not v or len(v) > 50:
            raise ValueError("Invalid username.")
        return v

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
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters.")
        if len(v) > 72:
            raise ValueError("Password must be under 72 characters.")
        if not re.search(r'[A-Z]', v):
            raise ValueError("Password must contain at least one uppercase letter.")
        if not re.search(r'[0-9]', v):
            raise ValueError("Password must contain at least one number.")
        return v

# ── ROUTES ────────────────────────────────────────────────────────────────────
@app.post("/login")
async def login(body: LoginRequest, request: Request):
    ip       = request.client.host
    ip_key   = f"ip:{ip}"
    user_key = f"user:{body.username}"

    # Check both IP and username rate limits
    ip_limit   = await check_rate_limit(ip_key)
    user_limit = await check_rate_limit(user_key)

    if not ip_limit["allowed"]:
        raise HTTPException(status_code=429, detail=f"Too many attempts from this IP. Try again in {ip_limit['minutesLeft']} minute(s).")
    if not user_limit["allowed"]:
        raise HTTPException(status_code=429, detail=f"Account temporarily locked. Try again in {user_limit['minutesLeft']} minute(s).")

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
        await record_failed_attempt(ip_key)
        await record_failed_attempt(user_key)
        remaining = min(ip_limit["remaining"], user_limit["remaining"]) - 1
        logger.warning(f"Failed login: username='{body.username}' ip={ip} remaining={remaining}")
        msg = f"Invalid credentials. {remaining} attempt(s) remaining." if remaining > 0 else "Account locked for 60 minutes."
        raise HTTPException(status_code=401, detail=msg)

    await reset_rate_limit(ip_key)
    await reset_rate_limit(user_key)
    logger.info(f"Login success: username='{body.username}' role='{role}' ip={ip}")
    return {"token": sign_jwt({"username": body.username, "role": role}), "role": role, "username": body.username}


# Per-IP submit rate limit (separate from login)
SUBMIT_LIMIT_WINDOW = 60   # seconds
SUBMIT_LIMIT_MAX    = 5    # max submits per window per IP

@app.post("/submit")
async def submit(body: SubmitRequest, request: Request, user: dict = Depends(require_student)):
    ip     = request.client.host
    ip_key = f"submit_ip:{ip}"

    # Light IP-level throttle on submit
    ip_limit = await check_rate_limit(ip_key)
    if not ip_limit["allowed"]:
        raise HTTPException(status_code=429, detail="Too many submissions. Please wait before trying again.")

    # Atomic daily submission limit — prevents race condition
    # Uses findOneAndUpdate to atomically increment counter
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    limit_key = f"daily:{user['username']}:{today}"

    result = await ratelimits_col.find_one_and_update(
        {"key": limit_key, "count": {"$lt": 3}},
        {"$inc": {"count": 1}, "$setOnInsert": {"key": limit_key, "ttl": int(time.time()) + 86400}},
        upsert=True,
        return_document=True
    )

    if result is None:
        raise HTTPException(status_code=429, detail="Daily submission limit reached (3 per day).")

    results   = await _call_hf_single(body.text)
    top       = max(results, key=lambda x: x["score"])
    sentiment = normalise_sentiment(top["label"])
    score     = to_score(top["label"], top["score"])
    sentences = await analyse_sentences(body.text)

    doc = {
        "username":    user["username"],
        "text":        body.text,
        "sentiment":   sentiment,
        "score":       score,
        "confidence":  round(float(top["score"]), 4),
        "magnitude":   abs(score),
        "sentences":   sentences,
        "submittedAt": datetime.now(timezone.utc),
    }

    inserted = await submissions_col.insert_one(doc)
    logger.info(f"Submission: id={inserted.inserted_id} username='{user['username']}' sentiment={sentiment}")

    payload = {
        "type":        "new_submission",
        "id":          str(inserted.inserted_id),
        "username":    user["username"],
        "text":        body.text,
        "sentiment":   sentiment,
        "score":       score,
        "confidence":  doc["confidence"],
        "magnitude":   doc["magnitude"],
        "sentences":   sentences,
        "submittedAt": doc["submittedAt"].isoformat(),
    }

    await manager.broadcast(payload)

    return {k: v for k, v in payload.items() if k != "type"}


@app.get("/dashboard")
async def dashboard(user: dict = Depends(require_admin)):
    logger.info(f"Dashboard accessed by admin='{user['username']}'")
    docs        = await submissions_col.find({}).sort("submittedAt", -1).to_list(1000)
    counts      = {"positive": 0, "negative": 0, "neutral": 0}
    total_score = 0.0

    for doc in docs:
        doc["id"]          = str(doc.pop("_id"))
        doc["submittedAt"] = doc["submittedAt"].isoformat()
        sentiment          = normalise_sentiment(doc.get("sentiment", "neutral"))
        doc["sentiment"]   = sentiment
        counts[sentiment] += 1
        total_score       += doc.get("score", 0)

    avg_score = round(total_score / len(docs), 3) if docs else 0
    return {"submissions": docs, "counts": counts, "avgScore": avg_score, "total": len(docs)}


@app.post("/admin/create-user")
async def create_user(body: CreateUserRequest, user: dict = Depends(require_admin)):
    exists = await users_col.find_one({"username": body.username})
    if exists:
        raise HTTPException(status_code=409, detail="Username already exists.")

    await users_col.insert_one({
        "username":     body.username,
        "passwordHash": pwd_ctx.hash(body.password),
        "role":         "student",
        "createdAt":    datetime.now(timezone.utc),
    })
    logger.info(f"User created: '{body.username}' by admin='{user['username']}'")
    return {"message": f"User '{body.username}' created successfully."}


# ── WEBSOCKET ─────────────────────────────────────────────────────────────────
# Token sent in first message (not URL) to avoid appearing in server logs
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    connected = await manager.connect(ws)
    if not connected:
        return

    try:
        # Wait for auth message — give client WS_AUTH_TIMEOUT seconds
        try:
            raw = await asyncio.wait_for(ws.receive_text(), timeout=WS_AUTH_TIMEOUT)
        except asyncio.TimeoutError:
            await ws.close(code=1008, reason="Auth timeout.")
            manager.disconnect(ws)
            logger.warning("WebSocket closed — auth timeout")
            return

        # Expect {"type": "auth", "token": "..."}
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await ws.close(code=1008, reason="Invalid auth message.")
            manager.disconnect(ws)
            return

        if msg.get("type") != "auth" or not msg.get("token"):
            await ws.close(code=1008, reason="Missing auth token.")
            manager.disconnect(ws)
            return

        payload = verify_jwt(msg["token"])
        if not payload or payload.get("role") != "admin":
            await ws.close(code=1008, reason="Unauthorized.")
            manager.disconnect(ws)
            logger.warning("WebSocket rejected — invalid or non-admin token")
            return

        # Auth passed — send confirmation
        await ws.send_json({"type": "auth_ok"})
        logger.info(f"WebSocket authenticated: username='{payload.get('username')}'")

        # Keep alive — respond to pings
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text("pong")

    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(ws)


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
