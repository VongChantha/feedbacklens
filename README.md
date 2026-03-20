# FeedbackLens v3 — Railway + FastAPI Deployment Guide

## Stack
```
Railway (FastAPI + uvicorn)
├── GET  /           → student.html
├── GET  /admin      → dashboard.html
├── POST /login
├── POST /submit
├── GET  /dashboard
└── POST /admin/create-user
        ↓                ↓
  HuggingFace       MongoDB Atlas
```

---

## Step 1 — Push to GitHub

1. Create a new GitHub repository (e.g. `feedbacklens`)
2. Push all files:
```bash
git init
git add .
git commit -m "initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/feedbacklens.git
git push -u origin main
```

---

## Step 2 — Deploy on Railway

1. Go to [railway.app](https://railway.app) → **Login with GitHub**
2. Click **New Project → Deploy from GitHub repo**
3. Select your `feedbacklens` repo
4. Railway will auto-detect Python and start building

---

## Step 3 — Add Environment Variables

Railway → your service → **Variables** tab → add these:

```
ADMIN_USERNAME  = admin
ADMIN_PASSWORD  = admin
JWT_SECRET      = (generate below)
HF_TOKEN        = hf_your_token_here
MONGODB_URI     = mongodb+srv://...
```

Generate JWT secret:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

---

## Step 4 — Get your Railway URL

Railway → your service → **Settings → Networking → Generate Domain**

Your app will be live at:
```
https://feedbacklens-production.up.railway.app
```

---

## URLs

| Page | URL |
|---|---|
| Student feedback | `https://your-railway-url/` |
| Admin dashboard  | `https://your-railway-url/admin` |
| API docs         | `https://your-railway-url/docs` |

---

## Security Checklist

- [ ] Change `ADMIN_PASSWORD` from `admin`
- [ ] Set a strong random `JWT_SECRET`
- [ ] Restrict HuggingFace token to read-only
- [ ] MongoDB Atlas IP whitelist (0.0.0.0/0 is fine for student project)
