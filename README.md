# Moringa Leaf Disease Detection (4 Classes)

This project is a full-stack system for moringa leaf disease detection using your YOLO model.

- Backend: FastAPI + Ultralytics (YOLO)
- Frontend: React + Vite
- Model file: `moringa_yolov8_best.pt` at project root

## Project Structure

```text
Moringa/
├── moringa_yolov8_best.pt
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── README.md
```

## 1) Backend Setup (FastAPI)

Open terminal in project root, then:

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows CMD:
# .venv\Scripts\activate.bat
pip install -r requirements.txt
```

Copy env file:

```bash
copy .env.example .env
```

Edit `backend/.env`:

- `MODEL_PATH` (optional): if empty, it auto-uses `../moringa_yolov8_best.pt`
- `CLASS_NAMES`: put your 4 class names in index order
  - Example: `Healthy,Leaf Spot,Powdery Mildew,Rust`
- `CONFIDENCE_THRESHOLD`: default `0.25`

Run backend:

```bash
uvicorn app.main:app --reload --port 8000
```

Backend endpoints:

- `GET /health`
- `GET /classes`
- `POST /predict` (form-data: `file`)

## 2) Frontend Setup (React)

Open another terminal:

```bash
cd frontend
copy .env.example .env
npm install
npm run dev
```

Frontend runs at:

- `http://127.0.0.1:5173`

It sends API requests to:

- `VITE_API_BASE_URL` from `frontend/.env` (default: `http://127.0.0.1:8000`)

## 3) How to Use

1. Open frontend in browser.
2. Drag and drop a moringa leaf image.
3. Click **Detect Disease**.
4. See predicted class and confidence.

The backend supports both:

- YOLO classification output (`result.probs`)
- YOLO detection output (`result.boxes`)

## Notes

- If class names from model are not as expected, set `CLASS_NAMES` explicitly in `backend/.env`.
- If model file location changes, set `MODEL_PATH` in `backend/.env`.
- If no object is detected in detection mode, response returns `No disease detected`.
