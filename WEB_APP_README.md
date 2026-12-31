# CropCare multimodal web app

This adds a browser frontend and FastAPI backend around the existing crop-disease pipeline.
The same Gemini model accepts a farmer's text and an optional leaf image. The model only
identifies the crop/disease; treatment facts are still taken from `Full_KB_Dataset.csv` and
the existing verification/recommendation code.

## Start it

From PowerShell in this folder:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn web_app:app --reload
```

Open `http://127.0.0.1:8000` in a browser.

## Required local configuration

The existing `.env` file must contain `GEMINI_API_KEY`. Do not paste the key into the
frontend or commit it. `OPENWEATHER_API_KEY`, `FARM_LATITUDE`, and `FARM_LONGITUDE` are
optional; without them, the app uses mock weather and skips location-based timing data.

## API endpoints

- `GET /api/health` — confirms whether the local Gemini configuration is present.
- `POST /api/chat` — multipart form with `message`, `history`, and optional `image`.

Supported image types are JPG, PNG, and WEBP, up to 10 MB.
