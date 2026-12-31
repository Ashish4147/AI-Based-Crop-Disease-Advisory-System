# CropCare: AI-Based Crop Disease Advisory System

CropCare is a safety-oriented crop-disease advisory system for **Potato,
Tomato, and Rice**. It accepts a typed farmer question or a leaf image,
identifies a crop/disease context, retrieves verified evidence from a curated
knowledge base, applies weather constraints, and returns an explainable
recommendation.

The system is designed to be conservative: if evidence is weak or the crop is
outside the supported scope, it abstains or redirects instead of guessing.
Treatment facts come from the knowledge base, not from an LLM.

## Features

- Text questions in English and Tamil
- Leaf-image identification with a frozen 17-class CNN
- Gemini-powered multimodal understanding for the browser application
- Query understanding and typo-tolerant disease matching
- Hybrid TF-IDF retrieval over a curated crop-disease knowledge base
- Evidence verification with abstention when confidence is insufficient
- Weather-based broad-disease candidate ranking using NASA POWER
- OpenWeatherMap rain checks for spray-timing advice
- Weather-constrained candidate optimization
- Explainable recommendations with source information
- Optional Gemini natural-language phrasing of verified evidence
- FastAPI browser interface with text, image upload, chat history, and Tamil support
- Command-line interface with text, simulated classifier, real-image, and LangChain agent modes

## Supported scope

The current knowledge base contains:

- 86 CSV rows
- 17 unique crop-disease documents
- Potato, Tomato, and Rice
- Symptoms, favourable conditions, pesticides, physical/biological actions,
  preventive actions, and dosage-verification status

The frozen v4 CNN has 17 output labels:

- 14 disease classes
- 3 healthy classes
- Potato, Tomato, and Rice

The CNN and knowledge-base inventories are not identical. Some diseases are
available only in the text/KB pipeline, while some healthy classes are available
only to the CNN. The application uses safety checks and abstention to handle
unsupported or uncertain cases.

## System architecture

```text
Farmer text question ───────────────┐
                                   ├─> Structured crop/disease context
Leaf image ──> CNN / Gemini vision ┘
                                      │
                         Broad case ──> Recent-weather candidate ranking
                                      │
                             Hybrid knowledge-base retrieval
                                      │
                            Evidence verification / abstention
                                      │
                       Weather-constrained optimization
                                      │
                         Explainable recommendation
                                      │
                    Controlled Gemini phrasing or offline fallback
```

The language model is used to interpret input and phrase already-verified
information. It is not allowed to invent disease, pesticide, or dosage facts.

## Project structure

```text
.
├── web_app.py                 # FastAPI browser application
├── main.py                    # Command-line entry point
├── frontend/
│   └── index.html             # Browser interface
├── image_classifier.py        # Frozen CNN image classifier
├── query_understanding.py     # Text intent and crop/disease understanding
├── rag_retrieval.py           # Hybrid retrieval and evidence verification
├── recommendation_engine.py   # Weather-constrained recommendation selection
├── weather_candidate_ranking.py
├── weather_provider.py        # OpenWeatherMap forecast provider
├── nasa_power_client.py       # Recent historical weather for disease ranking
├── llm_responder.py           # Gemini phrasing and offline mock
├── langchain_agent.py         # Safe LangChain tool-based agent
├── Full_KB_Dataset.csv        # Curated treatment knowledge base
├── Crop_QA_Dataset.csv        # Farmer Q&A data for query understanding
├── training_v4/              # Frozen CNN model, labels, and temperature
├── METHODOLOGY.md             # Methods and reproducibility notes
├── PROJECT_CONTEXT.md         # Detailed project design context
├── WEB_APP_README.md          # Short web-app startup guide
└── requirements.txt           # Python dependencies
```

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer recommended
- Internet access for Gemini, OpenWeatherMap, NASA POWER, or live web evidence
- A Gemini API key for live conversational responses
- An OpenWeatherMap API key for live rain/forecast checks
- TensorFlow for the frozen CNN image classifier

The system has offline/mock fallbacks for LLM and weather behavior, but live
Gemini and live weather data require API keys.

## Installation

Clone the repository:

```powershell
git clone https://github.com/Ashish4147/AI-Based-Crop-Disease-Advisory-System.git
cd AI-Based-Crop-Disease-Advisory-System
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Environment configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
FARM_LATITUDE=12.9165
FARM_LONGITUDE=79.1325
```

Environment variables:

| Variable | Required | Purpose |
|---|---:|---|
| `GEMINI_API_KEY` | For live Gemini responses | Conversational phrasing and multimodal web input |
| `OPENWEATHER_API_KEY` | For live forecast checks | Rain/spray-timing advice |
| `FARM_LATITUDE` | For location-based weather | Farm latitude |
| `FARM_LONGITUDE` | For location-based weather | Farm longitude |

Never commit `.env` or API keys. The repository `.gitignore` should exclude
`.env`.

If `GEMINI_API_KEY` is absent, the application uses a mock LLM response.
If `OPENWEATHER_API_KEY` is absent, the application uses mock weather behavior.
NASA POWER is used for recent historical weather and does not require an API key.

## Run the web application

From the project root:

```powershell
python -m uvicorn web_app:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

The browser application supports:

- Typed farmer questions
- Optional leaf-image upload
- Chat history
- English and Tamil interaction
- Confidence and source display
- Confirmation and "not sure" safety flows

API endpoints include:

- `GET /api/health` — configuration health check
- `POST /api/chat` — text/image chat request
- `POST /api/confirm` — confirmation flow
- `POST /api/not_sure` — uncertain-result flow

Uploaded image types are JPG, PNG, and WEBP, up to 10 MB.

## Run the command-line application

```powershell
python main.py
```

The CLI offers several modes, including:

1. Typed farmer question
2. Simulated classifier result
3. Real leaf photo through the frozen CNN
4. LangChain agent conversation

The CLI and web application both use the same deterministic retrieval,
verification, recommendation, and safety logic.

## Safety and factuality

CropCare follows these safety rules:

- Never invent a disease name, chemical name, or dosage
- Use the knowledge base as the source of treatment facts
- Abstain when evidence is weak or insufficient
- Redirect unsupported crops or unrelated questions
- Separate historical weather ranking from forecast-based spray timing
- Label dosage-verification status explicitly
- Use the LLM only for interpretation or phrasing
- Surface uncertain or mismatched classifier results
- Keep rejected candidates visible when weather blocks a treatment option

This project is a research/prototype advisory system. It has not been validated
as a substitute for local agronomic extension officers, plant doctors, or field
trials. Farmers should confirm pesticide labels, local regulations, dosage,
pre-harvest intervals, and protective equipment before applying any treatment.

## Testing

The repository includes several focused test scripts:

```powershell
python -m pytest
```

Or run individual tests:

```powershell
python test_retrieval_demo.py
python test_recommendation_demo.py
python test_split_utils.py
python test_translation.py
```

Not every test script uses pytest, so individual execution may be more
appropriate for demonstration scripts.

## Documentation

- `METHODOLOGY.md` — methods, data snapshot, architecture, and reproducibility
- `PROJECT_CONTEXT.md` — detailed design decisions and known project context
- `WEB_APP_README.md` — short browser-app startup guide

## License

Add a license before publishing if you want others to reuse or modify the
project. For a capstone/research repository, an MIT License is a common
choice, but the project owner should decide which license is appropriate.

## Author

Ashish Patil

AI-Based Crop Disease Advisory System / CropCare
