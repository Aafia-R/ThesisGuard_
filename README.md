# ThesisGuard

Defend your thesis or FYP against a panel of three AI professors.

Upload your thesis PDF. ThesisGuard reads it, finds the weak spots, prepares examiner questions and then runs a spoken (or typed) defence session. After a few answers you get a readiness score based on what you actually demonstrated.

## How it works

| Part | What it does |
|---|---|
| PDF processing | Extracts text page by page (Tesseract OCR for scanned pages) and detects chapters and sections |
| Retrieval (RAG) | Splits the thesis into section-aware chunks and searches them with hybrid search: BM25 keyword matching plus local embeddings (bge-small, runs on your PC), merged with Reciprocal Rank Fusion. Every question and piece of feedback points back to real pages |
| Thesis analysis | An LLM reviews the thesis aspect by aspect (methodology, results, claims, ...) with evidence |
| Literature | Optional search on OpenAlex and Crossref for related papers (sends a short description of your thesis or search keywords, see [What gets sent where](#what-gets-sent-where)) |
| Question selection (CSP) | Picks a balanced set of examiner questions under constraints (coverage, no duplicates, difficulty mix) |
| Knowledge tracing (BKT) | Updates how well you know each topic after every answer |
| Next move (Expectimax) | Chooses the next question or follow-up that teaches the panel the most about you |
| Voice | Local text-to-speech (Kokoro) for the professors and local speech-to-text (faster-whisper) for your answers |

Stack: FastAPI, SQLAlchemy and SQLite on the backend; React, TypeScript and Vite on the frontend. AI goes through one OpenAI-compatible adapter, so Groq, Google Gemini and local Ollama models all work.

## Requirements

- Python 3.13
- Node.js 20 or newer
- Optional: an API key for real AI ([Groq](https://console.groq.com/keys) or [Google AI Studio](https://aistudio.google.com/apikey)), or [Ollama](https://ollama.com) running locally. Without one, ThesisGuard runs in **demo mode** (below)
- Optional: [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) for scanned PDFs

## Setup (Windows)

```powershell
git clone https://github.com/Aafia-R/ThesisGuard_.git
cd ThesisGuard_

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env
```

Open `.env` in a text editor and set `JWT_SECRET_KEY` to any long random string. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

That's enough to start in **demo mode**.

The first time a thesis is processed, ThesisGuard downloads the small local embedding model it uses for search (BAAI/bge-small-en-v1.5, about 130 MB) into `storage/models/`. Only the public model files are downloaded, and this search runs entirely on your PC. After that it works offline. If the model can't be loaded, search falls back to BM25 keyword search. Set `RETRIEVAL_EMBEDDINGS_ENABLED=false` in `.env` to turn embeddings off.

### Demo mode (no API key)

Out of the box, `.env` has `AI_DEFAULT_MODEL=demo/sample`. In demo mode:

- click **Try the sample thesis** on the home page. It adds `docs/sample_thesis/sample_thesis.pdf`, a fictional thesis with deliberate flaws (see `docs/sample_thesis/ANSWER_KEY.md`);
- analysis, examiner questions and the defence session all work, in seconds, with pre-written AI answers for that thesis;
- your answers are scored by a simple word-matching check, not a real model, and the feedback says so;
- your own thesis also works, but only gets basic results built from its sentences;
- nothing is sent to any AI provider. A banner at the top of the app shows that demo mode is on.

The real algorithms (retrieval, CSP question selection, BKT and Expectimax) run exactly as they do with real AI.

### Real AI

Get a free key from [Groq](https://console.groq.com/keys) and change these lines in `.env`:

```
AI_DEFAULT_MODEL=groq-free/gpt-oss-120b
DATA_POLICY_PROFILE=fyp_demo
GROQ_API_KEY=<your key>
```

Other models you can use for `AI_DEFAULT_MODEL` are listed in `config/ai.toml` (for example `gemini-free/gemini-2.5-flash-lite` with `GEMINI_API_KEY`, or `ollama/qwen3:8b` for a local model). Restart ThesisGuard after editing `.env`.

## Run

Double-click `start_thesisguard.bat`. It prepares the database, starts the backend and the website, and opens http://localhost:5173. Stop everything with `stop_thesisguard.bat`.

Or run it by hand in two terminals:

```powershell
# Terminal 1: backend (http://127.0.0.1:8000, API docs at /docs)
.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --reload

# Terminal 2: frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```

The database (`thesisguard.db`) is created automatically on first start. There are no migrations: if you change a model, delete `thesisguard.db` and it will be rebuilt.

To try it quickly, click **Try the sample thesis**, or upload `docs/sample_thesis/sample_thesis.pdf` yourself.

## Voice (optional)

Voice runs locally; no audio leaves your computer.

```powershell
pip install "faster-whisper>=1.1" "kokoro-onnx>=0.4"
```

Download the models (about 0.5 GB):

```powershell
mkdir C:\ThesisGuardModels\kokoro
python -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-base.en', local_dir=r'C:\ThesisGuardModels\faster-whisper-base.en')"
Invoke-WebRequest https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx -OutFile C:\ThesisGuardModels\kokoro\kokoro-v1.0.onnx
Invoke-WebRequest https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin -OutFile C:\ThesisGuardModels\kokoro\voices-v1.0.bin
```

Then add to `.env`:

```
VOICE_ENABLED=true
VOICE_STT_MODEL_PATH=C:/ThesisGuardModels/faster-whisper-base.en
VOICE_TTS_MODEL_PATH=C:/ThesisGuardModels/kokoro/kokoro-v1.0.onnx
VOICE_TTS_VOICES_PATH=C:/ThesisGuardModels/kokoro/voices-v1.0.bin
```

Without voice you can still type your answers.

## What gets sent where

- **Demo mode** (`demo/sample`) sends nothing to any AI provider: the answers are built into ThesisGuard.
- **Your AI provider** (the one in `AI_DEFAULT_MODEL`) receives excerpts of your thesis and your answers. Free tiers of Groq and Gemini may store and train on what they receive, so use a local Ollama model or a paid tier for unpublished work.
- **OpenAlex and Crossref** are used only if `LITERATURE_SEARCH_ENABLED=true`. OpenAlex receives a short description of your thesis (up to 1,400 characters, taken from the AI analysis) to find papers by meaning. If that search isn't available, OpenAlex and Crossref receive search keywords instead. The PDF itself is never sent to them.
- Everything else (your account, the PDF, the database, voice) stays on your computer.

Your API keys live only in your own `.env`, which is git-ignored.

## Tests

```powershell
python -m pytest backend/tests        # backend (no network, uses a temporary database)
cd frontend; npm test                 # frontend
```

Groq's free tier allows about 8,000 tokens per minute, so preparing questions for a full thesis can take 10 to 15 minutes. The limits are set in `config/ai.toml`.

## License

MIT, see [LICENSE](LICENSE).
