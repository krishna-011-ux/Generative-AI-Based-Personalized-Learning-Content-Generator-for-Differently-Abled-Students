# Generative AI-Based Personalized Learning Content Generator for Differently-Abled Students

A Streamlit app that turns complex study material into short, simple English for **hearing-impaired students**.
Live app: https://ujpjabjcabyx7ezhp6wxok.streamlit.app/ | Model: https://huggingface.co/Ankit99716/simplifier-t5

## Features
- Input: topic (fetched from Wikipedia), pasted text, or PDF upload
- Three levels: Standard, Simple (1 T5 pass), Very simple (2 T5 passes + short sentences)
- Three content types: Short notes, Simplified explanation, Topic summary (extractive ranking + T5)
- Flesch Reading Ease before vs after, original vs simplified comparison
- Difficult-word glossary, topic image, auto-generated quiz
- Student profile, progress tracking and feedback form (SQLite)
- Font size slider and high-contrast mode, TXT download
- Honest labels: output is marked as model output or fallback

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Docker: `docker build -t learner . && docker run -p 8501:8501 learner`

## Train on a large dataset (Colab GPU)
```bash
pip install -r requirements-train.txt
python train.py                  # t5-small; trains on ASSET (~20k) + WikiAuto sample (up to 60k) + data.csv, writes model_dump/ and test.csv
# python train.py t5-base         # better but slow; use EXTRA=20000 with it
HF_REPO=yourname/simplifier-t5 python train.py   # also uploads to Hugging Face
python evaluate.py               # Flesch, ROUGE-L, SARI on held-out test.csv
```
Then set `HF_MODEL_ID` in `app.py` to your repo and redeploy.

## Deploy
Streamlit Community Cloud: push to GitHub, select `app.py`. Or use the Dockerfile on Render / Hugging Face Spaces / any VPS.

## Limitations
- ASSET gives sentence-level simplification, so very technical text may still be hard.
- Wikipedia content is not verified; AI output can contain mistakes.
- SQLite data on free cloud hosting may reset on restart.
- Results must be measured (`evaluate.py`) and tested with real users before any effectiveness claim.
