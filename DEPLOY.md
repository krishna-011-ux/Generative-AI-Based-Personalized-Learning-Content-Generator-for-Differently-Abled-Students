# Deploy guide (step by step)

## A. Deploy NOW (no training needed, ~10 minutes)
The app loads your existing model `Ankit99716/simplifier-t5` from Hugging Face.
1. Open your GitHub repo. Click **Add file > Upload files**.
2. Upload ALL files from this folder, including the hidden `.streamlit/config.toml`
   (in GitHub web: create it with **Add file > Create new file**, name `.streamlit/config.toml`, paste content).
   Replace the old `app.py`, `requirements.txt`, `train.py`. Commit.
3. Go to https://share.streamlit.io, open your existing app > **Reboot app** (or it redeploys automatically).
4. Wait 2-5 minutes, open the app and test with "Photosynthesis" and a pasted paragraph.

## B. Upgrade the model (bigger dataset)
1. Open `train_colab.ipynb` in https://colab.research.google.com (File > Upload notebook).
2. Runtime > Change runtime type > T4 GPU.
3. Create a Hugging Face WRITE token: huggingface.co > Settings > Access Tokens.
4. Run all cells. Training prints validation loss; evaluate prints Flesch, ROUGE-L, SARI.
5. The model is uploaded to `Ankit99716/simplifier-t5` automatically. Reboot the Streamlit app.
   If t5-base is too slow on free hosting, run `python train.py` (t5-small) instead.

## C. Other hosting options
- Docker: `docker build -t learner .` then `docker run -p 8501:8501 learner`
- Hugging Face Spaces: New Space > Streamlit > upload the same files.

## D. Before ETE
Run the 14 test cases, collect 10+ feedback responses (Feedback tab > download CSV),
fill the results table, take screenshots, update the report using the report-updates doc.

## Troubleshooting
- "Trained model could not be loaded": check HF_MODEL_ID in app.py and that the Hugging Face repo is public.
- Out of memory on Streamlit Cloud: use t5-small, not t5-base.
- Topic not found: Wikipedia may be unreachable; paste text instead.
- Database resets on restart: download the feedback CSV the same day.
