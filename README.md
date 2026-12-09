# Bitcoin Cycle Analytics
Single-page Streamlit application. Entry point: `streamlit_app.py`.

## Run locally
```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run streamlit_app.py
```
Deploy using the existing Streamlit Cloud repository and entry point. Coin Metrics is fetched on demand, cached for 24 hours; browser reload uses the automatic cache policy. No API key required. If network retrieval fails, the app shows a labeled cached or bundled snapshot. The snapshot is the user's supplied daily data through 2026-11-20.

## Replace old project
Back up or commit existing work first. Keep the existing `.git` directory. Remove obsolete tracked application files, then copy the contents of this archive into the repository root. Review `git status` and `git diff` before `git add -A`, commit and push. Do not copy nested project folders or old `.vs` state. See `docs/MODEL_SPECIFICATION.md` and `docs/UI_SPECIFICATION.md` before changing calculations or UI. Live API and deployed browser behavior require verification in your environment.
