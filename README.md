# AI Datasheet backend (Block 1)

Python 3.10-3.12 (scikit-learn 1.3.2, the version your scaler was saved with).

1. Unzip your Models.zip so the .pkl and .txt files sit directly in `models/`.
2. `python -m venv .venv`, then `.venv\Scripts\activate` (Windows)
3. `pip install -r requirements.txt`
4. `python -m pytest -q`
5. `uvicorn app.main:app --port 5000`

API docs: http://127.0.0.1:5000/docs. The current Angular app works unchanged.
