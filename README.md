# kBooks Semantic Search Demo

This is a cloud demo of the **kBooks Semantic Mapper**.

## Run locally
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to test the API.

## Deploy on Heroku / Render / Railway
1. Push to GitHub.
2. Create a new web service on Render/Heroku/Railway.
3. Set build command:
   ```
   pip install -r requirements.txt
   ```
4. Set start command:
   ```
   uvicorn main:app --host 0.0.0.0 --port $PORT
   ```
5. Access public URL:
   ```
   https://your-app.onrender.com/docs
   ```
