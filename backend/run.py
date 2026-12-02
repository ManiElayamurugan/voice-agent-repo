"""Start the LinguaBridge local service:  python run.py"""
import uvicorn

from app import config

if __name__ == "__main__":
    uvicorn.run("app.main:app", host=config.HOST, port=config.PORT, ws_max_size=4 * 1024 * 1024)
