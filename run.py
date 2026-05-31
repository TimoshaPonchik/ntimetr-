"""Точка входа в приложение.

Запуск для разработки:
    python run.py

Запуск через flask CLI:
    flask --app run:app run --debug
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

from app import create_app

app = create_app()


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=5000, debug=debug)
