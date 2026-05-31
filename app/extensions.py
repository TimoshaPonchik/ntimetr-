"""Общие расширения Flask, выделенные отдельным модулем для предотвращения
циклических импортов между ``app/__init__.py`` и ``app/models.py``."""
from __future__ import annotations

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()
