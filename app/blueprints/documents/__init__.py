"""Blueprint: загрузка и индексирование документов."""
from flask import Blueprint

bp = Blueprint("documents", __name__, url_prefix="/")

from . import routes  # noqa: E402,F401
