"""Blueprint: настройка и генерация теста."""
from flask import Blueprint

bp = Blueprint("tests", __name__, url_prefix="/tests")

from . import routes  # noqa: E402,F401
