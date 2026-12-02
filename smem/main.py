"""Run with:  uvicorn smem.main:app --reload"""

from .api import create_app

app = create_app()
