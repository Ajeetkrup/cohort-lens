"""Vercel Python entrypoint exporting the Cohort Lens FastAPI application."""

from backend.api import app

__all__ = ["app"]
