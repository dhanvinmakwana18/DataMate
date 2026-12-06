"""Pytest configuration for backend tests.

Sets TESTING=true so Qdrant uses in-memory storage (:memory:) instead of
file-based storage at data/qdrant, avoiding cross-test storage lock conflicts.
"""
import os

os.environ.setdefault("TESTING", "true")
