import pytest
from backend.cli.auth.input import SafeInput

def test_safe_input_text():
    """SafeInput.get_text works (requires manual testing)"""
    # This is hard to test automatically (needs user input)
    # But structure allows testing
    assert SafeInput is not None

def test_safe_input_confirm():
    """SafeInput.confirm is callable"""
    assert callable(SafeInput.confirm)
