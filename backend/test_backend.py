"""Legacy fixture imports. The test suite now lives in tests/test_backend.py."""
from tests.test_backend import PATIENT, client, training_rows

__all__ = ["PATIENT", "client", "training_rows"]
