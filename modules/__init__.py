"""
SpeechSet backend modules package.
"""
# Ensure numba and numba.core are initialized before librosa's lazy_loader compiles guvectorize ufuncs.
try:
    import numba  # noqa: F401
    import numba.core  # noqa: F401
except ImportError:
    pass

