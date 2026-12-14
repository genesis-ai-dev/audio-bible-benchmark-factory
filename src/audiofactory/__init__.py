"""Bible Brain Audio Factory — reproducible audio AI training & benchmark factory."""

from __future__ import annotations

from .hybrid_tls import install as _install_hybrid_tls

__version__ = "0.1.0"
__all__ = ["__version__"]

_install_hybrid_tls()
