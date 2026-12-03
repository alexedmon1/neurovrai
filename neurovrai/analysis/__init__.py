"""
neurovrai.analysis: Group-level statistical analyses

This module provides group-level statistical analyses for neuroimaging data.

Planned Submodules
------------------
vbm : Voxel-Based Morphometry (structural analysis)
tbss : Tract-Based Spatial Statistics (DWI skeleton analysis)
melodic : Group ICA for resting-state networks
functional : ReHo, fALFF, seed-based connectivity
perfusion : Group-level CBF analysis
myelin : T1w/T2w ratio myelin mapping

Status
------
This module is under active development (Phase 3).
See docs/NEUROVRAI_ARCHITECTURE.md for implementation roadmap.
"""

try:  # the installed package's version (pyproject.toml), not a second copy of it
    from importlib.metadata import version as _version
    __version__ = _version("neurovrai")
except Exception:  # pragma: no cover - running from a tree that is not installed
    __version__ = "unknown"
__all__ = []  # Will be populated as submodules are implemented

# Placeholder - will be populated in Phase 3
