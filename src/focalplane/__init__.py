"""Flat fibre-positioner modules populated on a focal surface, and the defocus of their fibres.

    from focalplane import FocalPlane
    fp = FocalPlane.from_config("configs/must.yaml")
    fp.summary()
"""
from importlib.metadata import version

from .focalplane import FocalPlane
from .module import Module
from .populate import ALIGNMENTS, Paving, semi_frameless
from .surface import Asphere, Surface

__all__ = ["ALIGNMENTS", "Asphere", "FocalPlane", "Module", "Paving", "Surface", "semi_frameless"]
__version__ = version("focalplane")                 # set in pyproject.toml
