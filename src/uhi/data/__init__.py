"""Data layer: synthetic generation and real-ready loaders."""
from .synthetic import generate_scene
from .loaders import load_scene

__all__ = ["generate_scene", "load_scene"]
