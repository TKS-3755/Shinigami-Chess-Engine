"""Shinigami - a chess engine with personality."""

from .config import ShinigamiConfig
from .engine import ShinigamiEngine
from .transposition import TranspositionTable

__all__ = ["ShinigamiEngine", "ShinigamiConfig", "TranspositionTable"]
__version__ = "2.1.0"
