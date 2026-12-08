"""CPU-only request routing policies shared by the service and the experiments."""

from .core import POLICIES, Request, Router
from .selectors import RoundRobinSelector

__all__ = ["POLICIES", "Request", "Router", "RoundRobinSelector"]
__version__ = "0.1.0"
