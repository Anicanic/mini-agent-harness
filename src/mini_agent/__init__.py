"""Mini Agent Harness — lightweight educational Agent Runtime."""

__version__ = "0.2.0"

from mini_agent.agent import run_agent
from mini_agent.config import AppConfig, load_config

__all__ = ["__version__", "run_agent", "AppConfig", "load_config"]
