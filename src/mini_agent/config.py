"""Unified configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


class ConfigError(Exception):
    """Raised when configuration is invalid or incomplete."""


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be a float, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be an int, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class LLMConfig:
    """LLM client settings."""

    base_url: str = "http://127.0.0.1:8000/v1/chat/completions"
    model: str = "qwen-local"
    api_key: str | None = None
    connect_timeout: float = 5.0
    request_timeout: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    extra_body: dict = field(default_factory=dict)


@dataclass
class RuntimeFeatures:
    """Ablatable runtime capabilities. Defaults match full_runtime."""

    normalizer_enabled: bool = True
    format_repair_enabled: bool = True
    error_feedback_enabled: bool = True
    loop_detection_enabled: bool = True
    output_truncation_enabled: bool = True

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


EXPERIMENT_PRESETS: dict[str, RuntimeFeatures] = {
    "full_runtime": RuntimeFeatures(),
    "no_normalizer": RuntimeFeatures(normalizer_enabled=False),
    "no_format_repair": RuntimeFeatures(format_repair_enabled=False),
    "no_error_feedback": RuntimeFeatures(error_feedback_enabled=False),
    "no_loop_detection": RuntimeFeatures(loop_detection_enabled=False),
    "no_output_truncation": RuntimeFeatures(output_truncation_enabled=False),
}


def get_experiment_features(name: str) -> RuntimeFeatures:
    """Return a copy of a named experiment preset."""
    if name not in EXPERIMENT_PRESETS:
        known = ", ".join(sorted(EXPERIMENT_PRESETS))
        raise ConfigError(f"Unknown experiment {name!r}. Known: {known}")
    preset = EXPERIMENT_PRESETS[name]
    return RuntimeFeatures(**preset.to_dict())


@dataclass
class AgentConfig:
    """Agent runtime safeguards and limits."""

    max_steps: int = 12
    max_tool_calls: int = 20
    max_repeated_actions: int = 3
    max_repeated_observations: int = 3
    max_runtime_seconds: float = 300.0
    max_tool_output_chars: int = 4000
    workspace_root: str = "workspace"
    trace_dir: str = "traces"
    shell_timeout: float = 30.0
    allow_shell_string: bool = True
    max_parse_retries: int = 1
    tools_config_path: str = "tools.json"
    features: RuntimeFeatures = field(default_factory=RuntimeFeatures)


@dataclass
class AppConfig:
    """Top-level application configuration."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    def ensure_directories(self) -> None:
        """Create workspace and trace directories if missing."""
        Path(self.agent.workspace_root).mkdir(parents=True, exist_ok=True)
        Path(self.agent.trace_dir).mkdir(parents=True, exist_ok=True)
        Path(self.agent.trace_dir, "tool_outputs").mkdir(parents=True, exist_ok=True)


def load_config() -> AppConfig:
    """Load configuration from environment variables with sensible defaults."""
    seed_raw = _env("MINI_AGENT_LLM_SEED")
    seed = int(seed_raw) if seed_raw is not None else None

    llm = LLMConfig(
        base_url=_env("MINI_AGENT_LLM_BASE_URL", LLMConfig.base_url) or LLMConfig.base_url,
        model=_env("MINI_AGENT_LLM_MODEL", LLMConfig.model) or LLMConfig.model,
        api_key=_env("MINI_AGENT_LLM_API_KEY"),
        connect_timeout=_env_float("MINI_AGENT_LLM_CONNECT_TIMEOUT", LLMConfig.connect_timeout),
        request_timeout=_env_float("MINI_AGENT_LLM_REQUEST_TIMEOUT", LLMConfig.request_timeout),
        max_retries=_env_int("MINI_AGENT_LLM_MAX_RETRIES", LLMConfig.max_retries),
        retry_backoff_seconds=_env_float(
            "MINI_AGENT_LLM_RETRY_BACKOFF", LLMConfig.retry_backoff_seconds
        ),
        temperature=_env_float("MINI_AGENT_LLM_TEMPERATURE", LLMConfig.temperature),
        top_p=_env_float("MINI_AGENT_LLM_TOP_P", LLMConfig.top_p),
        max_tokens=_env_int("MINI_AGENT_LLM_MAX_TOKENS", LLMConfig.max_tokens),
        seed=seed,
    )

    agent = AgentConfig(
        max_steps=_env_int("MINI_AGENT_MAX_STEPS", AgentConfig.max_steps),
        max_tool_calls=_env_int("MINI_AGENT_MAX_TOOL_CALLS", AgentConfig.max_tool_calls),
        max_repeated_actions=_env_int(
            "MINI_AGENT_MAX_REPEATED_ACTIONS", AgentConfig.max_repeated_actions
        ),
        max_repeated_observations=_env_int(
            "MINI_AGENT_MAX_REPEATED_OBSERVATIONS",
            AgentConfig.max_repeated_observations,
        ),
        max_runtime_seconds=_env_float(
            "MINI_AGENT_MAX_RUNTIME_SECONDS", AgentConfig.max_runtime_seconds
        ),
        max_tool_output_chars=_env_int(
            "MINI_AGENT_MAX_TOOL_OUTPUT_CHARS", AgentConfig.max_tool_output_chars
        ),
        workspace_root=_env("MINI_AGENT_WORKSPACE_ROOT", AgentConfig.workspace_root)
        or AgentConfig.workspace_root,
        trace_dir=_env("MINI_AGENT_TRACE_DIR", AgentConfig.trace_dir) or AgentConfig.trace_dir,
        shell_timeout=_env_float("MINI_AGENT_SHELL_TIMEOUT", AgentConfig.shell_timeout),
        allow_shell_string=_env_bool(
            "MINI_AGENT_ALLOW_SHELL_STRING", AgentConfig.allow_shell_string
        ),
        max_parse_retries=_env_int(
            "MINI_AGENT_MAX_PARSE_RETRIES", AgentConfig.max_parse_retries
        ),
        tools_config_path=_env("MINI_AGENT_TOOLS_CONFIG", AgentConfig.tools_config_path)
        or AgentConfig.tools_config_path,
        features=RuntimeFeatures(
            normalizer_enabled=_env_bool("MINI_AGENT_NORMALIZER_ENABLED", True),
            format_repair_enabled=_env_bool("MINI_AGENT_FORMAT_REPAIR_ENABLED", True),
            error_feedback_enabled=_env_bool("MINI_AGENT_ERROR_FEEDBACK_ENABLED", True),
            loop_detection_enabled=_env_bool("MINI_AGENT_LOOP_DETECTION_ENABLED", True),
            output_truncation_enabled=_env_bool("MINI_AGENT_OUTPUT_TRUNCATION_ENABLED", True),
        ),
    )

    if llm.max_retries < 0:
        raise ConfigError("MINI_AGENT_LLM_MAX_RETRIES must be >= 0")
    if agent.max_steps < 1:
        raise ConfigError("MINI_AGENT_MAX_STEPS must be >= 1")
    if agent.max_tool_output_chars < 32:
        raise ConfigError("MINI_AGENT_MAX_TOOL_OUTPUT_CHARS must be >= 32")

    config = AppConfig(llm=llm, agent=agent)
    config.ensure_directories()
    return config
