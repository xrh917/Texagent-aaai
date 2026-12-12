"""
API Client for LLM Judge
=========================

Provides a unified interface for calling different LLM APIs (Claude, OpenAI, etc.)
"""

import base64
import mimetypes
import os
import time
import json
import shutil
import subprocess
import tempfile
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROJECT_CODEX_HOME = PROJECT_ROOT / ".codex-local"


@dataclass
class APIResponse:
    """Standardized API response."""

    content: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


class APIClient:
    """
    Unified API client for multiple LLM providers.

    Supports:
    - Anthropic Claude (via anthropic package)
    - OpenAI GPT (via openai package)
    - Codex CLI
    - Kimi CLI
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        timeout: int = 60,
        backend: str = "api",
        codex_bin: str = "codex",
        codex_workdir: Optional[str] = None,
        codex_model_provider: Optional[str] = None,
        kimi_bin: str = "kimi",
    ):
        """
        Initialize API client.

        Args:
            model: Model identifier
            api_key: API key (if None, reads from environment variable)
            api_base: Custom API base URL (for local models)
            timeout: Request timeout in seconds
        """
        self.model = model
        self.timeout = timeout
        self.api_base = api_base
        self.backend = (backend or "api").strip().lower()
        self.codex_bin = codex_bin or "codex"
        self.codex_workdir = codex_workdir or os.getcwd()
        self.codex_model_provider = (codex_model_provider or "").strip()
        self.kimi_bin = kimi_bin or "kimi"

        # Detect provider from explicit backend first, then model name.
        if self.backend == "codex":
            self.provider = "codex"
            self.codex_model_provider = self._resolve_default_codex_model_provider(self.codex_model_provider)
            self._init_codex()
        elif self.backend == "kimi":
            self.provider = "kimi"
            self._init_kimi()
        elif model.startswith("claude"):
            self.provider = "anthropic"
            self._init_anthropic(api_key)
        else:
            self.provider = "openai"
            self._init_openai(api_key)
        self.supports_attachments = self.provider in {"openai", "codex"}

    @staticmethod
    def _extract_toml_string_value(text: str, key: str) -> Optional[str]:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith(f"{key} ="):
                _, value = stripped.split("=", 1)
                cleaned = value.strip().strip('"').strip("'")
                return cleaned or None
        return None

    @classmethod
    def _resolve_default_codex_model_provider(cls, explicit_provider: str) -> str:
        explicit = str(explicit_provider or "").strip()
        if explicit:
            return explicit

        # Escape hatch for CI / one-off runs.
        env_override = str(os.getenv("TEXAGENT_LLM_JUDGE_CODEX_MODEL_PROVIDER", "")).strip()
        if env_override:
            return env_override

        # Prefer CODEX_HOME config (session-local and user-declared canonical config).
        config_home = str(os.getenv("CODEX_HOME", "")).strip()
        if config_home:
            cfg_path = Path(config_home) / "config.toml"
            if cfg_path.exists():
                text = cfg_path.read_text(encoding="utf-8", errors="replace")
                provider = cls._extract_toml_string_value(text, "model_provider")
                if provider:
                    return provider
        return ""

    def _resolve_codex_backup_base_url(self) -> Optional[str]:
        config_home = os.getenv("CODEX_HOME")
        if not config_home:
            return None
        config_path = Path(config_home) / "config.toml"
        if not config_path.exists():
            return None
        text = config_path.read_text(encoding="utf-8", errors="replace")
        marker = "[model_providers.backup]"
        idx = text.find(marker)
        if idx == -1:
            return None
        section = text[idx:].split("\n[", 1)[0]
        for line in section.splitlines():
            stripped = line.strip()
            if stripped.startswith("base_url"):
                _, value = stripped.split("=", 1)
                return value.strip().strip('"').strip("'")
        return None

    def _init_anthropic(self, api_key: Optional[str]):
        """Initialize Anthropic client."""
        try:
            import anthropic

            self.anthropic = anthropic
            self.aclient = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        except ImportError:
            raise ImportError(
                "anthropic package required for Claude models. "
                "Install with: pip install anthropic"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Anthropic client: {e}")

    def _init_openai(self, api_key: Optional[str]):
        """Initialize OpenAI client."""
        try:
            import openai

            self.openai = openai
            resolved_api_key = (
                api_key
                or os.getenv("CODEX_BACKUP_API_KEY")
                or os.getenv("OPENAI_API_KEY")
            )
            resolved_api_base = self.api_base or self._resolve_codex_backup_base_url()
            self.oclient = openai.OpenAI(
                api_key=resolved_api_key,
                base_url=resolved_api_base,
            )
        except ImportError:
            raise ImportError(
                "openai package required for GPT models. "
                "Install with: pip install openai"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize OpenAI client: {e}")

    def _init_codex(self) -> None:
        """Initialize Codex CLI backend."""
        resolved = self.codex_bin
        if not Path(resolved).is_absolute():
            which = shutil.which(resolved)
            if which:
                resolved = which
        if not Path(resolved).exists():
            raise RuntimeError(f"Codex binary not found: {self.codex_bin}")
        self.codex_bin_resolved = resolved

    def _init_kimi(self) -> None:
        """Initialize Kimi CLI backend."""
        resolved = self.kimi_bin
        if not Path(resolved).is_absolute():
            which = shutil.which(resolved)
            if which:
                resolved = which
        if not Path(resolved).exists():
            raise RuntimeError(f"Kimi binary not found: {self.kimi_bin}")
        self.kimi_bin_resolved = resolved

    def call(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        retry_attempts: int = 3,
        retry_delay: float = 1.0,
        attachments: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        Call the LLM API with retry logic.

        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            retry_attempts: Number of retries on failure
            retry_delay: Initial delay between retries (exponential backoff)

        Returns:
            Response text content

        Raises:
            RuntimeError: If all retry attempts fail
        """
        last_error = None

        for attempt in range(retry_attempts):
            try:
                if self.provider == "anthropic":
                    return self._call_anthropic(prompt, temperature, max_tokens)
                elif self.provider == "openai":
                    return self._call_openai(prompt, temperature, max_tokens, attachments=attachments)
                elif self.provider == "codex":
                    return self._call_codex(prompt, attachments=attachments)
                elif self.provider == "kimi":
                    return self._call_kimi(prompt)
            except Exception as e:
                last_error = e
                if attempt < retry_attempts - 1:
                    # Exponential backoff
                    time.sleep(retry_delay * (2**attempt))
                    continue
                else:
                    raise RuntimeError(
                        f"API call failed after {retry_attempts} attempts: {e}"
                    ) from last_error

    def _call_anthropic(
        self, prompt: str, temperature: float, max_tokens: int
    ) -> str:
        """Call Anthropic Claude API."""
        start_time = time.time()

        response = self.aclient.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )

        latency_ms = int((time.time() - start_time) * 1000)

        # Log usage info (can be collected for cost tracking)
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        # Extract content
        content = response.content[0].text

        return content

    @staticmethod
    def _guess_mime_type(path: str) -> str:
        mime_type, _ = mimetypes.guess_type(path)
        return mime_type or "image/png"

    def _build_openai_message_content(
        self,
        prompt: str,
        attachments: Optional[List[Dict[str, Any]]] = None,
    ) -> Any:
        if not attachments:
            return prompt
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for attachment in attachments:
            if not isinstance(attachment, dict):
                continue
            if str(attachment.get("type", "")).strip().lower() != "image":
                continue
            image_path = str(attachment.get("path", "") or "")
            if not image_path:
                continue
            raw = Path(image_path).read_bytes()
            mime_type = str(attachment.get("mime_type", "") or self._guess_mime_type(image_path))
            encoded = base64.b64encode(raw).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{encoded}",
                    },
                }
            )
        return content

    def _call_openai(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        attachments: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Call OpenAI GPT API."""
        start_time = time.time()

        response = self.oclient.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": self._build_openai_message_content(prompt, attachments)}],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        latency_ms = int((time.time() - start_time) * 1000)

        # Extract content
        content = response.choices[0].message.content

        return content

    def _call_codex(self, prompt: str, attachments: Optional[List[Dict[str, Any]]] = None) -> str:
        """Call Codex CLI non-interactively and return the last assistant message."""
        output_file = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".txt",
            delete=False,
        )
        output_file_path = Path(output_file.name)
        output_file.close()

        cmd = [
            self.codex_bin_resolved,
            "exec",
            "-c",
            "model_reasoning_effort=low",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--ephemeral",
            "--color",
            "never",
            "--cd",
            str(self.codex_workdir),
            "--model",
            self.model,
            "--output-last-message",
            str(output_file_path),
        ]
        if self.codex_model_provider:
            cmd[4:4] = ["-c", f'model_provider="{self.codex_model_provider}"']
        for attachment in attachments or []:
            if not isinstance(attachment, dict):
                continue
            if str(attachment.get("type", "")).strip().lower() != "image":
                continue
            image_path = str(attachment.get("path", "") or "")
            if not image_path:
                continue
            cmd.extend(["--image", image_path])
        # Pass the prompt through stdin instead of argv. Large TF judge payloads
        # can exceed the OS argument-length limit when supplied as a positional
        # argument, especially with rendered evidence and long diffs. Codex exec
        # reads instructions from stdin when PROMPT is "-".
        cmd.extend(["--", "-"])

        try:
            env = os.environ.copy()
            if not env.get("CODEX_HOME") and PROJECT_CODEX_HOME.exists():
                env["CODEX_HOME"] = str(PROJECT_CODEX_HOME)
            run_kwargs = {
                "input": prompt,
                "capture_output": True,
                "text": True,
                "timeout": self.timeout,
            }
            if env.get("CODEX_HOME") != os.environ.get("CODEX_HOME"):
                run_kwargs["env"] = env
            transient_markers = ("502", "bad gateway", "reconnecting", "temporarily unavailable", "rate limit", "timeout")
            max_retries = 3
            result: subprocess.CompletedProcess[str] | None = None
            for attempt in range(1, max_retries + 1):
                result = subprocess.run(cmd, **run_kwargs)
                if result.returncode == 0:
                    break
                detail = ((result.stderr or "") + "\n" + (result.stdout or "")).lower()
                if attempt < max_retries and any(marker in detail for marker in transient_markers):
                    continue
                break
            if result is None:
                raise RuntimeError("codex exec did not execute")
            if result.returncode != 0:
                stderr = (result.stderr or "").strip()
                stdout = (result.stdout or "").strip()
                diagnostic_dir = Path(
                    os.getenv(
                        "TEXAGENT_LLM_JUDGE_DIAGNOSTIC_DIR",
                        str(PROJECT_ROOT / "texagent/eval/results/llm_judge_diagnostics"),
                    )
                )
                diagnostic_dir.mkdir(parents=True, exist_ok=True)
                fd, diagnostic_name = tempfile.mkstemp(
                    prefix="codex_failure_", suffix=".json", dir=diagnostic_dir
                )
                diagnostic_path = Path(diagnostic_name)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(
                        {
                            "returncode": result.returncode,
                            "model": self.model,
                            "model_provider": self.codex_model_provider,
                            "stderr": result.stderr or "",
                            "stdout": result.stdout or "",
                        },
                        handle,
                        ensure_ascii=False,
                        indent=2,
                    )
                    handle.write("\n")

                def last_line(value: str) -> str:
                    return next((line.strip() for line in reversed(value.splitlines()) if line.strip()), "")

                summary = "; ".join(
                    part
                    for part in (
                        f"stderr: {last_line(stderr)}" if stderr else "",
                        f"stdout: {last_line(stdout)}" if stdout else "",
                    )
                    if part
                ) or "no stdout or stderr"
                raise RuntimeError(
                    f"codex exec exited {result.returncode}: {summary}; diagnostic_log={diagnostic_path}"
                )

            content = output_file_path.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                return content

            fallback = (result.stdout or "").strip()
            if fallback:
                return fallback
            raise RuntimeError("codex exec returned empty output")
        finally:
            try:
                output_file_path.unlink(missing_ok=True)
            except Exception:
                pass

    def _call_kimi(self, prompt: str) -> str:
        """Call Kimi CLI and return assistant text."""
        cmd = [
            self.kimi_bin_resolved,
            "--print",
            "--output-format",
            "stream-json",
            "--final-message-only",
            "-p",
            prompt,
        ]
        if str(self.model or "").strip():
            cmd.extend(["-m", str(self.model).strip()])

        env = dict(os.environ)
        project_root = Path(self.codex_workdir)
        program_root = project_root.parent
        project_kimi_local = program_root / ".kimi-local"
        env.setdefault("KIMI_SHARE_DIR", str(project_kimi_local / "share"))
        env.setdefault("UV_CACHE_DIR", str(project_kimi_local / "cache"))
        env.setdefault("UV_PYTHON_INSTALL_DIR", str(project_kimi_local / "python"))
        env.setdefault("UV_TOOL_BIN_DIR", str(project_kimi_local / "bin"))
        path_entries = [
            str(project_kimi_local / "bin"),
            str(project_kimi_local / "uv"),
            env.get("PATH", ""),
        ]
        env["PATH"] = os.pathsep.join(entry for entry in path_entries if entry)

        result = subprocess.run(
            cmd,
            cwd=str(self.codex_workdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            stdout = (result.stdout or "").strip()
            detail = stderr or stdout
            raise RuntimeError(f"kimi exited {result.returncode}: {detail[:600]}")

        text = result.stdout or ""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) == 1:
            try:
                payload = json.loads(lines[0])
                content = payload.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
            except Exception:
                pass

        parts: List[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if isinstance(ev, dict):
                if ev.get("type") == "text":
                    part = ev.get("part", {}) if isinstance(ev.get("part"), dict) else {}
                    chunk = part.get("text") or ev.get("text") or ""
                    if isinstance(chunk, str) and chunk:
                        parts.append(chunk)
                        continue
                content = ev.get("content")
                if isinstance(content, str) and content:
                    parts.append(content)
        merged = "".join(parts).strip()
        if merged:
            return merged
        raise RuntimeError("kimi returned empty output")


def test_api_connection(model: str = "gpt-4o-mini-2024-07-18") -> bool:
    """
    Test API connection with a simple prompt.

    Args:
        model: Model identifier to test

    Returns:
        True if connection successful, False otherwise
    """
    try:
        client = APIClient(model=model)
        response = client.call("Hello! Please respond with 'OK'.", max_tokens=10)
        return "OK" in response.upper()
    except Exception as e:
        print(f"API connection test failed: {e}")
        return False


if __name__ == "__main__":
    # Test API connection
    print("Testing API connection...")
    if test_api_connection():
        print("✓ API connection successful!")
    else:
        print("✗ API connection failed!")
        print("\nMake sure to set your API key:")
        print("  export ANTHROPIC_API_KEY='your-key-here'")
        print("  export OPENAI_API_KEY='your-key-here'")
