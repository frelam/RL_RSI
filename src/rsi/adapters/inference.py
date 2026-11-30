from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from rsi.adapters.openai_http import api_key_from_config, normalize_base_url, openai_chat
from rsi.adapters.llm import _substitute
from rsi.adapters.probes import poll_command
from rsi.adapters.templating import format_template
from rsi.core.config import check_keys
from rsi.core.errors import AdapterError
from rsi.core.interfaces import InferenceBackend
from rsi.core.registry import register
from rsi.core.types import ChatRequest, ChatResponse, Checkpoint, EndpointInfo


@register("inference", "mock")
class MockInference(InferenceBackend):
    """Deterministic policy endpoint for offline loops."""

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self._checkpoint: Checkpoint | None = None
        self.answer_template = str(self.cfg.get("answer_template", "MOCK[{{checkpoint}}] answer {{index}}"))

    def ensure(self, checkpoint: Checkpoint) -> EndpointInfo:
        if self._checkpoint is None or self._checkpoint.id != checkpoint.id:
            self.logger.info("mock endpoint now serving %s (%s)", checkpoint.id, checkpoint.model_path)
            self._checkpoint = checkpoint
        return EndpointInfo(
            base_url="mock://inference",
            model=f"mock-{checkpoint.version}",
            checkpoint_id=checkpoint.id,
            managed=False,
        )

    def supports_checkpoint_switch(self) -> bool:
        return True

    def chat(self, request: ChatRequest) -> ChatResponse:
        version = self._checkpoint.version if self._checkpoint else 0
        texts = []
        for index in range(max(1, request.n)):
            prompt = request.messages[-1].content if request.messages else ""
            texts.append(
                _substitute(
                    self.answer_template,
                    {
                        "checkpoint": version,
                        "index": index,
                        "prompt": prompt[:80],
                    },
                )
            )
        return ChatResponse(texts=texts, model=f"mock-{version}", usage={}, raw={"mock": True})


@register("inference", "openai")
class OpenAICompatibleInference(InferenceBackend):
    """Assumes an external OpenAI-compatible server is already serving the model."""

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self.base_url = normalize_base_url(str(self.cfg.require("base_url").get("base_url")))
        self.model = str(self.cfg.get("model", "default"))
        self.api_key = api_key_from_config(self.cfg)
        self.timeout_s = self.cfg.get_float("timeout_s", 300.0)
        self.max_retries = self.cfg.get_int("max_retries", 2)
        self.follow_checkpoints = self.cfg.get_bool("follow_checkpoints", False)
        self._checkpoint: Checkpoint | None = None

    def ensure(self, checkpoint: Checkpoint) -> EndpointInfo:
        if self._checkpoint is not None and self._checkpoint.id != checkpoint.id:
            if self.follow_checkpoints:
                self.logger.warning(
                    "Checkpoint changed to %s but no launch block is configured; "
                    "the external server must reload it.",
                    checkpoint.id,
                )
            else:
                self.logger.warning(
                    "Checkpoint changed to %s; this adapter points at a fixed external server.",
                    checkpoint.id,
                )
        self._checkpoint = checkpoint
        return EndpointInfo(
            base_url=self.base_url,
            model=self.model,
            checkpoint_id=checkpoint.id,
            managed=False,
        )

    def supports_checkpoint_switch(self) -> bool:
        return self.follow_checkpoints

    def chat(self, request: ChatRequest) -> ChatResponse:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        started = time.time()
        raw = openai_chat(
            base_url=self.base_url,
            model=self.model,
            messages=messages,
            api_key=self.api_key,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            n=request.n,
            stop=request.stop,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
        )
        choices = raw.get("choices") or []
        texts = [str((choice.get("message") or {}).get("content") or "") for choice in choices]
        if not texts:
            raise AdapterError(f"Inference endpoint returned no choices: {str(raw)[:1000]}")
        return ChatResponse(
            texts=texts,
            model=str(raw.get("model") or self.model),
            usage=dict(raw.get("usage") or {}),
            raw=raw,
            latency_s=time.time() - started,
        )


@register("inference", "vllm")
class VLLMLocalInference(OpenAICompatibleInference):
    """Optionally launches a local vLLM OpenAI server when the checkpoint changes.

    Config::

        infer:
          type: vllm
          model: served-model
          base_url: http://127.0.0.1:8000/v1
          launch:
            enabled: true
            command: [python, -m, vllm.entrypoints.openai.api_server,
                      --model, "{model_path}", --served-model-name, "{model}",
                      --port, "{port}"]
            startup_timeout_s: 600
    """

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self.launch_cfg = self.cfg.section("launch", required=False)
        self.launch_enabled = self.launch_cfg.get_bool("enabled", False)
        self.port = self.launch_cfg.get_int("port", 8000)
        self.startup_timeout_s = self.launch_cfg.get_float("startup_timeout_s", 600.0)
        self.launch_env = self.launch_cfg.get_dict("env", {})
        stop_probe = self.launch_cfg.section("stop_probe", required=False)
        self.stop_probe_command = stop_probe.get("command", []) or []
        self.stop_probe_interval_s = stop_probe.get_float("interval_s", 15.0)
        self.stop_probe_timeout_s = stop_probe.get_float("timeout_s", 600.0)
        strict = bool(getattr(self.runtime, "strict", False))
        check_keys(
            self.launch_cfg,
            {"enabled", "port", "startup_timeout_s", "env", "command", "stop_probe"},
            where="infer.launch",
            logger=self.logger,
            strict=strict,
        )
        check_keys(
            stop_probe,
            {"command", "interval_s", "timeout_s"},
            where="infer.launch.stop_probe",
            logger=self.logger,
            strict=strict,
        )
        self._proc = None
        self._log_handle = None
        self._served_model_path: str | None = None
        self._served_checkpoint_id: str | None = None

    def supports_checkpoint_switch(self) -> bool:
        return self.launch_enabled or self.follow_checkpoints

    def stop(self) -> None:
        self._stop_server()

    def ensure(self, checkpoint: Checkpoint) -> EndpointInfo:
        if not self.launch_enabled:
            return super().ensure(checkpoint)
        if (
            self._served_model_path == checkpoint.model_path
            and self._served_checkpoint_id == checkpoint.id
            and self._alive()
        ):
            self._checkpoint = checkpoint
            return self._info(checkpoint)
        self._stop_server()
        self._start_server(checkpoint)
        self._checkpoint = checkpoint
        return self._info(checkpoint)

    def _info(self, checkpoint: Checkpoint) -> EndpointInfo:
        return EndpointInfo(
            base_url=self.base_url,
            model=self.model,
            checkpoint_id=checkpoint.id,
            managed=True,
            pid=self._proc.pid if self._proc else None,
        )

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _launch_spec(
        self, checkpoint: Checkpoint
    ) -> tuple[str | list[str], dict[str, Any]]:
        command = self.launch_cfg.get("command", [])
        if not command:
            raise AdapterError("vllm launch.enabled=true requires launch.command")
        variables = {
            "model_path": checkpoint.model_path,
            "model": self.model,
            "port": self.port,
            "host": "127.0.0.1",
        }
        argv = format_template(command, variables)
        if not isinstance(argv, (str, list)):
            raise AdapterError("launch.command must be a string or list")
        env = format_template(self.launch_env, variables)
        return argv, env

    def _start_server(self, checkpoint: Checkpoint) -> None:
        argv, env = self._launch_spec(checkpoint)
        log_path = self.runtime.run_dir / "vllm" / f"{checkpoint.id}.log"
        self._proc, self._log_handle = self.runtime.executor.start(
            argv,
            cwd=self.runtime.run_dir,
            env={str(key): str(value) for key, value in env.items()},
            log_path=log_path,
            label="vllm.launch",
        )
        deadline = time.time() + self.startup_timeout_s
        health = self.base_url.rstrip("/") + "/models"
        while time.time() < deadline:
            if self._proc.poll() is not None:
                tail = ""
                if log_path.exists():
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise AdapterError(f"vLLM exited during startup:\n{tail}")
            try:
                with urllib.request.urlopen(health, timeout=5) as response:
                    if response.status == 200:
                        self._served_model_path = checkpoint.model_path
                        self._served_checkpoint_id = checkpoint.id
                        self.logger.info("vLLM ready at %s", self.base_url)
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(1.0)
        self._stop_server()
        raise AdapterError(f"vLLM did not become healthy within {self.startup_timeout_s}s")

    def _stop_server(self) -> None:
        was_running = self._proc is not None and self._proc.poll() is None
        if was_running:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=20)
            except Exception:  # noqa: BLE001
                self._proc.kill()
        self._proc = None
        if was_running:
            self._wait_released()
        self._served_model_path = None
        self._served_checkpoint_id = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def _wait_released(self) -> None:
        """Poll the configured probe until the device/HBM is free again."""
        if not self.stop_probe_command:
            return
        variables = {
            "model_path": self._served_model_path or "",
            "model": self.model,
            "port": self.port,
            "host": "127.0.0.1",
        }
        poll_command(
            self.runtime.executor,
            self.stop_probe_command,
            variables,
            cwd=self.runtime.run_dir,
            interval_s=self.stop_probe_interval_s,
            timeout_s=self.stop_probe_timeout_s,
            label="vllm.stop_probe",
            logger=self.logger,
            timeout_message=(
                f"vllm stop probe still busy after {self.stop_probe_timeout_s:.0f}s"
            ),
        )

    def close(self) -> None:
        self._stop_server()


# SGLang exposes the same OpenAI API surface; use the external-server adapter.
register("inference", "sglang")(OpenAICompatibleInference)
