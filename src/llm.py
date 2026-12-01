"""LLM orchestration, secret loading, native tool-calling loop, and defense tracing."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None

import streamlit as st
from dotenv import load_dotenv
from openai import APIConnectionError, AuthenticationError, BadRequestError, OpenAI, RateLimitError

from src.defenses import (
    build_sandwiched_user_payload,
    check_input_defense,
    inspect_model_output,
    sanitize_untrusted_text,
)
from src.prompts import SYSTEM_PROMPT
from src.rag import RetrievedChunk, format_retrieved_context
from src.tools import TOOL_SCHEMAS, ToolExecution, auto_select_fallback_tools, execute_tool

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)
SECRETS_PATH = ROOT_DIR / ".streamlit" / "secrets.toml"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
FREE_MODEL = "openrouter/free"
FALLBACK_MODEL_ATTEMPTS: tuple[tuple[str, dict | None, int], ...] = (
    ("nvidia/nemotron-3.5-lightning:free", {"reasoning": {"effort": "none"}}, 600),
    ("baidu/ernie-5.5-flash-preview:free", None, 700),
)
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
)

MODEL_PRESETS: dict[str, str] = {
    "auto": "Auto (Gemini / OpenRouter)",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite (Fast)",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    FREE_MODEL: "OpenRouter Free Models",
}


@dataclass
class ChatTurnResult:
    """Complete structured output from an EcoBite chat turn."""

    reply: str | None
    sources: list[RetrievedChunk] = field(default_factory=list)
    tool_calls: list[ToolExecution] = field(default_factory=list)
    defense_trace: list[dict[str, str]] = field(default_factory=list)
    provider_used: str = "Local Fallback"
    fallback_note: str | None = None
    blocked: bool = False


def _read_local_secret_file(name: str) -> str | None:
    """Read a key directly from .streamlit/secrets.toml if present on disk."""
    if tomllib is None or not SECRETS_PATH.is_file():
        return None
    try:
        data = tomllib.loads(SECRETS_PATH.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    value = data.get(name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def read_secret(name: str) -> str | None:
    """Load secrets cleanly: st.secrets -> environment/.env -> local secrets.toml."""
    try:
        value = st.secrets.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    except Exception:
        pass

    env_val = os.getenv(name)
    if env_val and env_val.strip():
        return env_val.strip()

    return _read_local_secret_file(name)


def get_api_key() -> str | None:
    """Load the OpenRouter key; legacy OPENAI_API_KEY supports safe local migration."""
    return read_secret("OPENROUTER_API_KEY") or read_secret("OPENAI_API_KEY")


def get_gemini_api_key() -> str | None:
    """Load the Gemini API key."""
    return read_secret("GEMINI_API_KEY")


def get_provider_status(
    openrouter_key: str | None = None,
    gemini_key: str | None = None,
) -> tuple[str, bool]:
    """Return a user-facing provider status badge and whether live LLM access is ready."""
    has_or = bool(openrouter_key if openrouter_key is not None else get_api_key())
    has_gm = bool(gemini_key if gemini_key is not None else get_gemini_api_key())
    if has_or and has_gm:
        return "Live LLM ready (OpenRouter + Gemini)", True
    if has_gm:
        return "Live LLM ready (Gemini API)", True
    if has_or:
        return "Live LLM ready (OpenRouter)", True
    return "Local fallback mode (no API key detected)", False


def friendly_api_error(error: Exception) -> str:
    """Return a useful, non-sensitive message for common OpenAI/OpenRouter/Gemini failures."""
    if isinstance(error, RateLimitError):
        return "EcoBite has reached a free-model limit or the shared model is busy. Please wait a moment and try again."
    if isinstance(error, AuthenticationError):
        return "EcoBite could not verify the API key. Check `OPENROUTER_API_KEY` or `GEMINI_API_KEY` in Streamlit secrets and restart the app."
    if isinstance(error, APIConnectionError):
        return "EcoBite could not connect to OpenRouter or Gemini. Check your internet connection, then try again."
    if isinstance(error, BadRequestError):
        return "The selected free endpoint rejected the request parameters. EcoBite switched to a safe fallback."
    return "EcoBite could not complete that request right now. Please try again in a moment."


def build_chat_messages(
    user_text: str,
    trusted_context: str,
    history: list[dict[str, Any]],
    *,
    retrieved_context: str = "",
    welcome_message: str = "",
) -> list[dict[str, str]]:
    """Build sanitized messages using Layer 2 XML Tagging + Layer 3 Sandwich Post-Prompting."""
    payload = build_sandwiched_user_payload(
        user_text=user_text,
        trusted_context=trusted_context,
        retrieved_context=retrieved_context,
    )

    prior_turns: list[dict[str, str]] = []
    for prev in history:
        role = prev.get("role")
        content = (prev.get("content") or "").strip()
        if not content or (welcome_message and content == welcome_message):
            continue
        if role not in {"user", "assistant"}:
            continue
        if not prior_turns and role == "assistant":
            continue
        if prior_turns and prior_turns[-1]["role"] == role:
            continue
        formatted = (
            f"<user_query>{sanitize_untrusted_text(content, max_chars=1200)}</user_query>"
            if role == "user"
            else content[:1200]
        )
        prior_turns.append({"role": role, "content": formatted})

    trimmed = prior_turns[-6:]
    while trimmed and trimmed[0]["role"] == "assistant":
        trimmed = trimmed[1:]
    if trimmed and trimmed[-1]["role"] == "user":
        trimmed = trimmed[:-1]

    return [{"role": "system", "content": SYSTEM_PROMPT}, *trimmed, {"role": "user", "content": payload}]


def _disable_sdk_retries(client: Any) -> None:
    """Avoid long stalls on overloaded models while keeping unittest mocks untouched."""
    if isinstance(getattr(client, "max_retries", None), int):
        client.max_retries = 0


def _call_with_tools(
    client: Any,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float | None = None,
    extra_body: dict | None = None,
    enable_tools: bool = True,
) -> tuple[str | None, list[ToolExecution]]:
    """Invoke chat completions with optional native function calling and 1 tool-execution round."""
    request_kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        request_kwargs["temperature"] = temperature
    if extra_body:
        request_kwargs["extra_body"] = extra_body
    if enable_tools:
        request_kwargs["tools"] = TOOL_SCHEMAS
        request_kwargs["tool_choice"] = "auto"

    response = client.chat.completions.create(**request_kwargs)
    message = response.choices[0].message
    raw_tool_calls = getattr(message, "tool_calls", None)

    if enable_tools and raw_tool_calls and isinstance(raw_tool_calls, (list, tuple)):
        executions: list[ToolExecution] = []
        followup_messages: list[dict[str, Any]] = list(messages)
        serialized_calls: list[dict[str, Any]] = []

        for idx, tc in enumerate(raw_tool_calls[:3]):
            fn = getattr(tc, "function", None)
            fn_name = getattr(fn, "name", None) if fn is not None else None
            fn_args_raw = getattr(fn, "arguments", "{}") if fn is not None else "{}"
            tc_id = getattr(tc, "id", f"call_{idx}")
            if not isinstance(fn_name, str) or not fn_name:
                continue
            try:
                parsed_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else dict(fn_args_raw)
            except Exception:
                parsed_args = {}
            tool_result = execute_tool(fn_name, parsed_args)
            executions.append(
                ToolExecution(
                    name=fn_name,
                    arguments=parsed_args,
                    result=tool_result,
                    via="native_function_calling",
                )
            )
            serialized_item: dict[str, Any] = {
                "id": tc_id,
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(parsed_args)},
            }
            extra_content = getattr(tc, "extra_content", None)
            if isinstance(extra_content, dict) and extra_content:
                serialized_item["extra_content"] = extra_content
            serialized_calls.append(serialized_item)

        if executions:
            dumped_msg = None
            if hasattr(message, "model_dump") and callable(message.model_dump):
                try:
                    candidate = message.model_dump(exclude_none=True)
                    if isinstance(candidate, dict) and candidate.get("tool_calls"):
                        dumped_msg = candidate
                except Exception:
                    dumped_msg = None
            if dumped_msg is not None:
                followup_messages.append(dumped_msg)
            else:
                followup_messages.append(
                    {
                        "role": "assistant",
                        "content": getattr(message, "content", None) or "",
                        "tool_calls": serialized_calls,
                    }
                )
            for tc_payload, ex in zip(serialized_calls, executions):
                followup_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_payload["id"],
                        "name": ex.name,
                        "content": json.dumps(ex.result),
                    }
                )
            second_kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": followup_messages,
                "max_tokens": max_tokens,
            }
            if temperature is not None:
                second_kwargs["temperature"] = temperature
            if extra_body:
                second_kwargs["extra_body"] = extra_body
            second_resp = client.chat.completions.create(**second_kwargs)
            final_text = (second_resp.choices[0].message.content or "").strip()
            return (final_text or None), executions

    answer = (getattr(message, "content", None) or "").strip()
    return (answer or None), []


def run_llm_turn(
    user_text: str,
    trusted_context: str,
    history: list[dict[str, Any]],
    *,
    sources: list[RetrievedChunk] | None = None,
    selected_model: str = "auto",
    temperature: float = 0.3,
    location: str = "Cebu City",
    welcome_message: str = "",
    openrouter_key: str | None = None,
    gemini_key: str | None = None,
    openai_cls: Any = OpenAI,
) -> ChatTurnResult:
    """Orchestrate multi-layer defenses, RAG context, native tools, and provider fallback."""
    rag_sources = list(sources or [])
    retrieved_text = format_retrieved_context(rag_sources)

    # Layer 1: Input Filter
    decision = check_input_defense(user_text)
    if not decision.allowed:
        return ChatTurnResult(
            reply=decision.message or "I can only assist with safe surplus food rescue.",
            sources=[],
            tool_calls=[],
            defense_trace=[
                {
                    "layer": decision.triggered_layer,
                    "status": "BLOCKED",
                    "detail": f"Rule `{decision.matched_rule or decision.reason}` intercepted the request before any LLM call.",
                },
                {"layer": "Layer 2: XML Delimiter Isolation", "status": "SKIPPED", "detail": "Blocked at Layer 1."},
                {"layer": "Layer 3: Sandwich Post-Prompting", "status": "SKIPPED", "detail": "Blocked at Layer 1."},
                {"layer": "Layer 4: Output Guardrail", "status": "SKIPPED", "detail": "No model output generated."},
            ],
            provider_used="Blocked by Layer 1 Defense",
            blocked=True,
        )

    trace: list[dict[str, str]] = [
        {"layer": "Layer 1: Input Filter", "status": "PASSED", "detail": "No injection, harm, or scope violation detected."},
        {
            "layer": "Layer 2: XML Delimiter Isolation",
            "status": "APPLIED",
            "detail": f"Wrapped query in <user_query> and {len(rag_sources)} RAG chunk(s) in <retrieved_context>.",
        },
        {
            "layer": "Layer 3: Sandwich Post-Prompting",
            "status": "APPLIED",
            "detail": "Appended post-prompt security reminder after </user_query>.",
        },
    ]

    or_key = openrouter_key if openrouter_key is not None else get_api_key()
    gm_key = gemini_key if gemini_key is not None else get_gemini_api_key()

    # Deterministic fallback tools prepared in case no API key or non-tool endpoint is used
    fallback_tools = auto_select_fallback_tools(user_text, default_area=location)

    if not or_key and not gm_key:
        trace.append({"layer": "Layer 4: Output Guardrail", "status": "PASSED", "detail": "Verified local template output."})
        return ChatTurnResult(
            reply=None,
            sources=rag_sources,
            tool_calls=fallback_tools,
            defense_trace=trace,
            provider_used="Local Fallback",
            fallback_note=(
                "Live LLM chat is in local fallback mode (no `OPENROUTER_API_KEY` or `GEMINI_API_KEY` detected). "
                "Verified local intake, RAG lookup, Python tools, and safety checklists remain active."
            ),
        )

    messages = build_chat_messages(
        user_text,
        trusted_context,
        history,
        retrieved_context=retrieved_text,
        welcome_message=welcome_message,
    )

    last_error: Exception | None = None
    prefer_gemini = selected_model.startswith("gemini-")
    provider_order = ("gemini", "openrouter") if prefer_gemini else ("openrouter", "gemini")

    for provider in provider_order:
        if provider == "openrouter" and or_key:
            model_choice = selected_model if selected_model == FREE_MODEL else FREE_MODEL
            attempts: list[tuple[str, dict | None, int]] = [
                (model_choice, {"reasoning": {"effort": "low"}}, 1200),
                (model_choice, None, 1500),
            ]
            for fb in FALLBACK_MODEL_ATTEMPTS:
                if fb[0] != model_choice:
                    attempts.append(fb)

            client = openai_cls(api_key=or_key, base_url=OPENROUTER_BASE_URL, timeout=35.0)
            _disable_sdk_retries(client)
            for model_id, extra_body, max_tokens in attempts:
                for use_tools in (True, False):
                    try:
                        answer, tool_execs = _call_with_tools(
                            client,
                            model_id,
                            messages,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            extra_body=extra_body,
                            enable_tools=use_tools,
                        )
                        if answer:
                            out_guard = inspect_model_output(answer)
                            trace.append(
                                {
                                    "layer": "Layer 4: Output Guardrail",
                                    "status": "PASSED" if out_guard.safe else "BLOCKED",
                                    "detail": (
                                        "No system-prompt or delimiter leakage detected."
                                        if out_guard.safe
                                        else "Intercepted leaked prompt phrase and substituted safe response."
                                    ),
                                }
                            )
                            return ChatTurnResult(
                                reply=out_guard.text,
                                sources=rag_sources,
                                tool_calls=tool_execs or fallback_tools,
                                defense_trace=trace,
                                provider_used=f"OpenRouter ({model_id})",
                            )
                    except AuthenticationError as err:
                        last_error = err
                        break
                    except BadRequestError as err:
                        last_error = err
                        if use_tools:
                            continue
                        break
                    except Exception as err:
                        last_error = err
                        break
                if isinstance(last_error, AuthenticationError):
                    break

        if provider == "gemini" and gm_key:
            if selected_model in GEMINI_FALLBACK_MODELS:
                gemini_models: tuple[str, ...] = (
                    selected_model,
                    *(m for m in GEMINI_FALLBACK_MODELS if m != selected_model),
                )
            else:
                gemini_models = GEMINI_FALLBACK_MODELS

            client = openai_cls(api_key=gm_key, base_url=GEMINI_BASE_URL, timeout=35.0)
            _disable_sdk_retries(client)
            for gemini_model in gemini_models:
                for use_tools in (True, False):
                    try:
                        answer, tool_execs = _call_with_tools(
                            client,
                            gemini_model,
                            messages,
                            max_tokens=1200,
                            temperature=temperature,
                            enable_tools=use_tools,
                        )
                        if answer:
                            out_guard = inspect_model_output(answer)
                            trace.append(
                                {
                                    "layer": "Layer 4: Output Guardrail",
                                    "status": "PASSED" if out_guard.safe else "BLOCKED",
                                    "detail": (
                                        "No system-prompt or delimiter leakage detected."
                                        if out_guard.safe
                                        else "Intercepted leaked prompt phrase and substituted safe response."
                                    ),
                                }
                            )
                            return ChatTurnResult(
                                reply=out_guard.text,
                                sources=rag_sources,
                                tool_calls=tool_execs or fallback_tools,
                                defense_trace=trace,
                                provider_used=f"Gemini ({gemini_model})",
                            )
                    except AuthenticationError as err:
                        last_error = err
                        break
                    except BadRequestError as err:
                        last_error = err
                        if use_tools:
                            continue
                        break
                    except Exception as err:
                        last_error = err
                        break
                if isinstance(last_error, AuthenticationError):
                    break

    trace.append({"layer": "Layer 4: Output Guardrail", "status": "PASSED", "detail": "Fell back to verified local rescue plan."})
    note = (
        f"{friendly_api_error(last_error)} Showing a verified local rescue plan instead."
        if last_error is not None
        else "The model returned an empty response, so EcoBite provided a verified local rescue plan."
    )
    return ChatTurnResult(
        reply=None,
        sources=rag_sources,
        tool_calls=fallback_tools,
        defense_trace=trace,
        provider_used="Local Fallback",
        fallback_note=note,
    )
