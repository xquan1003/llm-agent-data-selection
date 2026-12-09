"""Lets agent_core.run_agent drive a Gemini model: the same `client.messages.create(...)` call and the same
response shape (content blocks of type text / tool_use, stop_reason) as the Anthropic client, translated to
and from the google-genai SDK. Reads GEMINI_API_KEY from the environment.

The conversation is rebuilt for every call from run_agent's message list. A model turn is sent back exactly
as Gemini returned it (kept on the first block as `_raw`), which preserves its thought signatures.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

from google import genai
from google.genai import types


class GeminiClient:
    def __init__(self, timeout_s: int = 180, retries: int = 4, api_key: str | None = None):
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000))
        self._retries = retries
        self._n = 0
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "retries": 0}
        self.messages = SimpleNamespace(create=self._create)

    def _contents(self, messages: list[dict]) -> list:
        out, names = [], {}
        for m in messages:
            c = m["content"]
            if m["role"] == "assistant":
                raw = next((b._raw for b in c if getattr(b, "_raw", None) is not None), None)
                for b in c:
                    if b.type == "tool_use":
                        names[b.id] = b.name
                if raw is not None:
                    out.append(raw)
                continue
            if isinstance(c, str):
                out.append(types.Content(role="user", parts=[types.Part(text=c)]))
                continue
            parts = []
            for item in c:
                if item["type"] == "tool_result":
                    parts.append(types.Part.from_function_response(name=names[item["tool_use_id"]],
                                                                   response={"result": item["content"]}))
                else:
                    parts.append(types.Part(text=item["text"]))
            out.append(types.Content(role="user", parts=parts))
        return out

    def _create(self, *, model: str, max_tokens: int, system: str, tools: list[dict], messages: list[dict], **_):
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["input_schema"]) for t in tools]
        cfg = types.GenerateContentConfig(system_instruction=system, tools=[types.Tool(function_declarations=decls)],
                                          max_output_tokens=max_tokens)
        contents = self._contents(messages)
        for attempt in range(self._retries + 1):
            try:
                r = self._client.models.generate_content(model=model, contents=contents, config=cfg)
                break
            except Exception as e:  # rate limits and server timeouts: wait and try again
                code = getattr(e, "code", None)
                daily = "PerDay" in str(e)  # a daily quota does not come back within minutes
                if attempt == self._retries or code not in (429, 500, 503, 504) or daily:
                    raise
                self.usage["retries"] += 1
                time.sleep(15 * (attempt + 1))
        u = r.usage_metadata
        self.usage["requests"] += 1
        self.usage["input_tokens"] += u.prompt_token_count or 0
        self.usage["output_tokens"] += u.candidates_token_count or 0
        self.usage["thinking_tokens"] += getattr(u, "thoughts_token_count", None) or 0
        cand = r.candidates[0] if r.candidates else None
        blocks = []
        for p in (cand.content.parts if cand and cand.content and cand.content.parts else []):
            if getattr(p, "thought", False):
                continue
            if p.function_call:
                self._n += 1
                blocks.append(SimpleNamespace(type="tool_use", id=f"gemini_{self._n}", name=p.function_call.name,
                                              input=dict(p.function_call.args or {}), _raw=None))
            elif p.text:
                blocks.append(SimpleNamespace(type="text", text=p.text, _raw=None))
        if not blocks:
            blocks.append(SimpleNamespace(type="text", text="", _raw=None))
        blocks[0]._raw = cand.content if cand and cand.content and cand.content.parts else None
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
        return SimpleNamespace(content=blocks, stop_reason=stop, usage=SimpleNamespace(
            input_tokens=u.prompt_token_count or 0,
            output_tokens=(u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", None) or 0)))
