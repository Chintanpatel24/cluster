"""
Anthropic Messages API Translation Layer for cluster.
Translates between Anthropic Messages API (/v1/messages) and OpenAI / Ollama backends.
Enables native Claude Code (and similar harnesses) support via ANTHROPIC_BASE_URL.
"""

import json
import logging
import secrets
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

logger = logging.getLogger("cluster.anthropic")


def is_anthropic_messages_path(path: str) -> bool:
    """Check if the request path targets the Anthropic Messages API."""
    cleaned = path.split("?")[0].rstrip("/")
    return cleaned in ("/v1/messages", "/messages")


def translate_anthropic_request_to_openai(
    body: Dict[str, Any], default_model: str = "qwen2.5-coder:14b"
) -> Dict[str, Any]:
    """
    Translate an Anthropic /v1/messages JSON request to OpenAI /v1/chat/completions format.
    Handles system prompt, multi-turn messages, tools (input_schema -> parameters),
    tool_choice, and streaming.
    """
    requested_model = body.get("model", "")
    # If the client requests a Claude model (or generic model), use the cluster's active model
    # while preserving coding model intent
    if not requested_model or "claude" in requested_model.lower():
        model = default_model
    else:
        model = requested_model

    openai_messages: List[Dict[str, Any]] = []

    # 1. System prompt translation
    system_field = body.get("system")
    if system_field:
        if isinstance(system_field, str):
            openai_messages.append({"role": "system", "content": system_field})
        elif isinstance(system_field, list):
            text_parts = []
            for block in system_field:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    text_parts.append(block)
            if text_parts:
                openai_messages.append({"role": "system", "content": "\n".join(text_parts)})

    # 2. Messages translation
    raw_messages = body.get("messages", [])
    for msg in raw_messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if isinstance(content, str):
            openai_messages.append({"role": role, "content": content})
        elif isinstance(content, list):
            text_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                b_type = block.get("type")
                if b_type == "text":
                    text_parts.append(block.get("text", ""))
                elif b_type == "tool_use":
                    call_id = block.get("id") or f"call_{secrets.token_hex(10)}"
                    fn_name = block.get("name", "")
                    fn_input = block.get("input", {})
                    args_str = json.dumps(fn_input) if isinstance(fn_input, dict) else str(fn_input)
                    tool_calls.append({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": args_str,
                        },
                    })
                elif b_type == "tool_result":
                    # Tool result sent by user in response to assistant tool_use
                    result_content = block.get("content", "")
                    if isinstance(result_content, list):
                        sub_texts = [
                            b.get("text", "") for b in result_content if isinstance(b, dict) and b.get("type") == "text"
                        ]
                        result_content = "\n".join(sub_texts)
                    elif not isinstance(result_content, str):
                        result_content = json.dumps(result_content)

                    tool_use_id = block.get("tool_use_id") or ""
                    openai_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": result_content,
                    })

            if text_parts or tool_calls:
                m_obj: Dict[str, Any] = {"role": role, "content": "".join(text_parts)}
                if tool_calls:
                    m_obj["tool_calls"] = tool_calls
                openai_messages.append(m_obj)

    out_body: Dict[str, Any] = {
        "model": model,
        "messages": openai_messages,
    }

    # 3. Stream option
    if "stream" in body:
        out_body["stream"] = bool(body["stream"])

    # 4. Max tokens
    if "max_tokens" in body:
        out_body["max_tokens"] = body["max_tokens"]

    # 5. Temperature and top_p
    if "temperature" in body:
        out_body["temperature"] = body["temperature"]
    if "top_p" in body:
        out_body["top_p"] = body["top_p"]

    # 6. Stop sequences
    if "stop_sequences" in body:
        out_body["stop"] = body["stop_sequences"]

    # 7. Tools translation (Anthropic input_schema -> OpenAI parameters)
    raw_tools = body.get("tools")
    if raw_tools and isinstance(raw_tools, list):
        openai_tools = []
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            })
        out_body["tools"] = openai_tools

    # 8. Tool choice translation
    tool_choice = body.get("tool_choice")
    if tool_choice:
        if isinstance(tool_choice, dict):
            tc_type = tool_choice.get("type")
            if tc_type == "auto":
                out_body["tool_choice"] = "auto"
            elif tc_type == "any":
                out_body["tool_choice"] = "required"
            elif tc_type == "tool":
                out_body["tool_choice"] = {
                    "type": "function",
                    "function": {"name": tool_choice.get("name", "")},
                }
            else:
                out_body["tool_choice"] = "auto"
        elif isinstance(tool_choice, str):
            out_body["tool_choice"] = tool_choice

    return out_body


def translate_openai_to_anthropic_response(
    openai_resp: Dict[str, Any], requested_model: str = "claude-3-5-sonnet-20241022"
) -> Dict[str, Any]:
    """
    Translate an OpenAI /v1/chat/completions non-streaming response into Anthropic Messages API format.
    """
    choices = openai_resp.get("choices", [])
    choice = choices[0] if choices else {}
    message = choice.get("message", {})

    content_blocks: List[Dict[str, Any]] = []

    # Text content block
    text_content = message.get("content")
    if text_content:
        content_blocks.append({"type": "text", "text": text_content})

    # Tool calls blocks
    tool_calls = message.get("tool_calls") or []
    for tc in tool_calls:
        fn = tc.get("function", {})
        fn_name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            parsed_args = {"raw": raw_args}

        content_blocks.append({
            "type": "tool_use",
            "id": tc.get("id") or f"toolu_{secrets.token_hex(12)}",
            "name": fn_name,
            "input": parsed_args,
        })

    # Finish reason mapping
    finish_reason = choice.get("finish_reason", "stop")
    if finish_reason in ("tool_calls", "function_call"):
        stop_reason = "tool_use"
    elif finish_reason == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"

    usage = openai_resp.get("usage", {})
    return {
        "id": openai_resp.get("id") or f"msg_{secrets.token_hex(12)}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


class AnthropicSSEStreamer:
    """
    Parses OpenAI Server-Sent Events stream (/v1/chat/completions)
    and formats as Anthropic Messages API SSE stream.
    """

    def __init__(self, requested_model: str = "claude-3-5-sonnet-20241022", msg_id: Optional[str] = None):
        self.requested_model = requested_model
        self.msg_id = msg_id or f"msg_{secrets.token_hex(12)}"
        self.has_sent_start = False
        self.text_block_index: Optional[int] = None
        self.tool_blocks: Dict[int, Dict[str, Any]] = {}  # index -> {block_index, id, name}
        self.next_block_index = 0
        self.total_output_tokens = 0
        self.final_stop_reason = "end_turn"

    def format_event(self, event_type: str, data_dict: Dict[str, Any]) -> bytes:
        data_json = json.dumps(data_dict)
        return f"event: {event_type}\ndata: {data_json}\n\n".encode("utf-8")

    def handle_message_start(self) -> bytes:
        if self.has_sent_start:
            return b""
        self.has_sent_start = True
        return self.format_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.requested_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )

    def process_chunk(self, chunk_data: Dict[str, Any]) -> List[bytes]:
        events: List[bytes] = []
        if not self.has_sent_start:
            events.append(self.handle_message_start())

        choices = chunk_data.get("choices", [])
        if not choices:
            return events

        choice = choices[0]
        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason")

        # 1. Text Delta
        text_content = delta.get("content")
        if text_content:
            self.total_output_tokens += 1
            if self.text_block_index is None:
                self.text_block_index = self.next_block_index
                self.next_block_index += 1
                events.append(
                    self.format_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": self.text_block_index,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                )

            events.append(
                self.format_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self.text_block_index,
                        "delta": {"type": "text_delta", "text": text_content},
                    },
                )
            )

        # 2. Tool Calls Delta
        tool_calls = delta.get("tool_calls")
        if tool_calls and isinstance(tool_calls, list):
            self.total_output_tokens += 2
            for tc in tool_calls:
                tc_idx = tc.get("index", 0)
                if tc_idx not in self.tool_blocks:
                    block_idx = self.next_block_index
                    self.next_block_index += 1
                    call_id = tc.get("id") or f"toolu_{secrets.token_hex(10)}"
                    fn_name = tc.get("function", {}).get("name", "")
                    self.tool_blocks[tc_idx] = {
                        "block_index": block_idx,
                        "id": call_id,
                        "name": fn_name,
                    }
                    events.append(
                        self.format_event(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": call_id,
                                    "name": fn_name,
                                    "input": {},
                                },
                            },
                        )
                    )

                arg_chunk = tc.get("function", {}).get("arguments")
                if arg_chunk:
                    block_idx = self.tool_blocks[tc_idx]["block_index"]
                    events.append(
                        self.format_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": arg_chunk,
                                },
                            },
                        )
                    )

        if finish_reason:
            if finish_reason in ("tool_calls", "function_call"):
                self.final_stop_reason = "tool_use"
            elif finish_reason == "length":
                self.final_stop_reason = "max_tokens"
            else:
                self.final_stop_reason = "end_turn"

        return events

    def finalize(self) -> List[bytes]:
        events: List[bytes] = []
        if not self.has_sent_start:
            events.append(self.handle_message_start())

        # Close open text block if any
        if self.text_block_index is not None:
            events.append(
                self.format_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": self.text_block_index},
                )
            )

        # Close open tool blocks
        for info in self.tool_blocks.values():
            events.append(
                self.format_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": info["block_index"]},
                )
            )

        events.append(
            self.format_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": self.final_stop_reason,
                        "stop_sequence": None,
                    },
                    "usage": {"output_tokens": max(1, self.total_output_tokens)},
                },
            )
        )
        events.append(self.format_event("message_stop", {"type": "message_stop"}))
        return events
