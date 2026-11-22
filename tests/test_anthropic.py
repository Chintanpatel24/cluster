import json
import unittest

from cluster.anthropic import (
    is_anthropic_messages_path,
    translate_anthropic_request_to_openai,
    translate_openai_to_anthropic_response,
    AnthropicSSEStreamer,
)

class TestAnthropicTranslation(unittest.TestCase):
    def test_is_anthropic_messages_path(self):
        self.assertTrue(is_anthropic_messages_path("/v1/messages"))
        self.assertTrue(is_anthropic_messages_path("/v1/messages/"))
        self.assertTrue(is_anthropic_messages_path("/messages"))
        self.assertTrue(is_anthropic_messages_path("/messages/"))
        self.assertTrue(is_anthropic_messages_path("/v1/messages?query=1"))
        self.assertFalse(is_anthropic_messages_path("/v1/chat/completions"))
        self.assertFalse(is_anthropic_messages_path("/api/chat"))

    def test_translate_anthropic_request_basic(self):
        anthropic_req = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "You are an expert engineer.",
            "messages": [
                {"role": "user", "content": "Write hello world in python"},
            ],
            "max_tokens": 1024,
            "temperature": 0.5,
            "stream": False,
        }
        openai_req = translate_anthropic_request_to_openai(anthropic_req, default_model="qwen2.5-coder:14b")
        self.assertEqual(openai_req["model"], "qwen2.5-coder:14b")
        self.assertEqual(len(openai_req["messages"]), 2)
        self.assertEqual(openai_req["messages"][0]["role"], "system")
        self.assertEqual(openai_req["messages"][0]["content"], "You are an expert engineer.")
        self.assertEqual(openai_req["messages"][1]["role"], "user")
        self.assertEqual(openai_req["messages"][1]["content"], "Write hello world in python")
        self.assertEqual(openai_req["max_tokens"], 1024)
        self.assertEqual(openai_req["temperature"], 0.5)
        self.assertFalse(openai_req["stream"])

    def test_translate_anthropic_request_with_system_blocks(self):
        anthropic_req = {
            "system": [
                {"type": "text", "text": "Instruction 1"},
                {"type": "text", "text": "Instruction 2"},
            ],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
            ],
        }
        openai_req = translate_anthropic_request_to_openai(anthropic_req)
        self.assertEqual(openai_req["messages"][0]["role"], "system")
        self.assertIn("Instruction 1\nInstruction 2", openai_req["messages"][0]["content"])
        self.assertEqual(openai_req["messages"][1]["role"], "user")
        self.assertEqual(openai_req["messages"][1]["content"], "Hello")

    def test_translate_anthropic_request_tools_and_tool_choice(self):
        anthropic_req = {
            "messages": [{"role": "user", "content": "List files"}],
            "tools": [
                {
                    "name": "bash",
                    "description": "Execute bash command",
                    "input_schema": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                }
            ],
            "tool_choice": {"type": "auto"},
        }
        openai_req = translate_anthropic_request_to_openai(anthropic_req)
        self.assertIn("tools", openai_req)
        self.assertEqual(len(openai_req["tools"]), 1)
        tool = openai_req["tools"][0]
        self.assertEqual(tool["type"], "function")
        self.assertEqual(tool["function"]["name"], "bash")
        self.assertEqual(tool["function"]["description"], "Execute bash command")
        self.assertEqual(tool["function"]["parameters"]["properties"]["command"]["type"], "string")
        self.assertEqual(openai_req["tool_choice"], "auto")

        # Test any -> required mapping
        anthropic_req["tool_choice"] = {"type": "any"}
        req2 = translate_anthropic_request_to_openai(anthropic_req)
        self.assertEqual(req2["tool_choice"], "required")

    def test_translate_anthropic_request_multi_turn_tool_results(self):
        anthropic_req = {
            "messages": [
                {"role": "user", "content": "List directory contents"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me check..."},
                        {
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": "bash",
                            "input": {"command": "ls -l"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_01",
                            "content": "file1.txt\nfile2.txt",
                        }
                    ],
                },
            ]
        }
        openai_req = translate_anthropic_request_to_openai(anthropic_req)
        msgs = openai_req["messages"]
        self.assertEqual(len(msgs), 3)

        # Assistant message with text + tool_calls
        self.assertEqual(msgs[1]["role"], "assistant")
        self.assertEqual(msgs[1]["content"], "Let me check...")
        self.assertIn("tool_calls", msgs[1])
        tc = msgs[1]["tool_calls"][0]
        self.assertEqual(tc["id"], "toolu_01")
        self.assertEqual(tc["function"]["name"], "bash")
        self.assertIn("ls -l", tc["function"]["arguments"])

        # Tool result message
        self.assertEqual(msgs[2]["role"], "tool")
        self.assertEqual(msgs[2]["tool_call_id"], "toolu_01")
        self.assertEqual(msgs[2]["content"], "file1.txt\nfile2.txt")

    def test_translate_openai_to_anthropic_response(self):
        openai_resp = {
            "id": "chatcmpl-test-123",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "I will run ls now.",
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": json.dumps({"command": "ls"}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 15},
        }

        anthropic_resp = translate_openai_to_anthropic_response(openai_resp, requested_model="claude-3-5-sonnet")
        self.assertEqual(anthropic_resp["type"], "message")
        self.assertEqual(anthropic_resp["role"], "assistant")
        self.assertEqual(anthropic_resp["stop_reason"], "tool_use")
        self.assertEqual(len(anthropic_resp["content"]), 2)

        # Block 1: text
        self.assertEqual(anthropic_resp["content"][0]["type"], "text")
        self.assertEqual(anthropic_resp["content"][0]["text"], "I will run ls now.")

        # Block 2: tool_use
        self.assertEqual(anthropic_resp["content"][1]["type"], "tool_use")
        self.assertEqual(anthropic_resp["content"][1]["id"], "call_abc")
        self.assertEqual(anthropic_resp["content"][1]["name"], "bash")
        self.assertEqual(anthropic_resp["content"][1]["input"], {"command": "ls"})

        self.assertEqual(anthropic_resp["usage"]["input_tokens"], 20)
        self.assertEqual(anthropic_resp["usage"]["output_tokens"], 15)

    def test_anthropic_sse_streamer_text(self):
        streamer = AnthropicSSEStreamer(requested_model="claude-3-5-sonnet")

        # Chunk 1: message start and text delta
        chunk1 = {
            "choices": [{"delta": {"content": "Hello"}, "finish_reason": None}]
        }
        events1 = streamer.process_chunk(chunk1)
        raw1 = b"".join(events1).decode("utf-8")
        self.assertIn("event: message_start", raw1)
        self.assertIn("event: content_block_start", raw1)
        self.assertIn("event: content_block_delta", raw1)
        self.assertIn("Hello", raw1)

        # Chunk 2: text delta
        chunk2 = {
            "choices": [{"delta": {"content": " world!"}, "finish_reason": None}]
        }
        events2 = streamer.process_chunk(chunk2)
        raw2 = b"".join(events2).decode("utf-8")
        self.assertIn("event: content_block_delta", raw2)
        self.assertIn(" world!", raw2)

        # Finalize
        final_events = streamer.finalize()
        raw_final = b"".join(final_events).decode("utf-8")
        self.assertIn("event: content_block_stop", raw_final)
        self.assertIn("event: message_delta", raw_final)
        self.assertIn("event: message_stop", raw_final)

    def test_anthropic_sse_streamer_tool_calls(self):
        streamer = AnthropicSSEStreamer(requested_model="claude-3-5-sonnet")

        # Chunk with tool call start
        chunk1 = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_123",
                                "type": "function",
                                "function": {"name": "bash", "arguments": '{"cmd":'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        ev1 = streamer.process_chunk(chunk1)
        raw1 = b"".join(ev1).decode("utf-8")
        self.assertIn("event: content_block_start", raw1)
        self.assertIn("tool_use", raw1)
        self.assertIn("call_123", raw1)
        self.assertIn("bash", raw1)
        self.assertIn("input_json_delta", raw1)

        # Chunk with tool call argument continuation
        chunk2 = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": ' "pwd"}'}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        ev2 = streamer.process_chunk(chunk2)
        raw2 = b"".join(ev2).decode("utf-8")
        self.assertIn("input_json_delta", raw2)
        self.assertIn("pwd", raw2)

        # Finalize
        final_ev = streamer.finalize()
        raw_final = b"".join(final_ev).decode("utf-8")
        self.assertIn("tool_use", raw_final)
        self.assertIn("event: message_stop", raw_final)

if __name__ == "__main__":
    unittest.main()
