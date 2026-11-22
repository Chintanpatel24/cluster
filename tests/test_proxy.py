import http.client
import json
import os
import tempfile
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
import unittest

from cluster.config import update_config
from cluster.proxy import ThreadedHTTPServer, OllamaProxyHandler

class MockUpstreamOllama(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        auth = self.headers.get("Authorization", "")
        if self.path == "/api/tags":
            if auth != "Bearer secret-proxy-token":
                self.send_response(401)
                self.send_header("Connection", "close")
                self.end_headers()
                return
            body = b'{"models": [{"name": "llama3.1:8b"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.send_header("Connection", "close")
        self.end_headers()

    def do_POST(self):
        auth = self.headers.get("Authorization", "")
        if auth != "Bearer secret-proxy-token":
            self.send_response(401)
            self.send_header("Connection", "close")
            self.end_headers()
            return

        if self.path == "/v1/chat/completions":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length) if content_length > 0 else b""
            req = json.loads(body.decode("utf-8"))

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                # Stream SSE chunks
                chunks = [
                    b'data: {"id":"cmpl-1","choices":[{"delta":{"content":"Hello"}}]}\n\n',
                    b'data: {"id":"cmpl-1","choices":[{"delta":{"content":" Claude!"}}]}\n\n',
                    b'data: [DONE]\n\n',
                ]
                for c in chunks:
                    hex_len = f"{len(c):X}\r\n".encode("latin-1")
                    self.wfile.write(hex_len + c + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return

            # Non-streaming OpenAI response with tool call or text
            tools_called = []
            if req.get("tools"):
                tools_called.append({
                    "id": "call_12345",
                    "type": "function",
                    "function": {
                        "name": req["tools"][0]["function"]["name"],
                        "arguments": json.dumps({"command": "ls -la"}),
                    },
                })

            resp_payload = {
                "id": "chatcmpl-test-abc",
                "object": "chat.completion",
                "created": 1234567890,
                "model": req.get("model", "qwen2.5-coder:14b"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Executing tool..." if tools_called else "Hello world",
                            "tool_calls": tools_called if tools_called else None,
                        },
                        "finish_reason": "tool_calls" if tools_called else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 18},
            }
            body_resp = json.dumps(resp_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body_resp)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body_resp)
            return

        if self.path == "/api/generate":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length) if content_length > 0 else b""
            req = json.loads(body.decode("utf-8"))

            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            # Stream chunks
            chunks = [
                b'{"response": "Hello"}',
                b'{"response": " world"}',
                b'{"done": true}',
            ]
            for c in chunks:
                hex_len = f"{len(c):X}\r\n".encode("latin-1")
                self.wfile.write(hex_len + c + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return

        self.send_response(404)
        self.send_header("Connection", "close")
        self.end_headers()

class TestProxy(unittest.TestCase):
    def test_proxy_root_and_unconfigured(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.environ.get("CLUSTER_CONFIG_DIR")
            os.environ["CLUSTER_CONFIG_DIR"] = tmpdir
            
            proxy_server = ThreadedHTTPServer(("127.0.0.1", 0), OllamaProxyHandler)
            proxy_port = proxy_server.server_port
            t = threading.Thread(target=proxy_server.serve_forever, daemon=True)
            t.start()

            try:
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port)

                # Root route check
                conn.request("GET", "/")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8")
                self.assertIn("Ollama is running", body)

                # When no remote is configured, API requests should return 503
                conn.request("GET", "/api/tags")
                resp503 = conn.getresponse()
                self.assertEqual(resp503.status, 503)
                data = json.loads(resp503.read().decode("utf-8"))
                self.assertIn("not connected to a remote cloud runner", data["error"])
                conn.close()
            finally:
                proxy_server.shutdown()
                proxy_server.server_close()
                if orig:
                    os.environ["CLUSTER_CONFIG_DIR"] = orig
                else:
                    os.environ.pop("CLUSTER_CONFIG_DIR", None)

    def test_proxy_forwarding_and_streaming(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.environ.get("CLUSTER_CONFIG_DIR")
            os.environ["CLUSTER_CONFIG_DIR"] = tmpdir

            upstream = HTTPServer(("127.0.0.1", 0), MockUpstreamOllama)
            upstream_port = upstream.server_port
            up_t = threading.Thread(target=upstream.serve_forever, daemon=True)
            up_t.start()

            update_config(remote_url=f"http://127.0.0.1:{upstream_port}", auth_token="secret-proxy-token")

            proxy_server = ThreadedHTTPServer(("127.0.0.1", 0), OllamaProxyHandler)
            proxy_port = proxy_server.server_port
            proxy_t = threading.Thread(target=proxy_server.serve_forever, daemon=True)
            proxy_t.start()

            try:
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port)

                # Verify proxy forward of /api/tags
                conn.request("GET", "/api/tags")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                tags_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(tags_data["models"][0]["name"], "llama3.1:8b")

                # Verify streaming chunked response of /api/generate
                post_body = json.dumps({"prompt": "hi"}).encode("utf-8")
                conn.request("POST", "/api/generate", body=post_body, headers={"Content-Type": "application/json"})
                resp_stream = conn.getresponse()
                self.assertEqual(resp_stream.status, 200)
                self.assertEqual(resp_stream.getheader("Transfer-Encoding"), "chunked")

                stream_data = resp_stream.read().decode("utf-8")
                self.assertIn("Hello", stream_data)
                self.assertIn("world", stream_data)

                conn.close()
            finally:
                proxy_server.shutdown()
                proxy_server.server_close()
                upstream.shutdown()
                upstream.server_close()
                if orig:
                    os.environ["CLUSTER_CONFIG_DIR"] = orig
                else:
                    os.environ.pop("CLUSTER_CONFIG_DIR", None)

    def test_ollama_endpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.environ.get("CLUSTER_CONFIG_DIR")
            os.environ["CLUSTER_CONFIG_DIR"] = tmpdir

            # Configure remote so endpoints requiring connection succeed
            update_config(remote_url="http://127.0.0.1:54321", auth_token="tok", last_model="qwen2.5:14b")

            proxy_server = ThreadedHTTPServer(("127.0.0.1", 0), OllamaProxyHandler)
            proxy_port = proxy_server.server_port
            proxy_t = threading.Thread(target=proxy_server.serve_forever, daemon=True)
            proxy_t.start()

            try:
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port)

                # Test /api/version
                conn.request("GET", "/api/version")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                ver_data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("version", ver_data)

                # Test /api/ps
                conn.request("GET", "/api/ps")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                ps_data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("models", ps_data)
                self.assertGreaterEqual(len(ps_data["models"]), 1)
                self.assertIn("size_vram", ps_data["models"][0])

                # Test /api/tags (returns synthesized/proxied model)
                conn.request("GET", "/api/tags")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                tags_data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("models", tags_data)
                self.assertGreaterEqual(len(tags_data["models"]), 1)
                m = tags_data["models"][0]
                self.assertEqual(m["name"], "qwen2.5:14b")
                self.assertIn("details", m)

                # Test /api/show context length metadata (num_ctx: 32768)
                show_req = json.dumps({"name": "qwen2.5:14b"}).encode("utf-8")
                conn.request("POST", "/api/show", body=show_req, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                show_data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("modelfile", show_data)
                self.assertIn("details", show_data)
                self.assertEqual(show_data["details"]["num_ctx"], 32768)
                self.assertEqual(show_data["details"]["context_length"], 32768)
                self.assertEqual(show_data["model_info"]["context_length"], 32768)
                self.assertEqual(show_data["model_info"]["num_ctx"], 32768)

                # Test /v1/models context length metadata (num_ctx: 32768)
                conn.request("GET", "/v1/models")
                resp_v1 = conn.getresponse()
                self.assertEqual(resp_v1.status, 200)
                models_data = json.loads(resp_v1.read().decode("utf-8"))
                self.assertIn("data", models_data)
                self.assertGreaterEqual(len(models_data["data"]), 1)
                self.assertEqual(models_data["data"][0]["context_length"], 32768)
                self.assertEqual(models_data["data"][0]["num_ctx"], 32768)

                conn.close()
            finally:
                proxy_server.shutdown()
                proxy_server.server_close()
                if orig:
                    os.environ["CLUSTER_CONFIG_DIR"] = orig
                else:
                    os.environ.pop("CLUSTER_CONFIG_DIR", None)

    def test_anthropic_messages_non_streaming_and_streaming(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.environ.get("CLUSTER_CONFIG_DIR")
            os.environ["CLUSTER_CONFIG_DIR"] = tmpdir

            upstream = HTTPServer(("127.0.0.1", 0), MockUpstreamOllama)
            upstream_port = upstream.server_port
            up_t = threading.Thread(target=upstream.serve_forever, daemon=True)
            up_t.start()

            update_config(remote_url=f"http://127.0.0.1:{upstream_port}", auth_token="secret-proxy-token", last_model="qwen2.5-coder:14b")

            proxy_server = ThreadedHTTPServer(("127.0.0.1", 0), OllamaProxyHandler)
            proxy_port = proxy_server.server_port
            proxy_t = threading.Thread(target=proxy_server.serve_forever, daemon=True)
            proxy_t.start()

            try:
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port)

                # 1. Non-streaming /v1/messages with tools
                anthropic_body = json.dumps({
                    "model": "claude-3-5-sonnet-20241022",
                    "system": "You are a coding assistant.",
                    "messages": [{"role": "user", "content": "List files in directory"}],
                    "tools": [
                        {
                            "name": "bash",
                            "description": "Run shell command",
                            "input_schema": {
                                "type": "object",
                                "properties": {"command": {"type": "string"}},
                                "required": ["command"],
                            },
                        }
                    ],
                    "stream": False,
                }).encode("utf-8")

                conn.request("POST", "/v1/messages", body=anthropic_body, headers={"Content-Type": "application/json", "x-api-key": "test-key"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                resp_json = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp_json["type"], "message")
                self.assertEqual(resp_json["role"], "assistant")
                self.assertEqual(resp_json["stop_reason"], "tool_use")
                self.assertIn("content", resp_json)
                self.assertEqual(resp_json["content"][1]["type"], "tool_use")
                self.assertEqual(resp_json["content"][1]["name"], "bash")
                self.assertEqual(resp_json["content"][1]["input"], {"command": "ls -la"})

                # 2. Streaming /v1/messages
                stream_body = json.dumps({
                    "model": "claude-3-5-sonnet-20241022",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True,
                }).encode("utf-8")

                conn.request("POST", "/v1/messages", body=stream_body, headers={"Content-Type": "application/json"})
                resp_stream = conn.getresponse()
                self.assertEqual(resp_stream.status, 200)
                self.assertIn("text/event-stream", resp_stream.getheader("Content-Type"))
                stream_content = resp_stream.read().decode("utf-8")
                self.assertIn("event: message_start", stream_content)
                self.assertIn("event: content_block_delta", stream_content)
                self.assertIn("Hello", stream_content)
                self.assertIn("event: message_stop", stream_content)

                conn.close()
            finally:
                proxy_server.shutdown()
                proxy_server.server_close()
                upstream.shutdown()
                upstream.server_close()
                if orig:
                    os.environ["CLUSTER_CONFIG_DIR"] = orig
                else:
                    os.environ.pop("CLUSTER_CONFIG_DIR", None)

if __name__ == "__main__":
    unittest.main()
