import json
import os
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock, patch
from click.testing import CliRunner

import remote.server as rs
from cluster.cli import main
from cluster.fetch import search_models


class _MockAlpacaOpenAIHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
            return
        if self.path == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"object":"list","data":[{"id":"mock-alpaca"}]}')
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/v1/chat/completions":
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n')
                self.wfile.write(b'data: {"choices":[{"delta":{"content":" from Alpaca"}}]}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                resp = {"choices": [{"message": {"role": "assistant", "content": "Hello from Alpaca"}}]}
                self.wfile.write(json.dumps(resp).encode("utf-8"))
            return
        self.send_response(404)
        self.end_headers()


class TestAlpacaSingleHost(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.orig_models_dir = rs.ALPACA_MODELS_DIR
        rs.ALPACA_MODELS_DIR = self.tmpdir.name
        with rs.cluster_state["lock"]:
            self.orig_engine = rs.cluster_state["engine"]
            self.orig_mode = rs.cluster_state["mode"]
            self.orig_active = rs.cluster_state["active_model"]
            self.orig_token = rs.cluster_state["admin_token"]
            rs.cluster_state["engine"] = "alpaca"
            rs.cluster_state["mode"] = "single"
            rs.cluster_state["active_model"] = ""
            rs.cluster_state["alpaca_models"] = {}
            rs.cluster_state["admin_token"] = "test-alpaca-token"
            rs.cluster_state["member_token"] = "test-alpaca-token"

    def tearDown(self):
        rs.ALPACA_MODELS_DIR = self.orig_models_dir
        with rs.cluster_state["lock"]:
            rs.cluster_state["engine"] = self.orig_engine
            rs.cluster_state["mode"] = self.orig_mode
            rs.cluster_state["active_model"] = self.orig_active
            rs.cluster_state["admin_token"] = self.orig_token
        self.tmpdir.cleanup()

    def test_alpaca_sh_dry_run(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script_path = os.path.join(repo_root, "alpaca.sh")
        self.assertTrue(os.path.isfile(script_path))
        res = subprocess.run([script_path, "--dry-run"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Engine: alpaca", res.stdout)
        self.assertIn("Mode: single", res.stdout)

    def test_search_models_hf_only_excludes_ollama(self):
        results = search_models("qwen", pooled_vram_gb=30.0, hf_only=True)
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertNotEqual(r["provider"], "Ollama")
            self.assertTrue(r["pull_id"].startswith("hf.co/"))

    def test_cli_fetch_hf_flag(self):
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as cfg_dir:
            env = {"CLUSTER_CONFIG_DIR": cfg_dir, "CLUSTER_NONINTERACTIVE": "1"}
            result = runner.invoke(main, ["fetch", "qwen", "--hf"], env=env)
            self.assertEqual(result.exit_code, 0)
            self.assertIn("Searching Hugging Face GGUF models", result.output)
            self.assertIn("bartowski/Qwen2.5-14B-Instruct-GGUF", result.output)
            self.assertNotIn("Ollama", result.output)

    def test_resolve_hf_gguf_prefers_q4_k_m(self):
        mock_payload = json.dumps({
            "siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "Model-Q8_0.gguf"},
                {"rfilename": "Model-Q4_K_M.gguf"},
                {"rfilename": "mmproj-model-f16.gguf"},
            ]
        }).encode("utf-8")

        mock_resp = MagicMock()
        mock_resp.read.return_value = mock_payload
        mock_resp.__enter__.return_value = mock_resp

        with patch("remote.server.urllib.request.urlopen", return_value=mock_resp):
            repo_id, filename, url = rs.resolve_hf_gguf("hf.co/bartowski/Test-GGUF")

        self.assertEqual(repo_id, "bartowski/Test-GGUF")
        self.assertEqual(filename, "Model-Q4_K_M.gguf")
        self.assertEqual(url, "https://huggingface.co/bartowski/Test-GGUF/resolve/main/Model-Q4_K_M.gguf")

    def test_alpaca_supervisor_api_translation_and_health(self):
        # Start mock Alpaca OpenAI backend
        mock_alpaca = HTTPServer(("127.0.0.1", 0), _MockAlpacaOpenAIHandler)
        mock_port = mock_alpaca.server_address[1]
        t_backend = threading.Thread(target=mock_alpaca.serve_forever, daemon=True)
        t_backend.start()

        # Point remote.server to mock Alpaca port
        orig_port = rs.INTERNAL_ALPACA_PORT
        rs.INTERNAL_ALPACA_PORT = mock_port
        rs.cluster_state["active_model"] = "bartowski/Qwen2.5-7B-Instruct-GGUF"

        sup_server = rs.ThreadedHTTPServer(("127.0.0.1", 0), rs.ClusterSupervisorHandler)
        sup_port = sup_server.server_address[1]
        t_sup = threading.Thread(target=sup_server.serve_forever, daemon=True)
        t_sup.start()

        try:
            import http.client
            # 1. Health check reports engine=alpaca, mode=single
            conn = http.client.HTTPConnection("127.0.0.1", sup_port, timeout=5)
            conn.request("GET", "/_cluster/health", headers={"Authorization": "Bearer test-alpaca-token"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            h = json.loads(resp.read().decode("utf-8"))
            conn.close()
            self.assertEqual(h["engine"], "alpaca")
            self.assertEqual(h["mode"], "single")

            # 2. Ollama /api/chat translates to Alpaca /v1/chat/completions (streaming)
            conn = http.client.HTTPConnection("127.0.0.1", sup_port, timeout=5)
            conn.request(
                "POST",
                "/api/chat",
                body=json.dumps({
                    "model": "bartowski/Qwen2.5-7B-Instruct-GGUF",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer test-alpaca-token",
                },
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            lines = [json.loads(l) for l in resp.read().decode("utf-8").splitlines() if l.strip()]
            conn.close()
            text = "".join(l["message"]["content"] for l in lines)
            self.assertEqual(text, "Hello from Alpaca")
            self.assertTrue(lines[-1]["done"])
        finally:
            sup_server.shutdown()
            sup_server.server_close()
            mock_alpaca.shutdown()
            mock_alpaca.server_close()
            rs.INTERNAL_ALPACA_PORT = orig_port

    def test_serve_defaults_to_7070_for_alpaca(self):
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as cfg_dir:
            env = {"CLUSTER_CONFIG_DIR": cfg_dir}
            with open(os.path.join(cfg_dir, "config.json"), "w") as f:
                json.dump({"remote_url": "https://example.trycloudflare.com", "engine": "alpaca"}, f)
            with patch("cluster.cli.run_proxy") as mock_run_proxy:
                res_serve = runner.invoke(main, ["serve"], env=env)
                self.assertEqual(res_serve.exit_code, 0)
                mock_run_proxy.assert_called_with(port=7070, host="127.0.0.1", ollama_port=11434)

                res_proxy = runner.invoke(main, ["proxy"], env=env)
                self.assertEqual(res_proxy.exit_code, 0)
                mock_run_proxy.assert_called_with(port=7070, host="127.0.0.1", ollama_port=11434)

    def test_start_alpaca_falls_back_to_llama_server_when_no_serve_flag(self):
        fake_alpaca = os.path.join(self.tmpdir.name, "alpaca")
        fake_llama = os.path.join(self.tmpdir.name, "llama-server")
        fake_model = os.path.join(self.tmpdir.name, "test.gguf")
        for p in (fake_alpaca, fake_llama, fake_model):
            with open(p, "w") as f:
                f.write("")

        rs.cluster_state["alpaca_bin"] = fake_alpaca
        rs.cluster_state["llama_bin"] = fake_llama

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None

        mock_conn = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_conn.getresponse.return_value = mock_resp

        with patch("remote.server._alpaca_supports_serve", return_value=False), \
             patch("remote.server.subprocess.Popen", return_value=mock_proc) as mock_popen, \
             patch("remote.server.http.client.HTTPConnection", return_value=mock_conn):
            rs.start_alpaca_server(fake_model, "bartowski/Test-GGUF", port=7070)

        called_cmd = mock_popen.call_args[0][0]
        self.assertEqual(called_cmd[0], fake_llama)
        self.assertIn("--jinja", called_cmd)
        self.assertIn("-ngl", called_cmd)
        self.assertEqual(rs.cluster_state["active_model"], "bartowski/Test-GGUF")

    def test_interactive_chat_no_default_qwen_when_alpaca_empty(self):
        from cluster.tui import interactive_chat
        with tempfile.TemporaryDirectory() as cfg_dir:
            with open(os.path.join(cfg_dir, "config.json"), "w") as f:
                json.dump({"remote_url": "https://example.trycloudflare.com", "engine": "alpaca", "last_model": ""}, f)
            with patch.dict(os.environ, {"CLUSTER_CONFIG_DIR": cfg_dir}), \
                 patch("cluster.client.ClusterClient.health", return_value={"status": "ok", "engine": "alpaca", "active_model": "", "latency_ms": 10.0}), \
                 patch("cluster.client.ClusterClient.gpu_stats", return_value={"gpu_name": "2x Tesla T4", "vram_total_mb": 30720, "vram_used_mb": 0}), \
                 patch("cluster.client.ClusterClient.list_models", return_value=[]), \
                 patch("builtins.input") as mock_input:
                interactive_chat()
                mock_input.assert_not_called()

    def test_interactive_chat_prefers_installed_alpaca_model_over_stale_last_model(self):
        from cluster.tui import interactive_chat
        with tempfile.TemporaryDirectory() as cfg_dir:
            with open(os.path.join(cfg_dir, "config.json"), "w") as f:
                json.dump({"remote_url": "https://example.trycloudflare.com", "engine": "alpaca", "last_model": "qwen2.5:14b"}, f)
            with patch.dict(os.environ, {"CLUSTER_CONFIG_DIR": cfg_dir}), \
                 patch("cluster.client.ClusterClient.health", return_value={"status": "ok", "engine": "alpaca", "active_model": "", "latency_ms": 10.0}), \
                 patch("cluster.client.ClusterClient.gpu_stats", return_value={"gpu_name": "2x Tesla T4", "vram_total_mb": 30720, "vram_used_mb": 0}), \
                 patch("cluster.client.ClusterClient.list_models", return_value=[{"name": "Qwen_Qwen3.5-4B-Q4_K_M.gguf", "size": 2873000000}]), \
                 patch("cluster.tui.print_banner") as mock_banner, \
                 patch("builtins.input", side_effect=["/exit"]):
                interactive_chat()
                self.assertEqual(mock_banner.call_args[0][0], "Qwen_Qwen3.5-4B-Q4_K_M.gguf")


if __name__ == "__main__":
    unittest.main()
