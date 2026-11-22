import http.client
import json
import os
import socket
import subprocess
import time
import unittest

from cluster.proxy import get_go_server_path, GoProxyProcessWrapper

def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

class TestGoServerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.go_bin = get_go_server_path()
        if not cls.go_bin or not os.path.exists(cls.go_bin):
            raise unittest.SkipTest("Go binary bin/cluster-server not found or not compiled.")

    def test_go_binary_detection(self):
        path = get_go_server_path()
        self.assertIsNotNone(path)
        self.assertTrue(os.path.isfile(path))
        self.assertTrue(os.access(path, os.X_OK))

    def test_go_leader_server_lifecycle_and_endpoints(self):
        port = get_free_port()
        proc = subprocess.Popen(
            [self.go_bin, "--mode", "leader", "--port", str(port), "--workers", "2"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.4)

        try:
            # 1. Health check
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/_cluster/health")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertEqual(data.get("service"), "cluster")
            self.assertEqual(data.get("health"), "HEALTHY")

            # 2. Status
            conn.request("GET", "/_cluster/status")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            status_data = json.loads(resp.read().decode())
            self.assertEqual(status_data.get("expected_workers"), 2)
            self.assertIn("workers", status_data)

            # 3. GPU telemetry
            conn.request("GET", "/_cluster/gpu")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            gpu_data = json.loads(resp.read().decode())
            self.assertIn("vram_total_mb", gpu_data)

            # 4. Ollama mock tags & show
            conn.request("GET", "/api/tags")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            tags_data = json.loads(resp.read().decode())
            self.assertIn("models", tags_data)

            conn.request("GET", "/api/version")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            ver_data = json.loads(resp.read().decode())
            self.assertEqual(ver_data.get("version"), "0.5.7")

            # 5. Worker join
            join_payload = json.dumps({
                "name": "notebook-1",
                "gpu_name": "NVIDIA A100-SXM4-40GB",
                "vram_total_mb": 40960,
                "port": 50052,
                "token": "cluster-worker-test",
            })
            conn.request("POST", "/_cluster/worker/join", body=join_payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            join_data = json.loads(resp.read().decode())
            self.assertEqual(join_data.get("status"), "joined")

            # 6. Model deploy
            deploy_payload = json.dumps({
                "model": "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
                "token": "cluster-admin-test",
            })
            conn.request("POST", "/_cluster/deploy", body=deploy_payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            deploy_data = json.loads(resp.read().decode())
            self.assertEqual(deploy_data.get("status"), "deployed")
            self.assertEqual(deploy_data.get("model"), "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF")

            conn.close()
        finally:
            proc.terminate()
            proc.wait(timeout=2.0)

    def test_go_proxy_forwarding(self):
        leader_port = get_free_port()
        proxy_port = get_free_port()

        leader_proc = subprocess.Popen(
            [self.go_bin, "--mode", "leader", "--port", str(leader_port), "--workers", "1"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.4)

        proxy_proc = subprocess.Popen(
            [
                self.go_bin,
                "--mode", "proxy",
                "--port", str(proxy_port),
                "--remote-url", f"http://127.0.0.1:{leader_port}",
                "--token", "cluster-member-secret",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.4)

        try:
            # Query proxy for /api/version
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
            conn.request("GET", "/api/version")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            ver = json.loads(resp.read().decode())
            self.assertEqual(ver.get("version"), "0.5.7")

            # Query proxy for /_cluster/health (forwarded through to leader)
            conn.request("GET", "/_cluster/health")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            health = json.loads(resp.read().decode())
            self.assertEqual(health.get("health"), "HEALTHY")

            conn.close()
        finally:
            wrapper = GoProxyProcessWrapper(proxy_proc)
            wrapper.server_close()
            leader_proc.terminate()
            leader_proc.wait(timeout=2.0)

if __name__ == "__main__":
    unittest.main()
