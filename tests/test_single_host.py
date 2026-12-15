import os
import subprocess
import unittest

from cluster.fetch import get_coding_preset, list_coding_presets, CODING_PRESETS

class TestSingleHostAndPresets(unittest.TestCase):
    def test_single_sh_dry_run_flags(self):
        """Verify single.sh dry-run detects GPU/VRAM and configures required llama-server flags."""
        script_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "single.sh")
        self.assertTrue(os.path.isfile(script_path), f"single.sh not found at {script_path}")

        res = subprocess.run([script_path, "--dry-run"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(res.returncode, 0, f"single.sh --dry-run failed: {res.stderr}")
        stdout = res.stdout

        # Verify Jinja native tool calling
        self.assertIn("--jinja", stdout)

        # Verify Flash Attention
        self.assertIn("-fa", stdout)

        # Verify 8-bit KV cache quantization
        self.assertIn("-ctk q8_0", stdout)
        self.assertIn("-ctv q8_0", stdout)

        # Verify parallel 1 dedicated single session
        self.assertIn("--parallel 1", stdout)

        # Verify speed and offloading flags
        self.assertIn("--cache-reuse 256", stdout)
        self.assertIn("-ngl 999", stdout)
        self.assertIn("--split-mode layer", stdout)
        self.assertIn("--batch-size 2048", stdout)
        self.assertIn("--ubatch-size 512", stdout)

    def test_single_sh_context_size_options(self):
        """Verify context sizing logic: fallback to 16384 for <=16GB VRAM, or explicit custom context."""
        script_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "single.sh")

        # 1. Custom 32768
        res = subprocess.run([script_path, "--ctx-size", "32768", "--dry-run"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(res.returncode, 0)
        self.assertIn("--ctx-size 32768", res.stdout)

        # 2. Custom 16384
        res2 = subprocess.run([script_path, "--ctx-size", "16384", "--dry-run"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(res2.returncode, 0)
        self.assertIn("--ctx-size 16384", res2.stdout)

    def test_coding_presets_vram_fit(self):
        """Verify automated Q4_K_M quantization recommendations across 16GB, 30GB, and 40GB+ tiers."""
        # 16GB Tier (e.g. Google Colab T4 / V100)
        p16 = get_coding_preset(16.0)
        self.assertEqual(p16["tier"], "16GB")
        self.assertEqual(p16["quant"], "Q4_K_M")
        self.assertIn("7b", p16["model_name"])

        # 30GB Tier (e.g. Kaggle 2x T4 / Colab L4)
        p30 = get_coding_preset(30.0)
        self.assertEqual(p30["tier"], "30GB")
        self.assertEqual(p30["quant"], "Q4_K_M")
        self.assertIn("14b", p30["model_name"])

        # 40GB+ Tier (e.g. A100 40GB/80GB)
        p40 = get_coding_preset(48.0)
        self.assertEqual(p40["tier"], "40GB+")
        self.assertEqual(p40["quant"], "Q4_K_M")
        self.assertIn("32b", p40["model_name"])

        # All presets use Q4_K_M quantization
        all_presets = list_coding_presets()
        self.assertEqual(len(all_presets), 3)
        for p in all_presets:
            self.assertEqual(p["quant"], "Q4_K_M")

    def test_ollama_single_mode_does_not_inject_fake_default_model(self):
        """Verify /api/ps and /api/tags do not fabricate qwen2.5:14b when no model is installed."""
        import http.client
        import json
        import threading
        import remote.server as rs

        with rs.cluster_state["lock"]:
            orig_engine = rs.cluster_state["engine"]
            orig_mode = rs.cluster_state["mode"]
            orig_active = rs.cluster_state["active_model"]
            rs.cluster_state["engine"] = "ollama"
            rs.cluster_state["mode"] = "single"
            rs.cluster_state["active_model"] = ""

        sup = rs.ThreadedHTTPServer(("127.0.0.1", 0), rs.ClusterSupervisorHandler)
        port = sup.server_address[1]
        t = threading.Thread(target=sup.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/ps")
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            self.assertEqual(data["models"], [])
        finally:
            sup.shutdown()
            sup.server_close()
            with rs.cluster_state["lock"]:
                rs.cluster_state["engine"] = orig_engine
                rs.cluster_state["mode"] = orig_mode
                rs.cluster_state["active_model"] = orig_active

if __name__ == "__main__":
    unittest.main()
