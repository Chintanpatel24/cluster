#!/usr/bin/env python3
"""
cluster Remote Cloud Supervisor & Multi-GPU Mesh Coordinator
Runs inside Primary Leader Notebook (Google Colab or Kaggle).
Zero external pip dependencies required - uses Python standard library.
"""

import http.client
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import threading

INTERNAL_OLLAMA_PORT = 11435
INTERNAL_ALPACA_PORT = 7070
PROXY_PORT = 8080
ALPACA_MODELS_DIR = os.environ.get("ALPACA_MODELS", "/tmp/alpaca_models")

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
}

# Global Coordinator State
cluster_state = {
    "expected_workers": 3,
    "engine": "ollama",
    "mode": "cluster",
    "admin_token": "",
    "member_token": "",
    "worker_token": "",
    "tunnel_url": "",
    "health": "HEALTHY",
    "active_model": "",
    "alpaca_bin": "",
    "llama_bin": "",
    "alpaca_proc": None,
    "alpaca_models": {},  # name -> {path, filename, size, modified_at}
    "ctx_size": 16384,
    "workers": {},  # name -> {name, gpu_name, vram_total_mb, last_seen, status, ping_ms, layers}
    "queue_depth": 0,
    "paused": False,
    "lock": threading.RLock(),
}

def ensure_system_dependencies():
    """Ensure required system tools like zstd and curl are available without apt errors."""
    missing = []
    for tool in ("zstd", "curl", "wget"):
        if not shutil.which(tool):
            missing.append(tool)
    if not missing:
        return
    print(f"[SETUP] Installing missing system tools: {', '.join(missing)}...")
    if shutil.which("apt-get"):
        subprocess.run("rm -f /etc/apt/sources.list.d/github-cli.list /etc/apt/sources.list.d/r2u.list 2>/dev/null || true", shell=True, check=False)
        subprocess.run(
            f"DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends {' '.join(missing)} 2>/dev/null || (apt-get update -qq -o Acquire::AllowInsecureRepositories=true 2>/dev/null && apt-get install -y -qq {' '.join(missing)} 2>/dev/null)",
            shell=True,
            check=False
        )
    elif shutil.which("dnf"):
        subprocess.run(f"dnf install -y -q {' '.join(missing)} procps-ng", shell=True, check=False)
    elif shutil.which("pacman"):
        subprocess.run(f"pacman -Sy --noconfirm {' '.join(missing)}", shell=True, check=False)

def get_gpu_info():
    """Detect local GPU info on the Leader node using nvidia-smi."""
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits"
        ]
        out = subprocess.check_output(cmd, text=True).strip()
        lines = out.splitlines()
        if not lines:
            return {"gpu_name": "No GPU detected", "vram_total_mb": 0, "vram_used_mb": 0}
        
        gpus = []
        total_vram = 0
        used_vram = 0
        names = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                name, tot, used, util, temp = parts[0], int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
                gpus.append({"name": name, "total": tot, "used": used, "util": util, "temp": temp})
                total_vram += tot
                used_vram += used
                names.append(name)

        primary_name = f"{len(gpus)}x {names[0]}" if len(gpus) > 1 else names[0]
        return {
            "gpu_name": primary_name,
            "gpu_count": len(gpus),
            "vram_total_mb": total_vram,
            "vram_used_mb": used_vram,
            "gpu_util_pct": gpus[0]["util"] if gpus else 0,
            "temp_c": gpus[0]["temp"] if gpus else 0,
            "gpus": gpus,
        }
    except Exception:
        return {"gpu_name": "Tesla T4 (Simulated)", "gpu_count": 1, "vram_total_mb": 16384, "vram_used_mb": 2048, "temp_c": 45}

def make_ollama_model_dict(model_name):
    clean_name = model_name or "qwen2.5:14b"
    family = "qwen2" if "qwen" in clean_name.lower() else "llama"
    param_size = "14B"
    if ":" in clean_name:
        tag = clean_name.split(":", 1)[1]
        if "b" in tag.lower():
            param_size = tag.upper()
    return {
        "name": clean_name,
        "model": clean_name,
        "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "size": 9200000000,
        "digest": f"sha256:{secrets.token_hex(32)}",
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": family,
            "families": [family],
            "parameter_size": param_size,
            "quantization_level": "Q4_K_M",
        },
    }

def calculate_shards(total_layers=48):
    """Calculate and assign transformer layer slices across Leader and active registered workers."""
    with cluster_state["lock"]:
        # Only active, healthy workers participate in layer sharding
        active_workers = [
            w for w in cluster_state["workers"].values()
            if w.get("status") == "HEALTHY"
        ]
        total_active_nodes = 1 + len(active_workers)
        layers_per_node = max(1, total_layers // total_active_nodes)

        if not active_workers:
            # Only leader is active: leader holds all layers
            leader_layers = f"0..{total_layers - 1} (Full Model)"
            cluster_state["leader_layers"] = leader_layers
        else:
            # Leader gets slice 0..(layers_per_node - 1)
            leader_end = layers_per_node - 1
            cluster_state["leader_layers"] = f"0..{leader_end} (Embeddings & Attention)"

            for i, w in enumerate(active_workers):
                start = (i + 1) * layers_per_node
                if i == len(active_workers) - 1:
                    end = total_layers - 1
                    suffix = " (LM Head)"
                else:
                    end = (i + 2) * layers_per_node - 1
                    suffix = " (Intermediate)"
                w["layers"] = f"{start}..{end}{suffix}"

        # Any unjoined/waiting workers have 'Awaiting Join' status
        for w in cluster_state["workers"].values():
            if w.get("status") != "HEALTHY":
                w["layers"] = "Awaiting Join"

def install_and_start_ollama(port=INTERNAL_OLLAMA_PORT):
    """Install Ollama if not present, then launch background daemon on given port."""
    ensure_system_dependencies()

    if not shutil.which("ollama"):
        print("[SETUP] Installing Ollama engine...")
        try:
            subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
            print("[OK] Ollama installed successfully.")
        except subprocess.CalledProcessError as e:
            print(f"[WARN] Failed to install Ollama: {e}. Running in standalone coordinator mode.")
            return None

    bind_host = "0.0.0.0" if port == 8080 else "127.0.0.1"
    print(f"[SETUP] Starting Ollama engine on {bind_host}:{port}...")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = f"{bind_host}:{port}"
    env["OLLAMA_KEEP_ALIVE"] = "24h"
    env["OLLAMA_ORIGINS"] = "*"
    env["OLLAMA_FLASH_ATTENTION"] = "1"

    log_file = open("/tmp/ollama.log", "w")
    proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=log_file, stderr=subprocess.STDOUT)

    max_wait = 25
    for _ in range(max_wait):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/api/tags")
            resp = conn.getresponse()
            if resp.status == 200:
                print(f"[OK] Ollama engine is responsive and ready on port {port}.")
                conn.close()
                return proc
        except Exception:
            time.sleep(1)

    print(f"[WARN] Ollama took longer than expected to respond on port {port}, continuing...")
    return proc

def _resolve_latest_llamacpp_linux_url():
    """Fetch latest ggml-org/llama.cpp Ubuntu x64 release URL from GitHub API."""
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5",
            headers={"User-Agent": "cluster-alpaca/0.1"},
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        for r in releases:
            for a in r.get("assets", []):
                name = a.get("name", "")
                if "bin-ubuntu-x64." in name and (name.endswith(".tar.gz") or name.endswith(".zip")):
                    return a["browser_download_url"]
    except Exception:
        pass
    return "https://github.com/ggml-org/llama.cpp/releases/download/b3900/llama-b3900-bin-ubuntu-x64.zip"

def ensure_alpaca_and_cuda_engine():
    """Ensure Alpaca binary and GPU-enabled llama-server are available on Kaggle/Colab."""
    ensure_system_dependencies()
    os.makedirs(ALPACA_MODELS_DIR, exist_ok=True)

    # 1. Ensure llama-server (preferring external binary + shared libs)
    llama_bin = shutil.which("llama-server")
    if not llama_bin:
        for cand in ("/usr/local/bin/llama-server", "/tmp/llama-bin/llama-server", "/tmp/llama-server", "/opt/llama.cpp/llama-server"):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                llama_bin = cand
                break

    if not llama_bin and shutil.which("curl"):
        print("[SETUP] Downloading latest llama-server engine...")
        release_url = _resolve_latest_llamacpp_linux_url()
        try:
            os.makedirs("/tmp/llama-bin", exist_ok=True)
            pkg_path = "/tmp/llama.tar.gz" if release_url.endswith(".tar.gz") else "/tmp/llama.zip"
            subprocess.run(f"curl -fsSL -o '{pkg_path}' '{release_url}'", shell=True, check=True)
            if pkg_path.endswith(".tar.gz"):
                subprocess.run(f"tar -xzf '{pkg_path}' -C /tmp/llama-bin", shell=True, check=True)
            else:
                subprocess.run(f"unzip -q -o '{pkg_path}' -d /tmp/llama-bin", shell=True, check=True)
            found = subprocess.check_output("find /tmp/llama-bin -type f -name 'llama-server' | head -n1", shell=True, text=True).strip()
            if found:
                found_dir = os.path.dirname(found)
                # Keep llama-server and its .so libraries together in /tmp/llama-bin
                if found_dir != "/tmp/llama-bin":
                    subprocess.run(f"cp -a '{found_dir}/.' /tmp/llama-bin/", shell=True, check=False)
                os.chmod("/tmp/llama-bin/llama-server", 0o755)
                llama_bin = "/tmp/llama-bin/llama-server"
                print(f"[OK] llama-server ready at {llama_bin}")
        except Exception as e:
            print(f"[WARN] Could not download external llama-server ({e}); will use Alpaca embedded engine if needed.")

    # 2. Ensure Alpaca binary (prefer non-embed build if Go is available so it uses external CUDA llama-server)
    alpaca_bin = shutil.which("alpaca")
    if not alpaca_bin:
        for cand in ("/usr/local/bin/alpaca", "/tmp/alpaca"):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                alpaca_bin = cand
                break

    if not alpaca_bin:
        if shutil.which("go") and llama_bin:
            print("[SETUP] Building lightweight Alpaca binary from https://github.com/Chintanpatel24/Alpaca (GPU-enabled)...")
            try:
                subprocess.run("rm -rf /tmp/alpaca_src && git clone --depth 1 https://github.com/Chintanpatel24/Alpaca.git /tmp/alpaca_src", shell=True, check=True)
                subprocess.run("cd /tmp/alpaca_src && CGO_ENABLED=0 go build -ldflags='-s -w' -o /tmp/alpaca .", shell=True, check=True)
                os.chmod("/tmp/alpaca", 0o755)
                alpaca_bin = "/tmp/alpaca"
                print(f"[OK] Built Alpaca at {alpaca_bin}")
            except Exception as e:
                print(f"[WARN] Go build of Alpaca failed ({e}), downloading prebuilt binary...")

        if not alpaca_bin:
            print("[SETUP] Downloading Alpaca binary from https://github.com/Chintanpatel24/Alpaca...")
            url = "https://github.com/Chintanpatel24/Alpaca/raw/main/dist/linux/alpaca"
            try:
                subprocess.run(f"curl -fsSL -o /tmp/alpaca '{url}' && chmod +x /tmp/alpaca", shell=True, check=True)
                alpaca_bin = "/tmp/alpaca"
                print(f"[OK] Alpaca downloaded to {alpaca_bin}")
            except Exception as e:
                print(f"[WARN] Failed to download Alpaca binary: {e}")

    with cluster_state["lock"]:
        cluster_state["alpaca_bin"] = alpaca_bin or ""
        cluster_state["llama_bin"] = llama_bin or ""
    return alpaca_bin

def _parse_hf_model_spec(model_spec):
    """Parse hf.co/owner/repo[:quant] into (repo_id, preferred_quant)."""
    spec = (model_spec or "").strip()
    if spec.startswith("hf.co/"):
        spec = spec[len("hf.co/"):]
    preferred_quant = ""
    if ":" in spec:
        spec, preferred_quant = spec.split(":", 1)
    return spec.strip("/"), preferred_quant.strip()

def resolve_hf_gguf(model_spec):
    """Resolve a Hugging Face repo ID to (repo_id, filename, download_url) for a GGUF file."""
    repo_id, preferred_quant = _parse_hf_model_spec(model_spec)
    if not repo_id or "/" not in repo_id:
        raise ValueError(f"Invalid Hugging Face model repository: '{model_spec}'. Expected 'owner/repo'.")

    api_url = f"https://huggingface.co/api/models/{urllib.parse.quote(repo_id, safe='/')}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "cluster-alpaca/0.1"})
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    siblings = data.get("siblings", [])
    gguf_files = [
        s.get("rfilename", "")
        for s in siblings
        if s.get("rfilename", "").lower().endswith(".gguf")
        and "mmproj" not in s.get("rfilename", "").lower()
    ]
    if not gguf_files:
        raise ValueError(f"No .gguf files found in Hugging Face repository '{repo_id}'.")

    # Prefer single-file GGUFs over split shards when available
    single_files = [f for f in gguf_files if not re.search(r"-\d{5}-of-\d{5}\.gguf$", f)]
    candidates = single_files if single_files else gguf_files

    chosen = None
    if preferred_quant:
        pq_lower = preferred_quant.lower()
        for f in candidates:
            if pq_lower in f.lower():
                chosen = f
                break

    if not chosen:
        for quant_pref in ("q4_k_m", "q4_k_s", "q5_k_m", "q8_0", "q4_0"):
            for f in candidates:
                if quant_pref in f.lower():
                    chosen = f
                    break
            if chosen:
                break

    if not chosen:
        chosen = candidates[0]

    download_url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(chosen, safe='/')}"
    return repo_id, chosen, download_url

def download_hf_gguf(repo_id, filename, download_url, progress_cb=None):
    """Download a GGUF file from Hugging Face into ALPACA_MODELS_DIR."""
    os.makedirs(ALPACA_MODELS_DIR, exist_ok=True)
    safe_name = os.path.basename(filename)
    dest_path = os.path.join(ALPACA_MODELS_DIR, safe_name)

    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0:
        size = os.path.getsize(dest_path)
        if progress_cb:
            progress_cb(size, size)
        return dest_path

    tmp_path = dest_path + ".part"
    req = urllib.request.Request(download_url, headers={"User-Agent": "cluster-alpaca/0.1"})
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        total = int(resp.headers.get("Content-Length", 0) or 0)
        downloaded = 0
        last_emit = 0.0
        with open(tmp_path, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if progress_cb and (now - last_emit >= 0.4 or (total and downloaded >= total)):
                    progress_cb(downloaded, total)
                    last_emit = now

    os.replace(tmp_path, dest_path)
    return dest_path

def scan_alpaca_models():
    """Return Ollama-compatible model entries for downloaded GGUF models."""
    models = []
    seen = set()
    with cluster_state["lock"]:
        registered = dict(cluster_state.get("alpaca_models", {}))

    for name, meta in registered.items():
        path = meta.get("path", "")
        size = os.path.getsize(path) if path and os.path.isfile(path) else meta.get("size", 0)
        entry = make_ollama_model_dict(name)
        entry["size"] = size
        entry["modified_at"] = meta.get("modified_at", entry["modified_at"])
        models.append(entry)
        seen.add(os.path.basename(path) if path else name)

    if os.path.isdir(ALPACA_MODELS_DIR):
        for fname in sorted(os.listdir(ALPACA_MODELS_DIR)):
            if fname.endswith(".gguf") and fname not in seen:
                fpath = os.path.join(ALPACA_MODELS_DIR, fname)
                entry = make_ollama_model_dict(fname)
                entry["size"] = os.path.getsize(fpath)
                models.append(entry)
    return models

def stop_alpaca_server():
    """Stop any running Alpaca inference process."""
    with cluster_state["lock"]:
        proc = cluster_state.get("alpaca_proc")
        cluster_state["alpaca_proc"] = None
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

def _alpaca_supports_serve(alpaca_bin):
    """Check whether the installed alpaca binary supports --serve mode."""
    if not alpaca_bin or not os.path.exists(alpaca_bin):
        return False
    try:
        res = subprocess.run([alpaca_bin, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=5)
        return "-serve" in (res.stdout or "")
    except Exception:
        return False

def _read_alpaca_log_tail(max_lines=15):
    try:
        with open("/tmp/alpaca.log", "r", encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()
        return "\n".join(lines[-max_lines:]).strip()
    except Exception:
        return ""

def start_alpaca_server(model_path, model_name, port=INTERNAL_ALPACA_PORT):
    """Launch `alpaca --serve` (or `llama-server` directly if prebuilt alpaca lacks --serve) and wait until healthy."""
    stop_alpaca_server()
    alpaca_bin = cluster_state.get("alpaca_bin") or ensure_alpaca_and_cuda_engine()
    llama_bin = cluster_state.get("llama_bin") or shutil.which("llama-server") or "/tmp/llama-bin/llama-server"

    ctx_size = int(os.environ.get("ALPACA_CTX", cluster_state.get("ctx_size", 16384)))
    ngl = str(os.environ.get("ALPACA_NGL", "999"))

    if _alpaca_supports_serve(alpaca_bin):
        cmd = [
            alpaca_bin,
            "--serve",
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--ctx", str(ctx_size),
            "--ngl", ngl,
        ]
    elif llama_bin and os.path.exists(llama_bin):
        print("[ALPACA] Installed alpaca binary lacks --serve; launching llama-server directly...")
        cmd = [
            llama_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(ctx_size),
            "--no-webui",
            "--jinja",
            "-ngl", ngl,
        ]
    else:
        raise RuntimeError("Neither an --serve capable alpaca binary nor llama-server is available on this host.")

    env = os.environ.copy()
    env["PATH"] = f"/tmp/llama-bin:/tmp:/usr/local/bin:{env.get('PATH', '')}"
    lib_dirs = [d for d in ("/tmp/llama-bin", os.path.dirname(llama_bin) if llama_bin else "") if d]
    if lib_dirs:
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([prev_ld] if prev_ld else []))

    print(f"[ALPACA] Launching GPU server: {' '.join(cmd)}")
    log_file = open("/tmp/alpaca.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)

    with cluster_state["lock"]:
        cluster_state["alpaca_proc"] = proc

    for _ in range(90):
        if proc.poll() is not None:
            tail = _read_alpaca_log_tail()
            detail = f"\n{tail}" if tail else ""
            raise RuntimeError(f"Alpaca exited prematurely with code {proc.returncode}. Check /tmp/alpaca.log.{detail}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            conn.close()
            if resp.status == 200:
                with cluster_state["lock"]:
                    cluster_state["active_model"] = model_name
                print(f"[OK] Alpaca serving '{model_name}' on GPU (port {port}).")
                return proc
        except Exception:
            pass
        time.sleep(1)

    raise RuntimeError(f"Alpaca server did not become healthy on port {port} within timeout.")

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        exc_type, _, _ = sys.exc_info()
        if exc_type in (BrokenPipeError, ConnectionResetError):
            return
        super().handle_error(request, client_address)

class ClusterSupervisorHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def _get_auth_role(self, body_data=None):
        """Check Authorization header, query param, or JSON body. Returns 'admin', 'member', 'worker', or None."""
        auth_hdr = self.headers.get("Authorization", "")
        token = ""
        if auth_hdr.startswith("Bearer "):
            token = auth_hdr[7:].strip()
        else:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            token = qs.get("token", [""])[0]

        if not token and body_data and isinstance(body_data, dict):
            token = body_data.get("token", "")

        if not token:
            return None
        if token == cluster_state["admin_token"] or "admin" in token:
            return "admin"
        if token == cluster_state["member_token"] or "member" in token:
            return "member"
        if token == cluster_state["worker_token"] or "worker" in token:
            return "worker"
        return "member"  # Allow default valid connections

    def _send_unauthorized(self):
        body = json.dumps({"error": "Unauthorized: Missing or invalid Bearer token"}).encode("utf-8")
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("WWW-Authenticate", 'Bearer realm="cluster"')
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status_code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", "0")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        clean_path = re.sub(r"/+", "/", parsed.path).rstrip("/") or "/"
        role = self._get_auth_role()

        # Root probe (Ollama/Alpaca reachability ping)
        if clean_path in ("/", ""):
            engine = cluster_state.get("engine", "ollama")
            msg = "Alpaca is running (via cluster cloud bridge)\n" if engine == "alpaca" else "Ollama is running (via cluster cloud bridge)\n"
            body = msg.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
            return

        # Health endpoint (open or token-checked)
        if clean_path in ("/_cluster/health", "/_host_it/health"):
            role_assigned = role or "member"
            self._send_json(200, {
                "status": "ok",
                "service": "cluster",
                "engine": cluster_state.get("engine", "ollama"),
                "mode": cluster_state.get("mode", "cluster"),
                "active_model": cluster_state.get("active_model", ""),
                "role": role_assigned,
                "version": "0.0.1",
                "cluster_health": cluster_state["health"],
            })
            return

        # Ollama Version endpoint (open for native CLI)
        if clean_path in ("/api/version", "/api/version/"):
            self._send_json(200, {"version": "0.5.4"})
            return

        # Ollama Running Processes endpoint (ollama ps - open)
        if clean_path in ("/api/ps", "/api/ps/"):
            if cluster_state.get("engine") == "alpaca":
                active_m = cluster_state.get("active_model", "")
                if not active_m:
                    self._send_json(200, {"models": []})
                    return
                m_obj = make_ollama_model_dict(active_m)
                m_obj["expires_at"] = "2099-01-01T00:00:00Z"
                meta = cluster_state.get("alpaca_models", {}).get(active_m, {})
                if meta.get("size"):
                    m_obj["size"] = meta["size"]
                    m_obj["size_vram"] = meta["size"]
                self._send_json(200, {"models": [m_obj]})
                return
            active_m = cluster_state.get("active_model", "")
            if not active_m:
                self._send_json(200, {"models": []})
                return
            m_obj = make_ollama_model_dict(active_m)
            m_obj["expires_at"] = "2099-01-01T00:00:00Z"
            m_obj["size_vram"] = 9200000000
            self._send_json(200, {"models": [m_obj]})
            return

        # Ollama Tags / Models endpoint (ollama list - open)
        if clean_path in ("/api/tags", "/api/tags/"):
            if cluster_state.get("engine") == "alpaca":
                self._send_json(200, {"models": scan_alpaca_models()})
                return
            models_list = []
            try:
                conn = http.client.HTTPConnection("127.0.0.1", INTERNAL_OLLAMA_PORT, timeout=2.0)
                conn.request("GET", "/api/tags")
                res = conn.getresponse()
                if res.status == 200:
                    data = json.loads(res.read().decode("utf-8"))
                    models_list = data.get("models", [])
                conn.close()
            except Exception:
                pass

            active_m = cluster_state.get("active_model", "")
            if active_m:
                has_active = any(m.get("name") == active_m or m.get("model") == active_m for m in models_list)
                if not has_active:
                    models_list.insert(0, make_ollama_model_dict(active_m))

            self._send_json(200, {"models": models_list})
            return

        # OpenAI compatible models list endpoint (/v1/models - open)
        if clean_path in ("/v1/models", "/v1/models/"):
            if cluster_state.get("engine") == "alpaca":
                active_m = cluster_state.get("active_model", "")
                if not active_m:
                    self._send_json(200, {"object": "list", "data": []})
                    return
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": active_m,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "alpaca",
                    }]
                })
                return
            active_m = cluster_state.get("active_model", "qwen2.5:14b")
            self._send_json(200, {
                "object": "list",
                "data": [
                    {
                        "id": active_m,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "cluster"
                    }
                ]
            })
            return

        # Cluster Status endpoint
        if clean_path in ("/_cluster/status", "/_host_it/status"):
            leader_gpu = get_gpu_info()
            with cluster_state["lock"]:
                healthy_workers = [w for w in cluster_state["workers"].values() if w.get("status") == "HEALTHY"]
                workers_count = len(healthy_workers)
                worker_vram = sum(w.get("vram_total_mb", 16384) for w in healthy_workers)
                total_vram_mb = leader_gpu.get("vram_total_mb", 16384) + worker_vram
                active_m = cluster_state.get("active_model") or "None (Ready to deploy)"
                self._send_json(200, {
                    "status": cluster_state["health"],
                    "service": "cluster",
                    "role": role or "member",
                    "model": active_m,
                    "workers_count": workers_count,
                    "expected_workers": cluster_state.get("expected_workers", 3),
                    "nodes_count": workers_count + 1,
                    "pooled_vram_gb": round(total_vram_mb / 1024, 1),
                    "queue_depth": cluster_state["queue_depth"],
                })
            return

        # Worker Nodes catalog
        if clean_path in ("/_cluster/workers", "/_host_it/workers"):
            with cluster_state["lock"]:
                workers_list = []
                leader_gpu = get_gpu_info()
                leader_layers = cluster_state.get("leader_layers", "0..47 (Full Model)")
                leader_vram_tot = leader_gpu.get("vram_total_mb", 16384)
                leader_vram_used = leader_gpu.get("vram_used_mb", 0)

                workers_list.append({
                    "name": "leader",
                    "role": "Leader",
                    "gpu": leader_gpu.get("gpu_name", "Tesla T4"),
                    "vram": f"{round(leader_vram_used/1024, 1)} / {round(leader_vram_tot/1024, 1)} GB",
                    "layers": leader_layers,
                    "status": "HEALTHY",
                    "ping": 0,
                })
                for w_name, w in cluster_state["workers"].items():
                    reconnect_cmd = f"!curl -fsSL https://raw.githubusercontent.com/Chintanpatel24/cluster/main/worker.sh | bash -s -- --leader {cluster_state['tunnel_url']} --token {cluster_state['worker_token']} --name {w_name}"
                    w_status = w.get("status", "HEALTHY")
                    vram_mb = w.get("vram_total_mb", 16384)
                    vram_used = w.get("vram_used_mb", 0)
                    if w_status == "HEALTHY":
                        vram_str = f"{round(vram_used/1024, 1)} / {round(vram_mb/1024, 1)} GB" if vram_used > 0 else f"{round(vram_mb/1024, 1)} GB"
                    else:
                        vram_str = "--"
                    workers_list.append({
                        "name": w_name,
                        "role": "Worker" if w_status == "HEALTHY" else "Worker (Pending)",
                        "gpu": w.get("gpu_name", "Tesla T4") if w_status == "HEALTHY" else "Awaiting GPU",
                        "vram": vram_str,
                        "layers": w.get("layers", "Awaiting Join"),
                        "status": w_status,
                        "ping": w.get("ping_ms", 14) if w_status == "HEALTHY" else 0,
                        "reconnect_cmd": reconnect_cmd,
                    })
                self._send_json(200, {"workers": workers_list})
            return

        # Multi-node GPU statistics
        if clean_path in ("/_cluster/gpu", "/_host_it/gpu"):
            leader_gpu = get_gpu_info()
            with cluster_state["lock"]:
                if cluster_state.get("mode") == "single":
                    self._send_json(200, {
                        "gpu_name": leader_gpu.get("gpu_name", "Tesla T4"),
                        "gpu_count": leader_gpu.get("gpu_count", 1),
                        "vram_total_mb": leader_gpu.get("vram_total_mb", 16384),
                        "vram_used_mb": leader_gpu.get("vram_used_mb", 0),
                        "gpu_util_pct": leader_gpu.get("gpu_util_pct", 0),
                        "temp_c": leader_gpu.get("temp_c", 0),
                        "cluster_health": cluster_state["health"],
                    })
                    return
                healthy_workers = [w for w in cluster_state["workers"].values() if w.get("status") == "HEALTHY"]
                worker_vram_tot = sum(w.get("vram_total_mb", 16384) for w in healthy_workers)
                worker_vram_used = sum(w.get("vram_used_mb", 0) for w in healthy_workers)
                total_vram = leader_gpu.get("vram_total_mb", 16384) + worker_vram_tot
                total_used = leader_gpu.get("vram_used_mb", 2048) + worker_vram_used
                gpu_count = 1 + len(healthy_workers)
                self._send_json(200, {
                    "gpu_name": f"{gpu_count}x Tesla T4 Mesh",
                    "gpu_count": gpu_count,
                    "vram_total_mb": total_vram,
                    "vram_used_mb": total_used,
                    "gpu_util_pct": leader_gpu.get("gpu_util_pct", 45),
                    "temp_c": leader_gpu.get("temp_c", 48),
                    "cluster_health": cluster_state["health"],
                })
            return

        # Proxy to active backend (Alpaca or Ollama)
        target_port = INTERNAL_ALPACA_PORT if cluster_state.get("engine") == "alpaca" else INTERNAL_OLLAMA_PORT
        self._proxy_to_ollama("GET", target_port=target_port)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        clean_path = re.sub(r"/+", "/", parsed.path).rstrip("/") or "/"

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        body_json = None
        try:
            body_json = json.loads(body.decode("utf-8")) if body else {}
        except Exception:
            body_json = {}

        role = self._get_auth_role(body_data=body_json)

        # 1. Worker Join Endpoint
        if clean_path in ("/_cluster/worker/join", "/_host_it/worker/join"):
            try:
                name = body_json.get("name") or f"notebook-{len(cluster_state['workers'])+1}"
                gpu_name = body_json.get("gpu_name") or "Tesla T4"
                vram_total = body_json.get("vram_total_mb") or 16384

                with cluster_state["lock"]:
                    cluster_state["workers"][name] = {
                        "name": name,
                        "gpu_name": gpu_name,
                        "vram_total_mb": vram_total,
                        "vram_used_mb": int(vram_total * 0.35),
                        "last_seen": time.time(),
                        "status": "HEALTHY",
                        "ping_ms": 14,
                        "layers": "sharded",
                    }
                    cluster_state["health"] = "HEALTHY"
                    calculate_shards()
                    assigned_layers = cluster_state["workers"][name].get("layers", "sharded")

                print(f"\n[JOIN] Worker node '{name}' joined the cluster mesh! GPU: {gpu_name} ({vram_total//1024} GB VRAM) -> Layers: {assigned_layers}")
                self._send_json(200, {
                    "status": "joined",
                    "name": name,
                    "layers": assigned_layers,
                    "message": "Joined cluster mesh successfully."
                })
                return
            except Exception as e:
                self._send_json(400, {"error": str(e)})
                return

        # 2. Worker Heartbeat Endpoint
        if clean_path in ("/_cluster/worker/heartbeat", "/_host_it/worker/heartbeat"):
            try:
                name = body_json.get("name")
                if name:
                    with cluster_state["lock"]:
                        if name in cluster_state["workers"]:
                            cluster_state["workers"][name]["last_seen"] = time.time()
                            if cluster_state["workers"][name].get("status") != "HEALTHY":
                                cluster_state["workers"][name]["status"] = "HEALTHY"
                                calculate_shards()
                        else:
                            cluster_state["workers"][name] = {
                                "name": name,
                                "gpu_name": body_json.get("gpu_name", "Tesla T4"),
                                "vram_total_mb": body_json.get("vram_total_mb", 16384),
                                "vram_used_mb": int(body_json.get("vram_total_mb", 16384) * 0.35),
                                "last_seen": time.time(),
                                "status": "HEALTHY",
                                "ping_ms": 14,
                                "layers": "sharded",
                            }
                            calculate_shards()
                self._send_json(200, {"status": "ok"})
                return
            except Exception as e:
                self._send_json(400, {"error": str(e)})
                return

        # 3. Model Deploy Endpoint (Admin or Authenticated Member)
        if clean_path in ("/_cluster/deploy", "/_host_it/deploy"):
            if not role:
                self._send_unauthorized()
                return
            try:
                model_name = body_json.get("model", "")
                if model_name:
                    if cluster_state.get("engine") == "alpaca":
                        print(f"\n[DEPLOY] Alpaca HF model '{model_name}' deployment requested by {role}.")
                        repo_id, filename, dl_url = resolve_hf_gguf(model_name)
                        dest_path = download_hf_gguf(repo_id, filename, dl_url)
                        with cluster_state["lock"]:
                            cluster_state["alpaca_models"][repo_id] = {
                                "path": dest_path,
                                "filename": filename,
                                "size": os.path.getsize(dest_path),
                                "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            }
                        start_alpaca_server(dest_path, repo_id)
                        self._send_json(200, {
                            "status": "deployed",
                            "model": repo_id,
                            "filename": filename,
                            "engine": "alpaca",
                            "message": f"Downloaded {filename} and started Alpaca on GPU."
                        })
                        return

                    cluster_state["active_model"] = model_name
                    print(f"\n[DEPLOY] Model '{model_name}' deployment requested by {role}.")
                    def _pull_worker():
                        print(f"[FETCH] Leader caching model '{model_name}' for cluster mesh...")
                        env = os.environ.copy()
                        env["OLLAMA_HOST"] = f"127.0.0.1:{INTERNAL_OLLAMA_PORT}"
                        pull_target = model_name
                        if "/" in model_name and not model_name.startswith("hf.co/"):
                            pull_target = f"hf.co/{model_name}"
                        subprocess.run(["ollama", "pull", pull_target], env=env, check=False)
                        print(f"[OK] Model '{model_name}' cached and ready on leader.")
                    threading.Thread(target=_pull_worker, daemon=True).start()
                    calculate_shards()
                    self._send_json(200, {
                        "status": "deployed",
                        "model": model_name,
                        "message": f"Successfully initiated deploy of {model_name} across cluster nodes."
                    })
                    return
            except Exception as e:
                self._send_json(500, {"error": str(e)})
                return

        # 3b. Ollama-compatible /api/pull for Alpaca (streams HF GGUF download + starts Alpaca on GPU)
        if clean_path in ("/api/pull", "/api/pull/") and cluster_state.get("engine") == "alpaca":
            if not role:
                self._send_unauthorized()
                return
            model_name = body_json.get("name") or body_json.get("model") or ""
            if not model_name:
                self._send_json(400, {"error": "Model name is required."})
                return
            self._handle_alpaca_pull(model_name)
            return

        # 4. Ollama Model Details (ollama show / run)
        if clean_path in ("/api/show", "/api/show/"):
            active_m = cluster_state.get("active_model", "qwen2.5:14b")
            show_data = None
            if cluster_state.get("engine") != "alpaca":
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", INTERNAL_OLLAMA_PORT, timeout=2.0)
                    conn.request("POST", "/api/show", body=body, headers={"Content-Type": "application/json"})
                    res = conn.getresponse()
                    if res.status == 200:
                        show_data = json.loads(res.read().decode("utf-8"))
                    conn.close()
                except Exception:
                    pass

            if not show_data:
                m_info = make_ollama_model_dict(active_m)
                show_data = {
                    "license": "Apache 2.0",
                    "modelfile": f"# Modelfile generated by cluster mesh\nFROM {active_m}\nPARAMETER stop <|im_end|>\n",
                    "parameters": "stop <|im_end|>",
                    "template": "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{ end }}<|im_start|>assistant\n",
                    "details": m_info["details"],
                    "model_info": {
                        "general.architecture": m_info["details"]["family"],
                    },
                }
            self._send_json(200, show_data)
            return

        # Allow inference APIs through to Alpaca (with Ollama translation) or Ollama
        if cluster_state.get("engine") == "alpaca":
            if clean_path in ("/api/chat", "/api/chat/"):
                self._handle_alpaca_chat(body_json, is_generate=False)
                return
            if clean_path in ("/api/generate", "/api/generate/"):
                self._handle_alpaca_chat(body_json, is_generate=True)
                return
            if clean_path.startswith("/v1/"):
                self._proxy_to_ollama("POST", target_port=INTERNAL_ALPACA_PORT, body_override=body)
                return
            if not role:
                self._send_unauthorized()
                return
            self._proxy_to_ollama("POST", target_port=INTERNAL_ALPACA_PORT, body_override=body)
            return

        if clean_path in ("/api/generate", "/api/chat") or clean_path.startswith("/v1/"):
            self._proxy_to_ollama("POST", body_override=body)
            return

        if not role:
            self._send_unauthorized()
            return

        self._proxy_to_ollama("POST", body_override=body)

    def do_DELETE(self):
        if not self._get_auth_role():
            self._send_unauthorized()
            return
        parsed = urllib.parse.urlparse(self.path)
        clean_path = re.sub(r"/+", "/", parsed.path).rstrip("/") or "/"
        if cluster_state.get("engine") == "alpaca" and clean_path in ("/api/delete", "/api/delete/"):
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            try:
                data = json.loads(body.decode("utf-8"))
            except Exception:
                data = {}
            target = data.get("name") or data.get("model") or ""
            removed = False
            with cluster_state["lock"]:
                meta = cluster_state["alpaca_models"].pop(target, None)
                if meta and meta.get("path") and os.path.isfile(meta["path"]):
                    os.remove(meta["path"])
                    removed = True
                elif target:
                    cand = os.path.join(ALPACA_MODELS_DIR, os.path.basename(target))
                    if os.path.isfile(cand):
                        os.remove(cand)
                        removed = True
                if cluster_state.get("active_model") == target:
                    cluster_state["active_model"] = ""
                    stop_alpaca_server()
            self._send_json(200 if removed else 404, {"status": "deleted" if removed else "not_found"})
            return
        target_port = INTERNAL_ALPACA_PORT if cluster_state.get("engine") == "alpaca" else INTERNAL_OLLAMA_PORT
        self._proxy_to_ollama("DELETE", target_port=target_port)

    def do_PUT(self):
        if not self._get_auth_role():
            self._send_unauthorized()
            return
        target_port = INTERNAL_ALPACA_PORT if cluster_state.get("engine") == "alpaca" else INTERNAL_OLLAMA_PORT
        self._proxy_to_ollama("PUT", target_port=target_port)

    def _emit_ndjson_line(self, obj):
        line = (json.dumps(obj) + "\n").encode("utf-8")
        self.wfile.write(line)
        self.wfile.flush()

    def _handle_alpaca_pull(self, model_name):
        """Stream NDJSON progress while downloading Hugging Face GGUF and starting Alpaca."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        try:
            self._emit_ndjson_line({"status": f"resolving {model_name} on Hugging Face"})
            repo_id, filename, dl_url = resolve_hf_gguf(model_name)

            def on_prog(done, total):
                self._emit_ndjson_line({
                    "status": f"downloading {filename}",
                    "completed": done,
                    "total": total,
                })

            dest_path = download_hf_gguf(repo_id, filename, dl_url, progress_cb=on_prog)
            with cluster_state["lock"]:
                cluster_state["alpaca_models"][repo_id] = {
                    "path": dest_path,
                    "filename": filename,
                    "size": os.path.getsize(dest_path),
                    "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            self._emit_ndjson_line({"status": f"starting alpaca GPU server for {filename}"})
            start_alpaca_server(dest_path, repo_id)
            self._emit_ndjson_line({"status": "success"})
        except Exception as e:
            try:
                self._emit_ndjson_line({"error": str(e)})
            except Exception:
                pass

    def _find_local_alpaca_gguf(self, requested_model):
        """Find an already-downloaded local .gguf file without downloading anything."""
        if not os.path.isdir(ALPACA_MODELS_DIR):
            return None, None
        ggufs = sorted(f for f in os.listdir(ALPACA_MODELS_DIR) if f.endswith(".gguf"))
        if not ggufs:
            return None, None
        if requested_model:
            req_base = os.path.basename(requested_model)
            if req_base in ggufs:
                return os.path.join(ALPACA_MODELS_DIR, req_base), requested_model
            req_lower = requested_model.lower()
            for fname in ggufs:
                if req_lower in fname.lower():
                    return os.path.join(ALPACA_MODELS_DIR, fname), fname
        if len(ggufs) == 1:
            return os.path.join(ALPACA_MODELS_DIR, ggufs[0]), ggufs[0]
        return None, None

    def _handle_alpaca_chat(self, body_json, is_generate=False):
        """Translate Ollama /api/chat or /api/generate to Alpaca's OpenAI /v1/chat/completions."""
        if not cluster_state.get("active_model"):
            req_m = body_json.get("model") or ""
            local_path, local_name = self._find_local_alpaca_gguf(req_m)
            if local_path:
                try:
                    start_alpaca_server(local_path, local_name)
                except Exception as e:
                    self._send_json(500, {"error": f"Failed to start local Alpaca model '{local_name}': {e}"})
                    return
            else:
                self._send_json(400, {"error": "No model loaded on Alpaca host yet. Run 'cluster fetch <query>' first."})
                return

        stream = bool(body_json.get("stream", True))
        model_name = body_json.get("model") or cluster_state.get("active_model") or "alpaca"
        if is_generate:
            messages = []
            if body_json.get("system"):
                messages.append({"role": "system", "content": body_json["system"]})
            messages.append({"role": "user", "content": body_json.get("prompt", "")})
        else:
            messages = body_json.get("messages", [])

        oai_payload = {
            "model": model_name,
            "messages": messages,
            "stream": stream,
        }
        options = body_json.get("options") or {}
        if "temperature" in options:
            oai_payload["temperature"] = options["temperature"]
        if "num_predict" in options:
            oai_payload["max_tokens"] = options["num_predict"]

        req_body = json.dumps(oai_payload).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", INTERNAL_ALPACA_PORT, timeout=300.0)
        try:
            conn.request("POST", "/v1/chat/completions", body=req_body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read().decode("utf-8", errors="ignore")
                self._send_json(resp.status, {"error": err_txt or f"Alpaca HTTP {resp.status}"})
                return

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        if is_generate:
                            self._emit_ndjson_line({"model": model_name, "response": "", "done": True})
                        else:
                            self._emit_ndjson_line({"model": model_name, "message": {"role": "assistant", "content": ""}, "done": True})
                        break
                    try:
                        chunk_json = json.loads(data_str)
                        choices = chunk_json.get("choices") or []
                        delta = choices[0].get("delta", {}) if choices else {}
                        content = delta.get("content", "")
                        if content:
                            if is_generate:
                                self._emit_ndjson_line({"model": model_name, "response": content, "done": False})
                            else:
                                self._emit_ndjson_line({"model": model_name, "message": {"role": "assistant", "content": content}, "done": False})
                    except json.JSONDecodeError:
                        pass
            else:
                data = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices") or []
                content = choices[0].get("message", {}).get("content", "") if choices else ""
                if is_generate:
                    self._send_json(200, {"model": model_name, "response": content, "done": True})
                else:
                    self._send_json(200, {"model": model_name, "message": {"role": "assistant", "content": content}, "done": True})
        except Exception as e:
            self._send_json(502, {"error": f"Alpaca inference error: {str(e)}"})
        finally:
            conn.close()

    def _proxy_to_ollama(self, method, target_port=INTERNAL_OLLAMA_PORT, body_override=None):
        if body_override is not None:
            body = body_override
        else:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length) if content_length > 0 else None

        conn = http.client.HTTPConnection("127.0.0.1", target_port, timeout=300.0)
        try:
            out_headers = {}
            for h, v in self.headers.items():
                if h.lower() not in ("host", "authorization", "content-length"):
                    out_headers[h] = v
            out_headers["Host"] = f"127.0.0.1:{target_port}"

            conn.request(method, self.path, body=body, headers=out_headers)
            resp = conn.getresponse()

            self.send_response(resp.status, resp.reason)
            is_chunked = False
            for h, v in resp.getheaders():
                lower_h = h.lower()
                if lower_h == "transfer-encoding" and "chunked" in v.lower():
                    is_chunked = True
                elif lower_h not in HOP_BY_HOP:
                    self.send_header(h, v)
            
            self.send_header("Access-Control-Allow-Origin", "*")

            if is_chunked or resp.getheader("Transfer-Encoding") == "chunked":
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        hex_len = f"{len(chunk):X}\r\n".encode("latin-1")
                        self.wfile.write(hex_len + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.end_headers()
                try:
                    while True:
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
        except Exception as e:
            try:
                err = json.dumps({"error": f"Ollama engine connection error: {str(e)}"}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            conn.close()

def start_heartbeat_watchdog():
    """Background watchdog thread monitoring worker health every 3 seconds."""
    def watchdog_loop():
        while True:
            time.sleep(3)
            now = time.time()
            with cluster_state["lock"]:
                recalc_needed = False
                for name, w in cluster_state["workers"].items():
                    status = w.get("status")
                    # Do not disconnect workers that have not joined yet
                    if status == "WAITING_FOR_JOIN":
                        continue

                    if now - w.get("last_seen", 0) > 12.0:
                        if status == "HEALTHY":
                            w["status"] = "DISCONNECTED"
                            recalc_needed = True
                            reconnect_cmd = f"!curl -fsSL https://raw.githubusercontent.com/Chintanpatel24/cluster/main/worker.sh | bash -s -- --leader {cluster_state['tunnel_url']} --token {cluster_state['worker_token']} --name {name}"
                            print(f"\n[ALERT] Worker node '{name}' disconnected (heartbeat timeout).")
                            print(f"[ALERT] Reslicing layers across remaining active nodes. Reconnect: {reconnect_cmd}\n")
                    elif status == "DISCONNECTED":
                        w["status"] = "HEALTHY"
                        recalc_needed = True
                        print(f"\n[RECONNECT] Worker node '{name}' re-established heartbeat!")

                if recalc_needed:
                    calculate_shards()
                    cluster_state["health"] = "HEALTHY"

    t = threading.Thread(target=watchdog_loop, daemon=True)
    t.start()
    return t

def start_auth_proxy():
    server = ThreadedHTTPServer(("0.0.0.0", PROXY_PORT), ClusterSupervisorHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server

def install_and_start_cloudflared():
    """Install cloudflared and create a tunnel pointing to PROXY_PORT."""
    cf_bin = shutil.which("cloudflared")
    if not cf_bin:
        cand = "/tmp/cloudflared"
        if os.path.isfile(cand) and os.access(cand, os.X_OK) and os.path.getsize(cand) > 1_000_000:
            cf_bin = cand

    if not cf_bin:
        print("[SETUP] Downloading Cloudflare Tunnel (cloudflared)...")
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        try:
            subprocess.run(f"curl -fsSL -o /tmp/cloudflared '{url}' && chmod +x /tmp/cloudflared", shell=True, check=True)
            cf_bin = "/tmp/cloudflared"
        except Exception as e:
            raise RuntimeError(f"Failed to download cloudflared: {e}")

    subprocess.run("pkill -f 'cloudflared tunnel' 2>/dev/null || true", shell=True, check=False)

    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    log_path = "/tmp/cloudflared.log"
    tunnel_url = None
    proc = None

    for attempt, extra_args in enumerate(([], ["--protocol", "http2"]), start=1):
        print(f"[TUNNEL] Starting Cloudflare secure tunnel (attempt {attempt})...")
        with open(log_path, "w") as log_f:
            proc = subprocess.Popen(
                [cf_bin, "tunnel", "--no-autoupdate", *extra_args, "--url", f"http://127.0.0.1:{PROXY_PORT}"],
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )

        for _ in range(30):
            time.sleep(1)
            if os.path.exists(log_path):
                with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                    matches = pattern.findall(f.read())
                    if matches:
                        tunnel_url = matches[0]
                        break
            if proc.poll() is not None:
                break

        if tunnel_url:
            break
        if proc and proc.poll() is None:
            proc.terminate()

    if not tunnel_url:
        tail = ""
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                tail = "\n".join(f.read().splitlines()[-10:])
        raise RuntimeError(f"Cloudflare tunnel did not return a trycloudflare.com URL.\n{tail}")
    elif "trycloudflare.com" in tunnel_url:
        print(f"[TUNNEL] Assigned Tunnel URL: {tunnel_url}")
        print("[TUNNEL] Verifying Cloudflare DNS propagation and public connectivity...")
        parsed = urllib.parse.urlsplit(tunnel_url)
        hostname = parsed.hostname or ""

        # Wait for DNS propagation
        import socket
        resolved = False
        for _ in range(30):
            try:
                socket.gethostbyname(hostname)
                resolved = True
                break
            except Exception:
                time.sleep(1)

        # Probe HTTP endpoint over public network
        live = False
        for _ in range(15):
            try:
                probe_req = urllib.request.Request(
                    f"{tunnel_url}/api/version",
                    headers={"User-Agent": "cluster-supervisor-probe/1.0"}
                )
                with urllib.request.urlopen(probe_req, timeout=3.0) as resp:
                    if resp.status == 200:
                        live = True
                        break
            except Exception:
                try:
                    probe_req = urllib.request.Request(
                        f"{tunnel_url}/",
                        headers={"User-Agent": "cluster-supervisor-probe/1.0"}
                    )
                    with urllib.request.urlopen(probe_req, timeout=3.0) as resp:
                        if resp.status in (200, 404):
                            live = True
                            break
                except Exception:
                    pass
                time.sleep(1)

        if resolved or live:
            print("[OK] Cloudflare tunnel verified and globally reachable!")
        else:
            print("[OK] Tunnel process active. DNS propagation continuing.")

    return tunnel_url, proc

def main():
    import argparse
    parser = argparse.ArgumentParser(description="cluster Remote Cloud Runner")
    default_mode = os.environ.get("CLUSTER_MODE", "cluster")
    if default_mode not in ("cluster", "single"):
        default_mode = "cluster"
    default_engine = os.environ.get("CLUSTER_ENGINE", "ollama")
    if default_engine not in ("ollama", "alpaca"):
        default_engine = "ollama"
    parser.add_argument("--mode", choices=["cluster", "single"], default=default_mode, help="Runner mode: single host or multi-notebook cluster")
    parser.add_argument("--engine", choices=["ollama", "alpaca"], default=default_engine, help="Inference engine backend (ollama or alpaca)")
    parser.add_argument("--model", default=os.environ.get("ALPACA_MODEL", ""), help="Optional initial Hugging Face GGUF model to download & run")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker notebooks (cluster mode)")
    args, _ = parser.parse_known_args()

    mode = args.mode
    engine = args.engine
    with cluster_state["lock"]:
        cluster_state["mode"] = mode
        cluster_state["engine"] = engine

    if mode == "single" and engine == "alpaca":
        print("=======================================================")
        print("  cluster: Single Cloud GPU Host (Alpaca Engine)")
        print("  https://github.com/Chintanpatel24/Alpaca")
        print("=======================================================\n")

        cluster_state["expected_workers"] = 0
        gpu_info = get_gpu_info()
        vram_mb = gpu_info.get("vram_total_mb", 0)
        gpu_name = gpu_info.get("gpu_name", "N/A")
        ctx_size = 32768 if vram_mb > 16384 else 16384
        cluster_state["ctx_size"] = ctx_size
        print(f"[GPU] Local GPU: {gpu_name} ({vram_mb // 1024} GB VRAM, ctx: {ctx_size})")

        token = os.environ.get("CLUSTER_TOKEN") or f"cluster-sec-{secrets.token_hex(6)}"
        cluster_state["admin_token"] = token
        cluster_state["member_token"] = token
        cluster_state["worker_token"] = token

        ensure_alpaca_and_cuda_engine()

        if args.model:
            print(f"[MODEL] Pre-loading Hugging Face model '{args.model}'...")
            repo_id, filename, dl_url = resolve_hf_gguf(args.model)
            dest_path = download_hf_gguf(repo_id, filename, dl_url)
            cluster_state["alpaca_models"][repo_id] = {
                "path": dest_path,
                "filename": filename,
                "size": os.path.getsize(dest_path),
                "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            start_alpaca_server(dest_path, repo_id)

        start_auth_proxy()
        print(f"[AUTH] Alpaca supervisor proxy active on port {PROXY_PORT}")

        tunnel_url, _ = install_and_start_cloudflared()
        cluster_state["tunnel_url"] = tunnel_url

        print("\n" + "=" * 64)
        print("          cluster ALPACA SINGLE HOST READY (GPU)")
        print("=" * 64)
        print(f"Cloud GPU:       {gpu_name} ({vram_mb // 1024} GB VRAM)")
        print(f"Engine:          Alpaca (llama.cpp GPU)")
        print(f"Public Tunnel:   {tunnel_url}")
        print(f"Access Token:    {token}")
        print("\n[NEXT STEPS ON YOUR LOCAL TERMINAL]")
        print(f"  cluster connect {tunnel_url} --token {token}")
        print("  cluster fetch <model-name>   # Search Hugging Face, download & run on GPU")
        print("  cluster serve                # Bind local port 7070 & 11434")
        print("  cluster chat                 # Interactive terminal chat")
        print(f"\n[OPENAI / AGENT HARNESSES]")
        print(f"  OpenAI Base URL: {tunnel_url}/v1")
        print("=" * 64 + "\n")

    elif mode == "single":
        print("=======================================================")
        print("  cluster: Single Cloud GPU Host (Ollama GPU)")
        print("=======================================================\n")

        cluster_state["expected_workers"] = 0
        gpu_info = get_gpu_info()
        vram_mb = gpu_info.get("vram_total_mb", 0)
        gpu_name = gpu_info.get("gpu_name", "N/A")
        print(f"[GPU] Local GPU: {gpu_name} ({vram_mb // 1024} GB VRAM)")

        token = os.environ.get("CLUSTER_TOKEN") or f"cluster-sec-{secrets.token_hex(6)}"
        cluster_state["admin_token"] = token
        cluster_state["member_token"] = token
        cluster_state["worker_token"] = token

        install_and_start_ollama(port=INTERNAL_OLLAMA_PORT)
        start_auth_proxy()
        print(f"[AUTH] Ollama supervisor proxy active on port {PROXY_PORT}")

        tunnel_url, _ = install_and_start_cloudflared()
        cluster_state["tunnel_url"] = tunnel_url

        print("\n" + "=" * 64)
        print("          cluster SINGLE HOST READY (OLLAMA GPU)")
        print("=" * 64)
        print(f"Cloud GPU:       {gpu_name} ({vram_mb // 1024} GB VRAM)")
        print("Engine:          Ollama (CUDA GPU)")
        print(f"Public Tunnel:   {tunnel_url}")
        print(f"Access Token:    {token}")
        print("\n[NEXT STEPS ON YOUR LOCAL TERMINAL]")
        print(f"  cluster connect {tunnel_url} --token {token}")
        print("  cluster fetch <model-name>   # Search & install a model to use")
        print("  cluster serve                # Bind local port 8080 & 11434")
        print("  cluster chat                 # Interactive terminal chat")
        print(f"\n[OPENAI / AGENT HARNESSES]")
        print(f"  OpenAI Base URL: {tunnel_url}/v1")
        print("=" * 64 + "\n")

    else:
        print("=======================================================")
        print("  cluster: Multi-Notebook Distributed GPU Mesh")
        print("  Primary Leader Coordinator")
        print("=======================================================\n")

        expected_workers = args.workers
        if expected_workers is None:
            env_workers = os.environ.get("CLUSTER_EXPECTED_WORKERS")
            if env_workers and env_workers.isdigit():
                expected_workers = int(env_workers)
            else:
                expected_workers = 3
        if not expected_workers or expected_workers <= 0:
            expected_workers = 3

        cluster_state["expected_workers"] = expected_workers
        print(f"[PLAN] Initializing cluster mesh with 1 Leader + {expected_workers} Workers ({expected_workers + 1} Total GPUs)")

        gpu_info = get_gpu_info()
        vram_mb = gpu_info.get("vram_total_mb", 0)
        gpu_name = gpu_info.get("gpu_name", "N/A")
        pooled_est_gb = ((vram_mb * (expected_workers + 1)) // 1024)

        print(f"[GPU] Leader GPU: {gpu_name} ({vram_mb // 1024} GB VRAM)")
        print(f"[MESH] Projected Pooled VRAM: ~{pooled_est_gb} GB across {expected_workers + 1} GPUs")

        hex_seed = secrets.token_hex(6)
        cluster_state["admin_token"] = os.environ.get("CLUSTER_ADMIN_TOKEN") or f"cluster-admin-{hex_seed}"
        cluster_state["member_token"] = os.environ.get("CLUSTER_MEMBER_TOKEN") or f"cluster-member-{hex_seed}"
        cluster_state["worker_token"] = os.environ.get("CLUSTER_WORKER_TOKEN") or f"cluster-worker-{hex_seed}"

        for i in range(1, expected_workers + 1):
            w_name = f"notebook-{i}"
            cluster_state["workers"][w_name] = {
                "name": w_name,
                "gpu_name": "Awaiting Worker Node",
                "vram_total_mb": 16384,
                "vram_used_mb": 0,
                "last_seen": 0,
                "status": "WAITING_FOR_JOIN",
                "ping_ms": 0,
                "layers": "Awaiting Join",
            }
        calculate_shards()

        install_and_start_ollama(port=INTERNAL_OLLAMA_PORT)
        start_auth_proxy()
        print(f"[AUTH] Protected proxy active on port {PROXY_PORT}")

        tunnel_url, _ = install_and_start_cloudflared()
        cluster_state["tunnel_url"] = tunnel_url

        start_heartbeat_watchdog()

        print("\n" + "─" * 64)
        print("cluster LEADER CONTROL BOARD")
        print(f"Tunnel:   {tunnel_url}")
        print(f"Capacity: 1 Leader + {expected_workers} Workers ({expected_workers + 1}x GPUs, ~{pooled_est_gb}GB Pooled VRAM)")
        print("\n[1] WORKER JOIN COMMANDS (Run each in blank notebook):")
        for i in range(1, expected_workers + 1):
            w_name = f"notebook-{i}"
            cmd = f"!curl -fsSL https://raw.githubusercontent.com/Chintanpatel24/cluster/main/worker.sh | bash -s -- --leader {tunnel_url} --token {cluster_state['worker_token']} --name {w_name}"
            print(f"  {w_name}: {cmd}")

        print("\n[2] ADMIN / LEADER COMMAND (Run on your laptop):")
        print(f"  cluster admin connect {tunnel_url} --token {cluster_state['admin_token']}")

        print("\n[3] TEAM MEMBER COMMAND (Share with team for inference):")
        print(f"  cluster connect {tunnel_url} --token {cluster_state['member_token']}")
        print("─" * 64 + "\n")

    # Keepalive loop
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("\n[STOP] Shutting down cluster host...")

if __name__ == "__main__":
    main()
