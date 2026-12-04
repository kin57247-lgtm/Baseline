"""Bounded SSH SOCKS startup recovery before formal model dispatch."""
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from graphrag_temporal.common import ROOT


def socks_ready(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5) as connection:
            connection.settimeout(0.5)
            connection.sendall(b"\x05\x01\x00")
            return connection.recv(2) == b"\x05\x00"
    except OSError:
        return False


class SSHTunnel:
    def __init__(self, log, *, retries=5, startup_timeout=90):
        self.log = Path(log)
        self.retries = retries
        self.timeout = startup_timeout
        self.process = None
        self.log_stream = None
        self.port = None

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
        if self.log_stream is not None:
            self.log_stream.close()
            self.log_stream = None

    def start(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(self.retries+1):
            self.close()
            with socket.socket() as candidate:
                candidate.bind(("127.0.0.1", 0))
                self.port = candidate.getsockname()[1]
            self.log_stream = self.log.open("a", buffering=1)
            self.log_stream.write(f"SSH startup attempt {attempt+1}/{self.retries+1}\n")
            args = ["ssh", "-NT", "-o", "BatchMode=yes", "-o", "NumberOfPasswordPrompts=0",
                "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=30", "-o", "ConnectionAttempts=1",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3", "-o", "StrictHostKeyChecking=yes",
                "-o", "ForwardAgent=no", "-o", "IdentitiesOnly=yes", "-i",
                str(ROOT.parent / ".ssh/th_rag_tunnel_ed25519"), "-D", f"127.0.0.1:{self.port}", "hd53286@176.1.13.2"]
            self.process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=self.log_stream)
            deadline = time.monotonic()+self.timeout
            while self.process.poll() is None and time.monotonic() < deadline:
                if socks_ready(self.port):
                    print(f"SSH SOCKS ready on startup attempt {attempt+1}", flush=True)
                    return f"socks5h://127.0.0.1:{self.port}"
                time.sleep(0.2)
            print(f"SSH startup attempt {attempt+1} failed; no model request dispatched by this launcher", flush=True)
            self.close()
            if attempt < self.retries:
                time.sleep(min(60, 5*2**attempt))
        raise RuntimeError("SSH SOCKS startup exhausted five retries; see SSH startup log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--method", required=True, choices=["GraphRAG-L", "GraphRAG-G"])
    parser.add_argument("--shard", required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    tunnel = SSHTunnel(args.log)
    child = None

    def terminate(signum, unused):
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
        tunnel.close()
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        proxy = tunnel.start()
        environment = {**os.environ, "GRAPHRAG_PROXY_URL": proxy}
        scripts = ROOT / "experiments/graphrag/scripts"
        commands = [[args.python, "-u", str(scripts / "run_formal_qa.py"), "run", "--method", args.method, "--shard", args.shard],
                    [args.python, "-u", str(scripts / "score_formal_qa.py"), "--method", args.method, "--if-ready"]]
        for command in commands:
            child = subprocess.Popen(command, env=environment)
            returncode = child.wait()
            if returncode:
                raise SystemExit(returncode)
    finally:
        tunnel.close()


if __name__ == "__main__":
    main()
