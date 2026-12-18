"""Loopback API for a trusted checkpoint and one optional training job."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import hmac, json, os, subprocess, sys
from pathlib import Path


class Jobs:
    def __init__(self, command=None):
        self.command = command
        self.process = None

    def state(self):
        if self.process is None:
            return {"status": "idle" if self.command else "disabled"}
        code = self.process.poll()
        return {"status": "running" if code is None else "finished", "exit_code": code}

    def start(self):
        if not self.command or self.state()["status"] == "running":
            raise ValueError("Training disabled or busy")
        self.process = subprocess.Popen(self.command, stdin=subprocess.DEVNULL)
        return self.state()

    def stop(self):
        if self.state()["status"] == "running":
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        return self.state()


def handler(infer, jobs, secret):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            auth = self.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(auth, ("Bearer " + secret).encode()):
                return self.reply(401, {"error": "Unauthorized"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Expected an object")
                if self.path == "/generate":
                    prompt = data.get("prompt")
                    limit = data.get("max_tokens", 16)
                    if (
                        not isinstance(prompt, str)
                        or not prompt.strip()
                        or type(limit) != int
                        or not 1 <= limit <= 256
                    ):
                        raise ValueError("Provide a prompt and 1 to 256 output tokens")
                    result = {"text": infer(prompt, limit)}
                elif self.path in (
                    "/training/status",
                    "/training/start",
                    "/training/stop",
                ):
                    result = {
                        "/training/status": jobs.state,
                        "/training/start": jobs.start,
                        "/training/stop": jobs.stop,
                    }[self.path]()
                else:
                    return self.reply(404, {"error": "Unknown route"})
                self.reply(200, result)
            except ValueError as exc:
                self.reply(400, {"error": str(exc)})
            except Exception:
                self.reply(500, {"error": "Request failed"})

    return Handler


def inference(checkpoint, rwkv):
    from src.model_io import load_model_and_tokenizer
    from src.generation import generate_text
    from src.model import AGI2Model
    from src.rwkv import RWKVModel

    model, tok = load_model_and_tokenizer(
        checkpoint, "cpu", RWKVModel if rwkv else AGI2Model
    )

    def infer(prompt, limit):
        size = len(tok.encode(prompt))
        if not size or size + limit > model.config.n_positions:
            raise ValueError("Outside model context")
        return generate_text(
            model, prompt, limit, 1.0, 1, 1.0, tok, "cpu", scoring="logits"
        )

    return infer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--train-config", type=Path)
    p.add_argument("--rwkv", action="store_true")
    p.add_argument("--port", type=int, default=8123)
    args = p.parse_args()
    key = os.environ.get("AGI2_TOKEN")
    if not key:
        p.error("Set AGI2_TOKEN")
    command = [sys.executable, str(Path(__file__).with_name("agi2.py"))]
    if args.rwkv:
        command.append("--rwkv")
    jobs = Jobs(
        command + ["train", str(args.train_config)] if args.train_config else None
    )
    with HTTPServer(
        ("127.0.0.1", args.port),
        handler(inference(args.checkpoint, args.rwkv), jobs, key),
    ) as server:
        try:
            server.serve_forever()
        finally:
            jobs.stop()


if __name__ == "__main__":
    main()
