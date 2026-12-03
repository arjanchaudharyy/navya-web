#!/usr/bin/env python3
"""Static server for site/ with the cross-origin isolation headers onnxruntime-web needs for threads.

    python3 serve.py [port]      (default 8765)
"""
import functools
import http.server
import os
import sys
from typing import Any


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream", ".json": "application/json"}

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass



def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    site = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=site))
    print(f"serving {site} on http://localhost:{srv.server_address[1]}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
