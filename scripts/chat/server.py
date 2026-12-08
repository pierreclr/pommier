#!/usr/bin/env python3
"""A chat page to try a running orchard, with timings under each answer.

Serves the page and relays /v1/* to the local Pommier API, because a page
cannot call the API directly (it sends no CORS headers). Standard library only.

    python3 scripts/chat/server.py            # then open http://127.0.0.1:11480/
    POMMIER_API=http://127.0.0.1:11435 POMMIER_CHAT_PORT=11480 python3 scripts/chat/server.py
"""
import http.server
import os
import urllib.error
import urllib.request
import webbrowser

API = os.environ.get("POMMIER_API", "http://127.0.0.1:11435").rstrip("/")
PORT = int(os.environ.get("POMMIER_CHAT_PORT", "11480"))
HERE = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # one connection per request: the stream ends when it closes

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/v1/"):
            return self.relay(None)
        with open(os.path.join(HERE, "index.html"), "rb") as page:
            body = page.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.relay(self.rfile.read(int(self.headers.get("Content-Length", 0))))

    def relay(self, data):
        headers = {"Content-Type": "application/json"} if data else {}
        try:
            answer = urllib.request.urlopen(urllib.request.Request(API + self.path, data, headers), timeout=900)
        except urllib.error.HTTPError as error:
            answer = error
        except OSError as error:
            self.send_response(502)
            self.end_headers()
            self.wfile.write(f"Pommier API unreachable at {API}: {error}".encode())
            return
        self.send_response(answer.status)
        self.send_header("Content-Type", answer.headers.get("Content-Type", "application/json"))
        self.end_headers()
        while True:
            chunk = answer.read1(4096)
            if not chunk:
                break
            self.wfile.write(chunk)
            self.wfile.flush()


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}/"
    print(f"chat page on {url}, relaying to {API} (Ctrl-C to stop)")
    if not os.environ.get("POMMIER_CHAT_NO_OPEN"):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
