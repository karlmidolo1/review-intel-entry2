"""Expose the most recently completed batch's metrics for Prometheus scraping."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != '/metrics':
            self.send_error(404)
            return
        p = Path('artifacts/monitor_stack/metrics.prom')
        data = p.read_bytes() if p.exists() else b'# No successful batch recorded yet\n'
        self.send_response(200)
        self.send_header('Content-Type','text/plain; version=0.0.4; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

if __name__ == '__main__':
    HTTPServer(('0.0.0.0',8001),Handler).serve_forever()
