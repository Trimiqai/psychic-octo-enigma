import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
from threading import Thread

BUNDLE = Path(__file__).resolve().parents[1]
VENDOR = BUNDLE / "vendor"
HTTPCORE_VENDOR = VENDOR / "httpcore"
HTTPCORE_WHEEL = BUNDLE / "wheels" / "httpcore-1.0.7-py3-none-any.whl"
HTTPCORE_WHEEL_SHA256 = (
    "a3fff8f43dc260d5bd363d9f9cf1830fa3a458b332856f34282de498ed420edd"
)

sys.path.insert(0, str(VENDOR))


def test_httpcore_compatibility_and_httpx_request():
    import httpcore
    import httpx

    assert httpcore.__version__ == "1.0.7"
    assert Path(httpcore.__file__).resolve().is_relative_to(HTTPCORE_VENDOR.resolve())
    assert httpx.__version__ == "0.28.1"
    assert Path(httpx.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    print(f"httpcore {httpcore.__version__}: {Path(httpcore.__file__).resolve()}")
    print(f"httpx {httpx.__version__}: {Path(httpx.__file__).resolve()}")
    for name, module in tuple(sys.modules.items()):
        if name == "httpcore" or name.startswith("httpcore."):
            source = getattr(module, "__file__", None)
            if source is not None:
                assert Path(source).resolve().is_relative_to(HTTPCORE_VENDOR.resolve())
    for name in httpcore.__all__:
        assert hasattr(httpcore, name), name
    assert hasattr(httpcore, "SOCKET_OPTION")
    assert hashlib.sha256(HTTPCORE_WHEEL.read_bytes()).hexdigest() == HTTPCORE_WHEEL_SHA256

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"httpx-httpcore-ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        response = httpx.get(
            f"http://127.0.0.1:{server.server_port}/",
            timeout=5,
        )
        assert response.status_code == 200
        assert response.content == b"httpx-httpcore-ok"
        print(f"local HTTPX request: {response.status_code}")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
