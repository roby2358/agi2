import json, sys, threading
from http.client import HTTPConnection
from http.server import HTTPServer
from serve import Jobs, handler


def test_http():
    jobs = Jobs([sys.executable, "-c", "import time;time.sleep(20)"])
    with HTTPServer(
        ("127.0.0.1", 0), handler(lambda p, n: p + "!", jobs, "key")
    ) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()

        def call(path, body=None, key="key"):
            with_conn = HTTPConnection(*server.server_address, timeout=5)
            with_conn.request(
                "POST", path, json.dumps(body or {}), {"Authorization": "Bearer " + key}
            )
            res = with_conn.getresponse()
            return res.status, json.loads(res.read())

        try:
            assert call("/generate", key="bad")[0] == 401
            assert call("/generate")[0] == 400
            assert call("/generate", {"prompt": "Hello"}) == (200, {"text": "Hello!"})
            assert call("/training/start")[1]["status"] == "running"
            assert call("/training/start")[0] == 400
            assert call("/training/status")[1]["status"] == "running"
            assert call("/training/stop")[1]["status"] == "finished"
        finally:
            jobs.stop()
            server.shutdown()
            thread.join()
