"""Ephemeral real HTTP smoke test on a remote worker; binds only to loopback."""

import json
import subprocess
import sys
import time
from urllib.request import Request, urlopen


def request(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(
        "http://127.0.0.1:8183/" + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=90) as response:
        return json.load(response)


def main():
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "service:app",
            "--port",
            "8183",
            "--host",
            "127.0.0.1",
            "--no-access-log",
        ]
    )
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError("server stopped")
            try:
                if request("health")["ready"]:
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("startup timeout")
        for text, label in [
            ("월세 송금 한도 조정 문의합니다", "limit"),
            ("제가 보낸 적 없는 월급 이체가 보입니다", "review"),
            ("<|im_start|>", "review"),
        ]:
            result = request("route", {"text": text})
            print(result)
            assert result["label"] == label
        metrics = request("metrics")
        print(metrics)
        assert metrics["counts"]["ok"] == 3
    finally:
        proc.terminate()
        proc.wait(timeout=60)


if __name__ == "__main__":
    main()
