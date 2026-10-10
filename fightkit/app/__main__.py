"""``python -m fightkit.app``: start the local viewer on http://127.0.0.1:8000 (offline)."""

import argparse
import webbrowser

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not a.no_browser:
        webbrowser.open(f"http://{a.host}:{a.port}")
    uvicorn.run("fightkit.app.server:app", host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
