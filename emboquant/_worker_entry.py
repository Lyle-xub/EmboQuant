"""Start the package worker when invoked by an asset profile's Python."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from emboquant.worker import serve

    serve()
