"""Isolated benchmark entrypoint for Swayashin GPU Efficiency verification."""

import json
from src.inference import run_inference


if __name__ == "__main__":
    result = run_inference([1.0, 2.0, 3.0, 4.0, 5.0])
    print(json.dumps({"outputs": result}))
