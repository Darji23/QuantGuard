"""Stub `vllm serve`: runs the fake OpenAI server on --port (smoke tests only)."""
import sys
from pathlib import Path

# import by folder, not as `tests.fake_servers`: some installed packages ship a top-level `tests` that would hide ours
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from fake_servers import main  # noqa: E402

args = sys.argv[1:]
main(int(args[args.index("--port") + 1]), args[args.index("--served-model-name") + 1])
