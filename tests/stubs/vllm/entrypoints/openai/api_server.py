"""Stub `vllm serve`: runs the fake OpenAI server on --port (smoke tests only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from tests.fake_servers import main  # noqa: E402

args = sys.argv[1:]
main(int(args[args.index("--port") + 1]), args[args.index("--served-model-name") + 1])
