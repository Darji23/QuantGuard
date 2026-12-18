#!/usr/bin/env bash
# CPU smoke test of every stage: tiny random model, synthetic data, stub vLLM, fake OpenAI + Parasail servers.
# It checks the plumbing and the spending guard, not model quality. No downloads, no money.
# Run from the project root:  bash tests/smoke_test.sh        (PYTHON=... picks the interpreter)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export PYTHONPATH="$PWD/tests/stubs" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
for m in peft modelopt llmcompressor compressed_tensors; do            # use the real package when it is installed
  "$PY" -c "import $m" 2>/dev/null || { echo "[smoke] $m is not installed: using a stand-in"; STUBS=1; }
done
if [ -n "${STUBS:-}" ]; then
  OPT="$(mktemp -d)"
  for m in peft modelopt llmcompressor compressed_tensors; do "$PY" -c "import $m" 2>/dev/null || cp -R "tests/stubs_optional/$m" "$OPT/"; done
  export PYTHONPATH="$PYTHONPATH:$OPT"
fi
export PARASAIL_API_KEY=test-key HF_READ_TOKEN=read-only-token
export QG_VLLM_AS_MODULE=1            # use the stub even where the real `vllm` command is installed
unset QG_RUN_DIR HF_TOKEN             # always writes to tests/run
Q="$PY -m quantguard -c tests/smoke.yaml"
rm -rf tests/run tests/run_resume tests/tiny_model
"$PY" tests/make_tiny_model.py
"$PY" tests/fake_servers.py 8765 > tests/fake_server.log 2>&1 &
FAKE=$!
trap 'kill $FAKE 2>/dev/null || true' EXIT
sleep 2
$Q prepare
$Q finetune
"$PY" tests/check_resume.py            # an interrupted fine-tune must end with the same weights
$Q calib
for m in fp8 awq gptq; do "$PY" scripts/quantize_llmcompressor.py $m tests/run; done
$Q ptq
$Q parasail budget --init-balance 15
$Q parasail gen-prompts
$Q repair
$Q realcheck --checkpoints base
$Q realcheck
$Q kvcache
$Q bench --ckpt ft_bf16 --with-eval
# deploying must be refused before the local tests of that checkpoint exist
if $Q parasail run --model me/qg-fp8 --ckpt fp8_ct --label fp8_h100 --yes; then echo "FAIL: deployed untested"; exit 1; fi
$Q bench --ckpt fp8_ct --with-eval
$Q bench --endpoint http://localhost:8765/v1 --model qg --label fake_endpoint --price 2.75
# stands in for `parasail push`, which needs a real Hugging Face account
"$PY" - <<'PYEOF'
from quantguard.config import load_config
from quantguard.provenance import ckpt_id
c = load_config("tests/smoke.yaml")
c.save_result("push_fp8_ct", {"repo_id": "me/qg-fp8", "ckpt_id": ckpt_id(c.ckpt("fp8_ct"))})
PYEOF
$Q parasail run --model me/qg-fp8 --ckpt fp8_ct --label fp8_h100 --dry-run
$Q parasail run --model me/qg-fp8 --ckpt fp8_ct --label fp8_h100 --yes
$Q report
"$PY" tests/check_smoke.py tests/run
echo "SMOKE TEST PASSED"
