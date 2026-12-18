"""QuantGuard command line.

python -m quantguard [-c configs/default.yaml] [--set key=value ...] <command>     (options go BEFORE the command)

  prepare     build the data splits
  finetune    LoRA fine-tune the base model for tool calling -> ckpt/ft_bf16   (the "customer checkpoint")
  calib       write the unlabeled calibration data for scripts/quantize_llmcompressor.py (FP8, INT4-AWQ, INT4-GPTQ)
  ptq         simulated quantization with ModelOpt (default: nvfp4), skill-aware evaluation
  repair      QAD with different unlabeled data sources
  realcheck   load exported checkpoints in vLLM (real kernels) vs simulation; HF vs vLLM bring-up check
  kvcache     FP8 / NVFP4 KV cache on long agent traces (vLLM)
  bench       load test: a local `vllm serve` of a checkpoint, or any OpenAI-compatible endpoint
  eval-endpoint  tool-call accuracy through an endpoint (our template vs the server's chat template)
  parasail    budget | push | support | devices | run | status | pause | delete | gen-prompts
  report      write report/REPORT.md
  all-local   prepare -> finetune -> ptq -> realcheck -> kvcache -> bench (local) -> report

Only `parasail run` (dedicated GPU) and `parasail gen-prompts` (a few cents) can cost money.
"""
import argparse
import os
import sys

from quantguard.config import load_config


def _cfg(a):
    return load_config(a.config, a.set)


def _bench_local(cfg, ckpt, kv, label, price, with_eval):
    from quantguard.bench import LocalServer, endpoint_eval, load_test
    from quantguard.common import check_derived, get_splits, gpu_name, source_ckpt
    from quantguard.provenance import ckpt_id
    get_splits(cfg)
    src = source_ckpt(cfg)
    if not (cfg.ckpt(ckpt) / "config.json").exists():
        sys.exit(f"no checkpoint {cfg.ckpt(ckpt)}")
    problem = check_derived(cfg, ckpt, src)
    if problem:
        sys.exit(f"{ckpt} {problem}")
    info = {"ckpt": ckpt, "ckpt_id": ckpt_id(cfg.ckpt(ckpt)), "kv": kv, "gpu": gpu_name()}
    with LocalServer(cfg, cfg.ckpt(ckpt), kv) as ep:
        if with_eval:
            endpoint_eval(cfg, ep, label, info=info)
        load_test(cfg, ep, label, price, info=info)


def _key(a):
    if not a.api_key_env:
        return None
    if not os.environ.get(a.api_key_env):
        sys.exit(f"{a.api_key_env} is not set")
    return os.environ[a.api_key_env]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quantguard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set repair.steps=100")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sub.add_parser("finetune")
    sub.add_parser("calib")
    p = sub.add_parser("ptq")
    p.add_argument("--formats", nargs="*")
    p = sub.add_parser("repair")
    p.add_argument("--sources", nargs="*")
    p = sub.add_parser("realcheck")
    p.add_argument("--checkpoints", nargs="*")
    p = sub.add_parser("kvcache")
    p.add_argument("--dtypes", nargs="*")
    p = sub.add_parser("bench")
    p.add_argument("--ckpt", help="local checkpoint name under run_dir/ckpt (starts vllm serve)")
    p.add_argument("--kv", default="auto", help="kv-cache dtype for the local server")
    p.add_argument("--endpoint", help="OpenAI-compatible base URL instead of a local server")
    p.add_argument("--model", help="model name at --endpoint")
    p.add_argument("--api-key-env", help="environment variable with the endpoint's API key (none is sent by default)")
    p.add_argument("--label")
    p.add_argument("--price", type=float, help="GPU $/hour for $/1M-token estimates")
    p.add_argument("--price-key", default="colab", help="key in bench.gpu_price_per_hour")
    p.add_argument("--with-eval", action="store_true", help="also run the endpoint tool-call check")
    p = sub.add_parser("eval-endpoint")
    p.add_argument("--endpoint", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key-env", help="environment variable with the endpoint's API key (none is sent by default)")
    p.add_argument("--label", required=True)
    p.add_argument("--n", type=int)
    p = sub.add_parser("parasail")
    p.add_argument("action", choices=["budget", "push", "support", "devices", "run", "status", "pause", "delete",
                                      "gen-prompts"])
    p.add_argument("--model", help="Hugging Face repo id, e.g. yourname/qg-fp8")
    p.add_argument("--ckpt", help="local checkpoint name (push, run)")
    p.add_argument("--device", default="H100", help="substring of the device name to deploy on")
    p.add_argument("--label", help="label for result files")
    p.add_argument("--id", help="deployment id")
    p.add_argument("--n", type=int)
    p.add_argument("--yes", action="store_true", help="don't ask before creating a billed deployment")
    p.add_argument("--dry-run", action="store_true", help="do every free check of `run`, create nothing")
    p.add_argument("--init-balance", type=float, help="budget: your current Parasail credit in dollars")
    p.add_argument("--resolve", action="store_true", help="budget: the dashboard shows no running deployment")
    sub.add_parser("report")
    sub.add_parser("all-local")
    a = ap.parse_args(argv)
    cfg = _cfg(a)

    if a.cmd == "prepare":
        from quantguard.common import get_splits
        get_splits(cfg)
    elif a.cmd == "finetune":
        from quantguard import finetune
        finetune.run(cfg)
    elif a.cmd == "calib":
        from quantguard.common import export_calibration
        export_calibration(cfg)
    elif a.cmd == "ptq":
        from quantguard import ptq
        ptq.run(cfg, a.formats)
    elif a.cmd == "repair":
        from quantguard import repair
        repair.run(cfg, a.sources)
    elif a.cmd == "realcheck":
        from quantguard import realcheck
        realcheck.run(cfg, a.checkpoints)
    elif a.cmd == "kvcache":
        from quantguard import kvcache
        kvcache.run(cfg, a.dtypes)
    elif a.cmd == "bench":
        from quantguard.bench import Endpoint, endpoint_eval, load_test
        price = a.price if a.price is not None else cfg["bench"]["gpu_price_per_hour"].get(a.price_key)
        if a.endpoint:
            ep = Endpoint(a.endpoint, a.model, _key(a))
            label = a.label or a.model
            if a.with_eval:
                endpoint_eval(cfg, ep, label)
            load_test(cfg, ep, label, price)
        else:
            ckpt = a.ckpt or "ft_bf16"
            label = a.label or f"local_{ckpt}_kv-{a.kv}"
            _bench_local(cfg, ckpt, a.kv, label, price, a.with_eval)
    elif a.cmd == "eval-endpoint":
        from quantguard.bench import Endpoint, endpoint_eval
        endpoint_eval(cfg, Endpoint(a.endpoint, a.model, _key(a)), a.label, a.n)
    elif a.cmd == "parasail":
        from quantguard import parasail as P
        if a.action == "gen-prompts":
            P.gen_prompts(cfg, a.n)
        elif a.action == "push":
            if not (a.ckpt and a.model):
                sys.exit("push needs --ckpt <local name> --model <hf user/repo>")
            P.push_to_hf(cfg, a.ckpt, a.model)
        elif a.action in ("support", "devices"):
            if not a.model:
                sys.exit(f"{a.action} needs --model <hf user/repo>")
            ctl, key = P.control(cfg), P.hf_read_token()
            if a.action == "support":
                print(P.redact(ctl.support(a.model, key)))
            else:
                P.print_devices(P._device_list(ctl.devices(a.model, key)))
        elif a.action == "run":
            if not (a.model and a.ckpt):
                sys.exit("run needs --model <hf user/repo> --ckpt <local name>")
            P.deploy_and_test(cfg, a.model, a.ckpt, a.device, a.label or a.model.split("/")[-1], yes=a.yes,
                              dry_run=a.dry_run)
        elif a.action == "budget":
            led = P.ledger(cfg)
            if a.init_balance is not None:
                led.init(a.init_balance)
            if a.resolve:
                for e in [e for e in led._load()["entries"] if e["state"] == "open" and not e["id"]]:
                    led.close(label=e["label"])        # still charged for the time since it was created
            print(led.summary())
        else:
            if not a.id:
                sys.exit(f"{a.action} needs --id")
            if a.action == "status":
                print(P.redact(P.control(cfg).get(a.id)))
            else:
                P.stop_by_hand(cfg, a.id)              # always stopped and settled first
                if a.action == "delete":
                    print(P.control(cfg).delete(a.id))
    elif a.cmd == "report":
        from quantguard import report
        report.run(cfg)
    elif a.cmd == "all-local":
        from quantguard import finetune, kvcache, ptq, realcheck, report
        from quantguard.common import get_splits
        get_splits(cfg)
        finetune.run(cfg)
        ptq.run(cfg)
        realcheck.run(cfg, ["base"] + realcheck._checkpoints(cfg))
        kvcache.run(cfg)
        for ck in ["ft_bf16", "fp8_ct", "int4_awq", "int4_gptq"]:
            if (cfg.ckpt(ck) / "config.json").exists():
                _bench_local(cfg, ck, "auto", f"local_{ck}_kv-auto", cfg["bench"]["gpu_price_per_hour"].get("colab"),
                             True)
        report.run(cfg)


if __name__ == "__main__":
    main()
