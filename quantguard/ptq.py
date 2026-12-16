"""Stage 2: post-training quantization of the customer checkpoint, skill-aware evaluation, and export."""
from quantguard import quant
from quantguard.common import (calib_batches, evaluate_bundle, general_chunks, get_splits, run_key, set_seed,
                               source_ckpt, teacher_completions, test_set)
from quantguard.modeling import free_memory, load_model, load_tokenizer


def run(cfg, formats=None):
    q = cfg["quantize"]
    set_seed(cfg["data"]["seed"])
    splits = get_splits(cfg)
    src = source_ckpt(cfg)
    key = run_key(cfg, src)
    tok = load_tokenizer(src)
    test, dev, chunks = test_set(cfg, splits), splits["dev"], general_chunks(cfg, tok)
    ref = load_model(src, cfg["model"]["dtype"])
    calib_out = teacher_completions(cfg, ref, key["source_id"], tok, splits["calib"], "calib")
    calib = calib_batches(tok, splits["calib"], calib_out, q["calib_batch"])

    if (cfg.load_result("ptq_bf16") or {}).get("key") != key:
        res = evaluate_bundle(ref, ref, tok, cfg, test, chunks, "bf16", dev=dev)
        cfg.save_result("ptq_bf16", {**res, "key": key})

    for fmt in formats or q["formats"]:
        print(f"\n=== PTQ {fmt} ===", flush=True)
        model = load_model(src, cfg["model"]["dtype"])
        try:
            model = quant.quantize(model, fmt, calib)
            res = evaluate_bundle(model, ref, tok, cfg, test, chunks, fmt, dev=dev)
        except Exception as e:   # noqa: BLE001  (one unsupported format should not stop the others)
            print(f"[ptq] {fmt} failed: {type(e).__name__}: {e}")
            cfg.save_result(f"ptq_{fmt}_error", {"format": fmt, "error": f"{type(e).__name__}: {e}", "key": key})
            del model
            free_memory()
            continue
        res["key"] = key
        res["quantizers"] = quant.quant_summary(model)
        if fmt in q["export"]:
            try:
                res["export_dir"] = str(quant.export(model, tok, cfg.ckpt(fmt), key["source_id"], fmt))
            except Exception as e:   # noqa: BLE001  (record and keep going: export support differs by format)
                res["export_error"] = f"{type(e).__name__}: {e}"
                print(f"[export] {fmt} failed: {res['export_error']}")
        cfg.save_result(f"ptq_{fmt}", res)
        del model
        free_memory()
