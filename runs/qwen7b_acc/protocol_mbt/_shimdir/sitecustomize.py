"""sitecustomize loaded in every Python process (via PYTHONPATH shim dir).

1) Repairs the injected KV_PER_CHANNEL_PATCH UnboundLocalError at runtime
   (site-packages untouched). Active only when PROTOCOL_MBT_SHIM=1.
2) When PROTOCOL_MBT_TRACE=1, logs the 2D/3D kernel-path decision from
   unified_attention to a JSONL file for path analysis.
"""
import os

if os.environ.get("PROTOCOL_MBT_SHIM", "") == "1":
    try:
        from vllm.v1.attention.backends import triton_attn as ta
    except Exception as e:  # pragma: no cover
        print(f"[PROTOCOL_MBT_SHIM] cannot import triton_attn at startup: {e}", flush=True)
    else:
        import ast

        src = ta.TritonAttentionImpl.forward.__code__.co_filename
        with open(src, encoding="utf-8") as f:
            src_text = f.read()
        anchor = "        # KV cache arrives in logical (B, H, N, 2*hs) order.\n"
        if anchor not in src_text:
            raise RuntimeError("[PROTOCOL_MBT_SHIM] anchor not found")
        patched = src_text.replace(
            anchor,
            "        per_channel_kv = False  # PROTOCOL_MBT_SHIM\n" + anchor,
            1,
        )
        tree = ast.parse(patched)
        cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "TritonAttentionImpl"
        )
        m = next(
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "forward"
        )
        mod = ast.Module(body=[m], type_ignores=[])
        ast.fix_missing_locations(mod)
        ns = dict(vars(ta))
        exec(compile(mod, src + " (shim)", "exec"), ns)
        ta.TritonAttentionImpl.forward = ns["forward"]
        print("[PROTOCOL_MBT_SHIM] installed forward() with per_channel_kv=False default",
              flush=True)

if os.environ.get("PROTOCOL_MBT_TRACE", "") == "1":
    try:
        from vllm.v1.attention.ops import triton_unified_attention as tua
    except Exception as e:  # pragma: no cover
        print(f"[PROTOCOL_MBT_TRACE] cannot import unified: {e}", flush=True)
    else:
        import functools
        import json
        import torch

        _orig = tua.unified_attention
        _trace_path = os.environ.get(
            "PROTOCOL_MBT_TRACE_FILE",
            os.path.expanduser("~/inference-research/runs/qwen7b_acc/protocol_mbt/kernel_path.jsonl"),
        )

        @functools.wraps(_orig)
        def _traced(*args, **kwargs):
            # Pull key fields from either args or kwargs.
            q = kwargs.get("q", args[0] if args else None)
            msq = kwargs.get("max_seqlen_q", args[2] if len(args) > 2 else None)
            seqused_k = kwargs.get("seqused_k", args[3] if len(args) > 3 else None)
            st3d = kwargs.get("seq_threshold_3D")
            nsegs = kwargs.get("num_par_softmax_segments")
            sm = kwargs.get("softmax_segm_max")
            # Recompute the exact 2D/3D decision from source logic.
            MAX_3D_QUERY_LEN = tua.MAX_3D_QUERY_LEN
            # num_seqs / BLOCK_Q from q shape & num_queries_per_kv.
            try:
                nq = q.shape[1]
                nkv = kwargs.get("k", args[1]).shape[2]
                npq = nq // nkv
                BLOCK_M = 16 if npq <= 16 else torch.next_power_of_2(npq)
                BLOCK_Q = BLOCK_M // npq
                num_seqs = len(seqused_k)
                num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs
                use_3d = not (
                    st3d is None
                    or nsegs is None
                    or sm is None
                    or (
                        msq is not None
                        and msq > 1
                        and msq > MAX_3D_QUERY_LEN
                    )
                    or (num_q_blocks > st3d)
                )
            except Exception:
                use_3d = None
                num_q_blocks = None
            rec = {
                "max_seqlen_q": msq,
                "num_seqs": seqused_k.shape[0] if seqused_k is not None else None,
                "q_tokens": q.shape[0] if q is not None else None,
                "seq_threshold_3D": st3d,
                "num_par_softmax_segments": nsegs,
                "num_q_blocks": num_q_blocks,
                "use_3d": use_3d,
            }
            try:
                with open(_trace_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            except Exception:
                pass
            return _orig(*args, **kwargs)

        tua.unified_attention = _traced
        # triton_attn binds `unified_attention` via `from ... import`, so also
        # patch that module-level reference (the one actually called at line 743).
        try:
            from vllm.v1.attention.backends import triton_attn as _ta
            _ta.unified_attention = _traced
            # The shim's recompiled forward() holds a COPY of the module globals
            # (captured before this tracer ran). Patch that copy too, otherwise
            # the recompiled forward still calls the original function.
            fwd = getattr(_ta.TritonAttentionImpl, "forward", None)
            if fwd is not None:
                fwd.__globals__["unified_attention"] = _traced
        except Exception as e:
            print(f"[PROTOCOL_MBT_TRACE] triton_attn patch failed: {e}", flush=True)
        print("[PROTOCOL_MBT_TRACE] installed unified_attention tracer ->", _trace_path, flush=True)
