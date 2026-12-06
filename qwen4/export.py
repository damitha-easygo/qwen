#!/usr/bin/env python3
"""
Qwen4 MoE (Qwen4MoeForConditionalGeneration, text part) -> ".q4" model file for qwen4.c.

Weights are written as int8 with one f16 scale per 32 values ("Q8"), small
tensors (norms, gates, conv kernels) as float32. Only numpy is needed.

The output is planned up front from the safetensors headers, then filled one
checkpoint shard at a time, so with --stream the source shards are downloaded,
converted and deleted one by one (peak extra disk = one shard, ~3.5 GB).
Interrupted runs resume where they stopped.

Usage:
    python3 export.py <hf_dir> <out.q4> [--repo Qwen/Qwen4-35B-A3B] [--stream] [--f32]

  <hf_dir>   folder with config.json, tokenizer.json (the tokenizer-compat one),
             tokenizer_config.json and model.safetensors.index.json (or *.safetensors)
  --repo R   download missing shards from huggingface.co/R into <hf_dir>
  --stream   delete each shard after it has been converted
  --f32      store every float tensor as float32 (only for testing small models)

File layout (little-endian):
    u32 magic 'Q4MO' (0x4F4D3451), u32 version 1, u64 index_offset, u64 index_len
    index (at index_offset):  u32 config_len, config text ("key value\\n" lines)
                              u32 n_tensors, per tensor:
                                u16 name_len, name, u8 dtype (0=F32 1=Q8 2=I64),
                                u8 ndim, i64 shape[ndim], u64 data_off, u64 scale_off
                              u64 tok_off, u64 tok_len
    tensors: 64-byte aligned. Q8: int8 data (rows*cols), then f16 scales (rows*cols/32)
    tokenizer blob: vocab, merges, i32 bos, i32 eos, i32 special_start, i32 ignore_merges, i32 eot_id
"""
import sys, os, json, struct, glob, subprocess, math, time
import numpy as np

MAGIC = 0x4F4D3451
import re
EXPERT_RE = re.compile(r"(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
F32, Q8, I64 = 0, 1, 2
GROUP = 32
ALIGN = 64


# --------------------------------------------------------------------------- tokenizer
def _byte_decoder():
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

BYTE_DECODER = _byte_decoder()

def vocab_to_bytes(s):
    out = bytearray()
    for ch in s:
        if ch in BYTE_DECODER: out.append(BYTE_DECODER[ch])
        else: out.extend(ch.encode("utf-8"))
    return bytes(out)

def tokenizer_blob(d, vs):
    tokj = json.load(open(os.path.join(d, "tokenizer.json")))
    vocab = dict(tokj["model"]["vocab"])
    added = tokj.get("added_tokens", [])
    for t in added: vocab[t["content"]] = t["id"]
    special = {t["content"] for t in added}
    arr = [b""] * vs
    for s, i in vocab.items():
        if 0 <= i < vs:
            arr[i] = s.encode("utf-8") if s in special else vocab_to_bytes(s)
    out = bytearray(struct.pack("<i", vs))
    for b in arr: out += struct.pack("<i", len(b)) + b
    merges = []
    for m in tokj["model"].get("merges", []):
        parts = m.split(" ") if isinstance(m, str) else list(m)
        if len(parts) == 2 and parts[0] in vocab and parts[1] in vocab:
            merges.append((vocab[parts[0]], vocab[parts[1]]))
    out += struct.pack("<i", len(merges)) + np.array(merges, dtype=np.int32).tobytes()
    eos = vocab.get("<|im_end|>", 0)
    eot = vocab.get("<|endoftext|>", eos)
    special_start = min((t["id"] for t in added), default=vs)
    ignore_merges = 1 if tokj["model"].get("ignore_merges") else 0
    out += struct.pack("<ii", eot, eos)                       # bos (unused), eos
    out += struct.pack("<iii", special_start, ignore_merges, eot)
    print(f"tokenizer: vocab={len(vocab)} merges={len(merges)} special_start={special_start} "
          f"eos={eos} eot={eot} ignore_merges={ignore_merges}")
    return bytes(out)


# --------------------------------------------------------------------------- headers
def read_header_local(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n

def read_header_remote(repo, fn):
    url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
    r = subprocess.run(["curl", "-sfL", "--retry", "5", "-r", "0-7", url], capture_output=True, check=True).stdout
    n = struct.unpack("<Q", r)[0]
    h = subprocess.run(["curl", "-sfL", "--retry", "5", "-r", f"8-{8 + n - 1}", url],
                       capture_output=True, check=True).stdout
    h = json.loads(h); h.pop("__metadata__", None)
    return h, 8 + n


def norm_name(k):
    """Map a checkpoint name to ours, or None to skip it."""
    if "visual" in k or k.startswith("mtp.") or ".mtp." in k: return None
    for p in ("model.language_model.", "model."):
        if k.startswith(p): return k[len(p):]
    return k


# --------------------------------------------------------------------------- planning
def plan(hdrs, f32_only):
    """hdrs: {file: {name: info}} -> ordered list of output tensors with sources."""
    out = {}          # our name -> dict(shape, dtype, parts=[(file, src_name, row_offset)])
    for fn, h in hdrs.items():
        for k, info in h.items():
            n = norm_name(k)
            if n is None: continue
            shape = list(info["shape"])
            mt = EXPERT_RE.match(n)
            if mt:      # per-expert layout (transformers save_pretrained) -> fused 3-D tensors
                pre, e, kind = mt.group(1), int(mt.group(2)), mt.group(3)
                rows, cols = shape
                if kind == "down_proj":
                    base, roff = f"{pre}.mlp.experts.down_proj", e * rows
                else:
                    base = f"{pre}.mlp.experts.gate_up_proj"
                    roff = e * 2 * rows + (rows if kind == "up_proj" else 0)
                ent = out.setdefault(base, {"shape": None, "parts": [], "src_dtype": info["dtype"], "fused": []})
                ent["fused"].append((e, kind, rows, cols))
                ent["parts"].append((roff, fn, k, rows))
                continue
            if ".ngram_embedding.shard_" in n:
                base = n.split(".shard_")[0] + ".weight"
                idx = int(n.split(".shard_")[1].split(".")[0])
                e = out.setdefault(base, {"shape": [0, shape[1]], "parts": [], "src_dtype": info["dtype"]})
                e["parts"].append((idx, fn, k, shape[0]))
                continue
            out[n] = {"shape": shape, "parts": [(0, fn, k, shape[0] if shape else 1)], "src_dtype": info["dtype"]}
    for n, e in out.items():
        e["parts"].sort()
        if e.get("fused"):
            ne = 1 + max(x[0] for x in e["fused"])
            rows, cols = e["fused"][0][2], e["fused"][0][3]
            e["shape"] = [ne, rows, cols] if n.endswith("down_proj") else [ne, 2 * rows, cols]
            e["parts"] = [(fn, k, roff) for roff, fn, k, _ in e["parts"]]
        elif ".ngram_embedding." in n:
            row = 0; parts = []
            for idx, fn, k, rows in e["parts"]:
                parts.append((fn, k, row)); row += rows
            e["shape"][0] = row; e["parts"] = parts
        else:
            e["parts"] = [(fn, k, 0) for _, fn, k, _ in e["parts"]]
        numel = math.prod(e["shape"]) if e["shape"] else 1
        cols = e["shape"][-1] if e["shape"] else 1
        if e["src_dtype"] in ("I64", "I32"):
            e["dtype"] = I64
        elif (not f32_only and len(e["shape"]) >= 2 and cols % GROUP == 0 and numel > 65536):
            e["dtype"] = Q8
        else:
            e["dtype"] = F32
        e["numel"] = numel
    return out


def align(x): return (x + ALIGN - 1) // ALIGN * ALIGN


def to_f32(raw, dt):
    if dt == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if dt == "F16": return raw.view(np.float16).astype(np.float32)
    if dt == "F32": return raw.view(np.float32)
    raise SystemExit(f"unsupported dtype {dt}")


def quant_q8(x):
    x = x.reshape(-1, GROUP)
    amax = np.abs(x).max(axis=1)
    scale = amax / 127.0
    inv = np.where(scale > 0, 1.0 / np.where(scale > 0, scale, 1), 0).astype(np.float32)
    q = np.clip(np.rint(x * inv[:, None]), -127, 127).astype(np.int8)
    s16 = scale.astype(np.float16)
    if np.isinf(s16).any(): print("  WARNING: scale overflows f16")
    return q.reshape(-1), s16


# --------------------------------------------------------------------------- main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = sys.argv[1:]
    if len(args) < 2: sys.exit(__doc__)
    d, out_path = args[0], args[1]
    repo = flags[flags.index("--repo") + 1] if "--repo" in flags else None
    if repo in args: args.remove(repo)
    stream, f32_only = "--stream" in flags, "--f32" in flags

    cfg = json.load(open(os.path.join(d, "config.json")))
    tc = cfg.get("text_config", cfg)

    idx_path = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        files = sorted(set(json.load(open(idx_path))["weight_map"].values()))
    else:
        files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.safetensors")))
    if not files: sys.exit("no safetensors files / index found")

    print(f"reading {len(files)} shard headers ...")
    hdrs, hlen = {}, {}
    for fn in files:
        p = os.path.join(d, fn)
        if os.path.exists(p) and not os.path.exists(p + ".part"):
            hdrs[fn], hlen[fn] = read_header_local(p)
        elif repo:
            hdrs[fn], hlen[fn] = read_header_remote(repo, fn)
        else:
            sys.exit(f"missing {p} (pass --repo to download)")

    T = plan(hdrs, f32_only)
    names = sorted(T)

    # ---- config text
    lt = tc.get("layer_types") or []
    rp = tc.get("rope_parameters") or {}
    eos = tc.get("eos_token_id"); eos = eos[0] if isinstance(eos, list) else eos
    conf = {
        "hidden": tc["hidden_size"], "layers": tc["num_hidden_layers"],
        "heads": tc["num_attention_heads"], "kv_heads": tc["num_key_value_heads"],
        "head_dim": tc.get("head_dim", 256), "vocab": tc["vocab_size"],
        "experts": tc["num_experts"], "topk": tc["num_experts_per_tok"],
        "moe_inter": tc["moe_intermediate_size"], "shared_inter": tc["shared_expert_intermediate_size"],
        "norm_topk": int(tc.get("norm_topk_prob", True)),
        "lin_k_heads": tc["linear_num_key_heads"], "lin_v_heads": tc["linear_num_value_heads"],
        "lin_k_dim": tc["linear_key_head_dim"], "lin_v_dim": tc["linear_value_head_dim"],
        "lin_conv": tc["linear_conv_kernel_dim"],
        "hc_count": tc["hc_count"], "hc_lowrank": tc["hc_lowrank"],
        "idx_heads": tc["indexer_n_heads"], "idx_dim": tc["indexer_head_dim"],
        "idx_budget": tc["indexer_budget"], "idx_ratio": tc["indexer_compress_ratio"],
        "ngram": tc["ngram_size"], "ngram_heads_per": tc["heads_per_ngram"],
        "ple_dim": tc["ple_embed_dim"], "ple_conv": tc["ple_conv_kernel_size"],
        "ple_layer": (tc.get("ple_layer_ids") or [0])[0] - 1,
        "eos": eos, "rope_theta": rp.get("rope_theta", tc.get("rope_theta", 1e7)),
        "rotary_factor": rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)),
        "eps": tc.get("rms_norm_eps", 1e-6),
        "gate_sigmoid": int((tc.get("output_gate_type") or tc.get("hidden_act")) == "sigmoid"),
        "layer_types": "".join("L" if t == "linear_attention" else "F" for t in lt),
    }
    if len(conf["layer_types"]) != conf["layers"]:
        sys.exit("layer_types missing or wrong length in config")
    conf_txt = "".join(f"{k} {v}\n" for k, v in conf.items()).encode()
    print(conf_txt.decode())

    tok = tokenizer_blob(d, conf["vocab"])

    # ---- layout
    index_len = 4 + len(conf_txt) + 4 + 16
    for n in names:
        index_len += 2 + len(n.encode()) + 2 + 8 * len(T[n]["shape"]) + 16
    off = align(24 + index_len)
    for n in names:
        e = T[n]
        e["data_off"] = off
        if e["dtype"] == Q8:
            e["scale_off"] = align(off + e["numel"])
            off = align(e["scale_off"] + e["numel"] // GROUP * 2)
        else:
            e["scale_off"] = 0
            off = align(off + e["numel"] * (8 if e["dtype"] == I64 else 4))
    tok_off = off
    total = tok_off + len(tok)
    gb = total / 1e9
    print(f"output: {len(names)} tensors, {gb:.1f} GB")

    idx = bytearray(struct.pack("<I", len(conf_txt)) + conf_txt + struct.pack("<I", len(names)))
    for n in names:
        e = T[n]; nb = n.encode()
        idx += struct.pack("<H", len(nb)) + nb + struct.pack("<BB", e["dtype"], len(e["shape"]))
        idx += struct.pack(f"<{len(e['shape'])}q", *e["shape"]) + struct.pack("<QQ", e["data_off"], e["scale_off"])
    idx += struct.pack("<QQ", tok_off, len(tok))
    assert len(idx) == index_len, (len(idx), index_len)

    # ---- resume bookkeeping
    prog_path = out_path + ".progress"
    layout_sig = f"{total}:{len(names)}:{int(f32_only)}"
    done = set()
    if os.path.exists(prog_path) and os.path.exists(out_path):
        pr = json.load(open(prog_path))
        if pr.get("sig") == layout_sig: done = set(pr["done"])
    if not done:
        st = os.statvfs(os.path.dirname(os.path.abspath(out_path)))
        free = st.f_bavail * st.f_frsize
        if free < total + 6e9 and stream:
            print(f"WARNING: {free/1e9:.1f} GB free, need ~{(total+6e9)/1e9:.1f} GB")
    fd = os.open(out_path, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, total)
    os.pwrite(fd, struct.pack("<IIQQ", MAGIC, 1, 24, index_len), 0)
    os.pwrite(fd, bytes(idx), 24)
    os.pwrite(fd, tok, tok_off)

    by_file = {}
    for n in names:
        for (fn, k, row) in T[n]["parts"]:
            by_file.setdefault(fn, []).append((n, k, row))

    def save_progress():
        json.dump({"sig": layout_sig, "done": sorted(done)}, open(prog_path, "w"))

    t0 = time.time()
    for i, fn in enumerate(files):
        if fn in done or fn not in by_file:
            done.add(fn); continue
        p = os.path.join(d, fn)
        if not os.path.exists(p) or os.path.exists(p + ".part"):
            if not repo: sys.exit(f"missing {p}")
            url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
            print(f"[{i+1}/{len(files)}] downloading {fn} ...", flush=True)
            open(p + ".part", "w").close()
            for attempt in range(200):   # a slow connection is dropped and resumed on a fresh one
                r = subprocess.run(["curl", "-fL", "--retry", "50", "--retry-all-errors", "--retry-delay", "3", "--speed-limit", "4000000", "--speed-time", "20", "-C", "-",
                                    "-o", p, url])
                if r.returncode == 0: break
                print(f"  curl exit {r.returncode}, reconnecting ...", flush=True); time.sleep(2)
            else: sys.exit(f"download failed: {fn}")
            os.remove(p + ".part")
        h, base = read_header_local(p)
        mm = np.memmap(p, dtype=np.uint8, mode="r")
        print(f"[{i+1}/{len(files)}] converting {fn} ({len(by_file[fn])} tensors) ...", flush=True)
        for (n, k, row) in by_file[fn]:
            e, info = T[n], h[k]
            s, t = info["data_offsets"]
            raw = mm[base + s: base + t]
            cols = e["shape"][-1] if e["shape"] else 1
            if e["dtype"] == I64:
                a = raw.view(np.int64) if info["dtype"] == "I64" else raw.view(np.int32).astype(np.int64)
                os.pwrite(fd, a.tobytes(), e["data_off"] + row * cols * 8)
                continue
            elem = {"BF16": 2, "F16": 2, "F32": 4}[info["dtype"]]
            nel = (t - s) // elem
            step = max(GROUP, (1 << 24) // cols * cols)       # ~16M values per chunk
            for c0 in range(0, nel, step):
                c1 = min(nel, c0 + step)
                x = to_f32(raw[c0 * elem: c1 * elem], info["dtype"])
                pos = row * cols + c0
                if e["dtype"] == F32:
                    os.pwrite(fd, np.ascontiguousarray(x, dtype=np.float32).tobytes(), e["data_off"] + pos * 4)
                else:
                    q, sc = quant_q8(x)
                    os.pwrite(fd, q.tobytes(), e["data_off"] + pos)
                    os.pwrite(fd, sc.tobytes(), e["scale_off"] + pos // GROUP * 2)
        del mm
        os.fsync(fd)
        done.add(fn); save_progress()
        if stream and repo:
            os.remove(p)
        el = time.time() - t0
        print(f"    done ({el/60:.1f} min elapsed)", flush=True)

    os.close(fd)
    missing = [n for n in names if not all(fn in done for fn, _, _ in T[n]["parts"])]
    if missing: sys.exit(f"incomplete: {missing[:5]}")
    os.remove(prog_path)
    print(f"done -> {out_path} ({total/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
