#!/usr/bin/env python3
"""
Qwen2 / Qwen2.5 Hugging Face checkpoint -> .bin file for qwen2.c

Reads config.json, tokenizer.json, tokenizer_config.json and *.safetensors
directly (only needs numpy). Writes format version 3.

Usage:
    python3 export.py <hf_model_dir> <out.bin> [max_seq=2048]

Format v3 (little-endian):
    uint32 magic=0x716B656E, uint32 version=3
    int32 x8: dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, head_size
    int32 flags (bit0 = QKV bias [Qwen2], bit1 = per-head QK RMSNorm [Qwen3])
    float32 rope_theta, float32 rms_eps
    f16 weights: embed, rms_att, wq, [bq], wk, [bk], wv, [bv], [q_norm, k_norm],
                 wo, rms_ffn, w_gate, w_up, w_down, rms_final, lm_head
    tokenizer: same as v2 (vocab, merges, bos, eos)
"""
import sys, os, json, struct, glob
import numpy as np

MAGIC = 0x716B656E
FLAG_QKV_BIAS = 1
FLAG_QK_NORM  = 2


def _build_byte_decoder():
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

BYTE_DECODER = _build_byte_decoder()

def vocab_to_bytes(s):
    out = bytearray()
    for ch in s:
        if ch in BYTE_DECODER: out.append(BYTE_DECODER[ch])
        else: out.extend(ch.encode("utf-8"))
    return bytes(out)


class SafeTensors:
    """Minimal memory-mapped safetensors reader."""
    def __init__(self, model_dir):
        self.index = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hlen))
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            base = 8 + hlen
            for name, info in header.items():
                if name == "__metadata__": continue
                self.index[name] = (mm, base, info)
        if not self.index:
            sys.exit(f"no .safetensors files in {model_dir}")

    def __contains__(self, k): return k in self.index

    def get(self, name):
        mm, base, info = self.index[name]
        s, e = info["data_offsets"]
        raw = mm[base + s: base + e]
        dt, shape = info["dtype"], info["shape"]
        if dt == "BF16":
            u = raw.view(np.uint16).astype(np.uint32) << 16
            a = u.view(np.float32)
        elif dt == "F16":
            a = raw.view(np.float16).astype(np.float32)
        elif dt == "F32":
            a = raw.view(np.float32)
        else:
            sys.exit(f"unsupported dtype {dt} for {name}")
        return a.reshape(shape)


def write_f16(f, a, name=""):
    m = float(np.abs(a).max()) if a.size else 0.0
    if m > 65504:
        print(f"  WARNING: {name} max |x|={m:g} overflows f16")
    f.write(np.ascontiguousarray(a, dtype=np.float16).tobytes())


def export(model_dir, out_path, max_seq=2048):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tokj = json.load(open(os.path.join(model_dir, "tokenizer.json")))
    tokc = json.load(open(os.path.join(model_dir, "tokenizer_config.json")))
    st = SafeTensors(model_dir)

    dim, hidden = cfg["hidden_size"], cfg["intermediate_size"]
    nl, nh, nkv = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    vs = cfg["vocab_size"]
    hs = cfg.get("head_dim") or dim // nh
    seq = min(cfg.get("max_position_embeddings", 32768), max_seq)
    theta = float(cfg.get("rope_theta", 1e6))
    eps = float(cfg.get("rms_norm_eps", 1e-6))

    p = "model.layers.{}."
    flags = 0
    if (p.format(0) + "self_attn.q_proj.bias") in st: flags |= FLAG_QKV_BIAS
    if (p.format(0) + "self_attn.q_norm.weight") in st: flags |= FLAG_QK_NORM

    if flags != FLAG_QKV_BIAS:
        sys.exit("this checkpoint is not a Qwen2 / Qwen2.5 model (use ../qwen3/export.py)")

    print(f"{cfg.get('model_type')}: dim={dim} hidden={hidden} layers={nl} heads={nh} "
          f"kv={nkv} head={hs} vocab={vs} seq={seq} theta={theta:g} eps={eps:g} flags={flags}")

    def layers(suffix, f):
        for l in range(nl):
            write_f16(f, st.get(p.format(l) + suffix), suffix)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", MAGIC, 3))
        f.write(struct.pack("<8i", dim, hidden, nl, nh, nkv, vs, seq, hs))
        f.write(struct.pack("<iff", flags, theta, eps))

        print("writing weights ...")
        write_f16(f, st.get("model.embed_tokens.weight"), "embed")
        layers("input_layernorm.weight", f)
        layers("self_attn.q_proj.weight", f)
        if flags & FLAG_QKV_BIAS: layers("self_attn.q_proj.bias", f)
        layers("self_attn.k_proj.weight", f)
        if flags & FLAG_QKV_BIAS: layers("self_attn.k_proj.bias", f)
        layers("self_attn.v_proj.weight", f)
        if flags & FLAG_QKV_BIAS: layers("self_attn.v_proj.bias", f)
        if flags & FLAG_QK_NORM:
            layers("self_attn.q_norm.weight", f)
            layers("self_attn.k_norm.weight", f)
        layers("self_attn.o_proj.weight", f)
        layers("post_attention_layernorm.weight", f)
        layers("mlp.gate_proj.weight", f)
        layers("mlp.up_proj.weight", f)
        layers("mlp.down_proj.weight", f)
        write_f16(f, st.get("model.norm.weight"), "norm")
        lm = "lm_head.weight" if "lm_head.weight" in st else "model.embed_tokens.weight"
        write_f16(f, st.get(lm), "lm_head")

        print("writing tokenizer ...")
        vocab = dict(tokj["model"]["vocab"])
        for t in tokj.get("added_tokens", []):
            vocab[t["content"]] = t["id"]
        special = {t["content"] for t in tokj.get("added_tokens", [])}
        arr = [b""] * vs
        for s, i in vocab.items():
            if 0 <= i < vs:
                arr[i] = s.encode("utf-8") if s in special else vocab_to_bytes(s)
        f.write(struct.pack("<i", vs))
        for b in arr:
            f.write(struct.pack("<i", len(b))); f.write(b)

        merges = []
        for m in tokj["model"].get("merges", []):
            parts = m.split(" ") if isinstance(m, str) else list(m)
            if len(parts) == 2 and parts[0] in vocab and parts[1] in vocab:
                merges.append((vocab[parts[0]], vocab[parts[1]]))
        f.write(struct.pack("<i", len(merges)))
        f.write(np.array(merges, dtype=np.int32).tobytes())

        def tid(key, default):
            v = tokc.get(key)
            if isinstance(v, dict): v = v.get("content")
            return vocab.get(v, default) if v else default
        bos = tid("bos_token", cfg.get("bos_token_id") or 151643)
        eos = tid("eos_token", 151645)
        f.write(struct.pack("<ii", bos, eos))
        print(f"  vocab={vs} merges={len(merges)} bos={bos} eos={eos}")

    print(f"done -> {out_path} ({os.path.getsize(out_path) / 1024**3:.2f} GB)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    export(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2048)
