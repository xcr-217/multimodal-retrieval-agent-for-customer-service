"""Extract RL checkpoint (dist_ckpt with optimizer states) → HuggingFace safetensors."""
import argparse, io, os, pickle
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoProcessor, AutoTokenizer
from accelerate import init_empty_weights


def load_fp32_params(dist_ckpt_dir):
    """Read optimizer.state.fp32_param.* from dist_ckpt shards."""
    with open(os.path.join(dist_ckpt_dir, ".metadata"), "rb") as f:
        meta = pickle.load(f)

    storage_map = {}
    for mi, si in meta.storage_data.items():
        key = (mi.fqn, tuple(mi.offset) if mi.offset is not None else None)
        storage_map[key] = si
    prefix = "optimizer.state.fp32_param."
    result = {}

    for fqn, tm in meta.state_dict_metadata.items():
        if not fqn.startswith(prefix):
            continue
        full = torch.zeros(tm.size, dtype=tm.properties.dtype)
        for chunk in tm.chunks:
            off = tuple(chunk.offsets)
            si = storage_map.get((fqn, off)) or storage_map.get((fqn, None))
            assert si is not None, f"Chunk not found: {fqn} offset={off}"
            with open(os.path.join(dist_ckpt_dir, si.relative_path), "rb") as f:
                f.seek(si.offset)
                t = torch.load(io.BytesIO(f.read(si.length)), map_location="cpu", weights_only=True)
            slices = tuple(slice(o, o + s) for o, s in zip(off, list(chunk.sizes)))
            full[slices] = t.reshape(chunk.sizes)
        result[fqn[len(prefix):]] = full

    return result


def build_target_shapes(hf_config_dir):
    """Get expected HF key→shape map from empty model."""
    from transformers import Qwen3VLForConditionalGeneration
    cfg = Qwen3VLForConditionalGeneration.config_class.from_pretrained(hf_config_dir, trust_remote_code=True)
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration._from_config(cfg)
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


def split_qkv(tensor, num_heads, num_kv_heads):
    nq = num_heads // num_kv_heads
    hd = tensor.shape[0] // (num_kv_heads * (nq + 2))
    q, k, v = [], [], []
    for g in range(num_kv_heads):
        s = g * hd * (nq + 2)
        q.append(tensor[s:s + hd * nq])
        k.append(tensor[s + hd * nq:s + hd * (nq + 1)])
        v.append(tensor[s + hd * (nq + 1):s + hd * (nq + 2)])
    return torch.cat(q, 0), torch.cat(k, 0), torch.cat(v, 0)


def convert(raw, hf_config, target_shapes):
    nh = hf_config.num_attention_heads
    nkv = hf_config.num_key_value_heads
    hf = {}

    # --- Language Model ---
    for mk, t in raw.items():
        if not mk.startswith("language_model."):
            continue
        key = mk[len("language_model."):]

        if key.startswith("decoder.layers."):
            lk = key[len("decoder.layers."):]
            nl = t.shape[0]
            for i in range(nl):
                lt = t[i].squeeze()
                p = f"model.language_model.layers.{i}."
                if lk == "self_attention.linear_qkv.layer_norm_weight":
                    hf[p + "input_layernorm.weight"] = lt.reshape(target_shapes[p + "input_layernorm.weight"])
                elif lk == "self_attention.linear_qkv.weight":
                    hidden = target_shapes[p + "self_attn.q_proj.weight"][-1]
                    q, k, v = split_qkv(lt.reshape(-1, hidden), nh, nkv)
                    hf[p + "self_attn.q_proj.weight"] = q.reshape(target_shapes[p + "self_attn.q_proj.weight"])
                    hf[p + "self_attn.k_proj.weight"] = k.reshape(target_shapes[p + "self_attn.k_proj.weight"])
                    hf[p + "self_attn.v_proj.weight"] = v.reshape(target_shapes[p + "self_attn.v_proj.weight"])
                elif lk == "self_attention.q_layernorm.weight":
                    hf[p + "self_attn.q_norm.weight"] = lt.reshape(target_shapes[p + "self_attn.q_norm.weight"])
                elif lk == "self_attention.k_layernorm.weight":
                    hf[p + "self_attn.k_norm.weight"] = lt.reshape(target_shapes[p + "self_attn.k_norm.weight"])
                elif lk == "self_attention.linear_proj.weight":
                    hf[p + "self_attn.o_proj.weight"] = lt.reshape(target_shapes[p + "self_attn.o_proj.weight"])
                elif lk == "mlp.linear_fc1.layer_norm_weight":
                    hf[p + "post_attention_layernorm.weight"] = lt.reshape(target_shapes[p + "post_attention_layernorm.weight"])
                elif lk == "mlp.linear_fc1.weight":
                    hidden = target_shapes[p + "mlp.gate_proj.weight"][-1]
                    flat = lt.reshape(-1, hidden)
                    gate, up = flat.chunk(2, dim=0)
                    hf[p + "mlp.gate_proj.weight"] = gate.reshape(target_shapes[p + "mlp.gate_proj.weight"])
                    hf[p + "mlp.up_proj.weight"] = up.reshape(target_shapes[p + "mlp.up_proj.weight"])
                elif lk == "mlp.linear_fc2.weight":
                    hf[p + "mlp.down_proj.weight"] = lt.reshape(target_shapes[p + "mlp.down_proj.weight"])

        elif key == "decoder.final_layernorm.weight":
            hf["model.language_model.norm.weight"] = t.reshape(target_shapes["model.language_model.norm.weight"])
        elif key == "embedding.word_embeddings.weight":
            hf["model.language_model.embed_tokens.weight"] = t.reshape(target_shapes["model.language_model.embed_tokens.weight"])

    # --- Vision Model ---
    for mk, t in raw.items():
        if not mk.startswith("vision_model."):
            continue
        key = mk[len("vision_model."):]

        if key.startswith("decoder.layers."):
            lk = key[len("decoder.layers."):]
            nl = t.shape[0]
            for i in range(nl):
                lt = t[i].squeeze()
                p = f"model.visual.blocks.{i}."
                mapping = {
                    "self_attention.linear_qkv.layer_norm_weight": "norm1.weight",
                    "self_attention.linear_qkv.layer_norm_bias": "norm1.bias",
                    "self_attention.linear_qkv.weight": "attn.qkv.weight",
                    "self_attention.linear_qkv.bias": "attn.qkv.bias",
                    "self_attention.linear_proj.weight": "attn.proj.weight",
                    "self_attention.linear_proj.bias": "attn.proj.bias",
                    "mlp.linear_fc1.layer_norm_weight": "norm2.weight",
                    "mlp.linear_fc1.layer_norm_bias": "norm2.bias",
                    "mlp.linear_fc1.weight": "mlp.linear_fc1.weight",
                    "mlp.linear_fc1.bias": "mlp.linear_fc1.bias",
                    "mlp.linear_fc2.weight": "mlp.linear_fc2.weight",
                    "mlp.linear_fc2.bias": "mlp.linear_fc2.bias",
                }
                if lk in mapping:
                    hf_key = p + mapping[lk]
                    hf[hf_key] = lt.reshape(target_shapes[hf_key])

        elif key.startswith("decoder.deepstack_merger_list."):
            sub = key[len("decoder.deepstack_merger_list."):]
            nm = {"patch_norm.weight": "norm.weight", "patch_norm.bias": "norm.bias",
                  "linear_fc1.weight": "linear_fc1.weight", "linear_fc1.bias": "linear_fc1.bias",
                  "linear_fc2.weight": "linear_fc2.weight", "linear_fc2.bias": "linear_fc2.bias"}
            if sub in nm:
                for idx in range(t.shape[0]):
                    hf_key = f"model.visual.deepstack_merger_list.{idx}.{nm[sub]}"
                    hf[hf_key] = t[idx].squeeze().reshape(target_shapes[hf_key])

        elif key.startswith("merger."):
            nm = {"merger.patch_norm.weight": "model.visual.merger.norm.weight",
                  "merger.patch_norm.bias": "model.visual.merger.norm.bias",
                  "merger.linear_fc1.weight": "model.visual.merger.linear_fc1.weight",
                  "merger.linear_fc1.bias": "model.visual.merger.linear_fc1.bias",
                  "merger.linear_fc2.weight": "model.visual.merger.linear_fc2.weight",
                  "merger.linear_fc2.bias": "model.visual.merger.linear_fc2.bias"}
            if key in nm:
                hf[nm[key]] = t.squeeze().reshape(target_shapes[nm[key]])

        elif key == "patch_embed.proj.weight":
            hf["model.visual.patch_embed.proj.weight"] = t.reshape(target_shapes["model.visual.patch_embed.proj.weight"])
        elif key == "patch_embed.proj.bias":
            hf["model.visual.patch_embed.proj.bias"] = t.reshape(target_shapes["model.visual.patch_embed.proj.bias"])
        elif key == "pos_embed.weight":
            hf["model.visual.pos_embed.weight"] = t.reshape(target_shapes["model.visual.pos_embed.weight"])

    return hf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    dist_dir = os.path.join(args.ckpt_dir, "dist_ckpt")
    hf_dir = os.path.join(args.ckpt_dir, "huggingface")

    print("1. Building target shape map from HF model...")
    target_shapes = build_target_shapes(hf_dir)
    print(f"   {len(target_shapes)} keys expected")

    hf_config = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
    tc = hf_config.text_config
    for a in ["num_attention_heads", "num_key_value_heads", "hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size"]:
        if not hasattr(hf_config, a) or getattr(hf_config, a) is None:
            if hasattr(tc, a):
                setattr(hf_config, a, getattr(tc, a))

    print("2. Loading fp32_param from dist_ckpt...")
    raw = load_fp32_params(dist_dir)
    print(f"   {len(raw)} raw tensors loaded")

    print("3. Converting to HF format...")
    hf_sd = convert(raw, hf_config, target_shapes)
    del raw

    # Check coverage
    missing = set(target_shapes.keys()) - set(hf_sd.keys())
    tie = getattr(hf_config.text_config, "tie_word_embeddings", False)
    if tie:
        missing.discard("lm_head.weight")
    if missing:
        print(f"   WARNING: {len(missing)} keys missing: {sorted(missing)[:10]}")
    print(f"   {len(hf_sd)} keys converted")

    print("4. Casting to bfloat16 & saving...")
    for k in hf_sd:
        hf_sd[k] = hf_sd[k].to(torch.bfloat16)

    os.makedirs(args.output_dir, exist_ok=True)
    save_file(hf_sd, os.path.join(args.output_dir, "model.safetensors"))
    hf_config.save_pretrained(args.output_dir)

    for cls in [AutoProcessor, AutoTokenizer]:
        try:
            cls.from_pretrained(hf_dir, trust_remote_code=True).save_pretrained(args.output_dir)
        except Exception:
            pass

    print(f"\nDone! {sum(t.numel() for t in hf_sd.values()):,} params → {args.output_dir}")


if __name__ == "__main__":
    main()
