"""Tests for checkpoint_qwen35.py (convert.py --checkpoint DIR, no --sections-from) on a tiny synthetic Model Optimizer
checkpoint: two layers (GDN, then gated attention) at the real GDN head geometry with narrow matrices, FP8 projections,
NVFP4 MLPs and head, a BF16 drafter, a two-block vision tower and tokenizer files; and on its compressed-tensors
variant: every projection NVFP4 (weight_packed, weight_global_scale), the a / b projections too, the head BF16 (FP8 rows
by default, NVFP4 with --head nvfp4).

    python3 tools/convert/test_checkpoint_qwen35.py
    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_qwen35.py'"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import basalt_values, bf16, modelopt_values, needs_regex, ue4m3, write_safetensors  # noqa: E402

H = 256                    # hidden size (Q8_0 rows and 64-value NVFP4 blocks need multiples of 32 and 64)
FF = 128                   # dense intermediate size
VOCAB = 128                # NVFP4 planes tile rows in 128s (the head)
NHEAD, NKV, HD = 2, 1, 64  # the attention layer
QKV = 2 * S.GDN_K_HEADS * S.GDN_HEAD + S.GDN_V_HEADS * S.GDN_HEAD      # 10240 GDN qkv channels
VALUE = S.GDN_V_HEADS * S.GDN_HEAD                                      # 6144
VH, VDEPTH, VHEADS, VFF, VOUT = 32, 2, 2, 64, H                         # the vision tower
NPOS = 9


def e4m3(c: int) -> float:
    e, m = (c >> 3) & 15, c & 7
    return (-1 if c & 0x80 else 1) * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


E4M3 = np.array([e4m3(c) for c in range(256)], dtype=np.float64)

TEXT_CONFIG = {
    "model_type": "qwen3_5_text", "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
    "hidden_size": H, "intermediate_size": FF, "num_attention_heads": NHEAD, "num_key_value_heads": NKV, "head_dim": HD,
    "rms_norm_eps": 1e-6, "max_position_embeddings": 4096, "vocab_size": VOCAB, "attn_output_gate": True,
    "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
    "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4, "full_attention_interval": 2, "mtp_num_hidden_layers": 1,
}
VISION_CONFIG = {"model_type": "qwen3_5_vision", "depth": VDEPTH, "hidden_size": VH, "num_heads": VHEADS,
                 "intermediate_size": VFF, "out_hidden_size": VOUT, "patch_size": 16, "temporal_patch_size": 2,
                 "spatial_merge_size": 2, "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": []}
TOKENS = list("abcdefghijkl") + ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>"]
PADDED = TOKENS + [f"[PAD{i}]" for i in range(len(TOKENS), VOCAB)]   # the vocabulary padded to the head's rows


def q8_values(blob: bytes, rows: int, cols: int):
    """A Q8_0 tensor of `rows` rows -> (values, per-value block step d)."""
    b = np.frombuffer(blob, np.uint8).reshape(rows * cols // 32, 34)
    d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float64).reshape(-1)
    q = b[:, 2:].view(np.int8).astype(np.float64)
    return (q * d[:, None]).reshape(rows, cols), np.repeat(d, 32).reshape(rows, cols)


class Fixture:
    """Writes the checkpoint and keeps the values it holds."""

    def __init__(self, d: Path, extra: dict | None = None, ct: bool = False):
        self.ct = ct                            # compressed-tensors: every projection NVFP4, the head BF16
        self.rng = np.random.default_rng(7)
        self.v: dict[str, np.ndarray] = {}      # BF16 / F32 tensors as float32
        self.fp8: dict[str, tuple] = {}         # name -> (codes, scale)
        self.fp4: dict[str, tuple] = {}         # name -> (codes, scales, weight_scale_2)
        self.tens: dict = {}
        r = self.rng
        HD = 128 if ct else globals()["HD"]      # NVFP4 planes need the k / v rows in 128s
        P = "model.language_model."
        L0, L1, M = P + "layers.0.", P + "layers.1.", "mtp.layers.0."
        self.bf(P + "embed_tokens.weight", (VOCAB, H))
        self.bf(P + "norm.weight", (H,))
        if ct:
            self.head(VOCAB, H)
        else:
            self.fp4w("lm_head.weight", VOCAB, H)
        self.bf(L0 + "input_layernorm.weight", (H,))
        self.bf(L0 + "post_attention_layernorm.weight", (H,))
        self.proj(L0 + "linear_attn.in_proj_qkv.weight", (QKV, H))
        self.proj(L0 + "linear_attn.in_proj_z.weight", (VALUE, H))
        self.proj(L0 + "linear_attn.out_proj.weight", (H, VALUE))
        for n in ("in_proj_a", "in_proj_b"):
            if ct:
                self.fp4w(L0 + f"linear_attn.{n}.weight", 48, H)
            else:
                self.bf(L0 + f"linear_attn.{n}.weight", (48, H))
        self.bf(L0 + "linear_attn.A_log", (48,))
        self.bf(L0 + "linear_attn.dt_bias", (48,))
        self.bf(L0 + "linear_attn.conv1d.weight", (QKV, 1, 4))
        self.bf(L0 + "linear_attn.norm.weight", (128,))
        for n, rows, cols in (("gate_proj", FF, H), ("up_proj", FF, H), ("down_proj", H, FF)):
            self.fp4w(L0 + f"mlp.{n}.weight", rows, cols)
        self.bf(L1 + "input_layernorm.weight", (H,))
        self.bf(L1 + "post_attention_layernorm.weight", (H,))
        self.proj(L1 + "self_attn.q_proj.weight", (2 * NHEAD * HD, H))      # query and its output gate
        self.proj(L1 + "self_attn.k_proj.weight", (NKV * HD, H))
        self.proj(L1 + "self_attn.v_proj.weight", (NKV * HD, H))
        self.proj(L1 + "self_attn.o_proj.weight", (H, NHEAD * HD))
        self.bf(L1 + "self_attn.q_norm.weight", (HD,))
        self.bf(L1 + "self_attn.k_norm.weight", (HD,))
        for n, rows, cols in (("gate_proj", FF, H), ("up_proj", FF, H), ("down_proj", H, FF)):
            self.fp4w(L1 + f"mlp.{n}.weight", rows, cols)
        # the drafter, all BF16
        self.bf("mtp.fc.weight", (H, 2 * H))
        for n in ("norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
            self.bf(f"mtp.{n}.weight", (H,))
        self.bf(M + "input_layernorm.weight", (H,))
        self.bf(M + "post_attention_layernorm.weight", (H,))
        for n, shape in (("q_proj", (2 * NHEAD * HD, H)), ("k_proj", (NKV * HD, H)), ("v_proj", (NKV * HD, H)),
                         ("o_proj", (H, NHEAD * HD))):
            self.bf(M + f"self_attn.{n}.weight", shape)
        self.bf(M + "self_attn.q_norm.weight", (HD,))
        self.bf(M + "self_attn.k_norm.weight", (HD,))
        for n, shape in (("gate_proj", (FF, H)), ("up_proj", (FF, H)), ("down_proj", (H, FF))):
            self.bf(M + f"mlp.{n}.weight", shape)
        # the vision tower
        V = "model.visual."
        for l in range(VDEPTH):
            B = V + f"blocks.{l}."
            self.bf(B + "attn.qkv.weight", (3 * VH, VH))
            self.bf(B + "attn.qkv.bias", (3 * VH,))
            self.bf(B + "attn.proj.weight", (VH, VH))
            self.bf(B + "attn.proj.bias", (VH,))
            self.bf(B + "mlp.linear_fc1.weight", (VFF, VH))
            self.bf(B + "mlp.linear_fc1.bias", (VFF,))
            self.bf(B + "mlp.linear_fc2.weight", (VH, VFF))
            self.bf(B + "mlp.linear_fc2.bias", (VH,))
            for n in ("norm1", "norm2"):
                self.bf(B + n + ".weight", (VH,))
                self.bf(B + n + ".bias", (VH,))
        self.bf(V + "merger.norm.weight", (VH,))
        self.bf(V + "merger.norm.bias", (VH,))
        self.bf(V + "merger.linear_fc1.weight", (4 * VH, 4 * VH))
        self.bf(V + "merger.linear_fc1.bias", (4 * VH,))
        self.bf(V + "merger.linear_fc2.weight", (VOUT, 4 * VH))
        self.bf(V + "merger.linear_fc2.bias", (VOUT,))
        self.bf(V + "patch_embed.proj.weight", (VH, 3, 2, 16, 16))
        self.bf(V + "patch_embed.proj.bias", (VH,))
        self.bf(V + "pos_embed.weight", (NPOS, VH))
        for k, v in (extra or {}).items():
            self.tens[k] = v
        write_safetensors(d / "model-00001-of-00001.safetensors", self.tens)
        cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"], "image_token_id": 11, "video_token_id": 10,
               "vision_start_token_id": 15, "text_config": dict(TEXT_CONFIG, head_dim=HD), "vision_config": VISION_CONFIG}
        (d / "config.json").write_text(json.dumps(cfg))
        (d / "generation_config.json").write_text(json.dumps({"top_k": 20, "top_p": 0.95, "temperature": 0.6}))
        (d / "README.md").write_text("---\nlicense: apache-2.0\nbase_model:\n- Qwen/Qwen3.8-27B\n---\n# card\n")
        (d / "preprocessor_config.json").write_text(json.dumps(
            {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.25, 0.25, 0.25]}))
        vocab = {t: i for i, t in enumerate(TOKENS[:12])}
        (d / "tokenizer.json").write_text(json.dumps({
            "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"], ["c", "d"]]},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": C.QWEN35_HF_SPLIT}}, {"type": "ByteLevel"}]},
            "added_tokens": [{"id": 12 + i, "content": t, "special": True} for i, t in enumerate(TOKENS[12:])]}))
        (d / "tokenizer_config.json").write_text(json.dumps(
            {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "add_bos_token": False,
             "chat_template": "{{ messages }}"}))

    def bf(self, name, shape):
        x = (self.rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
        self.v[name] = x
        u = x.view(np.uint32)
        self.tens[name] = ("BF16", shape, (u >> 16).astype("<u2").tobytes())

    def proj(self, name, shape):
        if self.ct:
            self.fp4w(name, *shape)
        else:
            self.f8(name, shape)

    def head(self, rows, cols):
        # BF16 values with a spread of group magnitudes and an outlier per row, so the scale search has work to do
        x = self.rng.standard_normal((rows, cols)) * np.exp(self.rng.uniform(-3, 0, (rows, cols // 16))).repeat(16, 1)
        x[:, 5] *= 8
        u = (x.astype(np.float32).view(np.uint32) + 0x8000) & 0xFFFF0000
        self.v["lm_head.weight"] = u.view(np.float32)
        self.tens["lm_head.weight"] = ("BF16", (rows, cols), (u >> 16).astype("<u2").tobytes())

    def f8(self, name, shape):
        codes = self.rng.integers(0, 127, size=shape, dtype=np.uint8) | (self.rng.integers(0, 2, size=shape, dtype=np.uint8) << 7)
        scale = np.float32(0.0123 + 0.001 * len(self.fp8))
        self.fp8[name] = (codes, scale)
        base = name[:-len(".weight")]
        self.tens[name] = ("F8_E4M3", shape, codes.tobytes())
        self.tens[base + ".weight_scale"] = ("F32", (), scale.tobytes())
        self.tens[base + ".input_scale"] = ("F32", (), np.float32(1).tobytes())

    def fp4w(self, name, rows, cols):
        codes = self.rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
        sc = self.rng.integers(1, 0x7F, size=(rows, cols // 16), dtype=np.uint8)
        g = np.float32(0.25 + 0.125 * len(self.fp4))
        if self.ct:
            g = np.float32(3000 + 7 * len(self.fp4))      # weight_global_scale: the divisor
        self.fp4[name] = (codes, sc, g)
        base = name[:-len(".weight")]
        if self.ct:
            self.tens[base + ".weight_packed"] = ("U8", codes.shape, codes.tobytes())
            self.tens[base + ".weight_scale"] = ("F8_E4M3", sc.shape, sc.tobytes())
            self.tens[base + ".weight_global_scale"] = ("F32", (1,), g.tobytes())
            self.tens[base + ".input_global_scale"] = ("F32", (1,), np.float32(100).tobytes())
            return
        self.tens[name] = ("U8", codes.shape, codes.tobytes())
        self.tens[base + ".weight_scale"] = ("F8_E4M3", sc.shape, sc.tobytes())
        self.tens[base + ".weight_scale_2"] = ("F32", (), g.tobytes())
        self.tens[base + ".input_scale"] = ("F32", (), np.float32(1).tobytes())


class Pack:
    """A converted pack: the `gguf` section's tensors by name, meta, the mmproj and text_vocab GGUFs."""

    def __init__(self, path: Path, tmp: Path):
        self.mf = ModelFile(str(path))
        self.meta = json.loads(self.mf.read("meta"))
        self.gguf = self.mf.read("gguf")
        self.mm = GGUFFile(self._dump("vision/mmproj", tmp / "mmproj.gguf"))
        self.mmraw = (tmp / "mmproj.gguf").read_bytes()
        self.tv = GGUFFile(self._dump("vision/text_vocab", tmp / "text_vocab.gguf"))

    def _dump(self, section, to: Path) -> Path:
        to.write_bytes(self.mf.read(section))
        return to

    def raw(self, name: str) -> bytes:
        t = self.meta["tensors"][name]
        return self.gguf[t["offset"]:t["offset"] + t["bytes"]]

    def f32(self, name: str) -> np.ndarray:
        return np.frombuffer(self.raw(name), "<f4").reshape(list(reversed(self.meta["tensors"][name]["shape"])))

    def bf16(self, name: str) -> np.ndarray:
        u = np.frombuffer(self.raw(name), "<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(list(reversed(self.meta["tensors"][name]["shape"])))

    def mm_raw(self, name: str) -> bytes:
        t = next(t for t in self.mm.tensors if t.name == name)
        n = int(np.prod(t.shape)) * {"F32": 4, "BF16": 2}[t.type_name]
        return self.mmraw[self.mm.data_start + t.offset:self.mm.data_start + t.offset + n]


def planes(codes: np.ndarray, sc: np.ndarray) -> bytes:
    """NVFP4_PLANES bytes of codes [rows, K / 2] and UE4M3 scales [rows, K / 16] (nvfp4_planes.hpp's formula)."""
    rows, cols = codes.shape[0], codes.shape[1] * 2
    tiles = np.zeros(rows * cols // 16, np.uint8)
    r, q = np.meshgrid(np.arange(rows), np.arange(cols // 16), indexing="ij")
    tiles[((r // 128) * (cols // 64) + q // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + q % 4] = sc
    return codes.tobytes() + tiles.tobytes()


def nvfp4_dequant(codes: np.ndarray, sc: np.ndarray) -> np.ndarray:
    v = np.empty((codes.shape[0], codes.shape[1] * 2), np.float64)
    v[:, 0::2], v[:, 1::2] = Q.E2M1[codes & 15], Q.E2M1[codes >> 4]
    return v * np.repeat(E4M3[sc], 16, axis=1)


def write_drafter(d: Path, targets=(0, 1)) -> dict:
    """A one-layer DFlash 2 drafter (z-lab's DFlash2DraftModel layout) at the fixture's width; returns its BF16 values."""
    rng = np.random.default_rng(11)
    vals, tens = {}, {}
    DH, DFF, RANK = 32, 128, 32

    def bf(name, shape):
        x = (rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
        vals[name] = x
        tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    bf("fc.weight", (H, H * len(targets)))
    for n in ("hidden_norm.weight", "norm.weight"):
        bf(n, (H,))
    bf("candidate_selector.hidden_projection.weight", (RANK, H))
    bf("candidate_selector.predecessor_codebook", (VOCAB, RANK))
    bf("candidate_selector.successor_codebook", (VOCAB, RANK))
    L = "layers.0."
    for n in ("input_layernorm", "post_attention_layernorm"):
        bf(L + n + ".weight", (H,))
    bf(L + "self_attn.q_proj.weight", (2 * DH, H))
    bf(L + "self_attn.k_proj.weight", (DH, H))
    bf(L + "self_attn.v_proj.weight", (DH, H))
    bf(L + "self_attn.o_proj.weight", (H, 2 * DH))
    bf(L + "self_attn.q_norm.weight", (DH,))
    bf(L + "self_attn.k_norm.weight", (DH,))
    bf(L + "mlp.gate_proj.weight", (DFF, H))
    bf(L + "mlp.up_proj.weight", (DFF, H))
    bf(L + "mlp.down_proj.weight", (H, DFF))
    for n in ("attention_conv", "mlp_conv"):
        bf(L + n + ".base_kernel", (2, 2, H))
        bf(L + n + ".kernel_projection.weight", (H // 16 * 4, H))
    write_safetensors(d / "model.safetensors", tens)
    (d / "config.json").write_text(json.dumps({
        "architectures": ["DFlash2DraftModel"], "is_causal": False, "layer_types": ["sliding_attention"],
        "hidden_size": H, "vocab_size": VOCAB, "num_hidden_layers": 1, "intermediate_size": DFF,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": DH, "sliding_window": 2048,
        "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 12,
                          "selector_rank": RANK, "selector_top_k": 4, "target_layer_ids": list(targets)}}))
    return vals


class UBTreeDrafterTest(unittest.TestCase):
    def test_factor_tables_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, draft = root / "target", root / "draft"
            target.mkdir()
            draft.mkdir()
            Fixture(target)
            ck = C.Checkpoint(target)
            rank, width = 32, 16
            cfg = {"architectures": ["Qwen3UBTreeModel"], "hidden_size": H, "vocab_size": VOCAB,
                   "num_hidden_layers": 1, "layer_types": ["full_attention"], "max_position_embeddings": 4096,
                   "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
                   "intermediate_size": FF, "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10000000},
                   "dflash_config": {"target_layer_ids": [0], "block_size": 16, "mask_token_id": 127},
                   "ubtree_config": {"token_factorizer": "target_embedding_mlp", "hidden_projection_type": "shared",
                                     "rank": rank, "candidate_k": 64}}
            (draft / "config.json").write_text(json.dumps(cfg))
            tensors = {}
            def put(name, x):
                raw = Q.bf16_round(np.asarray(x, dtype=np.float32))
                tensors[name] = ("BF16", raw.shape, raw.tobytes())
            put("fc.weight", np.eye(H))
            put("hidden_norm.weight", np.ones(H))
            put("norm.weight", np.ones(H))
            put("ubtree_selector.hidden_projection.weight", np.zeros((rank, H)))
            for offset, role in ((0, "predecessor"), (width, "successor")):
                wi, wo = np.zeros((width, H)), np.zeros((rank, width))
                wi[np.arange(width), offset + np.arange(width)] = 1
                wo[:width] = np.eye(width)
                put(f"ubtree_selector.tied_token_factorizer.{role}_mlp.input_projection.weight", wi)
                put(f"ubtree_selector.tied_token_factorizer.{role}_mlp.output_projection.weight", wo)
            for name in ("unary", "correction"):
                put(f"ubtree_selector.depth_conditioner.{name}_log_scale", np.full(15, 0.5 if name == "unary" else -0.5))
            write_safetensors(draft / "model.safetensors", tensors)
            d = Q.Drafter(draft, ck)
            self.assertEqual(d.kv()["qwen35.dflash.selector_top_k"], 64)
            self.assertEqual(d.kv()["qwen35.dflash.conv_kernel"], 0)
            self.assertEqual(d.kv()["qwen35.dflash.sliding_window"], 4096)
            embedding = ck.values("model.language_model.embed_tokens.weight")
            for offset, short in ((0, "pred"), (width, "succ")):
                x = embedding[:, offset:offset + width]
                expected = np.zeros((VOCAB, rank), dtype="<u2")
                expected[:, :width] = Q.bf16_round(x / (1 + np.exp(-x)))
                self.assertEqual(d.float_bytes(f"dflash.selector.{short}"), expected.tobytes())
            np.testing.assert_array_equal(np.frombuffer(d.float_bytes("dflash.selector.unary_scale"), "<f4"),
                                          np.exp(np.full(15, 0.5, dtype=np.float32)))
            put("ubtree_selector.unrecognized.weight", np.zeros((rank, H)))
            write_safetensors(draft / "model.safetensors", tensors)
            with self.assertRaisesRegex(S.ConvertError, "has no counterpart"):
                Q.Drafter(draft, ck)
            tensors.pop("ubtree_selector.unrecognized.weight")
            tensors.pop("ubtree_selector.depth_conditioner.correction_log_scale")
            write_safetensors(draft / "model.safetensors", tensors)
            with self.assertRaisesRegex(S.ConvertError, "missing UBTree tensor"):
                Q.Drafter(draft, ck)


if __name__ == "__main__":
    unittest.main()
