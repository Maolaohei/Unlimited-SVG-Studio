r"""Symlink-safe, idempotent, cross-backend patcher for baidu/Unlimited-SVG remote code.

Safety contract (unit-tested in scripts/verify.py):
  * NEVER writes through a symlink: if the snapshot file is a symlink into
    cache blobs, we backup, unlink(), and write a standalone file at the
    snapshot path. The blob bytes stay byte-identical.
  * Writes land via tempfile + os.replace, so hard links are broken too.
  * A '<name>.py.orig' backup of the ORIGINAL text is kept next to the file.
  * Idempotent: re-running produces no further changes.

Patches applied:
  1. CUDA-only device calls -> selected backend (xpu/cuda/cpu).
  2. SDPA enablement (mha_* branch) for the decoder.
  3. Vision device/dtype handoff hooks (2048px CPU offload capable).
  4. SAM rel-pos row-chunked SDPA (fixes the 16384x16384 attn_bias OOM at 2048px,
     with CORRECT global rel-pos indices - the "blinds" bug fix).
  5. MoE single-token decode fast path (USVG_MOE_DISABLE_FAST=1 to disable).
"""
from __future__ import annotations

import os
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__"}


def _device_replacements(device: str):
    if device == "xpu":
        return [
            ('.cuda()', '.to("xpu")'),
            ('torch.autocast("cuda"', 'torch.autocast("xpu"'),
            ("torch.autocast('cuda'", "torch.autocast('xpu'"),
            ('torch.cuda', 'torch.xpu'),
            ('device="cuda"', 'device="xpu"'),
            ("device='cuda'", "device='xpu'"),
        ]
    if device == "cpu":
        return [
            ('.cuda()', '.to("cpu")'),
            ('torch.autocast("cuda"', 'torch.autocast("cpu"'),
            ("torch.autocast('cuda'", "torch.autocast('cpu'"),
            ('device="cuda"', 'device="cpu"'),
            ("device='cuda'", "device='cpu'"),
            ("torch.cuda.empty_cache()", "pass  # patch_remote(cpu): no-op cache clear"),
            ("torch.cuda", "torch.cpu"),
        ]
    return []  # cuda: original code already targets cuda


def _safe_write(path: Path, new_text: str, original_text: str) -> None:
    """Backup, break symlink/hardlink, write standalone file."""
    backup = path.with_name(path.name + ".orig")
    if not backup.exists():
        backup.write_text(original_text, encoding="utf-8", newline="")
    if path.is_symlink():
        path.unlink()
    tmp = path.with_name(path.name + ".patchtmp")
    tmp.write_text(new_text, encoding="utf-8", newline="")
    os.replace(tmp, path)


SDPA_EDITS = (
    # _supports_sdpa marker
    (
        "class UnlimitedSVGForCausalLM(DeepseekV2ForCausalLM):\n\n    config_class = UnlimitedSVGConfig",
        "class UnlimitedSVGForCausalLM(DeepseekV2ForCausalLM):\n\n    _supports_sdpa = True\n    config_class = UnlimitedSVGConfig",
    ),
    (
        "from transformers.models.llama.modeling_llama import (\n    LlamaAttention,\n    # LlamaFlashAttention2\n)",
        "from transformers.models.llama.modeling_llama import (\n    LlamaAttention,\n    LlamaSdpaAttention,\n    # LlamaFlashAttention2\n)",
    ),
    (
        '"mha_eager": LlamaAttention,',
        '"mha_eager": LlamaAttention,\n    "mha_sdpa": LlamaSdpaAttention,',
    ),
)

VISION_EDITS = (
    (
        "patches = image[0]\n                image_ori = image[1]",
        'patches = image[0].to(getattr(self, "_vision_device", "{dev}"), dtype=getattr(self, "_vision_dtype", None))\n'
        '                image_ori = image[1].to(getattr(self, "_vision_device", "{dev}"), dtype=getattr(self, "_vision_dtype", None))',
    ),
    (
        'images_crop.to("{dev}")',
        'images_crop.to(getattr(self, "_vision_device", "{dev}"))',
    ),
    (
        'images_ori.to("{dev}")',
        'images_ori.to(getattr(self, "_vision_device", "{dev}"))',
    ),
    (
        "global_features = self.projector(global_features)",
        'global_features = self.projector(global_features).to(getattr(self, "_vision_device", "{dev}"), dtype=getattr(self, "_vision_dtype", None))',
    ),
    (
        "local_features = self.projector(local_features)",
        'local_features = self.projector(local_features).to(getattr(self, "_vision_device", "{dev}"), dtype=getattr(self, "_vision_dtype", None))',
    ),
)

SAM_CHUNKED_FORWARD = (
    "        if self.use_rel_pos:\n"
    "            import os as _os\n"
    "            _cr = max(1, int(_os.environ.get('USVG_SAM_CHUNK_ROWS', '4')))\n"
    "            if H * W > 4096:\n"
    "                x = _sam_relpos_rowchunk_attention(q, k, v, self.rel_pos_h, self.rel_pos_w, B, self.num_heads, H, W, _cr)\n"
    "            else:\n"
    "                rel_h, rel_w = add_decomposed_rel_pos(q.reshape(B * self.num_heads, H * W, -1), self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))\n"
    "                rel_h = rel_h.view(B, self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))\n"
    "                rel_w = rel_w.view(B, self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))\n"
    "                attn_bias = (rel_h + rel_w).view(B, self.num_heads, rel_h.size(2), rel_h.size(3) * rel_w.size(4))\n"
    "                x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)\n"
)

SAM_OLD_BLOCK = (
    "        if self.use_rel_pos:\n"
    "            rel_h = rel_h.view(B, self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))\n"
    "            rel_w = rel_w.view(B, self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))\n"
    "            attn_bias = (rel_h + rel_w).view(B, self.num_heads, rel_h.size(2), rel_h.size(3) * rel_w.size(4))\n"
    "            x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)\n"
    "            # x = _attention_rel_h_rel_w(q, k, v, rel_h, rel_w)\n"
)

SAM_CHUNK_HELPER = '''

def _sam_relpos_rowchunk_attention(q, k, v, rel_pos_h, rel_pos_w, B, num_heads, H, W, chunk_rows):
    """Memory-bounded SAM attention with CORRECT global rel-pos indices.

    Chunked query rows are a contiguous SLICE of the sequence, not a
    downsample: rel_h/rel_w are computed ONCE from the FULL q with global
    indices (identical to the full attn_bias path) then sliced per chunk.
    """
    import os as _os
    BN = B * num_heads
    C = q.size(-1)
    q_flat = q.reshape(BN, H * W, C)
    k_flat = k.reshape(BN, H * W, C)
    v_flat = v.reshape(BN, H * W, C)
    rel_h, rel_w = add_decomposed_rel_pos(q_flat, rel_pos_h, rel_pos_w, (H, W), (H, W))
    use_mm = _os.environ.get('USVG_SAM_MATMUL', '0') == '1'
    k_t = k_flat.transpose(-2, -1).contiguous() if use_mm else None
    scale = float(C) ** -0.5
    out = torch.empty_like(q_flat)
    cr = chunk_rows
    attempts = 0
    while True:
        try:
            for r0 in range(0, H, cr):
                r1 = min(r0 + cr, H)
                q_chunk = q_flat[:, r0 * W: r1 * W].contiguous()
                bias_c = (rel_h[:, r0 * W: r1 * W] + rel_w[:, r0 * W: r1 * W]).reshape(
                    BN, (r1 - r0) * W, H * W).contiguous()
                if use_mm:
                    scores = torch.matmul(q_chunk * scale, k_t)
                    scores.add_(bias_c)
                    attn = torch.softmax(scores.float(), dim=-1).to(q_chunk.dtype)
                    out[:, r0 * W: r1 * W] = torch.matmul(attn, v_flat)
                    del scores, attn
                else:
                    out[:, r0 * W: r1 * W] = torch.nn.functional.scaled_dot_product_attention(
                        q_chunk, k_flat, v_flat, attn_mask=bias_c)
                del q_chunk, bias_c
            return out.view(B, num_heads, H * W, C)
        except RuntimeError as _e:
            attempts += 1
            if attempts >= 3 or cr <= 1:
                raise
            if "OUT_OF_RESOURCES" in str(_e) or "out of memory" in str(_e).lower():
                try:
                    getattr(torch, __USVG_DEV__).empty_cache()
                except Exception:
                    pass
                cr = max(1, cr // 2)
            else:
                raise

'''

MOE_OLD = (
    "    @torch.no_grad()\n"
    "    def moe_infer(self, x, topk_ids, topk_weight):\n"
    "        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))\n"
)
MOE_NEW = (
    "    @torch.no_grad()\n"
    "    def moe_infer(self, x, topk_ids, topk_weight):\n"
    "        # decode fast path: single token - run selected experts directly\n"
    "        import os as _os\n"
    "        if x.shape[0] == 1 and self.ep_size == 1 and _os.environ.get('USVG_MOE_DISABLE_FAST', '0') != '1':\n"
    "            ids = topk_ids.reshape(-1).tolist()\n"
    "            ws = topk_weight.reshape(-1).tolist()\n"
    "            y = None\n"
    "            for e_i, w_j in zip(ids, ws):\n"
    "                o = self.experts[e_i](x)\n"
    "                y = o * w_j if y is None else y + o * w_j\n"
    "            return y\n"
    "        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))\n"
)


def _text_patch_file(path: Path, device: str) -> bool:
    """Device/SDPA/vision edits for one file."""
    try:
        original = path.read_text(encoding="utf-8")
    except Exception:
        return False
    text = original
    for old, new in _device_replacements(device):
        text = text.replace(old, new)
    for old, new in SDPA_EDITS:
        if old not in text:
            continue
        if "mha_sdpa" in new or "_supports_sdpa" in new:
            if new in text:
                continue
        text = text.replace(old, new, 1)
    for old, new in VISION_EDITS:
        new_dev = new.replace("{dev}", device)
        old_dev = old.replace("{dev}", device)
        if old_dev in text and new_dev not in text:
            text = text.replace(old_dev, new_dev)
    if text != original:
        _safe_write(path, text, original)
        return True
    return False


def patch_moe_fast(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return False
    if "decode fast path" in text:
        return False
    if MOE_OLD not in text:
        return False
    _safe_write(path, text.replace(MOE_OLD, MOE_NEW), text)
    return True


def patch_deepencoder(path: Path, device: str = "xpu") -> bool:
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return False
    if "_sam_relpos_rowchunk_attention" in text:
        return False
    if SAM_OLD_BLOCK not in text:
        return False
    helper = SAM_CHUNK_HELPER.replace("__USVG_DEV__", repr(device))
    new_text = text.replace(SAM_OLD_BLOCK, SAM_CHUNKED_FORWARD)
    anchor = "def add_decomposed_rel_pos("
    new_text = new_text.replace(anchor, helper + "\n\n" + anchor, 1)
    _safe_write(path, new_text, text)
    return True


def patch_tree(root: str | Path, device: str = "xpu") -> dict:
    """Patch every .py under a HF snapshot root (and the dynamic modules cache).
    Returns counters dict. Idempotent."""
    root = Path(root)
    stats = {"files": 0, "moe": 0, "sam": 0}
    for path in root.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        if "_sam_relpos_rowchunk_attention" in text and "decode fast path" in text:
            continue  # fully patched already
        changed = _text_patch_file(path, device)
        if "class DeepseekV2MoE" in text or "def moe_infer" in text:
            if patch_moe_fast(path):
                stats["moe"] += 1
                changed = True
        if "def add_decomposed_rel_pos(" in text and SAM_OLD_BLOCK in text:
            if patch_deepencoder(path, device):
                stats["sam"] += 1
                changed = True
        if changed:
            stats["files"] += 1
    return stats


def audit_visual_sdpa(root: str | Path) -> int:
    root = Path(root)
    occurrences = 0
    if not root.exists():
        return 0
    for path in root.rglob("*.py"):
        try:
            occurrences += path.read_text(encoding="utf-8").count("scaled_dot_product_attention")
        except Exception:
            continue
    return occurrences
