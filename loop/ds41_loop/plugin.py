"""Recurrent-depth loop for DeepSeek-V4.1-Flash on spark-ds41f's TileLang engine.

Runs R5-A style loop adapters (``sushi-dsv41-loop-v1``) in the vLLM that
``christopherowen/spark-ds41f`` builds (``vllm.models.deepseek_v4_1``, release 1126),
which the author's own ``dsv41_loop`` plugin cannot patch. The adapter maths and the
loader come from that release bundle's ``dsv41_loop.math_ops``, mounted beside this
package: nothing of it is copied here.

Layers ``[core_start, core_end)`` run ``DEPTH`` times. Pass 0 is the stock path, bit for
bit. Pass p >= 1 enters with ``entry(anchor, previous state)`` in the mHC streams, runs
the core with the stem LoRA and its own sliding-window KV, and the coda runs with its
LoRA. The compressed global KV (layers 0-20) is read, never written, by the loop.

Environment
    DS41_LOOP_DIR    adapter export directory (``loop.json``); empty = off
    DS41_LOOP_DEPTH  total passes T (2 = one extra pass); 1 = off
    DS41_LOOP_ZERO   1 = zero gates and LoRA-B (identity check: T=2 must equal T=1)
    DS41_LOOP_OMEGA  LoopCD-Hidden strength (0 = off)
"""

from __future__ import annotations

import logging
import os
import types

import torch

logger = logging.getLogger("vllm.ds41_loop")
_REGISTERED = False


def _dequant_mxfp8(values: torch.Tensor, scales: torch.Tensor, rows: int) -> torch.Tensor:
    """FP32 rows of an MXFP8 cast: E4M3 values times one UE8M0 exponent per 32."""
    v = values[:rows].to(torch.float32)
    k = v.shape[1]
    exp = scales[:rows, : k // 32].to(torch.int32) - 127
    return torch.ldexp(v.view(rows, k // 32, 32), exp.unsqueeze(-1)).view(rows, k)


def _delta(x: torch.Tensor, ab, dtype) -> torch.Tensor:
    """``x @ A @ B`` in FP32 with the scale already in B (the trainer's LoRA), rounded once."""
    a, b = ab
    return torch.mm(torch.mm(x.reshape(-1, x.shape[-1]).to(torch.float32), a), b).to(dtype)


class _LayerLoRA:
    """One layer's LoRA, TP-sharded and zero-padded like the base weights."""

    def __init__(self, raw, scale, attn, ffn, device, mo, tp_rank, tp_size):
        hf = attn.config.model_config.hf_config

        def mv(t):
            return t.to(device=device, dtype=torch.float32).contiguous()

        def pair(p):
            return None if p is None else (mv(p[0]), mv(p[1]))

        self.scale = float(scale)

        def fused(p, q, cols_p, cols_q):
            """One (A, B) for two sites with the same input: block-diagonal B, scale folded in."""
            a = torch.cat((p[0], q[0]), dim=1)
            rp, rq = p[0].shape[1], q[0].shape[1]
            b = p[0].new_zeros((rp + rq, cols_p + cols_q))
            b[:rp, :cols_p] = p[1]
            b[rp:, cols_p:] = q[1]
            return mv(a), mv(b * self.scale)

        self.front = fused(raw.wq_a, raw.wkv, raw.wq_a[1].shape[1], raw.wkv[1].shape[1])
        heads = hf.num_attention_heads // tp_size  # padded, before _trim_padded_groups
        groups = hf.o_groups // tp_size
        real_heads, real_groups = attn.n_local_heads, attn.n_local_groups
        self.wq_b = None
        if raw.wq_b is not None:
            b = mo.pad_and_slice_column(raw.wq_b[1], tp_rank, tp_size, heads * 512)
            self.wq_b = (mv(raw.wq_b[0]), mv(b[:, : real_heads * 512] * self.scale))
        g0 = tp_rank * groups
        self.wo_a = None
        if raw.wo_a is not None and real_groups:
            self.wo_a = (
                mv(raw.wo_a[0][g0 : g0 + real_groups]),
                mv(raw.wo_a[1][g0 : g0 + real_groups] * self.scale),
            )
        self.wo_b = None
        if raw.wo_b is not None and real_groups:
            a = mo.pad_and_slice_row(raw.wo_b[0], tp_rank, tp_size, groups * attn.o_lora_rank)
            self.wo_b = (mv(a[: real_groups * attn.o_lora_rank]), mv(raw.wo_b[1] * self.scale))
        self.w13 = self.w2 = None
        if raw.w1 is not None:
            inter = ffn.shared_experts.gate_up_proj.output_size_per_partition // 2
            cols = [mo.pad_and_slice_column(p[1], tp_rank, tp_size, inter) for p in (raw.w1, raw.w3)]
            self.w13 = fused((raw.w1[0], cols[0]), (raw.w3[0], cols[1]), inter, inter)
            self.w2 = (
                mv(mo.pad_and_slice_row(raw.w2[0], tp_rank, tp_size, inter)),
                mv(raw.w2[1] * self.scale),
            )


def _hook_attention(attn, mo) -> None:
    attn.__dict__["_loop_active"] = False
    attn.__dict__["_loop_lora"] = None

    orig_front = attn.fused_wqa_wkv.forward
    orig_wq_b = attn.wq_b.forward
    orig_o_proj = attn._o_proj

    def fused_wqa_wkv(x, *a, **k):
        out = orig_front(x, *a, **k)
        lora = attn._loop_lora
        if not attn._loop_active:
            return out
        qr_kv = out[0] if isinstance(out, tuple) else out
        new = qr_kv + _delta(x, lora.front, qr_kv.dtype).view_as(qr_kv)
        return (new, *out[1:]) if isinstance(out, tuple) else new

    def wq_b(qr, *a, **k):
        q = orig_wq_b(qr, *a, **k)
        if not attn._loop_active:
            return q
        lora = attn._loop_lora
        return q + _delta(qr, lora.wq_b, q.dtype).view_as(q)

    def o_proj(o, sp_rows=None):
        if not attn._loop_active:
            return orig_o_proj(o, sp_rows=sp_rows)
        if sp_rows is not None:
            raise RuntimeError("ds41_loop: a looped layer reached sequence-parallel prefill")
        from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
        from vllm.models.deepseek_v4_1 import l2_prefetch
        from vllm.models.deepseek_v4_1.tilelang.linear import (
            _activation_specs,
            _block32_gemm,
            _scratch,
            cast_mxfp8,
        )
        from vllm.v1.worker.workspace import current_preallocated_workspace

        lora, proj = attn._loop_lora, attn._wo_projection_weights
        rows = o.shape[0]
        local = torch.empty((rows, attn.hidden_size), dtype=torch.bfloat16, device=o.device)
        if proj.a.columns == 0:
            local.zero_()
        elif rows:
            partials_spec = proj.a.partial_specs(rows)
            views = _scratch(
                (
                    *partials_spec,
                    *_activation_specs(rows, proj.a.columns, proj.b.tilelang_decode_rows),
                ),
                current_preallocated_workspace(),
            )
            xq, sf = views[-2], views[-1]
            proj.a(
                o.view(rows, -1), xq[:rows], sf[:rows], views[0] if partials_spec else None
            )
            # WO-A's output, as WO-B reads it, plus its LoRA; cast once more for WO-B.
            z = _dequant_mxfp8(xq, sf, rows)
            groups = attn.n_local_groups
            a_g, b_g = lora.wo_a
            xg = o.reshape(rows, groups, -1).transpose(0, 1).to(torch.float32)
            d = torch.bmm(torch.bmm(xg, a_g), b_g).transpose(0, 1)
            z = (z + d.reshape(rows, -1)).to(torch.bfloat16)
            q = cast_mxfp8(z)
            _block32_gemm(proj.b, q.values, q.scales, local, rows)
            local += _delta(z, lora.wo_b, local.dtype)
        l2_prefetch.issue(attn._l2pf_ffn, rows)
        if get_tensor_model_parallel_world_size() > 1:
            local = get_tp_group().all_reduce(local)
        return local

    attn.fused_wqa_wkv.forward = fused_wqa_wkv
    attn.wq_b.forward = wq_b
    attn.__dict__["_o_proj"] = o_proj


def _hook_shared_experts(ffn, attn, mo) -> None:
    """The shared expert's LoRA follows the attention's active flag (same layer)."""
    shexp = ffn.shared_experts
    orig = shexp.forward

    def forward(x):
        if not attn._loop_active:
            return orig(x)
        from vllm.models.deepseek_v4_1.tilelang.linear import provide_mxfp8

        lora = attn._loop_lora
        gate_up, _ = shexp.gate_up_proj(x)
        gate_up = gate_up + _delta(x, lora.w13, gate_up.dtype).view_as(gate_up)
        cast_fwd = getattr(shexp.act_fn, "forward_mxfp8", None)
        if cast_fwd is not None and getattr(shexp.down_proj, "tilelang_mxfp8_input", False):
            act_q = cast_fwd(gate_up)
            with provide_mxfp8(act_q):
                out, _ = shexp.down_proj(act_q.rows)  # rows is the cast's handle, unwritten
            act = _dequant_mxfp8(act_q.values, act_q.scales, act_q.rows.shape[0])
        else:
            act = shexp.act_fn(gate_up)
            out, _ = shexp.down_proj(act)
        out = out.view(*gate_up.shape[:-1], out.shape[-1])
        # A partial sum, like down_proj's own: the MoE reduces it.
        return out + _delta(act, lora.w2, out.dtype).view_as(out)

    shexp.forward = forward


class _Loop:
    """Everything the two wrapped layer forwards share; owned by the model."""

    def __init__(self, model, bundle, depth, omega, mo):
        self.model, self.bundle, self.depth, self.omega, self.mo = (
            model, bundle, depth, omega, mo,
        )
        self.core = range(bundle.core_start, bundle.core_end)
        self.entries = {}
        self.anchor = self.anchor_pre = self.call = None
        self.base_forward = {i: model.layers[i].forward for i in self.core}
        model.layers[bundle.core_start].forward = self._first
        model.layers[bundle.core_end - 1].forward = self._last

    def _first(self, carry, positions, input_ids, *args, **kw):
        if kw.get("sp_rows") is not None:
            raise RuntimeError("ds41_loop: the loop core ran under sequence-parallel prefill")
        if kw.get("glp") is not None or kw.get("aux_out") is not None:
            raise RuntimeError("ds41_loop: GLP steering and aux capture do not cross the core")
        residual, res_mix, post_mix, pre_mix, hidden = carry
        mhc = self.model.layers[self.bundle.core_start - 1].mhc
        self.anchor = mhc.post(hidden, residual, post_mix, res_mix)
        self.anchor_pre = pre_mix
        del residual, res_mix, post_mix, pre_mix, hidden
        self.call = (positions, input_ids, args, kw)
        return self.base_forward[self.bundle.core_start](carry, positions, input_ids, *args, **kw)

    def _experts(self, layer_id):
        runner = self.model.layers[layer_id].ffn.experts
        kernel = getattr(runner._quant_method, "moe_kernel", None)
        return getattr(kernel, "fused_experts", None)

    def _last(self, carry, positions, input_ids, *args, **kw):
        layers, last = self.model.layers, self.bundle.core_end - 1
        experts, before = self._experts(last), self._experts(self.bundle.core_start - 1)
        final_lookahead = getattr(experts, "_next_lookahead", None)
        if final_lookahead is not None:
            # Until the last pass the layer after the core is its first one again.
            experts._next_lookahead = getattr(before, "_next_lookahead", None)
        try:
            out = self.base_forward[last](carry, positions, input_ids, *args, **kw)
            c_pos, c_ids, c_args, c_kw = self.call
            prev = None
            for p in range(1, self.depth):
                x, residual, post, res, _ = out
                state = layers[last].mhc.post(x, residual, post, res)
                del x, residual, post, res, out
                e = self.entries[min(p, self.bundle.passes - 1)]
                entry = (
                    self.anchor
                    if e.is_zero
                    else self.mo.entry_apply(self.anchor, state, e.gs, e.gm, e.a, e.b)
                )
                prev = state
                if final_lookahead is not None and p == self.depth - 1:
                    experts._next_lookahead = final_lookahead
                out = self._run_pass(p, entry, c_pos, c_ids, c_args, c_kw)
            if self.omega:
                x, residual, post, res, pre = out
                final = layers[last].mhc.post(x, residual, post, res)
                return self.mo.loop_cd(final, prev, self.omega), None, None, None, pre
            return out
        finally:
            if final_lookahead is not None:
                experts._next_lookahead = final_lookahead
            self.anchor = self.anchor_pre = self.call = None

    def _run_pass(self, p, entry, positions, input_ids, args, kw):
        layers = self.model.layers
        for i in self.core:
            attn = layers[i].attn
            attn.swa_cache_layer = attn._loop_caches[p - 1]
            attn.__dict__["_loop_active"] = True
        try:
            carry = [None, None, None, self.anchor_pre, entry]
            for i in self.core:
                x, residual, post, res, pre = self.base_forward[i](
                    carry, positions, input_ids, *args, **{**kw, "layer_idx": i}
                )
                carry = [residual, res, post, pre, x]
            return x, residual, post, res, pre
        finally:
            for i in self.core:
                attn = layers[i].attn
                attn.swa_cache_layer = attn._loop_base_cache
                attn.__dict__["_loop_active"] = False


def register() -> None:
    global _REGISTERED
    loop_dir = os.environ.get("DS41_LOOP_DIR", "").strip()
    depth = int(os.environ.get("DS41_LOOP_DEPTH", "2"))
    if _REGISTERED or not loop_dir or depth < 2:
        return
    _REGISTERED = True
    zero = os.environ.get("DS41_LOOP_ZERO", "0") == "1"
    omega = float(os.environ.get("DS41_LOOP_OMEGA", "0"))

    from dsv41_loop import math_ops as mo
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.models.deepseek_v4_1.attention import _Cache
    from vllm.models.deepseek_v4_1.nvidia import model as m

    bundle = mo.load_loop_bundle(loop_dir, zero=zero)
    logger.info(
        "ds41_loop: dir=%s depth=%d zero=%s omega=%.2f core=[%d,%d) trained_passes=%d",
        loop_dir, depth, zero, omega, bundle.core_start, bundle.core_end, bundle.passes,
    )
    base_init = m.DeepseekV4Model.__init__
    base_forward = m.DeepseekV4Model.forward
    base_declare = m.DeepseekV4Model.declare_kernels
    base_finish = m.DeepseekV41LLMForCausalLM.process_weights_after_loading

    def init(self, *, vllm_config, prefix=""):
        base_init(self, vllm_config=vllm_config, prefix=prefix)
        if self.start_layer > bundle.core_start - 1 or self.end_layer < len(self.layers):
            raise NotImplementedError("ds41_loop: pipeline parallelism cannot split the loop")
        if getattr(self, "glp", None) is not None:
            raise NotImplementedError("ds41_loop: serve without the GLP steering file")
        for i in range(bundle.core_start, bundle.core_end):
            attn = self.layers[i].attn
            # Plain attributes: the layer keeps exactly one registered SWA cache.
            attn.__dict__["_loop_base_cache"] = attn.swa_cache_layer
            attn.__dict__["_loop_caches"] = [
                _Cache(
                    vllm_config, f"{attn.prefix}.swa_cache_loop{p}",
                    kind="swa", window=attn.window_size,
                )
                for p in range(1, depth)
            ]
            owned = attn._owned_caches

            def owned_caches(self_, owned=owned):
                return [*owned(), *self_._loop_caches]

            attn.__dict__["_owned_caches"] = types.MethodType(owned_caches, attn)
            _hook_attention(attn, mo)
            _hook_shared_experts(self.layers[i].ffn, attn, mo)
        for i in bundle.coda_lora:
            _hook_attention(self.layers[i].attn, mo)
            _hook_shared_experts(self.layers[i].ffn, self.layers[i].attn, mo)
        self.__dict__["_loop"] = _Loop(self, bundle, depth, omega, mo)

    def declare_kernels(self):
        base_declare(self)
        from vllm.models.deepseek_v4_1.tilelang import linear, mhc, prepare

        hf = self.config
        rank = hf.o_lora_rank
        groups = self.layers[bundle.core_start].attn.n_local_groups

        def warm():
            if groups:
                linear._warm_casts(groups * rank)

        prepare.declare(lambda: [mhc._post_call(hf.hidden_size)], warm=warm)

    def process_weights_after_loading(self):
        base_finish(self)
        model = self.model
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        device = model.layers[bundle.core_start].attn_norm.weight.device
        for i, raw in {**bundle.core_lora, **bundle.coda_lora}.items():
            layer = model.layers[i]
            layer.attn.__dict__["_loop_lora"] = _LayerLoRA(
                raw, bundle.lora_scale, layer.attn, layer.ffn, device, mo, tp_rank, tp_size
            )
            layer.attn.__dict__["_loop_active"] = i in bundle.coda_lora
        model._loop.entries = {q: e.to(device) for q, e in bundle.entries.items()}
        logger.info(
            "ds41_loop: bound on tp_rank=%d/%d (%d core, %d coda layers, depth %d)",
            tp_rank, tp_size, len(bundle.core_lora), len(bundle.coda_lora), depth,
        )

    def forward(self, *args, **kw):
        ced = kw.get("ced_indices", args[5] if len(args) > 5 else None)
        if ced is not None or not self.prefill_sp_min_rows:
            return base_forward(self, *args, **kw)
        # Without a CED boundary, sequence-parallel rows would reach the loop core.
        saved, self.prefill_sp_min_rows = self.prefill_sp_min_rows, 0
        try:
            return base_forward(self, *args, **kw)
        finally:
            self.prefill_sp_min_rows = saved

    m.DeepseekV4Model.__init__ = init
    m.DeepseekV4Model.declare_kernels = declare_kernels
    m.DeepseekV4Model.forward = forward
    m.DeepseekV41LLMForCausalLM.process_weights_after_loading = process_weights_after_loading
