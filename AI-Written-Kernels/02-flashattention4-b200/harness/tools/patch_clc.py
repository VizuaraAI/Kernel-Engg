"""Port of upstream PR #3062 (Dao-AILab/flash-attention, merged 2 Nov 2026, after the pinned 4.0.0b37):
dense causal forward on Cluster Launch Control (CLC) by default for the measured cells (bf16 hd 64/96/128 on SM10x,
two Q stages, 1-CTA, unsplit), with (a) CLC tiles mapped through the L2-swizzled LPT order of the static grid,
(b) the next tile claimed by the load warp after it issues the current tile's loads (late claim), and
(c) one global LPT section when the launch has at most 2.25 tiles per SM (upstream #2909 'global LPT').
usage: patch_clc.py <tree> [--no-global]"""
import sys
from pathlib import Path
tree = Path(sys.argv[1]) / "cute"
use_global = "--no-global" not in sys.argv


def rep(p, old, new, count=1):
    s = p.read_text()
    assert s.count(old) == count, (p.name, s.count(old), old[:90])
    p.write_text(s.replace(old, new))


ts = tree / "tile_scheduler.py"
rep(ts, "    use_cluster_idx: cutlass.Constexpr[bool] = False\n    num_splits_dynamic_ptr: Optional[cute.Tensor] = None\n    num_m_blocks_ptr",
    "    use_cluster_idx: cutlass.Constexpr[bool] = False\n    # SingleTileLPTScheduler: one L2 section over the whole problem (upstream NOTE [global LPT]).\n"
    "    lpt_global: cutlass.Constexpr[bool] = False\n    num_splits_dynamic_ptr: Optional[cute.Tensor] = None\n    num_m_blocks_ptr")
rep(ts, """                1 if size_l2 < size_one_head else (1 << log2_floor(Int32(size_l2 // size_one_head)))
            )
            # If we're in the last section (called residual), we don't want to divide by
            # swizzle. Instead we want to divide by the remainder.
            num_hb_quotient = (args.num_head * args.num_batch) // swizzle""",
    """                1 if size_l2 < size_one_head else (1 << log2_floor(Int32(size_l2 // size_one_head)))
            )
            if const_expr(args.lpt_global):
                swizzle = Int32(args.num_head * args.num_batch)
            # If we're in the last section (called residual), we don't want to divide by
            # swizzle. Instead we want to divide by the remainder.
            num_hb_quotient = (args.num_head * args.num_batch) // swizzle""")
rep(ts, """        of a cluster decode the same logical tile; see NOTE [SM100 forward work coordinates].
        \"\"\"
        assert self.params.cluster_shape_m == 1 or self.params.use_cluster_idx, (
            "CLC with clusters requires use_cluster_idx"
        )""", """        of a cluster decode the same logical tile; see NOTE [SM100 forward work coordinates].
        Unsplit 1CTA grids reuse the static L2-swizzled LPT mapping (port of upstream #3062).
        \"\"\"
        if const_expr(self.params.cluster_shape_m == 1 and not self.params.is_split_kv):
            tile_idx = work.tile_idx[0] + self.params.num_block * (
                work.tile_idx[1] + self.params.num_head * work.tile_idx[2]
            )
            return WorkTileInfo(self._static_coords(tile_idx).tile_idx, work.is_valid_tile)
        assert self.params.cluster_shape_m == 1 or self.params.use_cluster_idx, (
            "CLC with clusters requires use_cluster_idx"
        )""")
rep(ts, """            return self.clc_work_to_coords(work)
        # Static path: L2-swizzled coordinate mapping
        params = self.params
        # Implement LPT scheduling coordinate calculation
        bidhb, l2_mod = divmod(self._tile_idx, params.l2_major_divmod)""",
    """            return self.clc_work_to_coords(work)
        return self._static_coords(self._tile_idx)

    @cute.jit
    def _static_coords(self, tile_idx: Int32) -> WorkTileInfo:
        # L2-swizzled coordinate mapping (static grid, or unsplit 1CTA CLC)
        params = self.params
        # Implement LPT scheduling coordinate calculation
        bidhb, l2_mod = divmod(tile_idx, params.l2_major_divmod)""")
s = ts.read_text()
i = s.index("    def _static_coords(self, tile_idx: Int32) -> WorkTileInfo:")
j = s.index("    @cute.jit\n    def initial_work_tile_info", i)
body = s[i:j]
assert "is_valid = self._tile_idx < params.total_blocks" in body
body2 = body.replace("is_valid = self._tile_idx < params.total_blocks", "is_valid = tile_idx < params.total_blocks")
ts.write_text(s[:i] + body2 + s[j:])

fw = tree / "flash_fwd_sm100.py"
rep(fw, "        use_clc_scheduler: bool = False,\n        has_tile_count_semaphore: bool = False,",
    "        use_clc_scheduler: bool = False,\n        lpt_global: bool = False,\n        has_tile_count_semaphore: bool = False,")
rep(fw, """        fa_log(1, f"TileScheduler={self.TileScheduler.__name__}, scheduling_mode={self.scheduling_mode.name}, USE_2CTA={self.use_2cta_instrs}")""",
    """        fa_log(1, f"TileScheduler={self.TileScheduler.__name__}, scheduling_mode={self.scheduling_mode.name}, USE_2CTA={self.use_2cta_instrs}")
        # Port of upstream #3062 / #2909: global LPT order and late CLC claim (1CTA unsplit dense CLC only).
        self.lpt_global = bool(lpt_global) and self.use_clc_scheduler and not self.use_2cta_instrs and not self.is_split_kv
        self._clc_late_claim_wanted = (
            self.use_clc_scheduler and not self.use_2cta_instrs and not self.is_split_kv
            and self.TileScheduler is SingleTileLPTScheduler
        )""")
rep(fw, "            use_cluster_idx=self.cta_group_size > 1,\n",
    "            use_cluster_idx=self.cta_group_size > 1,\n            lpt_global=self.lpt_global,\n")
rep(fw, """                # CLC: only leader CTA produces.
                if is_leader_cta:
                    self.scheduler_warp(tile_scheduler)""", """                # CLC: only the leader produces; late claims belong to the load warp (upstream #3062).
                if is_leader_cta and not self.clc_late_claim:
                    self.scheduler_warp(tile_scheduler)""")
rep(fw, """

            work_tile = tile_scheduler.advance_to_next_work()
            if const_expr(pipeline_load_epi is not None):""", """
            if const_expr(self.clc_late_claim):
                tile_scheduler.prefetch_next_work()
            work_tile = tile_scheduler.advance_to_next_work()
            if const_expr(pipeline_load_epi is not None):""")
rep(fw, """        if issue_kv_for_this_warp:
            pipeline_kv.producer_tail(kv_producer_state)
        # This is equivalent to pipeline_q.producer_tail""", """        if const_expr(self.clc_late_claim):
            tile_scheduler.producer_tail()
        if issue_kv_for_this_warp:
            pipeline_kv.producer_tail(kv_producer_state)
        # This is equivalent to pipeline_q.producer_tail""")
# clc_late_claim needs load_warp_ids, which are final only after the warp layout is set
s = fw.read_text()
anchor = "        self.tmem_s_offset = [0, self.n_block_size]"
assert s.count(anchor) == 1
s = s.replace(anchor, "        self.clc_late_claim = self._clc_late_claim_wanted and len(self.load_warp_ids) == 1\n" + anchor)
fw.write_text(s)

it = tree / "interface.py"
rep(it, """        # CLC does not map hd256 2CTA tiles correctly (wrong output, traps, hangs).
        and not (is_hdim256 and use_2cta_instrs)
    )
""", f"""        # CLC does not map hd256 2CTA tiles correctly (wrong output, traps, hangs).
        and not (is_hdim256 and use_2cta_instrs)
    )
    # Port of upstream #3062 (NOTE [causal CLC]): dense causal BF16 at padded head dim 64/96/128 on SM10x runs CLC
    # by default (1CTA, two Q stages, no varlen/local/split/paged/sparsity/mods/qv).
    _hdp = int(math.ceil(head_dim / 16) * 16)
    _causal_clc_default = (
        arch // 10 == 10 and causal and not local and not is_varlen and q.dtype == torch.bfloat16
        and _hdp in (64, 96, 128) and fwd_cfg.q_stage == 2 and fwd_cfg.num_splits <= 1 and not use_2cta_instrs
        and page_table is None and not use_block_sparsity and score_mod is None and mask_mod is None
        and qv is None and learnable_sink is None
    )
    use_clc_scheduler = bool(use_clc_scheduler or _causal_clc_default)
    # NOTE [global LPT] (upstream #2909 via #3062): one LPT section when tiles <= 2.25 per SM.
    _num_tiles = batch_size * num_head * ((seqlen_q_packgqa + fwd_cfg.q_stage * tile_m - 1) // (fwd_cfg.q_stage * tile_m))
    lpt_global = bool(
        {use_global} and use_clc_scheduler and not use_2cta_instrs and not is_split_kv and causal and not local
        and not is_varlen and _num_tiles <= 2.25 * get_num_sms_for_selection(device.index, arch)
    )
""")
rep(it, "        use_s_ping_pong,\n        num_splits_dynamic is not None,",
    "        use_s_ping_pong,\n        lpt_global,\n        num_splits_dynamic is not None,")
rep(it, """                    use_clc_scheduler=use_clc_scheduler,
                    seqlen_k_per_split=seqlen_k_per_split,
                    has_tile_count_semaphore=tile_count_semaphore is not None,
                    use_s_ping_pong=use_s_ping_pong,
                )""", """                    use_clc_scheduler=use_clc_scheduler,
                    lpt_global=lpt_global,
                    seqlen_k_per_split=seqlen_k_per_split,
                    has_tile_count_semaphore=tile_count_semaphore is not None,
                    use_s_ping_pong=use_s_ping_pong,
                )""")
print("patched", tree, "global" if use_global else "no-global")
