"""Port of optimization 4 of upstream PR #2909 (open, Dao-AILab/flash-attention, Zhuobin Huang): at two or fewer
causal tiles per SM, use a static persistent grid whose tiles are ranked longest-first and walked forwards on even
rounds and backwards on odd rounds, so each CTA pairs a long causal tile with a short one.
usage: patch_pair.py <tree>"""
import sys
from pathlib import Path
tree = Path(sys.argv[1]) / "cute"


def rep(p, old, new):
    s = p.read_text()
    assert s.count(old) == 1, (p.name, s.count(old), old[:90])
    p.write_text(s.replace(old, new))


it = tree / "interface.py"
rep(it, """    is_static_persistent = (
        not causal
        and not local
        and cu_seqlens_q is None""", """    # Port of upstream PR #2909, optimization 4: at <= 2 causal tiles per SM a fixed map pairs a long tile with a
    # short one; past that the dynamic schedule rebalances better.
    _nb_tile = -(-max_seqlen_q // (tile_m * q_stage)) * num_head * batch_size
    causal_fits_static_schedule = (
        causal
        and not local
        and not is_split_kv
        and not use_2cta_instrs
        and cu_seqlens_q is None
        and seqused_q is None
        and _nb_tile <= 2 * get_num_sms_for_selection(device.index, arch)
    )
    is_static_persistent = causal_fits_static_schedule or (
        not causal
        and not local
        and cu_seqlens_q is None""")

fw = tree / "flash_fwd_sm100.py"
rep(fw, """        # ClC does not compose with these other features, so disable even if requested
        self.use_clc_scheduler = (
            use_clc_scheduler""", """        self.pair_tiles = self.is_causal and self.is_static_persistent and not self.use_2cta_instrs
        # ClC does not compose with these other features, so disable even if requested
        self.use_clc_scheduler = (
            not self.pair_tiles
            and use_clc_scheduler""")
rep(fw, """        elif self.is_causal or self.is_local or self.use_clc_scheduler:
            self.TileScheduler = SingleTileLPTScheduler""", """        elif self.pair_tiles:
            self.TileScheduler = StaticPersistentTileScheduler
        elif self.is_causal or self.is_local or self.use_clc_scheduler:
            self.TileScheduler = SingleTileLPTScheduler""")
rep(fw, "            lpt_global=self.lpt_global,\n", "            lpt_global=self.lpt_global,\n            pair_tiles=self.pair_tiles,\n")

ts = tree / "tile_scheduler.py"
rep(ts, "    lpt_global: cutlass.Constexpr[bool] = False\n    num_splits_dynamic_ptr",
    "    lpt_global: cutlass.Constexpr[bool] = False\n    pair_tiles: cutlass.Constexpr[bool] = False\n    num_splits_dynamic_ptr")
rep(ts, """        num_block_cluster_divmod: FastDivmodDivisorV2
        num_head_divmod: FastDivmodDivisorV2
        total_blocks_cluster: Int32
        cluster_shape_m: cutlass.Constexpr[int] = 1

        @staticmethod
        def create(
            args: TileSchedulerArguments, *, loc=None, ip=None
        ) -> "StaticPersistentTileScheduler.Params":""", """        num_block_cluster_divmod: FastDivmodDivisorV2
        num_head_divmod: FastDivmodDivisorV2
        total_blocks_cluster: Int32
        grid_divmod: FastDivmodDivisorV2
        num_hb_divmod: FastDivmodDivisorV2
        grid_size: Int32
        num_block: Int32
        cluster_shape_m: cutlass.Constexpr[int] = 1
        pair_tiles: cutlass.Constexpr[bool] = False

        @staticmethod
        @cute.jit
        def create(
            args: TileSchedulerArguments, *, loc=None, ip=None
        ) -> "StaticPersistentTileScheduler.Params":""")
rep(ts, """            total_blocks_cluster = num_block_cluster * args.num_head * args.num_batch
            return StaticPersistentTileScheduler.Params(
                FastDivmodDivisorV2(num_block_cluster),
                FastDivmodDivisorV2(args.num_head),
                total_blocks_cluster,
                cluster_shape_m=args.cluster_shape_mn[0],
            )""", """            total_blocks_cluster = num_block_cluster * args.num_head * args.num_batch
            cluster_m = args.cluster_shape_mn[0]
            # the launch grid, which is also the stride a CTA advances by
            sm_count = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
            max_ctas = (sm_count // cluster_m) * cluster_m
            grid_size = cutlass.max(
                cutlass.min(Int32(max_ctas), total_blocks_cluster * cluster_m), Int32(1)
            )
            return StaticPersistentTileScheduler.Params(
                FastDivmodDivisorV2(num_block_cluster),
                FastDivmodDivisorV2(args.num_head),
                total_blocks_cluster,
                FastDivmodDivisorV2(grid_size),
                FastDivmodDivisorV2(args.num_head * args.num_batch),
                grid_size,
                num_block_cluster,
                cluster_shape_m=cluster_m,
                pair_tiles=args.pair_tiles,
            )""")
rep(ts, """    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        hn_idx, block_idx = divmod(self._tile_idx, self.params.num_block_cluster_divmod)""", """    @cute.jit
    def _paired_work(self) -> WorkTileInfo:
        \"\"\"Tiles ranked longest-first, traversed forwards on even rounds and backwards on odd ones, so a CTA's long
        tile in one round is paired with a short one in the next (upstream PR #2909, optimization 4).\"\"\"
        params = self.params
        round_idx, pos = divmod(self._tile_idx, params.grid_divmod)
        remaining = params.total_blocks_cluster - round_idx * params.grid_size
        nb_this_round = cutlass.max(cutlass.min(params.grid_size, remaining), Int32(1))
        rank = round_idx * params.grid_size
        if round_idx % 2 == 0:
            rank = rank + pos
        else:
            rank = rank + (nb_this_round - 1 - pos)
        m_rank, hb_idx = divmod(rank, params.num_hb_divmod)
        batch_idx, head_idx = divmod(hb_idx, params.num_head_divmod)
        is_valid = self._tile_idx < params.total_blocks_cluster
        return WorkTileInfo(
            (Int32(params.num_block - 1 - m_rank), Int32(head_idx), Int32(batch_idx), Int32(0)),
            is_valid,
        )

    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        if const_expr(self.params.pair_tiles):
            return self._paired_work()
        hn_idx, block_idx = divmod(self._tile_idx, self.params.num_block_cluster_divmod)""")
s = ts.read_text()
# get_grid_shape: use the precomputed grid
old = """        hardware_info = cutlass.utils.HardwareInfo()
        sm_count = hardware_info.get_device_multiprocessor_count()
        max_ctas = (sm_count // params.cluster_shape_m) * params.cluster_shape_m
        grid_x = cutlass.min(max_ctas, params.total_blocks_cluster * params.cluster_shape_m)
        return (grid_x, Int32(1), Int32(1))"""
assert s.count(old) == 1
s = s.replace(old, "        return (params.grid_size, Int32(1), Int32(1))")
ts.write_text(s)
print("patched", tree)
