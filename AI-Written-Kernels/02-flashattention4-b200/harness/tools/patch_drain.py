"""Port of optimization 3 of upstream PR #2909 (open): in persistent kernels the epilogue returns the O buffer to the
correction warps only when another tile follows; the correction warps drop their tail acquire. Safety addition of
ours: one final cp.async.bulk.wait_group.read 0 before the epilogue warp exits.  usage: patch_drain.py <tree>"""
import sys
from pathlib import Path
fw = Path(sys.argv[1]) / "cute" / "flash_fwd_sm100.py"
s = fw.read_text()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)


rep("        self.sched_stages = 1\n", "        # Port of upstream PR #2909 opt. 3: only an iteration with a successor owes its output buffer back.\n"
    "        self.skip_last_drain = self.is_persistent\n        self.sched_stages = 1\n")
rep("""        if const_expr(not self.use_correction_warps_for_epi):
            pipeline_o_epi.producer_acquire_w_index_phase(self.q_stage - 1, corr_epi_producer_phase)""",
    """        if const_expr(not self.use_correction_warps_for_epi and not (self.skip_last_drain and self.use_tma_O)):
            pipeline_o_epi.producer_acquire_w_index_phase(self.q_stage - 1, corr_epi_producer_phase)""")
rep("""                    for stage in cutlass.range_constexpr(self.q_stage):
                        # Ensure O0 / O1 buffer is ready to be released
                        cute.arch.cp_async_bulk_wait_group(self.q_stage - 1 - stage, read=True)
                        pipeline_o_epi.consumer_release_w_index(stage)""", """                    if const_expr(not self.skip_last_drain):
                        for stage in cutlass.range_constexpr(self.q_stage):
                            # Ensure O0 / O1 buffer is ready to be released
                            cute.arch.cp_async_bulk_wait_group(self.q_stage - 1 - stage, read=True)
                            pipeline_o_epi.consumer_release_w_index(stage)""")
i = s.index("    def epilogue_s2g(")
j = s.index("    @cute.jit\n    def scheduler_warp(", i)
seg = s[i:j]
old = """            # Advance to next tile
            work_tile = tile_scheduler.advance_to_next_work()
"""
assert seg.count(old) == 1
seg = seg.replace(old, """            # Advance to next tile
            work_tile = tile_scheduler.advance_to_next_work()
            if const_expr(self.skip_last_drain and self.use_tma_O):
                if work_tile.is_valid_tile:
                    for stage in cutlass.range_constexpr(self.q_stage):
                        cute.arch.cp_async_bulk_wait_group(self.q_stage - 1 - stage, read=True)
                        pipeline_o_epi.consumer_release_w_index(stage)
        if const_expr(self.skip_last_drain and self.use_tma_O):
            cute.arch.cp_async_bulk_wait_group(0, read=True)
""")
s = s[:i] + seg + s[j:]
fw.write_text(s)
print("patched", fw)
