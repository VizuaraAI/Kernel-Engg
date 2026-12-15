"""Port of upstream PR #3216 (open): lower the 'other' warps' registers once per warpgroup (PTX requires all warps of
a warpgroup to execute the same setmaxnreg), instead of one setmaxnreg.dec per role. Falls back to the per-role calls
when the other warps do not fill whole warpgroups.  usage: patch_wg.py <tree>"""
import re, sys
from pathlib import Path
fw = Path(sys.argv[1]) / "cute" / "flash_fwd_sm100.py"
s = fw.read_text()
anchor = "        self.tmem_s_offset = [0, self.n_block_size]"
assert s.count(anchor) == 1
s = s.replace(anchor, """        # Port of upstream PR #3216: one setmaxnreg.dec per warpgroup for the warps that run with num_regs_other.
        _other = {self.mma_warp_id, *self.load_warp_ids, *self.empty_warp_ids,
                  *(() if self.use_correction_warps_for_epi else self.epilogue_warp_ids)}
        self.other_warpgroup_ids = tuple(sorted({w // 4 for w in _other}))
        self.wg_lower = _other == {w for wg in self.other_warpgroup_ids for w in range(4 * wg, 4 * wg + 4)}
""" + anchor)
pat = re.compile(r"^( +)cute\.arch\.setmaxregister_decrease\(self\.num_regs_other\)\n", re.M)
n = len(pat.findall(s))
assert n == 6, n
s = pat.sub(lambda m: f"{m.group(1)}if const_expr(not self.wg_lower):\n{m.group(1)}    cute.arch.setmaxregister_decrease(self.num_regs_other)\n", s)
old = """        # ///////////////////////////////////////////////////////////////////////////////
        #  EMPTY / SCHEDULER WARP
"""
assert s.count(old) == 1
s = s.replace(old, """        if const_expr(self.wg_lower):
            for i in cutlass.range_constexpr(len(self.other_warpgroup_ids)):
                wg = self.other_warpgroup_ids[i]
                if warp_idx >= 4 * wg and warp_idx < 4 * wg + 4:
                    cute.arch.setmaxregister_decrease(self.num_regs_other)

""" + old)
fw.write_text(s)
print("patched", fw)
