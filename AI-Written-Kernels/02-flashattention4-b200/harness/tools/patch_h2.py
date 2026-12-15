"""Candidate: hardware exp2 on pairs in half precision (ex2.approx.f16x2): one MUFU op for two scores.
usage: patch_h2.py <tree> <mode>   mode: all | alt (every other hardware pair) | frg0 (fragment 0 only) """
import sys
from pathlib import Path
tree, mode = Path(sys.argv[1]), sys.argv[2]
u = tree / "cute" / "utils.py"
s = u.read_text()
helper = '''

@dsl_user_op
def ex2_f16x2(x: Float32, y: Float32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    """2^x and 2^y with one MUFU instruction: pack to f16x2, ex2.approx.f16x2, unpack to f32."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Float32(x).ir_value(loc=loc, ip=ip), Float32(y).ir_value(loc=loc, ip=ip)],
        "{\\n\\t"
        ".reg .b32 h, e;\\n\\t"
        ".reg .b16 lo, hi;\\n\\t"
        "cvt.rn.f16x2.f32 h, $3, $2;\\n\\t"
        "ex2.approx.f16x2 e, h;\\n\\t"
        "mov.b32 {lo, hi}, e;\\n\\t"
        "cvt.f32.f16 $0, lo;\\n\\t"
        "cvt.f32.f16 $1, hi;\\n\\t"
        "}\\n",
        "=f,=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)))
'''
anchor = "\n\n@dsl_user_op\ndef e2e_asm2("
assert s.count(anchor) == 1
s = s.replace(anchor, helper + anchor)
u.write_text(s)
p = tree / "cute" / "softmax.py"
s = p.read_text()
old = '''                        acc_S_row_frg[k, j] = cute.math.exp2(acc_S_row_frg[k, j], fastmath=True)
                        acc_S_row_frg[k + 1, j] = cute.math.exp2(
                            acc_S_row_frg[k + 1, j], fastmath=True
                        )
                    else:'''
cond = {"all": "True", "alt": "(k // 2) % 2 == 0", "frg0": "j == 0", "quarter": "(k // 2) % 4 == 0"}[mode]
new = f'''                        if cutlass.const_expr({cond}):
                            acc_S_row_frg[k, j], acc_S_row_frg[k + 1, j] = utils.ex2_f16x2(
                                acc_S_row_frg[k, j], acc_S_row_frg[k + 1, j]
                            )
                        else:
                            acc_S_row_frg[k, j] = cute.math.exp2(acc_S_row_frg[k, j], fastmath=True)
                            acc_S_row_frg[k + 1, j] = cute.math.exp2(
                                acc_S_row_frg[k + 1, j], fastmath=True
                            )
                    else:'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("patched", tree, mode)
