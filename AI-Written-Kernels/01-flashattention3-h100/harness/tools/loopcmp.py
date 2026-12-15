# usage: loopcmp.py SASS_A [SASS_B]  -> for every FlashAttnFwdSm90 kernel instance, the steady key loops (backward
# branch, HGMMA inside); prints per loop: length, HGMMA, LDC, S2UR, UR operands, position of the P*V wait
# (WARPGROUP.DEPBAR.LE gsb0, 0x0), and order diffs (opcode-only and full text with immediates normalised) vs
# the same-tag loop of SASS_B (default: the 'nocluster' instance of SASS_A).
import re,gzip,difflib,sys
def funcs(path):
    op=gzip.open if path.endswith('.gz') else open
    out=[];cur=None
    for line in op(path,'rt'):
        if 'Function :' in line:
            cur=[line.split('Function :')[1].strip(),[]]; out.append(cur); continue
        if cur is None: continue
        m=re.match(r'\s*/\*([0-9a-f]{4,})\*/\s+(.*?);',line)
        if m: cur[1].append((int(m.group(1),16),m.group(2).strip()))
    return out
def tag(k):
    if 'FlashAttnFwdSm90' not in k: return None
    return ('relay-' if 'TailRelay' in k else '')+('causal' if 'Dynamic' in k else ('cluster' if 'CILi2EEENS7_ILi1' in k else 'nocluster'))
def loops(ins):
    addr={a:i for i,(a,_) in enumerate(ins)}; res=[]
    for i,(a,t) in enumerate(ins):
        m=re.search(r'BRA.*?0x([0-9a-f]+)\s*$',t)
        if m:
            tg=int(m.group(1),16)
            if tg<a and tg in addr:
                B=ins[addr[tg]:i+1]
                n=sum('HGMMA' in x for _,x in B)
                if n>=8 and len(B)<1200: res.append(B)
    return res
def pick(L):
    S=[B for B in L if len(B)<=700] or L
    h=max(sum('HGMMA' in x for _,x in B) for B in S)
    return min([B for B in S if sum('HGMMA' in x for _,x in B)==h],key=len)
def opc(t): return re.sub(r'^@!?U?P\w+\s+','',t).split()[0]
def norm(t): return re.sub(r'0x[0-9a-f]+','X',t)
def stats(B):
    T=[t for _,t in B]
    w=[i for i,t in enumerate(T) if 'WARPGROUP.DEPBAR.LE gsb0, 0x0' in t]
    return dict(n=len(T),hgmma=sum('HGMMA' in t for t in T),ldc=sum(opc(t)=='LDC' for t in T),s2ur=sum(opc(t)=='S2UR' for t in T),
                r2ur=sum(opc(t)=='R2UR' for t in T),ur=sum(len(re.findall(r'\bUR\d+',t)) for t in T),waits=w)
def d(a,b):
    # differing lines, counted with autojunk OFF (difflib's default autojunk treats lines that recur in >1% of a
    # 600-line loop, e.g. NOP or HGMMA, as junk and inflates the count)
    sm=difflib.SequenceMatcher(None,a,b,autojunk=False)
    return sum(max(i2-i1,j2-j1) for o,i1,i2,j1,j2 in sm.get_opcodes() if o!='equal')
A=funcs(sys.argv[1]); Bf=funcs(sys.argv[2]) if len(sys.argv)>2 else A
ref={}
for k,ins in Bf:
    tg=tag(k)
    if tg and tg not in ref:
        L=loops(ins)
        if L: ref[tg]=pick(L)
for k,ins in A:
    tg=tag(k)
    if not tg: continue
    L=loops(ins)
    if not L: continue
    B=pick(L); s=stats(B)
    r=ref.get(tg.replace('relay-',''))
    T=[t for _,t in B]
    if r:
        R=[t for _,t in r]
        print(tg,'len',len(ins),s,'| vs ref: opcode-order diff',d([opc(x) for x in R],[opc(x) for x in T]),'text diff',d([norm(x) for x in R],[norm(x) for x in T]))
    else: print(tg,'len',len(ins),s)

def rot_best(R,T):
    # best cyclic rotation of T against R (opcode sequences)
    best=None
    for k in range(len(T)):
        TT=T[k:]+T[:k]
        if TT[:20]!=R[:20] and k: continue
        dd=d(R,TT)
        if best is None or dd<best[0]: best=(dd,k)
    return best
if '--rot' in sys.argv:
    for k,ins in A:
        tg=tag(k)
        if not tg: continue
        L=loops(ins)
        if not L: continue
        T=[opc(t) for _,t in pick(L)]
        r=ref.get(tg.replace('relay-',''))
        R=[opc(t) for _,t in r]
        print(tg,'rotation-aligned opcode diff',rot_best(R,T))
