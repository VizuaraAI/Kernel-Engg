# usage: causal_loops.py SASS(.gz) [CONTROL_SASS(.gz)] -> for the causal 128x128 kernel (Is_causal=1 instance(s)),
# list every backward-branch loop holding HGMMA, its length, and positions of key instructions; with a control file,
# diff each loop (order, immediates/addresses normalised) against the control's loop of the same rank.
import re,gzip,difflib,sys
def funcs(fn):
    op=gzip.open if fn.endswith('.gz') else open
    out=[];cur=None;r=re.compile(r'/\*([0-9a-f]{4,})\*/\s+(.*?);')
    for line in op(fn,'rt'):
        if 'Function :' in line: cur=[line.strip(),[]];out.append(cur);continue
        m=r.search(line)
        if m and cur is not None: cur[1].append((int(m.group(1),16),m.group(2).strip()))
    return out
def causal(fn):
    res=[]
    for name,ins in funcs(fn):
        if 'FlashAttnFwdSm90' not in name: continue
        if 'ILi128EEESA_SA_EEELi128ENS_10bfloat16_tEfNS_4arch4Sm90ELb1E' not in name: continue
        addr={a:i for i,(a,_) in enumerate(ins)}
        loops=[]
        for i,(ad,t) in enumerate(ins):
            m2=re.search(r'BRA.*?0x([0-9a-f]+)\s*$',t)
            if m2:
                tg=int(m2.group(1),16)
                if tg<ad and tg in addr:
                    B=ins[addr[tg]:i+1]
                    nh=sum('HGMMA' in x for _,x in B)
                    if nh>=8 and len(B)<900: loops.append((addr[tg],[x for _,x in B]))
        res.append((name[:60],len(ins),loops))
    return res
def norm(x): return re.sub(r'0x[0-9a-f]+','X',x)
def keypos(B):
    d={}
    for i,x in enumerate(B):
        for k in ('WARPGROUP.DEPBAR','MUFU.EX2','BAR.SYNC','BAR.ARV','SYNCS','HGMMA','LDC','R2UR','S2UR','STL','LDL'):
            if x.split()[0].lstrip('@!PU0123456789T ').startswith(k) or (' '+k) in ' '+x:
                d.setdefault(k,[]).append(i)
    return {k:(len(v),v[:3]) for k,v in d.items()}
if __name__=='__main__':
  A=causal(sys.argv[1]); C=causal(sys.argv[2]) if len(sys.argv)>2 else None
  for fi,(nm,n,loops) in enumerate(A):
      print('function',fi,nm,'instr',n,'loops',[(s,len(b)) for s,b in loops])
      for li,(s,B) in enumerate(loops):
          print('  loop',li,'len',len(B),keypos(B))
          if C and fi<len(C) and li<len(C[fi][2]):
              Bc=C[fi][2][li][1]
              dl=[l for l in difflib.unified_diff([norm(x) for x in Bc],[norm(x) for x in B],lineterm='',n=0) if l[:1] in '+-' and l[:3] not in ('---','+++')]
              print('    vs control: len',len(Bc),'diff lines',len(dl))
