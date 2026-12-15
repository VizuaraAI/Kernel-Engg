# usage: loworder.py SASS(.gz) -> per kernel instance, the 600-instruction tied steady loop diffed (order, registers
# normalised only for immediates) against the plain FA3 instance in the same file and against the control's
import re,gzip,difflib,sys
def loops(fn):
    op=gzip.open if fn.endswith('.gz') else open
    funcs=[];cur=None;r=re.compile(r'/\*([0-9a-f]{4,})\*/\s+(.*?);')
    for line in op(fn,'rt'):
        if 'Function :' in line: cur=[line.strip(),[]];funcs.append(cur);continue
        m=r.search(line)
        if m and cur is not None: cur[1].append((int(m.group(1),16),m.group(2).strip()))
    out={}
    for name,ins in funcs:
        addr={a:i for i,(a,_) in enumerate(ins)}
        m=re.search(r'FirstNILb0ELi(\d+)E',name); tag=m.group(1) if m else ('relay' if 'TailRelay' in name else ('dyn' if 'Dynamic' in name else 'plain'))
        for i,(ad,t) in enumerate(ins):
            m2=re.search(r'BRA.*?0x([0-9a-f]+)\s*$',t)
            if m2:
                tg=int(m2.group(1),16)
                if tg<ad and tg in addr:
                    B=ins[addr[tg]:i+1]
                    if sum('HGMMA' in x for _,x in B)==19 and len(B)<=602:
                        out.setdefault(tag,[re.sub(r'0x[0-9a-f]+','X',x) for _,x in B])
    return out
c=loops(sys.argv[2])['plain'] if len(sys.argv)>2 else None
L=loops(sys.argv[1])
for k,v in L.items():
    d=lambda a,b: sum(1 for l in difflib.unified_diff(a,b,lineterm='',n=0) if l[:1] in '+-' and l[:3] not in ('---','+++'))
    print(k,len(v),'diff vs plain',d(L['plain'],v),'diff vs control',d(c,v) if c else '')
