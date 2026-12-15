import sys,re,gzip,collections
def load(fn,func):
    op=gzip.open if fn.endswith('.gz') else open
    funcs=[];cur=None
    r=re.compile(r'/\*([0-9a-f]{4,})\*/\s+(.*?);')
    for line in op(fn,'rt'):
        if 'Function :' in line:
            cur=[line,[]];funcs.append(cur);continue
        m=r.search(line)
        if m and cur is not None: cur[1].append((int(m.group(1),16),m.group(2).strip()))
    return [f for f in funcs if func in f[0]][0][1]
def body(ins,a,b):
    return [t for ad,t in ins if a<=ad<=b]
def opc(t):
    t=re.sub(r'^@!?U?P\w+\s+','',t); return t.split()[0]
f1,a1,b1,f2,a2,b2,func=sys.argv[1:8]
B1=body(load(f1,func),int(a1,16),int(b1,16)); B2=body(load(f2,func),int(a2,16),int(b2,16))
c1=collections.Counter(map(opc,B1)); c2=collections.Counter(map(opc,B2))
print(len(B1),len(B2))
for k in sorted(set(c1)|set(c2)):
    if c1[k]!=c2[k]: print(k,c1[k],c2[k])
ur1=sum(len(re.findall(r'\bUR\d+',t)) for t in B1); ur2=sum(len(re.findall(r'\bUR\d+',t)) for t in B2)
print('UR operands',ur1,ur2)
if len(sys.argv)>8:
    for t in B2[:int(sys.argv[8])]: print(t)
