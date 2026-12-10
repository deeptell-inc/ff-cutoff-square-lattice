"""Run with python3 -I binary_audit.py. No input files or workers."""
import itertools as it
from collections import Counter
import signal

signal.alarm(230)


def red(rows):
    base = []
    for val in rows:
        for row in base:
            val = min(val, val ^ row)
        if val:
            base = sorted([min(row, row ^ val) for row in base] + [val], reverse=True)
    return tuple(base)


def elts(rows):
    vals = [0]
    for row in rows:
        vals += [v ^ row for v in vals]
    return vals


def outer(left, right):
    return sum(right << (3*i) for i in range(3) if left >> i & 1)


def maps():
    for cols in it.permutations(range(1,8),3):
        if cols[0] ^ cols[1] == cols[2]:
            continue
        yield elts([outer(left,right) for left in cols for right in cols])


def pack(rows):
    a,b,c,d = rows
    return a<<27 | b<<18 | c<<9 | d


def grass():
    for piv in it.combinations(range(9),4):
        yield from it.product(*[[1<<pos | low for low in elts([1<<j for j in range(pos) if j not in piv])] for pos in reversed(piv)])


def perp(rows):
    piv = {r.bit_length()-1 for r in rows}
    return red([1<<j | sum(1<<(r.bit_length()-1) for r in rows if r >> j & 1) for j in range(9) if j not in piv])


def points_edges(degree, poly):
    size = 1<<degree
    def mul(a,b):
        result = 0
        while b:
            if b&1: result ^= a
            b >>= 1
            a <<= 1
            if a & size: a ^= poly
        return result
    pts = [(1,a,b) for a in range(size) for b in range(size)] + [(0,1,b) for b in range(size)] + [(0,0,1)]
    grouped = {}
    for i,left in enumerate(pts):
        for j,right in enumerate(pts):
            pair = [mul(a,b) for a in left for b in right]
            key = red([sum(((v>>k)&1)<<t for t,v in enumerate(pair)) for k in range(degree)])
            grouped.setdefault(key,[]).append((i,j))
    return grouped


def cycle(space, groups):
    graph = {}
    for key, edges in groups.items():
        if all(val in space for val in key):
            for src,dst in edges:
                if src==dst: return True
                graph.setdefault(src,[]).append(dst)
    gray, black = set(),set()
    def visit(src):
        if src in gray: return True
        if src in black: return False
        gray.add(src)
        if any(visit(dst) for dst in graph.get(src,())): return True
        gray.remove(src); black.add(src)
        return False
    return any(visit(src) for src in graph)


def extend(last, forms, prev):
    piv, kernel = {}, []
    for basis,row in enumerate(last):
        for site in range(3):
            image = 0
            for idx,form in enumerate(forms):
                idxmask = sum(1<<i for i in range(3) if form>>(3*i+site)&1)
                bits = sum(((row>>(3*j)&idxmask).bit_count()&1)<<j for j in range(prev))
                image |= bits << (idx*prev)
            coord = 1<<(3*basis+site)
            while image:
                col = image.bit_length()
                if col not in piv:
                    piv[col] = image,coord
                    break
                value, code = piv[col]
                image ^= value; coord ^= code
            else: kernel.append(coord)
    return tuple(kernel)


def expand(coords, prev):
    result = []
    for row in coords:
        out = 0
        for idx in range(row.bit_length()):
            if row>>idx & 1:
                old = prev[idx//3]
                while old:
                    bit = old & -old; old ^= bit
                    out ^= 1<<(3*(bit.bit_length()-1)+idx%3)
        result.append(out)
    return result


def shape(history, dims):
    n = len(dims)-1
    if n<4 or dims[-3:]!=[2,1,0]: return ()
    vals = [1,2,4]
    for stage in history[:-1]: vals=expand(stage,vals)
    top, = vals
    def strip(value, sites):
        length=3**(sites-1); mask=(1<<length)-1
        left=[(value>>(j*length))&mask for j in range(3)]
        assert len(red(left))==1, ('left rank',dims)
        left=next(v for v in left if v)
        right=[sum(((left>>(3*j+i))&1)<<j for j in range(length//3)) for i in range(3)]
        assert len(red(right))==1, ('right rank',dims)
        return next(v for v in right if v)
    middle=strip(top,n)
    if n>=5 and dims[-4]==3:
        strip(middle,n-2)
        return (26,27)
    if n==4 and dims[1]==3: assert len(red([(middle>>(i*3))&7 for i in range(3)]))==1
    return (26,)


def classify(rows, groups, limit=11):
    space=set(elts(rows))
    if cycle(space,groups[0]): return 'cycle2',()
    forms=perp(rows); history=[rows]; dims=[3,len(rows)]; seen=set()
    while len(dims)<limit and dims[-1]<=14:
        state=(dims[-2],history[-1])
        if state in seen: return 'period',()
        seen.add(state)
        nxt=extend(history[-1],forms,dims[-2]); dims.append(len(nxt)); history.append(nxt)
        if not nxt:
            dim=len(rows); at=lambda n: dims[n-1] if n<=len(dims) else 0
            if dim==4 and at(6) and (at(3)<=3 or at(4)<=3 or at(5)<=1): raise AssertionError(dims)
            if dim==5 and at(8) and (min(at(3),at(4),at(5))<=3 or at(6)<=2 or at(7)<=1): raise AssertionError(dims)
            return tuple(dims),shape(history,dims)
    for size,group in zip([4,8],groups[1:]):
        if cycle(space,group): return 'cycle'+str(size),()
    return 'undecided',()


def main():
    transforms=list(maps()); groups=[points_edges(k,p) for k,p in [(1,3),(2,7),(3,11)]]
    counts=[Counter(),Counter()]; shapes=[Counter(),Counter()]; seen=set(); orbit_count=0
    for rows in grass():
        if pack(rows) in seen: continue
        orbit={pack(red([g[row] for row in rows])) for g in transforms}; seen.update(orbit); orbit_count+=1
        for slot,space in enumerate((rows,perp(rows))):
            outcome, checked=classify(space,groups); counts[slot][outcome]+=len(orbit)
            for label in checked: shapes[slot][label]+=len(orbit)
        if orbit_count%5000==0: print('progress',orbit_count,len(seen),flush=True)
    print('orbits',orbit_count,'spaces',len(seen),'counts',counts,'shapes',shapes,flush=True)
    for slot,table in enumerate(counts):
        finite={key:weight for key,weight in table.items() if isinstance(key,tuple)}
        print('summary',slot+4,len(finite),sum(finite.values()),'max',max(map(len,finite))-1,
              'infinite categories',{key:weight for key,weight in table.items() if isinstance(key,str)},
              'shapes',dict(shapes[slot]),flush=True)
    assert len(seen)==3309747


if __name__=='__main__': main()
