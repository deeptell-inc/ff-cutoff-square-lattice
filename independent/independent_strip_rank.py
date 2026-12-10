from itertools import product

import numpy as np


PRIME = 17
FORMS = (((15, 1, 5), (7, 13, 14), (9, 3, 0)),
         ((5, 14, 3), (16, 12, 7), (14, 1, 0)))
ALPHABET = [pair for pair in product(range(3), repeat=2) if pair != (2, 2)]


def boundary_forms():
    result = []
    for side, form, spectators in product(range(2), FORMS, product(range(3), repeat=2)):
        result.append([[form[left[side]][right[side]] if (left[1-side],right[1-side]) == spectators else 0
                        for right in ALPHABET] for left in ALPHABET])
    return np.array(result, dtype=np.int32)


def nullspace(matrix):
    original = matrix.copy()
    height, width = matrix.shape
    pivots = []
    for col in range(width):
        rank = len(pivots)
        candidates = np.flatnonzero(matrix[rank:,col])
        if not candidates.size: continue
        pivot = rank + candidates[0]
        matrix[[rank,pivot]] = matrix[[pivot,rank]]
        matrix[rank,col:] = matrix[rank,col:] * pow(int(matrix[rank,col]), -1, PRIME) % PRIME
        active = np.flatnonzero(matrix[rank+1:,col]) + rank+1
        matrix[active,col:] = (matrix[active,col:] - matrix[active,col,None]*matrix[rank,col:]) % PRIME
        pivots.append(col)
        if len(pivots) == height: break
    free = sorted(set(range(width))-set(pivots))
    basis = np.zeros((width,len(free)), dtype=np.int32)
    basis[free,range(len(free))] = 1
    for row,col in reversed(list(enumerate(pivots))):
        basis[col] = -(matrix[row,col+1:] @ basis[col+1:]) % PRIME
    assert not np.any(original @ basis % PRIME)
    return basis


def strip():
    forms = boundary_forms()
    embedding = np.eye(8, dtype=np.int32).reshape(1,8,8)
    dims = [8]
    for width in range(2,18):
        prefix, _, old = embedding.shape
        constraints = np.einsum('pau,hab->phub',embedding,forms) % PRIME
        basis = nullspace(constraints.reshape(prefix*36,old*8))
        dims.append(basis.shape[1])
        print('width / recursion variables / rank / nullity:',width,old*8,old*8-dims[-1],dims[-1],flush=True)
        embedding = basis.reshape(old,8,dims[-1])
    return dims


def brute(width):
    nsites = 2*width
    ambient = 3**nsites
    place = [3**(nsites-1-idx) for idx in range(nsites)]
    vertical = ((0,0,0),(0,0,0),(0,0,1))
    bonds = [(col,width+col,vertical) for col in range(width)]
    bonds += [(start+col,start+col+1,form) for start in (0,width) for col in range(width-1) for form in FORMS]
    pivots = {}
    for left,right,form in bonds:
        untouched = [place[idx] for idx in range(nsites) if idx not in (left,right)]
        for assignment in product(range(3),repeat=nsites-2):
            base = sum(weight*digit for weight,digit in zip(untouched,assignment))
            row = {base+place[left]*a+place[right]*b: form[a][b] for a,b in product(range(3),repeat=2) if form[a][b]}
            while row:
                pivot = min(row)
                factor = row[pivot]
                if pivot not in pivots:
                    inverse = pow(factor,-1,PRIME)
                    pivots[pivot] = {col:value*inverse%PRIME for col,value in row.items()}
                    break
                for col, value in pivots[pivot].items():
                    updated = (row.get(col,0)-factor*value)%PRIME
                    if updated: row[col] = updated
                    else: row.pop(col,None)
    print('brute width / ambient / rank / nullity:',width,ambient,len(pivots),ambient-len(pivots))
    return ambient-len(pivots)


if __name__ == '__main__':
    direct = [brute(width) for width in range(1,4)]
    dimensions = strip()
    assert direct == dimensions[:3]
    print('strip:', dimensions)
