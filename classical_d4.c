/* Exhaustive classical cutoff: T(H,V) = sup{L : a valid L x L pattern exists} for all (H,V) over d <= 4 symbols.
 *
 *   cc -O2 -o classical_d4 classical_d4.c
 *   ./classical_d4 D [nproc=16] [nmax=7] [nosym]     exhaustive sweep, histogram on stdout, unresolved on stderr
 *   ./classical_d4 pairs D [nmax=7] < "H V" lines    one result per line (masks: bit D*a+b = entry [a][b])
 *
 * H[a][b]: b may sit right of a.  V[a][b]: b may sit above a.  Internally masks are 4x4, bit 4a+b.
 * A set of length-n rows is a 4^n-bit set (row x_0..x_{n-1} <-> index sum x_k 4^k).  One primitive:
 *   S <- Succ_R(S) & W      (apply relation R along every axis, intersect with a walk mask W)
 * cyl(A,B,n):  W = closed A-walks of length n, R = B, iterate to a fixpoint.  Nonempty fixpoint => a cycle of
 *              rows => valid pattern on an n x q torus => T = infinity.  Run both as cyl(H,V,n) (horizontal
 *              period n) and cyl(V,H,n) (vertical period n; T(H,V) = T(V,H) by the diagonal reflection).
 * tiles(L):    W = open H-walks of length L, R = V, exactly L-1 iterations: does an L x L pattern exist?
 * classify:    n = 1,2,..: cyl either way => infinity; else if !tiles(n+1) => T = n exactly (tiles is monotone).
 * Symmetry:    H runs over canonical representatives under S_D x transpose, V over everything,
 *              weight = orbit size of H (T is invariant, and the sum over all V is orbit-invariant).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>

typedef unsigned long long u64;
#define INF 99
#define NM 16          /* table size; nmax must stay < NM-1 */
#define MINF 5         /* index of "infinity" for the 1D chain value */

static int D;
static u64 *Wm, *S, *Tt;                 /* scratch bitsets: 4^(nmax+1) bits each */

static size_t words(int n) { return n > 3 ? (size_t)1 << (2 * (n - 3)) : 1; }

static void gen(u64 *o, int n, int R, int closed, int pos, size_t idx, int first, int last) {
    if (pos == n) {
        if (!closed || (R >> (4 * last + first) & 1)) o[idx >> 6] |= 1ULL << (idx & 63);
        return;
    }
    for (int b = 0; b < D; b++)
        if (pos == 0 || (R >> (4 * last + b) & 1))
            gen(o, n, R, closed, pos + 1, idx | (size_t)b << (2 * pos), pos ? first : b, b);
}

static void walks(u64 *o, int n, int R, int closed) {
    memset(o, 0, words(n) * 8);
    gen(o, n, R, closed, 0, 0, 0, 0);
}

/* S <- { s : exists r in S with R[r_k][s_k] for every k } */
static void apply(u64 *s, int n, int R) {
    static const u64 M[3] = {0x1111111111111111ULL, 0x000F000F000F000FULL, 0x000000000000FFFFULL};
    size_t W = words(n);
    int pre[4];                           /* pre[b] = set of a with R[a][b] */
    for (int b = 0; b < 4; b++) {
        pre[b] = 0;
        for (int a = 0; a < 4; a++) pre[b] |= (R >> (4 * a + b) & 1) << a;
    }
    for (int k = 0; k < n && k < 3; k++) {            /* digits inside a word */
        int sh = 1 << (2 * k);
        for (size_t w = 0; w < W; w++) {
            u64 x = s[w], p[4], y = 0;
            for (int a = 0; a < 4; a++) p[a] = (x >> (a * sh)) & M[k];
            for (int b = 0; b < 4; b++) {
                u64 t = 0;
                for (int a = 0; a < 4; a++) if (pre[b] >> a & 1) t |= p[a];
                y |= t << (b * sh);
            }
            s[w] = y;
        }
    }
    for (int k = 3; k < n; k++) {                     /* digits selecting whole words */
        size_t st = (size_t)1 << (2 * (k - 3));
        for (size_t base = 0; base < W; base += 4 * st)
            for (size_t j = 0; j < st; j++) {
                u64 *q = s + base + j, p[4];
                for (int a = 0; a < 4; a++) p[a] = q[a * st];
                for (int b = 0; b < 4; b++) {
                    u64 t = 0;
                    for (int a = 0; a < 4; a++) if (pre[b] >> a & 1) t |= p[a];
                    q[b * st] = t;
                }
            }
    }
}

static int cyl(int A, int B, int n) {     /* closed A-walks of length n stacked by B: infinite stack? */
    size_t W = words(n);
    walks(Wm, n, A, 1);
    memcpy(S, Wm, W * 8);
    for (;;) {
        u64 any = 0, diff = 0;
        memcpy(Tt, S, W * 8);
        apply(S, n, B);
        for (size_t i = 0; i < W; i++) { S[i] &= Wm[i]; any |= S[i]; diff |= S[i] ^ Tt[i]; }
        if (!any) return 0;
        if (!diff) return 1;              /* S is decreasing, so this is the greatest fixpoint */
    }
}

static int tiles(int H, int V, int L) {   /* does an L x L pattern exist? (L >= 2) */
    size_t W = words(L);
    u64 any = 0;
    walks(Wm, L, H, 0);
    memcpy(S, Wm, W * 8);
    for (size_t i = 0; i < W; i++) any |= S[i];
    for (int j = 1; j < L && any; j++) {
        apply(S, L, V);
        any = 0;
        for (size_t i = 0; i < W; i++) { S[i] &= Wm[i]; any |= S[i]; }
    }
    return any != 0;
}

static int classify(int H, int V, int nmax, int *per, int *dir) {
    *per = *dir = 0;
    if (H & V & 0x8421) { *per = 1; return INF; }     /* a symbol with both self-loops (= cyl(H,V,1)) */
    for (int n = 1; n <= nmax; n++) {
        if (cyl(H, V, n)) { *per = n; *dir = 0; return INF; }
        if (cyl(V, H, n)) { *per = n; *dir = 1; return INF; }
        if (!tiles(H, V, n + 1)) return n;
    }
    return -1;                            /* an (nmax+1) x (nmax+1) pattern exists, no period <= nmax */
}

static int chain(int R) {                 /* T(R, all): vertices on the longest walk, MINF if R has a cycle */
    int A = (1 << D) - 1, c = 0;
    while (A && c < 5) {
        int B = 0;
        for (int a = 0; a < 4; a++) if ((R >> (4 * a)) & 15 & A) B |= 1 << a;
        A = B; c++;
    }
    return c > 4 ? MINF : c;
}

static int expand(int h) {                /* D x D layout (bit D*a+b) -> 4 x 4 layout (bit 4a+b) */
    int r = 0;
    for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) r |= (h >> (D * a + b) & 1) << (4 * a + b);
    return r;
}

static int orbit(int H) {                 /* 0 if H is not the minimum of its S_D x transpose orbit, else orbit size */
    int stab = 0, order = 0;
    for (int c = 0; c < 256; c++) {
        int s[4], used = 0, ok = 1;
        for (int i = 0; i < 4; i++) { s[i] = c >> (2 * i) & 3; used |= 1 << s[i]; if (i >= D && s[i] != i) ok = 0; }
        if (!ok || used != 15) continue;
        for (int tr = 0; tr < 2; tr++) {
            int g = 0;
            for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++)
                if (H >> (4 * a + b) & 1) g |= tr ? 1 << (4 * s[b] + s[a]) : 1 << (4 * s[a] + s[b]);
            if (g < H) return 0;
            stab += g == H; order++;
        }
    }
    return order / stab;
}

typedef struct {
    u64 inf, unres, total, nclass, hist[NM], tm[NM][6], per[NM][2];
    int nex[NM], ex[NM][3][2], pex[NM][2][2];
} Res;

static void worker(int c, int nproc, int nmax, int sym, Res *r) {
    int NV = 1 << (D * D), idx = 0;
    memset(r, 0, sizeof *r);
    for (int h = 0; h < NV; h++) {
        int H = expand(h), w = sym ? orbit(H) : 1, cH, per, dir;
        if (!w || idx++ % nproc != c) continue;
        cH = chain(H);
        r->nclass++;
        for (int v = 0; v < NV; v++) {
            int V = expand(v), t = classify(H, V, nmax, &per, &dir);
            r->total += w;
            if (t == INF) {
                if (!r->per[per][dir]) { r->pex[per][dir][0] = H; r->pex[per][dir][1] = V; }
                r->inf += w; r->per[per][dir] += w;
            } else if (t < 0) {
                r->unres += w;
                fprintf(stderr, "UNRESOLVED H=%d V=%d weight=%d tiles %dx%d, no period <= %d\n", H, V, w, nmax + 1, nmax + 1, nmax);
            } else {
                int cV = chain(V), m = cH < cV ? cH : cV;
                if (m < MINF && t > m) { fprintf(stderr, "BUG: T=%d > 1D bound %d (H=%d V=%d)\n", t, m, H, V); exit(1); }
                r->hist[t] += w; r->tm[t][m] += w;
                if (r->nex[t] < 3 && (!r->nex[t] || r->ex[t][r->nex[t] - 1][0] != H)) {
                    r->ex[t][r->nex[t]][0] = H; r->ex[t][r->nex[t]][1] = V; r->nex[t]++;
                }
            }
        }
    }
}

static void show(const char *name, int R) {
    printf("%s = [", name);
    for (int a = 0; a < D; a++) {
        printf("%s[", a ? "," : "");
        for (int b = 0; b < D; b++) printf("%s%d", b ? "," : "", R >> (4 * a + b) & 1);
        printf("]");
    }
    printf("]");
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s D [nproc] [nmax] [nosym] | pairs D [nmax]\n", argv[0]); return 2; }
    int pairs = !strcmp(argv[1], "pairs");
    D = atoi(argv[1 + pairs]);
    int nproc = !pairs && argc > 2 ? atoi(argv[2]) : 16;
    int nmax = argc > 3 ? atoi(argv[3]) : 7;
    int sym = !(argc > 4 && !strcmp(argv[4], "nosym"));
    if (D < 1 || D > 4 || nmax < 1 || nmax > NM - 2 || nproc < 1 || nproc > 64) { fprintf(stderr, "bad arguments\n"); return 2; }
    size_t W = words(nmax + 1);
    Wm = malloc(W * 8); S = malloc(W * 8); Tt = malloc(W * 8);

    if (pairs) {                          /* lines "H V" in D x D layout -> "H V T period dir" */
        int h, v, per, dir;
        while (scanf("%d %d", &h, &v) == 2) {
            int t = classify(expand(h), expand(v), nmax, &per, &dir);
            if (t == INF) printf("%d %d inf %d %c\n", h, v, per, dir ? 'v' : 'h');
            else printf("%d %d %d 0 -\n", h, v, t);
        }
        return 0;
    }

    int fd[64][2];
    for (int c = 0; c < nproc; c++) {
        if (pipe(fd[c])) { perror("pipe"); return 1; }
        pid_t pid = fork();
        if (pid < 0) { perror("fork"); return 1; }
        if (!pid) {
            Res r;
            worker(c, nproc, nmax, sym, &r);
            if (write(fd[c][1], &r, sizeof r) != (ssize_t)sizeof r) _exit(1);
            _exit(0);
        }
        close(fd[c][1]);
    }
    Res t, r;
    int bad = 0;
    memset(&t, 0, sizeof t);
    for (int c = 0; c < nproc; c++) {
        size_t got = 0;
        ssize_t k;
        while (got < sizeof r && (k = read(fd[c][0], (char *)&r + got, sizeof r - got)) > 0) got += k;
        if (got != sizeof r) { fprintf(stderr, "worker %d failed\n", c); bad = 1; continue; }
        t.inf += r.inf; t.unres += r.unres; t.total += r.total; t.nclass += r.nclass;
        for (int i = 0; i < NM; i++) {
            t.hist[i] += r.hist[i];
            for (int m = 0; m < 6; m++) t.tm[i][m] += r.tm[i][m];
            for (int d2 = 0; d2 < 2; d2++) {
                if (!t.per[i][d2] && r.per[i][d2]) memcpy(t.pex[i][d2], r.pex[i][d2], sizeof t.pex[i][d2]);
                t.per[i][d2] += r.per[i][d2];
            }
            for (int e = 0; e < r.nex[i] && t.nex[i] < 3; e++) memcpy(t.ex[i][t.nex[i]++], r.ex[i][e], sizeof t.ex[i][0]);
        }
    }
    while (wait(NULL) > 0) ;
    if (bad) return 1;

    u64 expect = 1ULL << (2 * D * D);
    int Tmax = 0, pmax = 0;
    printf("d = %d: %llu pairs (H,V); %llu H-classes x %d V; %s; nmax = %d\n", D, t.total, t.nclass, 1 << (D * D),
           sym ? "H reduced by S_d x transpose, orbit-weighted" : "no symmetry reduction", nmax);
    if (t.total != expect) { printf("ERROR: total != 2^(2 d^2) = %llu\n", expect); return 1; }
    printf("  T = infinity (torus certificate)   %12llu\n", t.inf);
    for (int i = 1; i < NM; i++) if (t.hist[i]) { printf("  T = %d %31s%12llu\n", i, "", t.hist[i]); Tmax = i; }
    printf("  UNRESOLVED %24s%12llu\n", "", t.unres);
    printf("  max finite T = %d, attained by %llu pairs; classical cutoff = %d%s\n", Tmax, t.hist[Tmax], Tmax + 1,
           t.unres ? "  (LOWER BOUND ONLY: unresolved instances)" : "  (exact: nothing unresolved)");
    for (int e = 0; e < t.nex[Tmax]; e++) {
        printf("  extremal instance %d: ", e + 1); show("H", t.ex[Tmax][e][0]); printf("  "); show("V", t.ex[Tmax][e][1]);
        int c[2] = {chain(t.ex[Tmax][e][0]), chain(t.ex[Tmax][e][1])};
        printf("  [1D values: T(H,all) = ");
        if (c[0] == MINF) printf("inf"); else printf("%d", c[0]);
        printf(", T(all,V) = ");
        if (c[1] == MINF) printf("inf"); else printf("%d", c[1]);
        printf("]\n");
    }
    printf("  finite T versus the 1D bound m = min(T(H,all), T(all,V))  (rows T, columns m = 1,2,3,4,inf):\n");
    u64 g2 = 0, forcedmax = 0;
    for (int i = 1; i <= Tmax; i++) {     /* column MINF is m = infinity, never equal to a finite T */
        u64 strict = 0, forced = i < MINF ? t.tm[i][i] : 0;
        printf("    T = %d:", i);
        for (int m = 1; m <= MINF; m++) { printf(" %11llu", t.tm[i][m]); if (m == MINF || m > i) strict += t.tm[i][m]; }
        printf("   | T < m (genuinely 2D): %llu, T = m (forced by one direction): %llu\n", strict, forced);
        g2 += strict; forcedmax = forced;
    }
    printf("  genuinely two-dimensional obstructions (finite T < m), all T: %llu\n", g2);
    printf("  extremal class T = %d: finiteness forced by one direction alone (T = m)? %s: %llu of %llu pairs have T = m\n", Tmax,
           forcedmax == t.hist[Tmax] ? "YES for ALL pairs" : forcedmax ? "NOT for all pairs" : "NO, for NO pair (all genuinely 2D)",
           forcedmax, t.hist[Tmax]);
    printf("  T = infinity certificates by minimal period n = min(horizontal, vertical); 'h' = horizontal period n works,\n"
           "  'v' = only the vertical period n works:\n");
    for (int i = 1; i < NM; i++) if (t.per[i][0] + t.per[i][1]) {
        printf("    n = %d: h %12llu  v %12llu\n", i, t.per[i][0], t.per[i][1]);
        pmax = i;
    }
    printf("  max period needed = %d", pmax);
    for (int d2 = 0; d2 < 2; d2++) if (t.per[pmax][d2]) {
        printf("; e.g. (%c) ", d2 ? 'v' : 'h'); show("H", t.pex[pmax][d2][0]); printf(" "); show("V", t.pex[pmax][d2][1]);
    }
    printf("\n");
    return 0;
}
