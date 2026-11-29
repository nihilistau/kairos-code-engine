"""Pass-to-pass expert overlap on a looped MoE, plus the LRU/Belady replay (2026-11-28).

Reads a moe_trace.exe trace (R <tok> <P|D> <slot> <ids>) from an inkling2_loop model and
answers three questions:
  1. within ONE token, how much do passes 1/2/3 of the same physical layer share experts?
  2. how does that compare with adjacent-token same-layer reuse (Gemma-4-26B: 0.432)?
  3. what do LRU and Belady do with it at 4/5/6 GB, keyed by PHYSICAL expert (the passes
     share weights, so a pass-2 access of an expert pass 1 just used is a hit)?

Controls, because a high overlap can be nothing but expert popularity:
  * uniform chance: k*k/E / k = k/E  (8 of 128 -> 0.0625)
  * popularity control: pass 1 of token t vs pass 2 of a DIFFERENT random decode token, same
    physical layer. Within-token overlap minus this is what the loop itself buys.

usage: python loop_overlap.py <trace> <model.gguf> [--gemma-slot-bytes 3345408]
"""
import sys, random, heapq
from collections import OrderedDict, defaultdict

trace, gguf_path = sys.argv[1], sys.argv[2]

# ── geometry from the GGUF ───────────────────────────────────────────────────
from gguf import GGUFReader
r = GGUFReader(gguf_path)
def kv(k):
    return r.fields[k].contents()
arch = kv("general.architecture")
NP = int(kv(f"{arch}.block_count"))
LS, LE, NPASS = int(kv(f"{arch}.loop.start")), int(kv(f"{arch}.loop.end")), int(kv(f"{arch}.loop.count"))
E = int(kv(f"{arch}.expert_count")); K = int(kv(f"{arch}.expert_used_count"))
CORE = LE - LS
NSLOT = NP + (NPASS - 1) * CORE
exp_bytes = defaultdict(int)   # physical layer -> bytes of ONE expert (all its exps tensors / E)
for t in r.tensors:
    if t.name.startswith("blk.") and "_exps." in t.name:
        exp_bytes[int(t.name.split(".")[1])] += int(t.n_bytes) // E
SLOT_B = sum(exp_bytes.values()) / len(exp_bytes)

def phys(s):        # llama_model_inkling2_loop::layer_phys
    return s if s < NP else LS + (s - NP) % CORE
def pass_of(s):
    return 0 if s < NP else 1 + (s - NP) // CORE
def slot_of(p, k):  # physical core layer p, pass k (0-based) -> graph slot
    return p if k == 0 else NP + (k - 1) * CORE + (p - LS)
# graph execution order within one token
ORDER = list(range(LS)) + [slot_of(p, k) for k in range(NPASS) for p in range(LS, LE)] + list(range(LE, NP))
assert sorted(ORDER) == list(range(NSLOT))

# ── read decode rows ─────────────────────────────────────────────────────────
dec = defaultdict(dict)
with open(trace, "rb") as f:
    for raw in f:
        p = raw.split()
        if len(p) != 5 or p[0] != b"R" or p[2] != b"D":
            continue
        dec[int(p[1])][int(p[3])] = [int(x) for x in p[4].split(b",")]
toks = [dec[t] for t in sorted(dec) if len(dec[t]) == NSLOT]
N = len(toks)
print(f"{arch}: {NP} physical layers, loop [{LS},{LE}) x{NPASS} -> {NSLOT} slots, {E} experts top-{K}")
print(f"one expert = {SLOT_B/1e6:.3f} MB avg (min {min(exp_bytes.values())/1e6:.3f}, max {max(exp_bytes.values())/1e6:.3f})")
print(f"decode tokens with all {NSLOT} slots: {N}  (dropped {len(dec)-N})")
if N < 10:
    sys.exit("too few decode tokens")

def ov(a, b):
    return len(set(a) & set(b)) / K

# ── 1. within-token pass-to-pass overlap, physical core layers ──────────────
print(f"\n## 1. within-token overlap, physical layers {LS}-{LE-1}  (chance = {K/E:.4f})")
pairs = [(0, 1), (1, 2), (0, 2)]
rng = random.Random(0)
hdr = "layer  " + "  ".join(f"p{a+1}-p{b+1}" for a, b in pairs) + "   ctrl p1-p2'   distinct/" + str(K * NPASS)
print(hdr)
tot = defaultdict(list); ctl_all = []; dist_all = []
for p in range(LS, LE):
    row = {}
    for a, b in pairs:
        v = [ov(t[slot_of(p, a)], t[slot_of(p, b)]) for t in toks]
        row[(a, b)] = sum(v) / N; tot[(a, b)] += v
    ctl = [ov(toks[i][slot_of(p, 0)], toks[rng.randrange(N)][slot_of(p, 1)]) for i in range(N)]
    ctl_all += ctl
    d = [len(set().union(*(t[slot_of(p, k)] for k in range(NPASS)))) for t in toks]
    dist_all += d
    print(f"{p:>5}  " + "  ".join(f"{row[pr]:>6.3f}" for pr in pairs) + f"   {sum(ctl)/N:>10.3f}   {sum(d)/N:>6.2f}")
print("  all  " + "  ".join(f"{sum(tot[pr])/len(tot[pr]):>6.3f}" for pr in pairs) +
      f"   {sum(ctl_all)/len(ctl_all):>10.3f}   {sum(dist_all)/len(dist_all):>6.2f}")
w12 = sum(tot[(0, 1)]) / len(tot[(0, 1)])
print(f"within-token reuse (1 - distinct/{K*NPASS}): {1 - sum(dist_all)/len(dist_all)/(K*NPASS):.3f}")

# ── 2. adjacent-token same-slot overlap (the Gemma 0.432 statistic) ─────────
print("\n## 2. adjacent-token same-slot overlap (Gemma-4-26B: 0.432)")
adj_by_pass = defaultdict(list); adj_nonloop = []
for a, b in zip(toks, toks[1:]):
    for s in range(NSLOT):
        v = ov(a[s], b[s])
        if LS <= phys(s) < LE: adj_by_pass[pass_of(s) if s >= NP else 0].append(v)
        else: adj_nonloop.append(v)
allv = adj_nonloop + [x for v in adj_by_pass.values() for x in v]
print(f"all slots {sum(allv)/len(allv):.3f}   non-loop layers {sum(adj_nonloop)/len(adj_nonloop):.3f}   " +
      "   ".join(f"core pass {k+1} {sum(v)/len(v):.3f}" for k, v in sorted(adj_by_pass.items())))
# next token's same PHYSICAL layer, any pass: what an expert cache actually sees across tokens
adjp = []
for a, b in zip(toks, toks[1:]):
    for p in range(LS, LE):
        A = set().union(*(a[slot_of(p, k)] for k in range(NPASS)))
        B = b[slot_of(p, 0)]
        adjp.append(len(A & set(B)) / K)
print(f"pass 1 of token t+1 covered by passes 1-{NPASS} of token t (core layers): {sum(adjp)/len(adjp):.3f}")

# ── 3. LRU / Belady replay, physical-expert keys ─────────────────────────────
acc = []
for t in toks:
    for s in ORDER:
        p = phys(s)
        for e in t[s]:
            acc.append(p * E + e)
A_ = len(acc)
nxt = [0] * A_; last = {}; INF = 1 << 60
for i in range(A_ - 1, -1, -1):
    nxt[i] = last.get(acc[i], INF); last[acc[i]] = i
def lru(S):
    c = OrderedDict(); m = 0
    for x in acc:
        if x in c: c.move_to_end(x)
        else:
            m += 1
            if len(c) >= S: c.popitem(last=False)
            c[x] = 1
    return m
def opt(S):
    res = {}; h = []; m = 0
    for i, x in enumerate(acc):
        n = nxt[i]
        if x in res:
            res[x] = n; heapq.heappush(h, (-n, x)); continue
        m += 1
        if len(res) >= S:
            while True:
                nn, y = h[0]
                if y in res and res[y] == -nn: break
                heapq.heappop(h)
            del res[h[0][1]]
        res[x] = n; heapq.heappush(h, (-n, x))
    return m
print(f"\n## 3. replay: {A_} accesses ({A_//N}/token), {len(set(acc))} distinct of {NP*E}; global pool, demand admission")
print(f"{'GB':>3} {'slots':>5} {'resid':>6} | {'LRU':>6} {'OPT':>6} | miss/tok LRU  OPT | MB/tok over PCIe LRU  OPT")
for gb in (4, 5, 6):
    S = int(gb * 1024**3 // SLOT_B)
    ml, mo = lru(S), opt(S)
    print(f"{gb:>3} {S:>5} {S/(NP*E):>6.1%} | {1-ml/A_:>6.3f} {1-mo/A_:>6.3f} | {ml/N:>8.1f} {mo/N:>5.1f} | "
          f"{ml/N*SLOT_B/1e6:>14.1f} {mo/N*SLOT_B/1e6:>5.1f}")
print("Gemma-4-26B (BENCH-2026-09-28, 30 layers x 8 = 240 accesses/token, 3.345 MB/expert):")
for gb, l, o, mt in ((4, .872, .944, None), (5, .918, .966, None), (6, .949, .980, 12.2)):
    ml = (1 - l) * 240; mo = (1 - o) * 240
    print(f"{gb:>3}  LRU {l:.3f} OPT {o:.3f}  miss/tok LRU {ml:.1f} OPT {mo:.1f}  MB/tok LRU {ml*3.345:.1f} OPT {mo*3.345:.1f}")
