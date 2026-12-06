import sys, collections, math
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..", "server"))
import feats, streets2, au_era_proto as E
EXPECT = {"paddington_qld": ("QLD", {"queenslander"}), "stafford_qld": ("QLD", {"postwar_highset"}),
 "aspley_qld": ("QLD", {"brick_veneer", "project"}), "north_lakes_qld": ("QLD", {"estate"}),
 "paddington_nsw": ("NSW", {"terrace"}), "haberfield_nsw": ("NSW", {"federation"}), "lalor_park_nsw": ("NSW", {"postwar"}),
 "kellyville_ridge_nsw": ("NSW", {"estate"}), "doncaster_vic": ("VIC", {"brick_veneer"}),
 "yeppoon_qld": ("QLD", None)}
HOLD = {"springfield_lakes_qld": ("QLD", {"estate"}), "sunnybank_qld": ("QLD", {"brick_veneer"}), "fitzroy_vic": ("VIC", {"terrace"}),
 "tarneit_vic": ("VIC", {"estate"}), "glenroy_vic": ("VIC", {"postwar"}), "castle_hill_nsw": ("NSW", {"project"})}
BLIND = {"ashgrove_qld": ("QLD", {"queenslander"}), "zillmere_qld": ("QLD", {"postwar_highset"}),
 "oran_park_nsw": ("NSW", {"estate"}), "ringwood_north_vic": ("VIC", {"brick_veneer"}),
 "norwood_sa": ("SA", {"victorian_cottage", "federation", "terrace"}), "ellenbrook_wa": ("WA", {"estate", "project"})}
if "hold" in sys.argv: EXPECT = HOLD
if "blind" in sys.argv: EXPECT = BLIND
ok = 0; rows = []
for name, (st, exp) in EXPECT.items():
    lat0, lon0, houses, roads = feats.load(name)
    allr = [r for _, r in houses]; hs = feats.house_feats(houses)
    idx = {id(r): j for j, r in enumerate(allr)}
    for h in hs: h["j"] = idx[id(h["ring"])]
    hs = [h for h in hs if np.hypot(*h["c"]) < 500]
    for h, g in zip(hs, feats.gaps(hs, allr)): h["gap"] = g
    g = streets2.graph(roads)
    memo = {}
    def turn_at(c):
        k = (round(c[0] / 50), round(c[1] / 50))
        if k not in memo: memo[k] = streets2.local(*g, np.array(k) * 50.0, 300)[0]
        return memo[k]
    E.classify(hs, lat0, lon0, st, turn_at)
    cnt = collections.Counter(h["family"] for h in hs); n = len(hs)
    top = cnt.most_common(1)[0][0]
    good = exp is None or top in exp; ok += exp is not None and good
    mix = ", ".join(f"{f} {100*c/n:.0f}%" for f, c in cnt.most_common(4))
    rows.append((name, st, "/".join(sorted(exp)) if exp else "mixed", mix, "PASS" if good else "FAIL", f"d'{np.median([h['dn'] for h in hs]):.2f} A{np.median([h['nA'] for h in hs]):.0f} gap{np.median([h['nG'] for h in hs]):.1f} turn{np.median([h['t'] for h in hs]):.0f}"))
    print(rows[-1], flush=True)
print("pass", ok, "/", sum(e is not None for _, e in EXPECT.values()))
