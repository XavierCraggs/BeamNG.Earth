import sys, os, collections, math, pickle, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "server"))
import au_era
SETS = {
 "calib": {"paddington_qld": ("QLD", {"queenslander"}), "stafford_qld": ("QLD", {"postwar_highset"}),
  "aspley_qld": ("QLD", {"brick_veneer", "project"}), "north_lakes_qld": ("QLD", {"estate"}),
  "paddington_nsw": ("NSW", {"terrace"}), "haberfield_nsw": ("NSW", {"federation"}), "lalor_park_nsw": ("NSW", {"postwar"}),
  "kellyville_ridge_nsw": ("NSW", {"estate"}), "doncaster_vic": ("VIC", {"brick_veneer"}), "yeppoon_qld": ("QLD", None)},
 "hold": {"springfield_lakes_qld": ("QLD", {"estate"}), "sunnybank_qld": ("QLD", {"brick_veneer"}), "fitzroy_vic": ("VIC", {"terrace"}),
  "tarneit_vic": ("VIC", {"estate"}), "glenroy_vic": ("VIC", {"postwar"}), "castle_hill_nsw": ("NSW", {"project"})},
 "blind": {"ashgrove_qld": ("QLD", {"queenslander"}), "zillmere_qld": ("QLD", {"postwar_highset"}),
  "oran_park_nsw": ("NSW", {"estate"}), "ringwood_north_vic": ("VIC", {"brick_veneer"}),
  "norwood_sa": ("SA", {"victorian_cottage", "federation", "terrace"}), "ellenbrook_wa": ("WA", {"estate", "project"})}}
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
tot = 0; n_ok = 0
for set_name in (sys.argv[1:] or SETS):
    for name, (st, exp) in SETS[set_name].items():
        d = pickle.load(open(f"{DATA}/{name}.pkl", "rb"))
        bf, rf = d["buildings"], d["roads"]
        t0 = time.perf_counter(); res = au_era.of_layer(bf, rf, st); dt = time.perf_counter() - t0
        lat0, lon0 = d["lat"], d["lon"]
        cnt = collections.Counter()
        for i, r in enumerate(res):
            if r is None: continue
            x = (bf.attrs["cx"][i] - lon0) * 111320 * math.cos(math.radians(lat0)); y = (bf.attrs["cy"][i] - lat0) * 110540
            if math.hypot(x, y) < 500: cnt[r[1]] += 1
        m = sum(cnt.values()); top = cnt.most_common(1)[0][0]
        good = exp is None or top in exp
        if exp is not None: tot += 1; n_ok += good
        print(f"{set_name:5s} {name:22s} {'PASS' if good else 'FAIL'} {dt*1000:5.0f} ms  " +
              ", ".join(f"{f} {100*c/m:.0f}%" for f, c in cnt.most_common(4)), flush=True)
print("pass", n_ok, "/", tot)
