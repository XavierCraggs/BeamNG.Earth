import os, sys, json, math, pickle
_here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(_here, "..", "..", "server"), os.path.join(_here, "..")]
from fetch_country_bounds import Fetcher
import overture, fetch_country_bounds as _f
_o=_f.Fetcher.get
def _g(self,url,*a,**k):
    url=url.replace("https://overturemapswestus2.blob.core.windows.net/","https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/")
    return _o(self,url,*a,**k)
_f.Fetcher.get=_g
SUBS = {
 "paddington_qld": (-27.459, 153.002), "stafford_qld": (-27.412, 153.010), "aspley_qld": (-27.360, 153.020),
 "north_lakes_qld": (-27.235, 153.020), "paddington_nsw": (-33.884, 151.229), "haberfield_nsw": (-33.880, 151.139),
 "lalor_park_nsw": (-33.760, 150.931), "kellyville_ridge_nsw": (-33.698, 150.921), "doncaster_vic": (-37.785, 145.125),
 "yeppoon_qld": (-23.128, 150.742),
 "springfield_lakes_qld": (-27.668, 152.925), "sunnybank_qld": (-27.578, 153.058), "fitzroy_vic": (-37.799, 144.978),
 "tarneit_vic": (-37.840, 144.680), "glenroy_vic": (-37.705, 144.920), "castle_hill_nsw": (-33.735, 151.005),
 "ashgrove_qld": (-27.444, 152.987), "zillmere_qld": (-27.358, 153.040), "oran_park_nsw": (-34.005, 150.740),
 "ringwood_north_vic": (-37.790, 145.240), "norwood_sa": (-34.921, 138.630), "ellenbrook_wa": (-31.780, 115.970), "new_farm_qld": (-27.467, 153.048), "west_end_qld": (-27.481, 153.006)}
class Cell:
    def __init__(s, b): s.b = b
    def bounds(s): return s.b
r = overture.Reader(os.path.join(_here, "data", "cache"), Fetcher())
for name in (sys.argv[1:] or SUBS):
    lat, lon = SUBS[name]; d = 0.6/111; dl = d/math.cos(math.radians(lat))
    c = Cell((lon-dl, lat-d, lon+dl, lat+d))
    out = {"lat": lat, "lon": lon}
    for layer in ("buildings", "roads"):
        f, _ = r.query(layer, c)
        out[layer] = f
    pickle.dump(out, open(os.path.join(_here, "data", f"{name}.pkl"), "wb"))
    print(name, {k: len(v.attrs.get("cx", [])) for k, v in out.items() if k in ("buildings", "roads")}, flush=True)
r.close()
