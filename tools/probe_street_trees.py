"""Checks every council tree source (server/streettrees.SOURCES) from this machine: one cell at the source's middle,
fetched as the generator fetches it, and a short line each: how many trees, which fields the botanical name / height /
girth / crown came from, the AU species groups they take, and how long the request took. A source that fails prints
its error; --find <words> lists CKAN datasets (data.gov.au, data.nsw.gov.au, data.sa.gov.au, data.qld.gov.au,
catalogue.data.wa.gov.au) and their resource URLs, to fix a moved endpoint.

    python tools/probe_street_trees.py [--only act,melbourne] [--find "street trees gold coast"]
"""
import argparse
import collections
import json
import math
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import netfetch  # noqa: E402
import streettrees as st  # noqa: E402

CKAN = ("https://data.gov.au/data", "https://data.nsw.gov.au/data", "https://data.sa.gov.au/data",
        "https://www.data.qld.gov.au", "https://catalogue.data.wa.gov.au")


# each source's city centre (a box's middle can be bush: the ACT's is south of Tuggeranong)
CENTRE = {"act": (-35.281, 149.129), "melbourne": (-37.814, 144.963), "sydney": (-33.870, 151.207),
          "adelaide": (-34.925, 138.600), "perth": (-31.953, 115.857), "goldcoast": (-28.002, 153.430)}


def mid_cell(src, z=14):
    lat, lon = CENTRE.get(src.name, ((src.box[0] + src.box[1]) / 2, (src.box[2] + src.box[3]) / 2))
    n = 2 ** z
    lr = math.radians(lat)
    return int((lon + 180.0) / 360.0 * n), int((1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n)


def probe(src, net, tmp):
    x, y = mid_cell(src)
    box = st.cell_box(x, y, 14)
    t0 = time.perf_counter()
    try:
        if src.kind == "file":
            a = st._clip(st.fetch_box(src, None, net), box)
        else:
            url = st.query_urls(src, box)
            doc = json.loads(net.get(url, kind="demand").body.decode("utf-8"))
            recs = st._geojson_records(doc)
            keys = sorted(recs[0][2].keys()) if recs else []
            a = st._rows(src, recs)
            print(f"  fields: {', '.join(keys)[:400]}")
    except Exception as e:
        print(f"{src.name:10s} FAILED {type(e).__name__}: {str(e)[:200]}")
        return
    dt = time.perf_counter() - t0
    n = len(a["lon"])
    named = int((a["name"] != "").sum()) if n else 0
    import fast
    groups = collections.Counter()
    if n:
        import natural
        fast.require(680, "probe")
        tags = [st.tree_tags(str(v)) for v in a["name"]]
        slot = natural.require().natural_tree_info(tags, True)[0]
        for s in slot:
            groups[natural.AU_GROUP.get(natural.AU_SPECIES[s], natural.AU_SPECIES[s]) if s < 20 else "?"] += 1
    fin = lambda k: int(sum(1 for v in a[k] if v == v))     # noqa: E731
    print(f"{src.name:10s} ok {n} trees in cell {x},{y} ({dt:.2f} s), named {named}, height {fin('height')}, "
          f"dbh {fin('dbh')}, crown {fin('crown')}; groups {dict(groups.most_common(6))}; "
          f"e.g. {sorted(set(a['name'][:200]))[:4]}")


def find(words, net):
    from urllib.parse import quote
    for base in CKAN:
        try:
            doc = json.loads(net.get(f"{base}/api/3/action/package_search?q={quote(words)}&rows=15",
                                     kind="demand").body)
        except Exception as e:
            print(f"{base}: {type(e).__name__}")
            continue
        for p in doc.get("result", {}).get("results", []):
            org = (p.get("organization") or {}).get("title", "")
            print(f"{base} | {p.get('name')} | {org} | {p.get('license_id')}")
            for r in p.get("resources", [])[:6]:
                print(f"    {r.get('format')}: {r.get('url')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--find", default="")
    args = ap.parse_args()
    net = netfetch.Fetcher()
    if args.find:
        find(args.find, net)
        return
    only = set(filter(None, args.only.split(",")))
    with tempfile.TemporaryDirectory() as tmp:
        for src in st.SOURCES:
            if not only or src.name in only:
                probe(src, net, tmp)


if __name__ == "__main__":
    main()
