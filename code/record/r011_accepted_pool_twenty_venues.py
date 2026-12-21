# Record of the analysis, cell 11 of the notebook (2026-12-18 17:45 UTC+1).
# Papers accepted at twenty venues in 2021-2026 (Paper Copilot lists).
# Reads: public sources.  Writes: accepted_pool.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, pickle, collections, time
D = "/home/claude/data/paperlists"; CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
VEN = ["icml", "nips", "iclr", "aaai", "aistats", "uai", "cvpr", "iccv", "eccv", "acl", "emnlp", "naacl", "kdd", "www", "ijcai", "corl", "colt", "acmmm", "wacv", "colm"]
BAD = ("reject", "withdraw", "desk", "active", "unknown")
t0 = time.time(); POOL = []; summ = []
for v in VEN:
    for y in range(2021, 2027):
        f = f"{D}/repo/{v}/{v}{y}.json"
        if v == "iclr" and y in (2025, 2026): f = f"{D}/iclr{y}_lfs.json"
        if v == "nips" and y == 2026: f = f"{D}/nips2026_lfs.json"
        if not os.path.exists(f): continue
        try:
            data = json.load(open(f, encoding="utf-8"))
        except Exception as e:
            summ.append((v, y, "no legible", 0, 0, 0)); continue
        n_acc = n_abs = n_au = 0
        for p in data:
            st = (p.get("status") or "").lower()
            if any(b in st for b in BAD): continue
            if v == "iclr" and ("workshop" in st or "iclr 2026" in st or st in ("ai&pde poster", "lla 2026 poster")): continue
            t = p.get("title") or ""; a = p.get("abstract") or ""
            au = {x.strip().lower() for x in (p.get("author") or "").replace(",", ";").split(";") if x.strip()}
            n_acc += 1; n_abs += len(a) > 200; n_au += bool(au)
            POOL.append(dict(venue=v, year=y, id=p.get("id"), title=t, abstract=a, authors=au, status=p.get("status") or ""))
        summ.append((v, y, "ok", n_acc, n_abs, n_au))
import pandas as pd
S = pd.DataFrame(summ, columns=["congreso", "año", "lectura", "aceptados", "con_resumen", "con_autores"])
print(S.pivot_table(index="congreso", columns="año", values="aceptados", aggfunc="sum", fill_value=0).to_string())
print("\ncon resumen (>200 caracteres), por congreso:"); print(S.groupby("congreso")[["aceptados", "con_resumen", "con_autores"]].sum().to_string())
print("total en la lista:", len(POOL), f"({time.time()-t0:.0f} s)")
pickle.dump(POOL, open(os.path.join(CACHE, "accepted_pool.pkl"), "wb"), protocol=4)
