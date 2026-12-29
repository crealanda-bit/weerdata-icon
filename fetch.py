# ICON Global (13 km, Deutscher Wetterdienst), zelfde formaat als GFS en GEM.
import calendar, json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import eccodes as ec
from scipy.spatial import cKDTree

SITE = os.environ.get("SITE", "")
VERSIE = 2
LEEG = -32768
BASIS = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p"
# zelfde rasters als GFS: (noord, zuid, west, oost, stap in graden)
GEBIEDEN = {"groot": (80, 20, -80, 40, 1.0), "benelux": (55, 48, 1, 10, 0.25)}

# sleutel: (naam bij DWD, drukvlak in Pa)
VELDEN = {
    "msl": ("PMSL", None), "gh500": ("FI", 50000),
    "t2m": ("T_2M", None), "d2m": ("TD_2M", None), "tp": ("TOT_PREC", None),
    "u10": ("U_10M", None), "v10": ("V_10M", None), "stoot": ("VMAX_10M", None),
    "tcc": ("CLCT", None), "cape": ("CAPE_ML", None), "pwat": ("TQV", None),
    "t850": ("T", 85000), "u300": ("U", 30000), "v300": ("V", 30000),
}

# naam: (titel, eenheid, schaal, benodigde velden)
PARAMETERS = {
    "temperatuur": ("Temperatuur", "°C", 10, ["t2m"]),
    "dauwpunt": ("Dauwpunt", "°C", 10, ["d2m"]),
    "neerslag": ("Neerslag per tijdstap", "mm", 10, ["tp"]),
    "wind": ("Wind", "km/u", 10, ["u10", "v10"]),
    "windrichting": ("Windrichting", "°", 1, ["u10", "v10"]),
    "windstoten": ("Windstoten", "km/u", 10, ["stoot"]),
    "bewolking": ("Bewolking", "%", 1, ["tcc"]),
    "onweer": ("Onweersenergie (CAPE)", "J/kg", 1, ["cape"]),
    "vocht": ("Vocht in de lucht", "mm", 10, ["pwat"]),
    "temp850": ("Temperatuur op 1,5 km", "°C", 10, ["t850"]),
    "straalstroom": ("Straalstroom", "km/u", 10, ["u300", "v300"]),
}


# polair- en vortexkaart: heel rond, 90 t/m 10 graden N (om de 5), lengte om de 15
P_LAT = list(range(90, 9, -5))
P_LON = list(range(0, 360, 15))
P_VELDEN = [("msl", None), ("gh", 500), ("gh", 100), ("gh", 50)]


def schrijf_pool(velden, stappen):
    """velden: {(code, vlak, stap): raster}. Geeft de stappen die compleet zijn."""
    os.makedirs("site/pool", exist_ok=True)
    klaar = []
    for s in stappen:
        if all((c, v, s) in velden for c, v in P_VELDEN):
            delen = [velden[(c, v, s)] / (10 if c == "msl" else 1) for c, v in P_VELDEN]
            with open(f"site/pool/{s:03d}.bin", "wb") as f:
                f.write(b"".join(int16(d) for d in delen))
            klaar.append(s)
    return klaar


P_EXTRA = {"gh100": ("FI", 10000), "gh50": ("FI", 5000)}
P_NAAM = {"msl": ("msl", None), "gh500": ("gh", 500),
          "gh100": ("gh", 100), "gh50": ("gh", 50)}


def get(url):
    for poging in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "weerdata-icon"})
            return urllib.request.urlopen(req, timeout=60).read()
        except Exception as e:
            if poging == 2 or getattr(e, "code", 0) == 404:
                raise
            time.sleep(5 * (poging + 1))


def url(t, s, veld, vlak=None):
    run = time.strftime("%Y-%m-%dT%H%%3A00", time.gmtime(t))
    laag = f"/lvt1/100/lv1/{vlak}" if vlak else ""
    return f"{BASIS}/{veld}{laag}/r/{run}/s/PT{s:03d}H00M.grib2"


def bestaat(u):
    try:
        req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": "weerdata-icon"})
        urllib.request.urlopen(req, timeout=30).close()
        return True
    except Exception:
        return False


def nieuwste():
    """Nieuwste run en de stappen die compleet online staan."""
    nu = int(time.time()) // 21600 * 21600
    for t in range(nu, nu - 5 * 21600, -21600):
        eind = 180 if time.gmtime(t).tm_hour in (0, 12) else 120
        alle = list(range(0, eind + 1, 3))

        def compleet(s):
            return all(bestaat(url(t, s, *v)) for v in VELDEN.values())

        if not compleet(6):
            continue
        laag, hoog = alle.index(6), len(alle) - 1
        while laag < hoog:
            mid = (laag + hoog + 1) // 2
            if compleet(alle[mid]):
                laag = mid
            else:
                hoog = mid - 1
        return t, alle[:laag + 1]
    raise SystemExit("Geen complete ICON-run gevonden")


def lees(data):
    g = ec.codes_new_from_message(data)
    ec.codes_set(g, "missingValue", 1e30)
    w = ec.codes_get_values(g)
    ec.codes_release(g)
    return np.where(w > 1e29, np.nan, w)


def bol(lat, lon):
    a, b = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)


def punten(t):
    """ICON rekent op driehoekjes: per kaartpunt de dichtstbijzijnde zoeken."""
    lat, lon = lees(get(url(t, 0, "CLAT"))), lees(get(url(t, 0, "CLON")))
    if np.abs(lat).max() < 1.6:  # radialen
        lat, lon = np.degrees(lat), np.degrees(lon)
    boom = cKDTree(bol(lat, lon))
    uit = {}
    for naam, (n, z, west, oost, stap_) in GEBIEDEN.items():
        y = np.arange(n, z - stap_ / 2, -stap_)
        x = np.arange(west, oost + stap_ / 2, stap_)
        uit[naam] = boom.query(bol(*np.meshgrid(y, x, indexing="ij")))[1]
    y, x = np.meshgrid(P_LAT, P_LON, indexing="ij")
    uit["pool"] = boom.query(bol(y, x))[1]
    return uit


def stap(t, idx, s):
    uit = {}
    extra = P_EXTRA if s % 12 == 0 else {}
    for sleutel, v in {**VELDEN, **extra}.items():
        try:
            w = lees(get(url(t, s, *v)))
        except Exception as e:
            print("Mist:", sleutel, s, e, flush=True)
            continue
        if sleutel.startswith("gh"):
            w = w / 9.80665  # geopotentiaal naar meters
        uit[sleutel] = {g: w[i].astype("float32") for g, i in idx.items()}
    print("stap", s, flush=True)
    return uit


def int16(waarden):
    w = np.where(np.isfinite(waarden), np.round(waarden), LEEG)
    return np.clip(w, LEEG, 32767).astype("<i2").tobytes()


def reken(p, v):
    if p in ("temperatuur", "dauwpunt", "temp850"):
        return v[0] - 273.15
    if p in ("wind", "straalstroom"):
        return np.hypot(v[0], v[1]) * 3.6
    if p == "windrichting":
        return (270 - np.degrees(np.arctan2(v[1], v[0]))) % 360
    if p == "windstoten":
        return v[0] * 3.6
    if p == "neerslag":  # opgeteld vanaf de start van de run
        return np.maximum(np.diff(v[0], axis=0, prepend=v[0][:1]), 0)
    return v[0]


def vul_aan(oud, naam, stappen, klaar):
    """Stappen die nog niet binnen zijn komen uit de vorige run (van de eigen site)."""
    def tijd(r):
        return calendar.timegm(time.strptime(r[:13], "%Y-%m-%dT%H"))

    verschil = (tijd(naam) - tijd(oud["run"])) // 3600
    runs = oud.get("runs") or [oud["run"]] * len(oud["stappen"])
    kandidaten = [(h - verschil, h, r) for h, r in zip(oud["stappen"], runs)
                  if h - verschil > stappen[-1]]

    def paden(h):
        return [f"{h:03d}.bin"] + [f"d/{g}/{p}/{h:03d}.bin"
                                   for g in GEBIEDEN for p in klaar]

    def download(k):
        try:
            return k, [get(f"{SITE}/{p}?v={oud['binnen']}") for p in paden(k[1])]
        except Exception:
            return k, None

    alle, alle_runs, vorige = list(stappen), [naam] * len(stappen), stappen[-1]
    with ThreadPoolExecutor(8) as pool:
        for (nieuw, was, r), inhoud in pool.map(download, kandidaten):
            if inhoud is None:
                continue
            i = oud["stappen"].index(was)
            oude_duur = was - oud["stappen"][i - 1] if i else nieuw - vorige
            for pad, data in zip(paden(nieuw), inhoud):
                if "/neerslag/" in pad:
                    w = np.frombuffer(data, "<i2").astype("float32")
                    w[w == LEEG] = np.nan
                    data = int16(w * (nieuw - vorige) / oude_duur)
                os.makedirs(os.path.dirname("site/" + pad), exist_ok=True)
                with open("site/" + pad, "wb") as f:
                    f.write(data)
            alle.append(nieuw)
            alle_runs.append(r)
            vorige = nieuw
    return alle, alle_runs


def main():
    t, stappen = nieuwste()
    namen = VELDEN
    naam = time.strftime("%Y-%m-%dT%H:00Z", time.gmtime(t))
    eerste, vorig = None, None
    try:
        oud = json.loads(get(f"{SITE}/index.json?t={int(time.time())}"))
        if oud.get("versie") == VERSIE:
            vorig = oud
        if oud["run"] == naam:
            eerste = oud.get("eerste", oud.get("binnen"))
            if oud.get("versie") == VERSIE and oud.get("nieuw", 0) >= len(stappen):
                print("Geen nieuwe run:", naam)
                return False
    except Exception as e:
        print("Nog geen eerdere gegevens:", e)

    idx = punten(t)
    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(lambda s: stap(t, idx, s), stappen))

    def vorm(g):
        return data[1]["t2m"][g].shape

    def reeks(sleutel, g):
        leeg = np.full(vorm(g), np.nan, "float32")
        w = np.stack([d[sleutel][g] if sleutel in d else leeg for d in data])
        if sleutel == "tp":
            w[0] = 0
        return w

    # geen dauwpunt maar wel het verschil met de temperatuur? dan zelf rekenen
    if "d2m" not in namen and "dd2m" in namen:
        for d in data:
            if "dd2m" in d and "t2m" in d:
                d["d2m"] = {g: d["t2m"][g] - d["dd2m"][g] for g in GEBIEDEN}

    def schrijf(map_, i, inhoud):
        os.makedirs(map_, exist_ok=True)
        with open(f"{map_}/{stappen[i]:03d}.bin", "wb") as f:
            f.write(inhoud)

    msl, gh = reeks("msl", "groot"), reeks("gh500", "groot")
    if np.isnan(msl).any() or np.isnan(gh).any():
        raise SystemExit("drukkaart is niet compleet")
    for i in range(len(stappen)):
        schrijf("site", i, int16(msl[i] / 10) + int16(gh[i]))

    klaar = {}
    for p, (titel, eenheid, schaal, nodig) in PARAMETERS.items():
        if not all(c in data[1] for c in nodig):
            print("Overgeslagen:", p)
            continue
        for g in GEBIEDEN:
            w = reken(p, [reeks(c, g) for c in nodig])
            for i in range(len(stappen)):
                schrijf(f"site/d/{g}/{p}", i, int16(w[i] * schaal))
        klaar[p] = dict(titel=titel, eenheid=eenheid, schaal=schaal)

    gebieden = {g: dict(lat=[n, z], lon=[w, o], ny=vorm(g)[0], nx=vorm(g)[1])
                for g, (n, z, w, o, _) in GEBIEDEN.items()}
    alle_stappen, runs = list(stappen), [naam] * len(stappen)
    if vorig:
        alle_stappen, runs = vul_aan(vorig, naam, stappen, klaar)
    binnen = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
    info = dict(run=naam, binnen=binnen, eerste=eerste or binnen, versie=VERSIE,
                stappen=alle_stappen, runs=runs, nieuw=len(stappen),
                **gebieden["groot"], gebieden=gebieden, parameters=klaar)
    wil = [s for s in stappen if s % 12 == 0 and s <= 240]
    velden = {(*P_NAAM[k], s): v["pool"] for s, d in zip(stappen, data)
              for k, v in d.items() if k in P_NAAM}
    info["pool"] = dict(stappen=schrijf_pool(velden, wil))
    with open("site/index.json", "w") as f:
        json.dump(info, f, ensure_ascii=False)
    print("Klaar:", naam, len(klaar), "parameters:", ", ".join(klaar))
    return True


if __name__ == "__main__":
    nieuw = main()
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
        f.write(f"nieuw={'ja' if nieuw else 'nee'}\n")
