"""Work out geosky/people/population_stats.npz from the public surveys. Needed only to change it.

    python tools/population_tables.py DATA geosky/people/population_stats.npz

DATA holds, as downloaded (README, "Sources", says what they are and under what terms):
    ansur2/ANSUR_II_MALE_Public.csv, ansur2/ANSUR_II_FEMALE_Public.csv          https://www.openlab.psu.edu/ansur2/
    nhanes/P_DEMO.xpt, nhanes/P_BMX.xpt                                         https://wwwn.cdc.gov/nchs/nhanes/ (2017 to March 2020)
    elife/elife-60060-data1-v2.xlsx                                             https://doi.org/10.7554/eLife.60060, source data 1 (CC BY 4.0)
    gnm/gnm_head_v3.npz, gnm/identity_decoder_model.npz                         https://github.com/google/GNM, https://huggingface.co/google/gnm-v3
"""
import csv
import html
import json
import os
import re
import struct
import sys
import zipfile
from statistics import NormalDist

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geosky.people import Model, tape, traits  # noqa: E402
from geosky.people.population import GROUPS  # noqa: E402

#: our measure: the column of ANSUR II that is the same thing, or nearly
COLUMNS = {"neck_height": "cervicaleheight", "hip_height": "trochanterionheight", "knee_height": "kneeheightmidpatella", "shoulder_breadth": "biacromialbreadth",
           "upper_arm_length": "shoulderelbowlength", "forearm_length": "radialestylionlength", "chest_girth": "chestcircumference", "waist_girth": "waistcircumference",
           "hip_girth": "buttockcircumference", "waist_breadth": "waistbreadth", "hip_breadth": "hipbreadth", "chest_depth": "chestdepth", "waist_depth": "waistdepth",
           "neck_girth": "neckcircumference", "thigh_girth": "thighcircumference", "calf_girth": "calfcircumference", "ankle_girth": "anklecircumference",
           "upper_arm_girth": "bicepscircumferenceflexed", "forearm_girth": "forearmcircumferenceflexed", "wrist_girth": "wristcircumference", "hand_length": "handlength",
           "hand_breadth": "handbreadth", "foot_length": "footlength", "pupil_distance": "interpupillarybreadth", "head_breadth": "headbreadth", "head_length": "headlength",
           "head_girth": "headcircumference", "cheekbone_breadth": "bizygomaticbreadth", "face_length": "mentonsellionlength", "ear_length": "earlength",
           "buttock_depth": "buttockdepth", "calf_girth": "calfcircumference"}
EAST, SOUTHEAST = {"Korean", "Japanese", "Chinese"}, {"Filipino", "Vietnamese", "Laotian", "Cambodian", "Thai", "Hmong", "Burmese", "Chinese Vietnamese"}
AMERICAS = {"Mexican", "Guatemalan", "Salvadoran", "Honduran", "Peruvian", "Ecuadorian", "Nicaraguan", "Bolivian"}


def sort_of(row) -> list:
    """What a person of ANSUR II said of themselves, as our keys; one person may count for a wide and a narrow one."""
    race, words = row["DODRace"], row["Ethnicity"]
    out = {"1": ["white"], "2": ["black"], "3": ["hispanic"], "4": ["asian"], "5": ["native"], "6": ["pacific"]}.get(race, [])
    out += ["east_asian"] * (words in EAST) + ["southeast_asian"] * (words in SOUTHEAST) + ["south_asian"] * (words in ("East/Asian Indian", "Nepali"))
    out += ["middle_eastern"] * (words == "Arab or Middle Eastern") + ["americas"] * (words in AMERICAS)
    return out


def ansur(folder):
    names, sorts, x, y, sex = list(COLUMNS), [], [], [], []
    for s, tag in enumerate(("FEMALE", "MALE")):
        with open(os.path.join(folder, f"ANSUR_II_{tag}_Public.csv"), encoding="latin-1") as f:
            for r in csv.DictReader(f):
                tall = float(r["stature"])
                x.append([tall, np.log(float(r["weightkg"]) / 10 / (tall / 1000) ** 2)])
                y.append([float(r[c]) for c in COLUMNS.values()])
                sorts.append(sort_of(r))
                sex.append(s)
    x, y, sex = np.array(x), np.array(y), np.array(sex)
    y[:, names.index("pupil_distance")] *= 0.1                                   # given in tenths of a millimeter
    keys = sorted({k for s in sorts for k in s})
    member = np.array([[k in s for k in keys] for s in sorts])
    out = {"names": names, "keys": keys, "center": np.array([[x[sex == s].mean(0)[0], x[sex == s].mean(0)[1]] for s in (0, 1)])}
    at, slope, cov, rest = [], [], [], np.zeros_like(y)
    for s in (0, 1):
        k = sex == s
        races = member[k][:, [keys.index(n) for n in ("white", "black", "hispanic", "asian", "native", "pacific")]].astype(float)
        A = np.column_stack([x[k] - out["center"][s], races, np.ones(k.sum())])
        b = np.linalg.lstsq(A, y[k], rcond=None)[0]                               # slopes within groups, not between them
        slope.append(b[:2])
        flat = y[k] - (x[k] - out["center"][s]) @ b[:2]
        at.append(flat[member[k][:, keys.index("white")]].mean(0))
        rest[k] = flat - at[-1]
        cov.append(np.cov((y[k] - A @ b).T))
    out.update(at=np.array(at), slope=np.array(slope), cov=np.array(cov))
    count = np.array([[(member[:, i] & (sex == s)).sum() for s in (0, 1)] for i in range(len(keys))])
    # the shape of a group against the white one, at the same height and weight; both sexes count alike
    shape = np.array([np.mean([rest[member[:, i] & (sex == s)].mean(0) for s in (0, 1)], 0) for i in range(len(keys))])
    out.update(count=count, shape=shape)
    return out


def xpt(path) -> dict:
    """The number columns of a SAS transport file."""
    with open(path, "rb") as f:
        b = f.read()
    i = b.index(b"HEADER RECORD*******NAMESTR")
    p, n, columns = i + 80, int(b[i + 54:i + 58]), []
    for k in range(n):
        r = b[p + 140 * k:p + 140 * (k + 1)]
        columns.append((r[8:16].decode().strip(), *struct.unpack(">h", r[0:2]), *struct.unpack(">h", r[4:6]), *struct.unpack(">i", r[84:88])))
    data, width = b[b.index(b"HEADER RECORD*******OBS") + 80:], sum(c[2] for c in columns)
    rows = np.frombuffer(data[:len(data) // width * width], np.uint8).reshape(-1, width)
    out = {}
    for name, kind, size, at in columns:
        if kind == 1:
            c = np.zeros((len(rows), 8), np.uint8)
            c[:, :size] = rows[:, at:at + size]
            u = c.copy().view(">u8").ravel().astype(np.uint64)
            part = (u & np.uint64((1 << 56) - 1)).astype(float) / 2.0 ** 56
            x = np.where(u >> np.uint64(63), -1, 1) * part * 16.0 ** (((u >> np.uint64(56)) & np.uint64(127)).astype(int) - 64)
            out[name] = np.where((part == 0) & (c[:, 0] != 0), np.nan, x)
    return out


AGES = np.array([20.0, 30, 40, 50, 60, 70, 80])


def nhanes(folder, soldiers):
    """Height, weight and waist over the years, for women and men: (2, 7) each, for people about 5 years older than AGES."""
    who, body = xpt(os.path.join(folder, "P_DEMO.xpt")), xpt(os.path.join(folder, "P_BMX.xpt"))
    row = {int(s): i for i, s in enumerate(who["SEQN"]) if s == s}
    have = np.array([i for i, s in enumerate(body["SEQN"]) if s == s and int(s) in row])
    there = np.array([row[int(body["SEQN"][i])] for i in have])
    age, sex, race, weight = (who[k][there] for k in ("RIDAGEYR", "RIAGENDR", "RIDRETH3", "WTMECPRP"))
    tall, bmi, waist = (body[k][have] for k in ("BMXHT", "BMXBMI", "BMXWAIST"))
    height, heavy, belly = np.zeros((2, 7)), np.zeros((2, 7)), np.zeros((2, 7))
    i_waist = soldiers["names"].index("waist_girth")
    for s, code in enumerate((2, 1)):
        for a, low in enumerate(AGES):
            k = (sex == code) & (age >= low) & (age < low + 10) & (tall == tall) & (bmi == bmi)
            one = k & (race == 3)                                                 # one group, or migration would count as aging
            height[s, a] = 10 * np.average(tall[one], weights=weight[one])
            heavy[s, a] = np.average(np.log(bmi[k]), weights=weight[k])
            k &= waist == waist
            fit = np.polyfit(np.log(bmi[k]), 10 * waist[k], 1, w=np.sqrt(weight[k]))
            a27 = soldiers["at"][s] + (np.log(27) - soldiers["center"][s][1]) * soldiers["slope"][s][1]
            belly[s, a] = np.polyval(fit, np.log(27)) - a27[i_waist]
        height[s] -= height[s, 1:3].mean()
        height[s, :3] = 0                                                         # 16 mm less for men in their twenties is the sample, not the years
        heavy[s] -= heavy[s, 1:5].mean()
    return {"ages": AGES + 5, "height": height, "heavy": heavy, "belly": belly}


#: Mean height in centimeters of women and men born in 1996, once grown: read off the drawn circles of figures 4 and 5 of NCD Risk Factor Collaboration,
#: A century of trends in adult human height, eLife 5, 2016, e13410. CC BY 4.0.
HEIGHTS = {
    "Netherlands": (168.7, 182.5), "Norway": (165.6, 179.7), "Germany": (165.9, 179.9), "United Kingdom": (164.4, 177.5), "Sweden": (165.7, 179.7),
    "Poland": (164.6, 177.3), "Ukraine": (166.3, 178.5), "Russian Federation": (165.3, 176.5), "Czechia": (168.5, 180.1), "Italy": (164.6, 177.8),
    "Spain": (163.4, 176.6), "Greece": (164.9, 177.3), "Portugal": (163.0, 172.9), "Egypt": (157.3, 166.7), "Turkiye": (160.5, 174.2),
    "Iran": (159.7, 173.6), "Morocco": (157.8, 170.4), "Iraq": (158.7, 170.4), "Algeria": (159.1, 170.1), "India": (152.6, 164.9),
    "Pakistan": (153.8, 166.9), "Bangladesh": (150.8, 163.8), "Sri Lanka": (154.6, 165.7), "Kazakhstan": (159.6, 171.1), "Uzbekistan": (157.8, 169.4),
    "Mongolia": (158.2, 169.1), "Kyrgyzstan": (159.3, 171.2), "China": (159.7, 171.8), "Japan": (158.3, 170.8), "South Korea": (162.3, 174.9),
    "Viet Nam": (153.6, 164.4), "Indonesia": (152.8, 163.6), "Philippines": (149.6, 163.2), "Thailand": (157.9, 169.2), "Nigeria": (156.3, 165.9),
    "Ghana": (157.9, 168.8), "Senegal": (162.5, 173.1), "DR Congo": (155.2, 166.8), "Ethiopia": (155.7, 166.2), "Kenya": (158.2, 169.6),
    "Somalia": (156.1, 166.6), "Rwanda": (154.8, 162.7), "Tanzania": (155.9, 164.8), "South Africa": (158.0, 166.7), "Zambia": (155.8, 166.5),
    "Zimbabwe": (158.2, 168.6), "Botswana": (161.4, 171.6), "Guatemala": (149.4, 163.4), "Peru": (152.9, 165.2), "Bolivia": (153.9, 166.8),
    "Samoa": (162.0, 174.4), "Tonga": (165.5, 176.8), "Fiji": (161.7, 173.9), "Papua New Guinea": (154.9, 163.6)}
#: Mean BMI of adults in 2016 at 25, 35 ... 75 years, women and men: supplementary file 5 of NCD Risk Factor Collaboration, Heterogeneous contributions of
#: change in population distribution of body mass index to change in obesity and underweight, eLife 10, 2021, e60060. CC BY 4.0.
REGIONS = {
    "Central and Eastern Europe": ((23.3, 25.6, 27.7, 29.1, 29.5, 28.7), (24.8, 26.6, 27.7, 28.1, 28.2, 27.7)),
    "Central Asia, Middle East and North Africa": ((25.4, 28.2, 30.0, 30.7, 30.4, 29.0), (24.9, 26.8, 27.7, 27.9, 27.6, 26.9)),
    "East and Southeast Asia": ((22.2, 23.6, 24.5, 24.8, 24.5, 23.6), (22.9, 24.0, 24.6, 24.6, 24.3, 23.7)),
    "High-income Asia Pacific": ((21.0, 21.8, 22.7, 23.4, 23.4, 23.0), (23.2, 24.2, 24.5, 24.5, 24.0, 23.3)),
    "High-income western": ((24.8, 26.4, 27.8, 28.9, 29.2, 28.6), (26.1, 27.7, 28.6, 29.1, 29.0, 28.4)),
    "Latin America and Caribbean": ((25.2, 27.3, 28.7, 29.2, 29.0, 28.0), (25.2, 27.0, 27.7, 27.8, 27.4, 26.6)),
    "Oceania": ((26.2, 27.4, 27.9, 27.8, 26.6, 24.8), (25.2, 26.3, 26.6, 26.5, 25.9, 24.9)),
    "South Asia": ((21.2, 22.6, 23.2, 23.1, 22.5, 21.6), (21.2, 22.3, 22.6, 22.4, 21.9, 21.2)),
    "Sub-Saharan Africa": ((22.8, 24.2, 24.9, 25.1, 24.7, 23.8), (21.4, 22.5, 22.9, 23.0, 22.7, 22.1))}


def survey_rows(path) -> list:
    """The sheet "Survey data" of source data 1 of the same article, a dict for each row."""
    z = zipfile.ZipFile(path)
    text = lambda x: html.unescape("".join(re.findall(r"<t[^>]*>([^<]*)</t>", x)))
    words = [text(x) for x in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode(), re.S)]
    k = re.findall(r'<sheet [^>]*name="([^"]*)"', z.read("xl/workbook.xml").decode()).index("Survey data") + 1
    rows = []
    for r in re.findall(r"<row [^>]*>(.*?)</row>", z.read(f"xl/worksheets/sheet{k}.xml").decode(), re.S):
        cells = {}
        for a, b in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", r, re.S):
            v = re.search(r"<v>([^<]*)</v>", b or "")
            if v:
                cells[re.search(r'r="([A-Z]+)', a).group(1)] = words[int(v.group(1))] if 't="s"' in a else v.group(1)
        rows.append(cells)
    return [{rows[0][c]: v for c, v in r.items() if c in rows[0]} for r in rows[1:]]


def nations(folder):
    """Height (mm), log of BMI and its spread for every group: the plain mean over its ``nations``, and for weight over the newest national survey of
    each country in ``weighed``. Weight is that of people of 30 to 70; a survey that stops earlier is led on along the years of its region."""
    norm, rows = NormalDist(), survey_rows(os.path.join(folder, "elife-60060-data1-v2.xlsx"))
    middle = lambda region, s: np.mean(REGIONS[region][s][1:5])

    def weighed(country, s):
        surveys = {}
        for r in rows:
            if r["Country"] == country and int(r["sex"]) == 2 - s and r["survey_type"] == "National" and 30 <= float(r["age"]) < 70 and r.get("mean_bmi"):
                surveys.setdefault((float(r["mid_year"]), r["id_study"]), []).append(r)
        surveys = {k: v for k, v in surveys.items() if len(v) > 1 and min(float(r["age"]) for r in v) < 40}
        if not surveys:
            return None
        found = surveys[max(surveys)]
        region = next(k for k in REGIONS if k[:12].lower() == found[0]["Superregion"][:12].lower())
        mean = np.mean([float(r["mean_bmi"]) - np.interp(float(r["age"]), np.arange(25, 80, 10), REGIONS[region][s]) for r in found]) + middle(region, s)
        many = [float(r["N_bmi"]) for r in found]
        thin, wide = (np.average([float(r[k]) for r in found], weights=many) for k in ("prev_bmi_185less", "prev_bmi_30plus"))
        thin, wide = (min(max(p, 0.002), 0.998) for p in (thin, wide))
        sd = np.log(30 / 18.5) / (norm.inv_cdf(1 - wide) - norm.inv_cdf(thin))       # the log-normal with these two shares
        return mean, sd, max(surveys)

    out = {"height": [], "bmi": [], "bmi_sd": [], "used": {}}
    for name, group in GROUPS.items():
        out["height"].append([10 * np.mean([HEIGHTS[n][s] for n in group["nations"]]) for s in (0, 1)])
        if "bmi_guess" in group:
            mean, sd = np.array(group["bmi_guess"]), np.array([0.17, 0.15])
        else:
            each = {(n, s): (middle(n, s), None, "region") if n in REGIONS else weighed(n, s) for n in group["weighed"] for s in (0, 1)}
            out["used"][name] = {f"{n} {'women' if s == 0 else 'men'}": v and v[2] for (n, s), v in each.items()}
            mean, sd = (np.array([np.mean([v[i] for (_, t), v in each.items() if t == s and v and v[i]]) for s in (0, 1)]) for i in (0, 1))
        out["bmi"].append(np.log(mean) - sd ** 2 / 2)
        out["bmi_sd"].append(sd)
    return {k: v if k == "used" else np.array(v) for k, v in out.items()}


def heads(folder, model):
    """GNM's own sampler of heads by sex and four groups, as numbers of our body: the change from women to men, and of each group from
    the mean of all, with how well the body can follow them."""
    head, net = (np.load(os.path.join(folder, n), allow_pickle=False) for n in ("gnm_head_v3.npz", "identity_decoder_model.npz"))
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32)
    basis = (head["vertex_identity_basis"] @ turn.T).astype(np.float32)
    to = twins(head, model, turn)
    rng, means = np.random.default_rng(0), np.zeros((2, 4, len(basis)))
    for s in range(2):
        for g in range(4):
            x = np.zeros((4000, 70), np.float32)
            x[:, :64], x[:, 64 + s], x[:, 66 + g] = rng.standard_normal((4000, 64)), 1, 1
            for i in range(5):
                x = x @ net[f"kernel_{i}"] + net[f"bias_{i}"]
                x = np.maximum(x, 0) if i < 4 else x
            means[s, g] = x.mean(0)
    wanted = np.concatenate([[means[1].mean(0) - means[0].mean(0)], means.mean(0) - means.mean((0, 1))])
    v = model.template[to]
    used = (model.group("skin_exterior")[to] > 0) & (v[:, 2] > model.template[model.group("chin_region") > 0, 2].min() - 0.01)
    used &= np.linalg.norm(v - v[model.group("pupils")[to] > 0].mean(0), axis=1) < 0.2
    pupils = np.flatnonzero(model.group("pupils")[to] > 0)
    still = lambda m: (m - m[:, pupils].mean(1, keepdims=True))[:, used].reshape(len(m), -1)
    part = traits._part(model, "body_", "face_")
    ours = np.zeros((len(part), len(to), 3), np.float32)
    for cols, rows, b in model.id_blocks:
        here = [(i, part.index(c)) for i, c in enumerate(cols) if c in part]
        if here and len(rows) == model.nv:
            b = np.asarray(b).reshape(len(cols), -1, 3)
            for i, k in here:
                ours[k] = b[i][to]
    F, Y, n = still(ours), still(np.tensordot(wanted.astype(np.float32), basis, 1)), used.sum()
    z = np.linalg.solve(F @ F.T / n * 1e6 + 0.05 * np.eye(len(part)), (F @ Y.T) / n * 1e6).T
    rms = lambda d: np.sqrt((d.reshape(len(d), -1, 3) ** 2).sum(-1).mean(-1)) * 1000
    return {"coef": z, "off_mm": rms(z @ F - Y), "size_mm": rms(Y)}


def twins(head, model, turn):
    """The vertex of our body for every vertex of GNM's head: the same place, and from there on along shared quads."""
    v = head["template_vertex_positions"] @ turn.T
    groups = {str(n): head["vertex_groups"][i] > 0 for i, n in enumerate(head["vertex_group_names"])}
    v = v + model.template[model.group("pupils") > 0].mean(0) - v[groups["pupils"]].mean(0)
    ours = np.flatnonzero(model.group("head") > 0)
    key = lambda p: [tuple(r) for r in np.round(p * 20000).astype(int)]
    table = {}
    for i, k in zip(ours, key(model.template[ours])):
        table.setdefault(k, []).append(i)
    to = np.full(len(v), -1)
    for i, k in enumerate(key(v)):
        if len(table.get(k, ())) == 1:
            to[i] = table[k][0]
    edges = {}
    for f in model.quads[(model.group("head") > 0)[model.quads].all(1)]:
        for a in range(4):
            edges[f[a], f[(a + 1) % 4]] = f, a
    todo, before = list(head["quads"]), -1
    while todo and len(todo) != before:
        before, later = len(todo), []
        for f in todo:
            a = next((a for a in range(4) if (to[f[a]], to[f[(a + 1) % 4]]) in edges), None)
            if a is None:
                later.append(f)
                continue
            g, b = edges[to[f[a]], to[f[(a + 1) % 4]]]
            for s in (2, 3):
                to[f[(a + s) % 4]] = g[(b + s) % 4]
        todo = later
    if (to < 0).any() or len(np.unique(to)) != len(to):
        raise SystemExit("the head and the body do not have the same skin")
    return to


def main(data, out):
    model = Model()
    a = ansur(os.path.join(data, "ansur2"))
    n, c, h = nhanes(os.path.join(data, "nhanes"), a), nations(os.path.join(data, "elife")), heads(os.path.join(data, "gnm"), model)
    F = np.float32
    np.savez_compressed(out, names=np.array(a["names"]), sorts=np.array(a["keys"]), sort_count=a["count"], sort_shape=a["shape"].astype(F), center=a["center"], at=a["at"].astype(F),
                        slope=a["slope"].astype(F), cov=a["cov"].astype(F), groups=np.array(list(GROUPS)), height=c["height"], bmi=c["bmi"], bmi_sd=c["bmi_sd"], ages=n["ages"],
                        age_height=n["height"], age_bmi=n["heavy"], age_waist=n["belly"], head=h["coef"].astype(F),
                        source=np.array("ANSUR II (US Army, public), NHANES 2017-2020 (CDC, public domain), eLife 2016 e13410 and 2021 e60060 (CC BY 4.0), GNM semantic sampler (Google, Apache-2.0)"))
    print(json.dumps({"file": out, "kilobytes": round(os.path.getsize(out) / 1000), "people": {k: [int(x) for x in v] for k, v in zip(a["keys"], a["count"])},
                      "heads_off_mm": h["off_mm"].round(2).tolist(), "heads_size_mm": h["size_mm"].round(2).tolist(),
                      "groups": {g: [c["height"][i].round().tolist(), np.exp(c["bmi"][i]).round(1).tolist(), c["bmi_sd"][i].round(3).tolist()] for i, g in enumerate(GROUPS)},
                      "surveys": c["used"], "age": {k: np.round(v, 3).tolist() for k, v in n.items()}}, indent=None))


if __name__ == "__main__":
    main(*sys.argv[1:3])
