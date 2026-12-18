"""Datu nolasīšana, statistiskā apstrāde, kļūdu novērtēšana un modeļa pielāgošana.

Kļūdu novērtēšanas metodika:
  * Nobīdes s gadījuma kļūda: Stjūdenta koeficients (95 % ticamība, n = 5)
    reizināts ar vidējās vērtības standartnovirzi.
  * Kopējā kļūda: sqrt(gadījuma kļūda^2 + instrumenta kļūda^2).
  * Lodītes ātruma kļūda: relatīvo kļūdu kvadrātiskā summa (kļūdu pārnese),
    pārbaudīta ar Monte Karlo metodi.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

import fizika

# --- Projekta mapes (ceļi tiek noteikti attiecībā pret šo failu) ---
SAKNE = Path(__file__).resolve().parent.parent
DATU_MAPE = SAKNE / "data"
REZULTATU_MAPE = SAKNE / "results"
GRAFIKU_MAPE = REZULTATU_MAPE / "plots"
ANIMACIJU_MAPE = REZULTATU_MAPE / "animations"
ATSKAITES_MAPE = SAKNE / "report"

TICAMIBA = 0.95  # ticamības līmenis gadījuma kļūdām

# Mērvienību pārveidošana uz SI
_UZ_SI = {"g": 1e-3, "kg": 1.0, "cm": 1e-2, "m": 1.0, "m/s2": 1.0}


def nolasit_merijumus(cels=DATU_MAPE / "eksperimentalie_dati.csv"):
    """Nolasa augstumus H un nobīdes s1..s5 no CSV faila.

    Atgriež (H, s, tabula): H - masīvs metros (garums N), s - masīvs metros
    (N x n, katrā rindā viena augstuma atkārtotie mērījumi), tabula - sākotnējie dati.
    """
    tabula = pd.read_csv(cels, comment="#", encoding="utf-8")
    s_kolonnas = [k for k in tabula.columns if k.startswith("s") and k.endswith("_cm")]
    H = tabula["H_cm"].to_numpy(dtype=float) * 1e-2
    s = tabula[s_kolonnas].to_numpy(dtype=float) * 1e-2
    return H, s, tabula


def nolasit_parametrus(cels=DATU_MAPE / "iekartas_parametri.csv"):
    """Nolasa iekārtas parametrus. Atgriež vārdnīcu {simbols: (vērtība SI, kļūda SI)}."""
    tabula = pd.read_csv(cels, comment="#", encoding="utf-8")
    parametri = {}
    for _, rinda in tabula.iterrows():
        reizinatajs = _UZ_SI[rinda["mervieniba"]]
        kluda = 0.0 if pd.isna(rinda["kluda"]) else float(rinda["kluda"])
        parametri[rinda["simbols"]] = (float(rinda["vertiba"]) * reizinatajs, kluda * reizinatajs)
    return parametri


def apstradat_nobides(s, ds_instr):
    """Katram augstumam aprēķina nobīdes vidējo vērtību un kļūdu.

    s - masīvs (N x n) metros, ds_instr - instrumenta kļūda metros.
    Atgriež vārdnīcu ar masīviem: vid, std, gad (gadījuma kļūda), kop (kopējā kļūda),
    kā arī Stjūdenta koeficientu t.
    """
    n = s.shape[1]
    vid = s.mean(axis=1)
    std = s.std(axis=1, ddof=1)                    # paraugkopas standartnovirze
    t = stats.t.ppf((1 + TICAMIBA) / 2, df=n - 1)  # Stjūdenta koeficients (n=5 -> 2,776)
    gad = t * std / np.sqrt(n)                     # gadījuma kļūda (95 %)
    kop = np.sqrt(gad**2 + ds_instr**2)            # kopā ar instrumenta kļūdu
    return {"vid": vid, "std": std, "gad": gad, "kop": kop, "t": t, "n": n}


def lodes_atruma_kluda(s, ds, par):
    """Lodītes ātruma kļūda ar kļūdu pārneses formulu.

    No v_l = (1 + m_r/m_l) s sqrt(g/l) relatīvā kļūda ir
    (dv/v)^2 = (ds/s)^2 + (dl/(2l))^2 + (dK/K)^2, kur K = 1 + m_r/m_l un
    dK = (m_r/m_l) sqrt((dm_r/m_r)^2 + (dm_l/m_l)^2).
    Atgriež (relatīvā kļūda, vārdnīca ar katra avota ieguldījumu relatīvās kļūdas kvadrātā).
    """
    m_l, dm_l = par["m_l"]
    m_r, dm_r = par["m_r"]
    l, dl = par["l"]
    K = fizika.masu_koeficients(m_l, m_r)
    dK = (m_r / m_l) * np.sqrt((dm_r / m_r) ** 2 + (dm_l / m_l) ** 2)
    ieguldijumi = {
        "nobīde s": (np.asarray(ds) / np.asarray(s)) ** 2,
        "diega garums l": np.full(np.shape(s), (dl / (2 * l)) ** 2),
        "masas m_l, m_r": np.full(np.shape(s), (dK / K) ** 2),
    }
    relativa = np.sqrt(sum(ieguldijumi.values()))
    return relativa, ieguldijumi


def monte_karlo_lodes_atrums(s_vid, ds, par, N=200_000, seed=2026):
    """Monte Karlo kļūdu pārnese vienam augstumam.

    Katru ievades lielumu (s, m_l, m_r, l) modelē kā normāli sadalītu gadījuma
    lielumu ar standartnovirzi, kas vienāda ar tā kļūdu, un aprēķina v_l ar
    precīzo formulu. Ja kļūdu pārneses formula ir pareiza, v_l izkliedei jābūt
    tuvai analītiskajai kļūdai. Atgriež (vidējā vērtība, standartnovirze, paraugi).
    """
    rng = np.random.default_rng(seed)
    g = par["g"][0]
    s = rng.normal(s_vid, ds, N)
    m_l = rng.normal(*par["m_l"], N)
    m_r = rng.normal(*par["m_r"], N)
    l = rng.normal(*par["l"], N)
    v_l = fizika.lodes_atrums(s, m_l, m_r, l, g)
    return v_l.mean(), v_l.std(ddof=1), v_l


def piemerit_beta(H, v, dv, g=fizika.G):
    """Ar mazāko kvadrātu metodi atrod efektīvo beta modelī v = sqrt(2 g H / (1 + beta)).

    Svari - ātruma kļūdas dv. Atgriež vārdnīcu: beta, beta kļūda, chi^2 un brīvības pakāpes.
    """
    def modelis(H, beta):
        return fizika.teoretiskais_atrums(H, beta, g)

    popt, pcov = optimize.curve_fit(modelis, H, v, p0=[fizika.BETA_RIPO], sigma=dv, absolute_sigma=True)
    beta = popt[0]
    atlikumi = (v - modelis(H, beta)) / dv
    return {"beta": beta, "dbeta": np.sqrt(pcov[0, 0]), "chi2": float(np.sum(atlikumi**2)), "bp": len(H) - 1}


def linearizacija(H, v, g=fizika.G):
    """Lineārā regresija v^2 = a H + b.

    Teorija paredz b = 0 un a = 2 g / (1 + beta). No a izsaka beta, no b - augstuma
    nobīdi H0 = b / a (ja H būtu mērīts no citas atskaites vietas).
    """
    reg = stats.linregress(H, v**2)
    a, b = reg.slope, reg.intercept
    return {
        "a": a, "da": reg.stderr, "b": b, "db": reg.intercept_stderr, "r2": reg.rvalue**2,
        "beta": 2 * g / a - 1, "dbeta": 2 * g / a**2 * reg.stderr, "H0": b / a,
    }


def mazo_lenku_relativa_kluda(s, l):
    """Relatīvā kļūda, ko rada mazo leņķu formula, salīdzinot ar precīzo formulu."""
    precizi = fizika.atrums_pec_sadursmes(s, l)
    tuvinati = fizika.atrums_pec_sadursmes_mazi_lenki(s, l)
    return (tuvinati - precizi) / precizi


def aprekinat_visu(merijumu_cels=DATU_MAPE / "eksperimentalie_dati.csv",
                   parametru_cels=DATU_MAPE / "iekartas_parametri.csv"):
    """Veic visu datu apstrādi un atgriež rezultātus vienā vārdnīcā.

    To izmanto gan Jupyter piezīmju grāmatiņa, gan skripts palaist_analizi.py,
    tāpēc abos gadījumos rezultāti ir vienādi.
    """
    H, s, tabula = nolasit_merijumus(merijumu_cels)
    par = nolasit_parametrus(parametru_cels)
    g = par["g"][0]
    m_l, m_r, l = par["m_l"][0], par["m_r"][0], par["l"][0]

    nob = apstradat_nobides(s, par["ds"][0])

    # Lodītes ātrums: precīzā un mazo leņķu formula
    v_l = fizika.lodes_atrums(nob["vid"], m_l, m_r, l, g, precizi=True)
    v_l_tuv = fizika.lodes_atrums(nob["vid"], m_l, m_r, l, g, precizi=False)
    rel, ieguldijumi = lodes_atruma_kluda(nob["vid"], nob["kop"], par)
    dv_l = v_l * rel

    # Teorētiskie ātrumi un to kļūdas (no augstuma kļūdas: dv/v = dH / (2H))
    dH = par["dH"][0]
    v_ripo = fizika.teoretiskais_atrums(H, fizika.BETA_RIPO, g)
    v_slid = fizika.teoretiskais_atrums(H, fizika.BETA_SLID, g)
    dv_ripo = v_ripo * dH / (2 * H)
    dv_slid = v_slid * dH / (2 * H)

    # Salīdzinājums ar teoriju
    attieciba = v_l / v_ripo
    dattieciba = attieciba * np.sqrt(rel**2 + (dH / (2 * H)) ** 2)
    energijas_attieciba = attieciba**2
    beta_katram = fizika.efektivais_beta(v_l, H, g)

    # Monte Karlo pārbaude katram augstumam
    mk = [monte_karlo_lodes_atrums(sv, ds, par) for sv, ds in zip(nob["vid"], nob["kop"])]

    return {
        "H": H, "s": s, "tabula": tabula, "par": par, "nob": nob,
        "v_pec": fizika.atrums_pec_sadursmes(nob["vid"], l, g),
        "v_l": v_l, "dv_l": dv_l, "v_l_tuv": v_l_tuv, "rel": rel, "ieguldijumi": ieguldijumi,
        "v_ripo": v_ripo, "dv_ripo": dv_ripo, "v_slid": v_slid, "dv_slid": dv_slid,
        "attieciba": attieciba, "dattieciba": dattieciba,
        "energijas_attieciba": energijas_attieciba, "beta_katram": beta_katram,
        "h": fizika.pacelsanas_augstums(nob["vid"], l),
        "mk_vid": np.array([m[0] for m in mk]), "mk_std": np.array([m[1] for m in mk]),
        "mk_paraugi": [m[2] for m in mk],
        "beta_fit": piemerit_beta(H, v_l, dv_l, g),
        "lin": linearizacija(H, v_l, g),
        "mazo_lenku_kluda": mazo_lenku_relativa_kluda(nob["vid"], l),
        "energija_sadursme": fizika.energijas_dala_pec_sadursmes(m_l, m_r),
    }


def rezultatu_tabula(r):
    """Galveno rezultātu tabula (pandas DataFrame) cilvēkam saprotamās mērvienībās."""
    return pd.DataFrame({
        "H, cm": r["H"] * 100,
        "s_vid, cm": r["nob"]["vid"] * 100,
        "Δs, cm": r["nob"]["kop"] * 100,
        "h, mm": r["h"] * 1000,
        "v pēc sadursmes, m/s": r["v_pec"],
        "v_l, m/s": r["v_l"],
        "Δv_l, m/s": r["dv_l"],
        "v_l MK σ, m/s": r["mk_std"],
        "v ripo, m/s": r["v_ripo"],
        "v slīd, m/s": r["v_slid"],
        "v_l / v ripo": r["attieciba"],
        "E_l / E ripo": r["energijas_attieciba"],
        "β_ef": r["beta_katram"],
    })
