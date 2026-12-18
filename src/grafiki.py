"""Grafiku veidošana. Katra funkcija izveido vienu grafiku, saglabā to mapē
results/plots un atgriež matplotlib figūru (lai to var parādīt arī Jupyter).

Katram grafikam ir jāatbild uz vienu projekta jautājumu (tas norādīts docstring).
Skaitļos izmantots decimālkomats, kā pieņemts latviešu valodā.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

import apstrade
import fizika
import simulacija

# --- Krāsas: eksperiments - melns (teksta tinte), teorija un modeļi - kategoriskās krāsas ---
TINTE = "#191919"
TINTE2 = "#666666"
REZGIS = "#e7e7e7"
ASS = "#c2c2c2"
ZILS = "#257de0"      # ideāla ripošana (beta = 2/5)
ORANZS = "#f47230"    # slīdēšana bez rotācijas (beta = 0)
AKVA = "#00b894"      # pielāgotais modelis / trešā kategorija


def stils():
    """Vienots grafiku noformējums."""
    plt.rcParams.update({
        "figure.figsize": (7.0, 4.4), "figure.dpi": 110, "savefig.dpi": 200,
        "font.size": 10.5, "axes.titlesize": 12, "axes.labelsize": 10.5,
        "axes.edgecolor": ASS, "axes.labelcolor": TINTE, "axes.titlecolor": TINTE,
        "xtick.color": TINTE2, "ytick.color": TINTE2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": REZGIS, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.8,
        "axes.formatter.use_mathtext": False,
    })


def sk(x, d=2):
    """Skaitlis kā teksts ar d cipariem aiz decimālkomata."""
    return f"{x:.{d}f}".replace(".", ",")


def _komats(ax, x=True, y=True):
    """Asu iedaļās decimālpunktu aizstāj ar komatu."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    if x:
        ax.xaxis.set_major_formatter(fmt)
    if y:
        ax.yaxis.set_major_formatter(fmt)


def _saglabat(fig, nosaukums):
    apstrade.GRAFIKU_MAPE.mkdir(parents=True, exist_ok=True)
    cels = apstrade.GRAFIKU_MAPE / nosaukums
    fig.savefig(cels, bbox_inches="tight", facecolor="white")
    return fig


def nobides_merijumi(r):
    """Cik atkārtojami ir nobīdes mērījumi katrā augstumā?"""
    fig, ax = plt.subplots()
    H_cm, s_cm = r["H"] * 100, r["s"] * 100
    nobides = np.linspace(-0.8, 0.8, s_cm.shape[1])   # neliela nobīde, lai punkti nepārklātos
    for j in range(s_cm.shape[1]):
        ax.plot(H_cm + nobides[j], s_cm[:, j], "o", ms=4.5, color=TINTE2, alpha=0.55,
                label="atsevišķi mērījumi" if j == 0 else None)
    ax.errorbar(H_cm, r["nob"]["vid"] * 100, yerr=r["nob"]["kop"] * 100, fmt="s", ms=6.5,
                color=TINTE, capsize=4, elinewidth=1.4, label="vidējā vērtība ± Δs (95 %)")
    ax.set_xlabel("Augstums H, cm")
    ax.set_ylabel("Svārsta nobīde s, cm")
    ax.set_title("Izmērītās svārsta nobīdes")
    ax.set_xlim(5, 55)
    ax.set_ylim(0, 6.5)
    ax.legend(loc="lower right")
    _komats(ax)
    return _saglabat(fig, "01_nobides_merijumi.png")


def atrums_no_augstuma(r):
    """Kā lodītes ātrums pirms sadursmes ir atkarīgs no augstuma H (darba 2. uzdevums)?"""
    fig, ax = plt.subplots()
    H = np.linspace(0, 0.55, 200)
    beta = r["beta_fit"]["beta"]
    ax.plot(H * 100, fizika.teoretiskais_atrums(H, fizika.BETA_SLID), "--", color=ORANZS,
            label=r"teorija: slīd bez rotācijas, $v=\sqrt{2gH}$")
    ax.plot(H * 100, fizika.teoretiskais_atrums(H, fizika.BETA_RIPO), "-", color=ZILS,
            label=r"teorija: ripo bez slīdēšanas, $v=\sqrt{10gH/7}$")
    ax.plot(H * 100, fizika.teoretiskais_atrums(H, beta), "-.", color=AKVA,
            label=f"pielāgots modelis, β = {sk(beta)}")
    ax.errorbar(r["H"] * 100, r["v_l"], yerr=r["dv_l"], fmt="o", ms=6.5, color=TINTE,
                capsize=4, elinewidth=1.4, label="eksperiments (ballistiskais svārsts)")
    # Tiešie apzīmējumi līniju galos
    for beta_i, teksts in ((fizika.BETA_SLID, "slīd"), (fizika.BETA_RIPO, "ripo"), (beta, "pielāgots")):
        ax.annotate(teksts, (55, fizika.teoretiskais_atrums(0.55, beta_i)), xytext=(4, 0),
                    textcoords="offset points", va="center", color=TINTE2, fontsize=9.5)
    ax.set_xlabel("Augstums H, cm")
    ax.set_ylabel(r"Lodītes ātrums pirms sadursmes $v_l$, m/s")
    ax.set_title("Lodītes ātrums atkarībā no augstuma")
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 3.5)
    ax.legend(loc="upper left", fontsize=9.5)
    _komats(ax)
    return _saglabat(fig, "02_atrums_no_augstuma.png")


def atruma_kvadrats(r):
    """Vai v^2 ir proporcionāls H, kā paredz enerģijas nezūdamības likums?"""
    fig, ax = plt.subplots()
    H = np.linspace(0, 0.55, 50)
    lin = r["lin"]
    v2, dv2 = r["v_l"] ** 2, 2 * r["v_l"] * r["dv_l"]
    ax.plot(H * 100, 2 * fizika.G * H / (1 + fizika.BETA_SLID), "--", color=ORANZS, label="teorija: slīd (β = 0)")
    ax.plot(H * 100, 2 * fizika.G * H / (1 + fizika.BETA_RIPO), "-", color=ZILS, label="teorija: ripo (β = 0,4)")
    ax.plot(H * 100, lin["a"] * H + lin["b"], "-.", color=AKVA,
            label=f"lineārā regresija: v² = {sk(lin['a'])}·H + {sk(lin['b'])}  (H metros; R² = {sk(lin['r2'], 3)})")
    ax.errorbar(r["H"] * 100, v2, yerr=dv2, fmt="o", ms=6.5, color=TINTE, capsize=4,
                elinewidth=1.4, label="eksperiments")
    ax.set_xlabel("Augstums H, cm")
    ax.set_ylabel(r"Ātruma kvadrāts $v_l^2$, m²/s²")
    ax.set_title("Linearizācija: ātruma kvadrāts atkarībā no augstuma")
    ax.set_xlim(0, 55)
    ax.set_ylim(0, 11)
    ax.legend(loc="upper left", fontsize=9.5)
    _komats(ax)
    return _saglabat(fig, "03_atruma_kvadrats.png")


def energijas_attieciba(r):
    """Cik liela daļa teorētiski paredzētās kinētiskās enerģijas sasniedz sadursmes vietu?"""
    fig, ax = plt.subplots()
    eta = r["energijas_attieciba"]
    deta = 2 * r["attieciba"] * r["dattieciba"]
    beta = r["beta_fit"]["beta"]
    eta_modelis = (1 + fizika.BETA_RIPO) / (1 + beta)
    ax.axhline(1.0, color=ZILS, lw=1.8, label="ideāla ripošana bez zudumiem")
    ax.axhline(eta_modelis, color=AKVA, ls="-.", lw=1.8,
               label=f"pielāgotais modelis (β = {sk(beta)}): {sk(eta_modelis * 100, 0)} %")
    ax.errorbar(r["H"] * 100, eta, yerr=deta, fmt="o", ms=6.5, color=TINTE, capsize=4,
                elinewidth=1.4, label="eksperiments")
    for x, y in zip(r["H"] * 100, eta):
        ax.annotate(f"{sk(y * 100, 0)} %", (x, y), xytext=(8, -3), textcoords="offset points",
                    color=TINTE2, fontsize=9)
    ax.set_xlabel("Augstums H, cm")
    ax.set_ylabel(r"$E_{eksp} / E_{teor}$ (ripošana)")
    ax.set_title("Kinētiskās enerģijas daļa, kas sasniedz sadursmes vietu")
    ax.set_xlim(5, 55)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="lower left", fontsize=9.5)
    _komats(ax)
    return _saglabat(fig, "04_energijas_attieciba.png")


def kludu_budzets(r):
    """Kura mērījuma kļūda visvairāk ietekmē lodītes ātruma precizitāti?"""
    fig, ax = plt.subplots()
    H_cm = r["H"] * 100
    nosaukumi = {"nobīde s": "nobīde $s$", "diega garums l": "diegu garums $l$",
                 "masas m_l, m_r": "masas $m_l$ un $m_r$"}
    krasas = [ZILS, ORANZS, AKVA]
    platums = 2.6
    for i, ((atslega, nos), kr) in enumerate(zip(nosaukumi.items(), krasas)):
        vertibas = np.sqrt(r["ieguldijumi"][atslega]) * 100   # relatīvā kļūda, %
        if i > 0:   # mazās (nemainīgās) vērtības norāda leģendā, jo stabiņi ir gandrīz neredzami
            nos += f" ({sk(vertibas[0], 3)} %)"
        x = H_cm + (i - 1) * (platums + 0.25)
        ax.bar(x, vertibas, width=platums, color=kr, edgecolor="white", linewidth=1.0, label=nos)
    ax.hlines(r["rel"] * 100, H_cm - 1.5 * platums - 0.4, H_cm + 1.5 * platums + 0.4, color=TINTE,
              lw=2, label="kopējā relatīvā kļūda")
    ax.set_xlabel("Augstums H, cm")
    ax.set_ylabel(r"Relatīvā kļūda $\Delta v_l / v_l$, %")
    ax.set_title("Kļūdu avotu ieguldījums lodītes ātruma kļūdā")
    ax.set_xticks(H_cm)
    ax.set_xlim(3, 57)
    ax.set_ylim(0, 6.5)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=9.5)
    _komats(ax)
    return _saglabat(fig, "05_kludu_budzets.png")


def monte_karlo(r, indekss=2):
    """Vai kļūdu pārneses formula dod pareizu ātruma kļūdu? (Monte Karlo simulācija)"""
    fig, ax = plt.subplots()
    paraugi = r["mk_paraugi"][indekss]
    v, dv = r["v_l"][indekss], r["dv_l"][indekss]
    ax.hist(paraugi, bins=80, density=True, color=ZILS, alpha=0.75, edgecolor="white",
            linewidth=0.4, label=f"Monte Karlo simulācija ({len(paraugi):,} paraugi)".replace(",", " "))
    x = np.linspace(v - 4 * dv, v + 4 * dv, 400)
    ax.plot(x, np.exp(-0.5 * ((x - v) / dv) ** 2) / (dv * np.sqrt(2 * np.pi)), color=TINTE,
            label=f"kļūdu pārnese: {sk(v, 3)} ± {sk(dv, 3)} m/s")
    ax.axvline(v, color=TINTE2, ls=":", lw=1.2)
    ax.set_xlabel(r"Lodītes ātrums $v_l$, m/s")
    ax.set_ylabel("Varbūtības blīvums, s/m")
    ax.set_title(f"Ātruma kļūdas pārbaude ar Monte Karlo metodi (H = {sk(r['H'][indekss] * 100, 0)} cm)")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    _komats(ax)
    return _saglabat(fig, "06_monte_karlo.png")


def mazo_lenku_tuvinajums(r):
    """Vai drīkst izmantot mazo leņķu formulu v = s sqrt(g/l)?"""
    fig, ax = plt.subplots()
    l = r["par"]["l"][0]
    s = np.linspace(0.005, 0.45, 400)
    kluda = np.abs(apstrade.mazo_lenku_relativa_kluda(s, l)) * 100
    ax.plot(s * 100, kluda, color=ZILS, label="mazo leņķu formulas relatīvā kļūda")
    s_min, s_max = r["s"].min() * 100, r["s"].max() * 100
    ax.axvspan(s_min, s_max, color=TINTE2, alpha=0.15, lw=0, label="izmērīto nobīžu apgabals")
    k_max = np.abs(r["mazo_lenku_kluda"]).max() * 100
    ax.axhline(r["rel"].min() * 100, color=ORANZS, ls="--",
               label=f"mazākā lodītes ātruma relatīvā kļūda ({sk(r['rel'].min() * 100, 1)} %)")
    ax.annotate(f"mērījumos ≤ {sk(k_max, 3)} %", (s_max, k_max), xytext=(12, -14),
                textcoords="offset points", color=TINTE2, fontsize=9.5,
                arrowprops={"arrowstyle": "-", "color": TINTE2, "lw": 0.8})
    ax.set_yscale("log")
    ax.set_xlabel("Svārsta nobīde s, cm")
    ax.set_ylabel("Relatīvā kļūda, %")
    ax.set_title("Mazo leņķu tuvinājuma kļūda (l = 77 cm)")
    ax.set_xlim(0, 45)
    ax.set_ylim(1e-4, 20)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.legend(loc="lower right", fontsize=9.5)
    return _saglabat(fig, "07_mazo_lenku_tuvinajums.png")


def simulacija_laika(r, indekss=-1):
    """Kā svārsts kustas pēc sadursmes un cik liela būtu nobīde ideālos apstākļos?"""
    fig, ax = plt.subplots()
    par = r["par"]
    m_l, m_r, l = par["m_l"][0], par["m_r"][0], par["l"][0]
    K = fizika.masu_koeficients(m_l, m_r)
    H = r["H"][indekss]
    gadijumi = [
        (r["v_l"][indekss] / K, TINTE, "-", "no izmērītā ātruma"),
        (fizika.teoretiskais_atrums(H, fizika.BETA_RIPO) / K, ZILS, "-", "ideāla ripošana"),
        (fizika.teoretiskais_atrums(H, fizika.BETA_SLID) / K, ORANZS, "--", "slīdēšana"),
    ]
    for v0, kr, ls, nos in gadijumi:
        sim = simulacija.simulet_svarstu(v0, l, t_beigas=1.2 * simulacija.svarsta_periods(l))
        ax.plot(sim["t"], sim["x"] * 100, ls, color=kr,
                label=f"{nos}: v = {sk(v0, 3)} m/s, $s_{{max}}$ = {sk(sim['x'].max() * 100)} cm")
    ax.axhline(r["nob"]["vid"][indekss] * 100, color=TINTE2, ls=":", lw=1.2)
    ax.annotate(f"izmērītā vidējā nobīde {sk(r['nob']['vid'][indekss] * 100)} cm",
                (0.95, r["nob"]["vid"][indekss] * 100), xytext=(0, 4), textcoords="offset points",
                color=TINTE2, fontsize=9)
    ax.set_xlabel("Laiks pēc sadursmes t, s")
    ax.set_ylabel("Svārsta horizontālā nobīde x, cm")
    ax.set_title(f"Svārsta kustības simulācija (H = {sk(H * 100, 0)} cm)")
    ax.set_ylim(-9, 12)
    ax.legend(loc="upper right", fontsize=9)
    _komats(ax)
    return _saglabat(fig, "08_simulacija_laika.png")


def nobide_no_augstuma(r):
    """Vai simulācija ar pielāgoto beta apraksta izmērītās nobīdes visā augstumu diapazonā?"""
    fig, ax = plt.subplots()
    par = r["par"]
    m_l, m_r, l = par["m_l"][0], par["m_r"][0], par["l"][0]
    H = np.linspace(0.01, 0.55, 28)
    beta = r["beta_fit"]["beta"]
    for b, kr, ls, nos in ((fizika.BETA_SLID, ORANZS, "--", "simulācija: slīd (β = 0)"),
                           (fizika.BETA_RIPO, ZILS, "-", "simulācija: ripo (β = 0,4)"),
                           (beta, AKVA, "-.", f"simulācija: pielāgots β = {sk(beta)}")):
        ax.plot(H * 100, simulacija.prognozeta_nobide(H, m_l, m_r, l, b) * 100, ls, color=kr, label=nos)
    ax.errorbar(r["H"] * 100, r["nob"]["vid"] * 100, yerr=r["nob"]["kop"] * 100, fmt="o", ms=6.5,
                color=TINTE, capsize=4, elinewidth=1.4, label="eksperiments")
    ax.set_xlabel("Augstums H, cm")
    ax.set_ylabel("Svārsta maksimālā nobīde s, cm")
    ax.set_title("Izmērītā un simulētā svārsta nobīde")
    ax.set_xlim(0, 55)
    ax.set_ylim(0, 9)
    ax.legend(loc="upper left", fontsize=9.5)
    _komats(ax)
    return _saglabat(fig, "09_nobide_no_augstuma.png")


def parametru_ietekme(r):
    """Kā svārsta masa ietekmē nobīdi un tās nolasīšanas relatīvo kļūdu?"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    par = r["par"]
    m_l, m_r, l = par["m_l"][0], par["m_r"][0], par["l"][0]
    ds = par["ds"][0]
    beta = r["beta_fit"]["beta"]
    H = np.linspace(0.01, 0.6, 60)
    for m, kr, ls in ((0.050, ZILS, "--"), (m_r, TINTE, "-"), (0.300, ORANZS, "-.")):
        s = fizika.nobide_no_lodes_atruma(fizika.teoretiskais_atrums(H, beta), m_l, m, l)
        nos = f"$m_r$ = {sk(m * 1000, 1)} g" + (" (laboratorijas svārsts)" if m == m_r else "")
        ax1.plot(H * 100, s * 100, ls, color=kr, label=nos)
    ax1.set_xlabel("Augstums H, cm")
    ax1.set_ylabel("Svārsta nobīde s, cm")
    ax1.set_title("a) Nobīde dažādām svārsta masām")
    ax1.set_xlim(0, 60)
    ax1.set_ylim(0, 16)
    ax1.legend(loc="upper left", fontsize=9)
    _komats(ax1)

    m = np.linspace(0.02, 0.5, 300)
    H0 = 0.30
    s = fizika.nobide_no_lodes_atruma(fizika.teoretiskais_atrums(H0, beta), m_l, m, l)
    ax2.plot(m * 1000, ds / s * 100, color=ZILS, label="nolasīšanas kļūda ±0,1 cm")
    s_r = fizika.nobide_no_lodes_atruma(fizika.teoretiskais_atrums(H0, beta), m_l, m_r, l)
    ax2.plot([m_r * 1000], [ds / s_r * 100], "o", ms=7, color=TINTE, label="laboratorijas svārsts")
    ax2.annotate(f"{sk(ds / s_r * 100, 1)} %", (m_r * 1000, ds / s_r * 100), xytext=(8, -12),
                 textcoords="offset points", color=TINTE2, fontsize=9.5)
    ax2.set_xlabel(r"Svārsta masa $m_r$, g")
    ax2.set_ylabel(r"Relatīvā nolasīšanas kļūda $\delta s / s$, %")
    ax2.set_title(f"b) Nolasīšanas kļūda (H = {sk(H0 * 100, 0)} cm)")
    ax2.set_xlim(0, 500)
    ax2.set_ylim(0, 8)
    ax2.legend(loc="upper left", fontsize=9)
    _komats(ax2)
    fig.tight_layout()
    return _saglabat(fig, "10_parametru_ietekme.png")


def visi_grafiki(r):
    """Izveido un saglabā visus grafikus. Atgriež figūru sarakstu."""
    stils()
    return [
        nobides_merijumi(r), atrums_no_augstuma(r), atruma_kvadrats(r), energijas_attieciba(r),
        kludu_budzets(r), monte_karlo(r), mazo_lenku_tuvinajums(r), simulacija_laika(r),
        nobide_no_augstuma(r), parametru_ietekme(r),
    ]
