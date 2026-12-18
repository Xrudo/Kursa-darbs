"""Eksperimenta animācija: lodīte noripo no augstuma H, ietriecas ballistiskajā svārstā,
svārsts kopā ar lodīti novirzās un pabīda rādītāju pa lineālu.

Kreisajā pusē redzama visa iekārta (shēma, slīpās plaknes forma un lodītes izmērs nav
mērogā), labajā pusē - palielināts svārsta un lineāla apgabals mērogā 1:1 attiecībā pret
izmērīto nobīdi. Svārsta kustība iegūta no simulācijas (simulacija.py) ar ātrumu, kas
aprēķināts no izmērītās nobīdes. Ar raustītām līnijām parādīts, kur rādītājs apstātos, ja
lodīte ripotu bez zudumiem (ripošana, beta = 2/5) vai slīdētu bez rotācijas (beta = 0).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation, patches

import apstrade
import fizika
import simulacija
from grafiki import AKVA, ORANZS, TINTE, TINTE2, ZILS, sk, stils

LENKIS = np.radians(30)       # slīpās plaknes leņķis (shēmai)
R_LODE = 0.015                # lodītes rādiuss zīmējumā, m (palielināts, lai būtu redzams)
PLATUMS, AUGSTUMS = 0.07, 0.06  # svārsta korpusa izmēri zīmējumā, m
HORIZ = 0.22                  # horizontālās daļas garums pirms svārsta, m
FPS = 25
PALENINAJUMS = 1.5            # animācija ir 1,5 reizes lēnāka par reālo kustību


class _Scena:
    """Aprēķina visu objektu stāvokli jebkurā laika momentā."""

    def __init__(self, r, indekss):
        par = r["par"]
        self.l = par["l"][0]
        m_l, m_r = par["m_l"][0], par["m_r"][0]
        self.H = r["H"][indekss]
        self.v_l = r["v_l"][indekss]
        self.v = self.v_l / fizika.masu_koeficients(m_l, m_r)
        self.s_merits = r["nob"]["vid"][indekss]
        self.s_ripo = fizika.nobide_no_lodes_atruma(fizika.teoretiskais_atrums(self.H), m_l, m_r, self.l)
        self.s_slid = fizika.nobide_no_lodes_atruma(
            fizika.teoretiskais_atrums(self.H, fizika.BETA_SLID), m_l, m_r, self.l)

        # Lodītes ceļš: slīpā plakne -> horizontālā daļa -> sadursme pie x = -PLATUMS/2 - R_LODE
        self.x_sadursme = -PLATUMS / 2 - R_LODE
        self.x_plaknes_beigas = self.x_sadursme - HORIZ
        self.L_plakne = self.H / np.sin(LENKIS)
        self.x_starts = self.x_plaknes_beigas - self.L_plakne * np.cos(LENKIS)
        # Shēmā lodīte vienmērīgi paātrinās pa plakni līdz izmērītajam ātrumam v_l
        self.a = self.v_l**2 / (2 * self.L_plakne)
        self.t1 = self.v_l / self.a
        self.t2 = self.t1 + HORIZ / self.v_l
        self.T = simulacija.svarsta_periods(self.l)
        self.t_beigas = self.t2 + 1.25 * self.T
        self.sim = simulacija.simulet_svarstu(self.v, self.l, t_beigas=1.25 * self.T, punkti=4001)

    def stavoklis(self, t):
        """Atgriež (lodītes centrs, lodītes pagrieziena leņķis, svārsta nobīde x, y, rādītāja s, fāze)."""
        if t < self.t1:                                   # 1. fāze: ripo pa slīpo plakni
            d = 0.5 * self.a * t**2
            x = self.x_starts + d * np.cos(LENKIS)
            y = self.H - d * np.sin(LENKIS)
            return (x, y), -d / R_LODE, 0.0, 0.0, 0.0, 1
        if t < self.t2:                                   # 2. fāze: horizontālā daļa
            d = self.v_l * (t - self.t1)
            return (self.x_plaknes_beigas + d, 0.0), -(self.L_plakne + d) / R_LODE, 0.0, 0.0, 0.0, 2
        tau = t - self.t2                                 # 3. fāze: svārsts kopā ar lodīti
        xp = np.interp(tau, self.sim["t"], self.sim["x"])
        yp = np.interp(tau, self.sim["t"], self.sim["y"])
        s_lidz_sim = np.interp(tau, self.sim["t"], np.maximum.accumulate(self.sim["x"]))
        lode = (xp + self.x_sadursme + R_LODE * 0.9, yp)
        return lode, -(self.L_plakne + HORIZ) / R_LODE, xp, yp, s_lidz_sim, 3


def _zimet_iekartu(ax, sc, tuvplans):
    """Uzzīmē nekustīgās daļas un izveido kustīgos objektus vienā asī."""
    elementi = {}
    if not tuvplans:
        # Slīpā plakne un horizontālā daļa (virsma ir R_LODE zem lodītes centra)
        n = np.array([-np.sin(LENKIS), -np.cos(LENKIS)])
        virsma = [(sc.x_starts - 0.05 * np.cos(LENKIS), sc.H + 0.05 * np.sin(LENKIS)),
                  (sc.x_plaknes_beigas, 0.0), (sc.x_sadursme + 0.004, 0.0)]
        virsma = [(x + R_LODE * n[0], y + R_LODE * n[1]) if i == 0 else (x, y - R_LODE)
                  for i, (x, y) in enumerate(virsma)]
        xs, ys = zip(*virsma)
        ax.fill_between(xs, ys, -0.12, color="#efefef", lw=0)
        ax.plot(xs, ys, color=TINTE2, lw=1.5)
        ax.annotate("", xy=(sc.x_starts - 0.08, sc.H), xytext=(sc.x_starts - 0.08, 0),
                    arrowprops={"arrowstyle": "<->", "color": TINTE2, "lw": 1})
        ax.text(sc.x_starts - 0.1, sc.H / 2, f"H = {sk(sc.H * 100, 0)} cm", rotation=90,
                ha="right", va="center", color=TINTE2, fontsize=9.5)
    # Iekares punkti un diegi (četri diegi - zīmējumā redzami divi)
    y_iek = sc.l + AUGSTUMS / 2
    ax.plot([-PLATUMS / 2 - 0.03, PLATUMS / 2 + 0.03], [y_iek, y_iek], color=TINTE, lw=3)
    elementi["diegs1"], = ax.plot([], [], color=TINTE2, lw=1)
    elementi["diegs2"], = ax.plot([], [], color=TINTE2, lw=1)
    elementi["korpuss"] = ax.add_patch(patches.Rectangle((0, 0), PLATUMS, AUGSTUMS, fc="#c9d9ee",
                                                         ec=TINTE, lw=1.2, zorder=3))
    elementi["lode"] = ax.add_patch(patches.Circle((0, 0), R_LODE, fc="#8a8f98", ec=TINTE, lw=1, zorder=4))
    elementi["lodes_linija"], = ax.plot([], [], color="white", lw=1.5, zorder=5)
    # Lineāls ar rādītāju (nulle sakrīt ar svārsta labo malu miera stāvoklī)
    y_lin = -AUGSTUMS / 2 - 0.012
    x0 = PLATUMS / 2
    ax.plot([x0, x0 + 0.15], [y_lin, y_lin], color=TINTE, lw=1.2)
    for i in range(0, 31):
        garums = 0.008 if i % 2 == 0 else 0.004
        ax.plot([x0 + i * 0.005] * 2, [y_lin, y_lin - garums], color=TINTE, lw=0.8)
        if tuvplans and i % 4 == 0:
            ax.text(x0 + i * 0.005, y_lin - 0.016, f"{i // 2}", ha="center", va="top", fontsize=8.5, color=TINTE2)
    if tuvplans:
        ax.text(x0 + 0.155, y_lin - 0.016, "cm", va="top", fontsize=8.5, color=TINTE2)
        for s_val, kr, ls, nos in ((sc.s_ripo, ZILS, "-", "ideāla ripošana"),
                                   (sc.s_slid, ORANZS, "--", "slīdēšana")):
            ax.plot([x0 + s_val] * 2, [y_lin, y_lin + 0.075], ls, color=kr, lw=1.6,
                    label=f"teorija, {nos}: s = {sk(s_val * 100, 1)} cm")
        ax.plot([], [], marker="v", ls="none", ms=8, mfc=AKVA, mec=TINTE,
                label="rādītājs (svārsts no mērījumiem)")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9, edgecolor="#e7e7e7")
    elementi["raditajs"] = ax.add_patch(patches.Polygon([[0, 0], [0, 0], [0, 0]], closed=True,
                                                        fc=AKVA, ec=TINTE, lw=0.8, zorder=6))
    elementi["y_lin"] = y_lin
    return elementi


def _atjaunot(el, sc, t):
    (xl, yl), phi, xp, yp, s_max, faze = sc.stavoklis(t)
    el["lode"].center = (xl, yl)
    el["lodes_linija"].set_data([xl, xl + R_LODE * np.cos(phi)], [yl, yl + R_LODE * np.sin(phi)])
    el["korpuss"].set_xy((xp - PLATUMS / 2, yp - AUGSTUMS / 2))
    y_iek = sc.l + AUGSTUMS / 2
    for nos, dx in (("diegs1", -PLATUMS / 2 + 0.008), ("diegs2", PLATUMS / 2 - 0.008)):
        el[nos].set_data([dx, xp + dx], [y_iek, yp + AUGSTUMS / 2])
    x_r = PLATUMS / 2 + s_max
    y = el["y_lin"]
    el["raditajs"].set_xy([[x_r, y], [x_r + 0.006, y + 0.012], [x_r - 0.0005, y + 0.012]])
    return faze, s_max


FAZES = {
    1: "1. Lodīte ripo pa slīpo plakni",
    2: "2. Lodīte ripo pa horizontālo daļu",
    3: "3. Neelastīga sadursme: svārsts kopā ar lodīti novirzās",
}


def izveidot_animaciju(r, indekss=-1, nosaukums="ballistiskais_svarsts.gif", saglabat_kadrus=True):
    """Izveido GIF animāciju un trīs atslēgas kadrus (PNG) mapē results/animations.

    Atgriež GIF faila ceļu.
    """
    stils()
    sc = _Scena(r, indekss)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.55, 1]})
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04, wspace=0.08)
    for ax in (ax1, ax2):
        ax.set_aspect("equal")
        ax.axis("off")
    ax1.set_xlim(sc.x_starts - 0.17, 0.25)
    ax1.set_ylim(-0.1, sc.l + 0.08)
    ax2.set_xlim(-0.065, 0.2)
    ax2.set_ylim(-0.115, 0.13)
    ax1.set_title("Iekārta (shēma, nav mērogā)", fontsize=11, color=TINTE)
    ax2.set_title("Palielināts svārsts un lineāls (nobīde mērogā)", fontsize=11, color=TINTE)
    el1 = _zimet_iekartu(ax1, sc, tuvplans=False)
    el2 = _zimet_iekartu(ax2, sc, tuvplans=True)
    virsraksts = fig.suptitle("", fontsize=12.5, color=TINTE, x=0.02, ha="left")
    info = ax1.text(0.0, 0.97, "", transform=ax1.transAxes, va="top", fontsize=9.5, color=TINTE,
                    family="DejaVu Sans Mono")
    nobide = ax2.text(0.02, 0.01, "", transform=ax2.transAxes, va="bottom", fontsize=10.5, color=TINTE)

    kadri_kustiba = int(np.ceil(sc.t_beigas * PALENINAJUMS * FPS))
    kadri = kadri_kustiba + FPS            # beigās 1 s pauze
    laiki = np.minimum(np.arange(kadri) / (PALENINAJUMS * FPS), sc.t_beigas)

    def kadrs(i):
        t = laiki[i]
        faze, s_max = _atjaunot(el1, sc, t)
        _atjaunot(el2, sc, t)
        virsraksts.set_text(f"Ballistiskais svārsts — {FAZES[faze]}")
        v_teksts = f"{sk(sc.v, 3)} m/s" if faze == 3 else "—"
        info.set_text(f"t = {sk(t, 2)} s\n"
                      f"v_l = {sk(sc.v_l, 2)} m/s (no mērījumiem)\n"
                      f"v   = {v_teksts} (pēc sadursmes)")
        nobide.set_text(f"rādītājs: s = {sk(s_max * 100, 2)} cm\n"
                        f"izmērītā vidējā nobīde: {sk(sc.s_merits * 100, 2)} cm")
        return []

    apstrade.ANIMACIJU_MAPE.mkdir(parents=True, exist_ok=True)
    if saglabat_kadrus:
        momenti = {
            "kadrs_1_ripo.png": 0.6 * sc.t1,
            "kadrs_2_sadursme.png": sc.t2 + 0.02,
            "kadrs_3_maksimala_nobide.png": sc.t2 + 0.25 * sc.T,
        }
        for nos, t in momenti.items():
            i = int(np.argmin(np.abs(laiki - t)))
            kadrs(i)
            fig.savefig(apstrade.ANIMACIJU_MAPE / nos, dpi=150, facecolor="white")

    anim = animation.FuncAnimation(fig, kadrs, frames=kadri, interval=1000 / FPS, blit=False)
    cels = apstrade.ANIMACIJU_MAPE / nosaukums
    anim.save(cels, writer=animation.PillowWriter(fps=FPS), dpi=90)
    plt.close(fig)
    return cels
