"""Palaiž visu projekta analīzi ar vienu komandu:

    python src/palaist_analizi.py

Rezultātā tiek izveidoti:
  results/rezultati.csv           - aprēķinu rezultātu tabula
  results/kopsavilkums.txt        - galveno rezultātu kopsavilkums
  results/plots/*.png             - visi grafiki
  results/animations/*.gif, *.png - animācija un tās atslēgas kadri
  report/generated/*.tex          - tabulas un skaitļi LaTeX ziņojumam
(Tie paši aprēķini soli pa solim ir aprakstīti piezīmju grāmatiņā code/ballistiskais_svarsts.ipynb.)
"""
import sys
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")   # grafiki tiek tikai saglabāti, logi netiek atvērti

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import animacija  # noqa: E402
import apstrade  # noqa: E402
import fizika  # noqa: E402
import grafiki  # noqa: E402
import simulacija  # noqa: E402


def _k(x, d):
    """Skaitlis ar d cipariem aiz komata, decimālkomats (LaTeX ar pakotni icomma)."""
    return f"{x:.{d}f}".replace(".", ",")


def _zinatniski(x):
    """Skaitlis formā a\\cdot 10^{b} LaTeX matemātikas režīmam."""
    eksp = int(np.floor(np.log10(abs(x))))
    return f"{_k(x / 10**eksp, 1)}\\cdot 10^{{{eksp}}}"


def papildu_parbaudes(r):
    """Rezultātu pārbaudes, kas nav iekļautas aprekinat_visu()."""
    par = r["par"]
    m_l, m_r, l = par["m_l"][0], par["m_r"][0], par["l"][0]
    # 1) Protokola aprēķina piemērs (H = 10 cm, s = 2,66 cm, mazo leņķu formula)
    protokols = fizika.lodes_atrums(0.0266, m_l, m_r, l, precizi=False)
    # 2) Simulācijas enerģijas saglabāšanās un salīdzinājums ar analītisko nobīdi
    sim = simulacija.simulet_svarstu(r["v_pec"][-1], l, t_beigas=5 * simulacija.svarsta_periods(l))
    energija = simulacija.energijas_novirze(sim, l)
    s_sim = simulacija.prognozeta_nobide(r["H"], m_l, m_r, l, fizika.BETA_RIPO)
    s_an = fizika.nobide_no_lodes_atruma(fizika.teoretiskais_atrums(r["H"]), m_l, m_r, l)
    # 3) Monte Karlo un kļūdu pārneses formulas salīdzinājums
    mk_starpiba = np.max(np.abs(r["mk_std"] / r["dv_l"] - 1))
    return {
        "protokols": protokols, "energija": energija,
        "s_sim_vs_an": np.max(np.abs(s_sim / s_an - 1)), "s_ripo": s_sim,
        "s_slid": simulacija.prognozeta_nobide(r["H"], m_l, m_r, l, fizika.BETA_SLID),
        "mk_starpiba": mk_starpiba,
    }


def ierakstit_latex(r, p, mape=apstrade.ATSKAITES_MAPE / "generated"):
    """Ieraksta tabulas un skaitļus, ko izmanto LaTeX ziņojums (lai tie vienmēr sakristu ar kodu)."""
    mape.mkdir(parents=True, exist_ok=True)
    H_cm, s_cm = r["H"] * 100, r["s"] * 100

    rindas = [f"{_k(H, 0)} & " + " & ".join(_k(x, 1) for x in s) + f" & {_k(sv, 2)} \\\\"
              for H, s, sv in zip(H_cm, s_cm, r["nob"]["vid"] * 100)]
    (mape / "datu_tabula.tex").write_text("\n".join(rindas) + "\n", encoding="utf-8")

    rindas = []
    for i in range(len(H_cm)):
        rindas.append(
            f"{_k(H_cm[i], 0)} & ${_k(r['nob']['vid'][i] * 100, 2)} \\pm {_k(r['nob']['kop'][i] * 100, 2)}$"
            f" & ${_k(r['v_l'][i], 3)} \\pm {_k(r['dv_l'][i], 3)}$"
            f" & ${_k(r['v_ripo'][i], 3)} \\pm {_k(r['dv_ripo'][i], 3)}$"
            f" & ${_k(r['v_slid'][i], 3)}$ & {_k(r['attieciba'][i] * 100, 1)} & {_k(r['beta_katram'][i], 2)} \\\\")
    (mape / "rezultatu_tabula.tex").write_text("\n".join(rindas) + "\n", encoding="utf-8")

    bf, lin = r["beta_fit"], r["lin"]
    rho = np.sqrt(fizika.BETA_RIPO / bf["beta"])   # kontakta rādiusa attiecība, ja lode ripo pa sliedēm
    s_parsniegums = p["s_ripo"] / r["nob"]["vid"] - 1   # par cik ideālā ripošana pārsniedz izmērīto nobīdi
    vertibas = {
        "StudentT": _k(r["nob"]["t"], 2),
        "BetaFit": _k(bf["beta"], 2), "BetaFitKluda": _k(bf["dbeta"], 2),
        "ChiKv": _k(bf["chi2"], 1), "BrivPak": str(bf["bp"]),
        "PVertiba": _k(1 - stats.chi2.cdf(bf["chi2"], bf["bp"]), 2),
        "SRelMin": _k(s_parsniegums.min() * 100, 0), "SRelMax": _k(s_parsniegums.max() * 100, 0),
        "LinA": _k(lin["a"], 2), "LinAKluda": _k(lin["da"], 2),
        "LinB": _k(lin["b"], 2), "LinBKluda": _k(lin["db"], 2), "LinRkv": _k(lin["r2"], 3),
        "LinBeta": _k(lin["beta"], 2), "LinBetaKluda": _k(lin["dbeta"], 2),
        "LinHnulle": _k(lin["H0"] * 100, 1),
        "AttMin": _k(r["attieciba"].min() * 100, 0), "AttMax": _k(r["attieciba"].max() * 100, 0),
        "EnMin": _k(r["energijas_attieciba"].min() * 100, 0), "EnMax": _k(r["energijas_attieciba"].max() * 100, 0),
        "EnModelis": _k((1 + fizika.BETA_RIPO) / (1 + bf["beta"]) * 100, 0),
        "EnSadursme": _k(r["energija_sadursme"] * 100, 1),
        "EnZudSadursme": _k((1 - r["energija_sadursme"]) * 100, 1),
        "MazoLenkuMax": _k(np.abs(r["mazo_lenku_kluda"]).max() * 100, 3),
        "RelMin": _k(r["rel"].min() * 100, 1), "RelMax": _k(r["rel"].max() * 100, 1),
        "RelMasas": _k(np.sqrt(r["ieguldijumi"]["masas m_l, m_r"][0]) * 100, 2),
        "RelGarums": _k(np.sqrt(r["ieguldijumi"]["diega garums l"][0]) * 100, 3),
        "ProtokolaPiemers": _k(p["protokols"], 4),
        "SimEnergija": _zinatniski(p["energija"]),
        "SimVsAnalit": _zinatniski(max(p["s_sim_vs_an"], 1e-16)),
        "MKStarpiba": _k(p["mk_starpiba"] * 100, 1),
        "SMeritsMax": _k(r["nob"]["vid"][-1] * 100, 2), "SRipoMax": _k(p["s_ripo"][-1] * 100, 2),
        "SSlidMax": _k(p["s_slid"][-1] * 100, 2),
        "SRipoMin": _k(p["s_ripo"][0] * 100, 2), "SMeritsMin": _k(r["nob"]["vid"][0] * 100, 2),
        "RhoAttieciba": _k(rho, 2),
        "VlMin": _k(r["v_l"].min(), 2), "VlMax": _k(r["v_l"].max(), 2),
        "hMin": _k(r["h"].min() * 1000, 2), "hMax": _k(r["h"].max() * 1000, 2),
        "VpecMax": _k(r["v_pec"].max(), 3),
    }
    teksts = "% Automātiski ģenerēts ar src/palaist_analizi.py - nelabot ar roku\n"
    teksts += "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in vertibas.items()) + "\n"
    (mape / "vertibas.tex").write_text(teksts, encoding="utf-8")
    return vertibas


def kopsavilkums(r, p):
    """Galveno rezultātu kopsavilkums teksta formā."""
    bf, lin = r["beta_fit"], r["lin"]
    rindas = [
        "BALLISTISKĀ SVĀRSTA DATU ANALĪZES KOPSAVILKUMS",
        "=" * 46,
        apstrade.rezultatu_tabula(r).round(4).to_string(index=False),
        "",
        f"Stjūdenta koeficients (95 %, n = {r['nob']['n']}): {r['nob']['t']:.3f}",
        f"Pielāgotais efektīvais beta: {bf['beta']:.3f} ± {bf['dbeta']:.3f} "
        f"(chi^2 = {bf['chi2']:.2f}, brīvības pakāpes {bf['bp']})",
        f"Lineārā regresija v^2 = a H + b: a = {lin['a']:.3f} ± {lin['da']:.3f} m/s^2, "
        f"b = {lin['b']:.3f} ± {lin['db']:.3f} m^2/s^2, R^2 = {lin['r2']:.4f}",
        f"Lodītes enerģijas daļa, kas saglabājas pēc sadursmes: {r['energija_sadursme'] * 100:.1f} %",
        f"Mazo leņķu formulas lielākā relatīvā kļūda mērījumos: {np.abs(r['mazo_lenku_kluda']).max() * 100:.4f} %",
        "",
        "PĀRBAUDES",
        f"Protokola piemērs (s = 2,66 cm, mazo leņķu formula): v_l = {p['protokols']:.5f} m/s "
        "(protokolā 1,03132 m/s)",
        f"Simulācijas mehāniskās enerģijas relatīvā novirze 5 periodos: {p['energija']:.1e}",
        f"Simulētās un analītiskās nobīdes lielākā relatīvā starpība: {p['s_sim_vs_an']:.1e}",
        f"Monte Karlo izkliedes un kļūdu pārneses lielākā relatīvā starpība: {p['mk_starpiba'] * 100:.2f} %",
    ]
    return "\n".join(rindas)


def saglabat_visu(r, ar_animaciju=True):
    """Saglabā visus rezultātu failus. Atgriež kopsavilkuma tekstu."""
    p = papildu_parbaudes(r)
    apstrade.REZULTATU_MAPE.mkdir(parents=True, exist_ok=True)
    apstrade.rezultatu_tabula(r).to_csv(apstrade.REZULTATU_MAPE / "rezultati.csv", index=False,
                                        float_format="%.6g", encoding="utf-8")
    teksts = kopsavilkums(r, p)
    (apstrade.REZULTATU_MAPE / "kopsavilkums.txt").write_text(teksts + "\n", encoding="utf-8")
    ierakstit_latex(r, p)
    grafiki.visi_grafiki(r)
    if ar_animaciju:
        animacija.izveidot_animaciju(r)
    return teksts


def main():
    # Windows konsolē nodrošina latviešu burtu un grieķu simbolu izvadi
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    r = apstrade.aprekinat_visu()
    print(saglabat_visu(r))
    print("\nRezultāti saglabāti mapē:", apstrade.REZULTATU_MAPE)


if __name__ == "__main__":
    main()
