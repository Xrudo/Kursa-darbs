"""Ballistiskā svārsta kustības skaitliskā simulācija.

Svārsts ir iekārts uz četriem vienāda garuma diegiem, tāpēc tas negriežas, bet
pārvietojas paralēli sev. Tā masas centrs kustas pa riņķa līniju ar rādiusu l,
un kustības vienādojums ir tāds pats kā matemātiskajam svārstam:

    d^2(theta)/dt^2 = -(g / l) sin(theta),

kur theta ir diegu novirzes leņķis. Vienādojumu risina bez mazo leņķu tuvinājuma
ar scipy.integrate.solve_ivp. Sākuma nosacījumi pēc sadursmes:
theta(0) = 0, d(theta)/dt(0) = v / l.
"""
import numpy as np
from scipy.integrate import solve_ivp

import fizika


def svarsta_periods(l, g=fizika.G):
    """Mazu svārstību periods T = 2 pi sqrt(l / g)."""
    return 2 * np.pi * np.sqrt(l / g)


def simulet_svarstu(v0, l, g=fizika.G, t_beigas=None, punkti=2001):
    """Simulē svārsta kustību pēc sadursmes.

    v0 - svārsta ātrums tūlīt pēc sadursmes, m/s; l - diegu garums, m.
    Atgriež vārdnīcu ar laiku t, leņķi theta, leņķisko ātrumu omega,
    horizontālo nobīdi x un pacelšanās augstumu y (visi masīvi, SI vienībās).
    """
    if t_beigas is None:
        t_beigas = svarsta_periods(l, g)

    def labas_puses(t, y):
        theta, omega = y
        return [omega, -(g / l) * np.sin(theta)]

    t = np.linspace(0.0, t_beigas, punkti)
    atr = solve_ivp(labas_puses, (0.0, t_beigas), [0.0, v0 / l], t_eval=t,
                    method="DOP853", rtol=1e-10, atol=1e-12)
    theta, omega = atr.y
    return {
        "t": atr.t, "theta": theta, "omega": omega,
        "x": l * np.sin(theta), "y": l * (1 - np.cos(theta)),
    }


def maksimala_nobide(v0, l, g=fizika.G):
    """Maksimālā horizontālā nobīde no simulācijas (pirmā ceturtdaļperioda laikā)."""
    sim = simulet_svarstu(v0, l, g, t_beigas=0.5 * svarsta_periods(l, g), punkti=20001)
    return sim["x"].max()


def energijas_novirze(sim, l, g=fizika.G):
    """Simulācijas pārbaude: mehāniskās enerģijas relatīvā maksimālā novirze.

    Enerģija uz masas vienību: E = (l omega)^2 / 2 + g l (1 - cos theta).
    Bez berzes tai jābūt nemainīgai; novirze parāda skaitliskās metodes kļūdu.
    """
    E = 0.5 * (l * sim["omega"]) ** 2 + g * l * (1 - np.cos(sim["theta"]))
    return np.max(np.abs(E - E[0])) / E[0]


def prognozeta_nobide(H, m_l, m_r, l, beta, g=fizika.G):
    """Simulācijā prognozētā nobīde s, ja lodīte noripo no augstuma H bez zudumiem.

    Lodītes ātrums v_l = sqrt(2 g H / (1 + beta)); pēc sadursmes v = v_l / (1 + m_r/m_l);
    nobīdi s nosaka, simulējot svārsta kustību.
    """
    v_l = fizika.teoretiskais_atrums(H, beta, g)
    v = v_l / fizika.masu_koeficients(m_l, m_r)
    return np.array([maksimala_nobide(vi, l, g) for vi in np.atleast_1d(v)])
