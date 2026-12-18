"""Ballistiskā svārsta fizikālās sakarības (laboratorijas darbs 1.6.1).

Visas funkcijas strādā ar SI vienībām (m, kg, s, m/s) un pieņem gan atsevišķus
skaitļus, gan NumPy masīvus, tāpēc tās var izmantot arī Monte Karlo aprēķinos.

Apzīmējumi (kā laboratorijas darba protokolā):
    m_l - lodītes masa,  m_r - svārsta masa,  l - svārsta diegu garums,
    s   - svārsta maksimālā horizontālā nobīde,  h - svārsta pacelšanās augstums,
    H   - augstums, no kura ripo lodīte,  v_l - lodītes ātrums pirms sadursmes,
    v   - svārsta (kopā ar lodīti) ātrums tūlīt pēc sadursmes.
"""
import numpy as np

G = 9.81  # brīvās krišanas paātrinājums, m/s^2 (tāda pati vērtība kā protokolā)

# Inerces momenta koeficients beta = I / (m r^2) dažādiem kustības modeļiem.
# Lodītes kinētiskā enerģija: E = m v^2 / 2 * (1 + beta).
BETA_RIPO = 2 / 5   # viendabīga lode ripo bez slīdēšanas pa plakni
BETA_SLID = 0.0     # lode slīd bez rotācijas (tikai translācija)


def pacelsanas_augstums(s, l):
    """Svārsta pacelšanās augstums h no horizontālās nobīdes s.

    Svārsta masas centrs pārvietojas pa riņķa līniju ar rādiusu l, tāpēc
    s^2 = l^2 - (l - h)^2  =>  h = l - sqrt(l^2 - s^2).
    """
    s = np.asarray(s, dtype=float)
    return l - np.sqrt(l**2 - s**2)


def atrums_pec_sadursmes(s, l, g=G):
    """Svārsta ātrums tūlīt pēc sadursmes (precīzā formula).

    Pēc sadursmes sistēmas kinētiskā enerģija pārvēršas potenciālajā:
    (m_l + m_r) v^2 / 2 = (m_l + m_r) g h  =>  v = sqrt(2 g h).
    """
    return np.sqrt(2 * g * pacelsanas_augstums(s, l))


def atrums_pec_sadursmes_mazi_lenki(s, l, g=G):
    """Tas pats ātrums mazu novirzes leņķu tuvinājumā.

    Ja s << l, tad h ~ s^2 / (2 l), un v = s * sqrt(g / l). Šo formulu
    izmanto protokolā; programmā to salīdzina ar precīzo formulu.
    """
    return np.asarray(s, dtype=float) * np.sqrt(g / l)


def masu_koeficients(m_l, m_r):
    """Koeficients (1 + m_r / m_l), kas no impulsa nezūdamības sasaista v_l un v."""
    return 1 + m_r / m_l


def lodes_atrums(s, m_l, m_r, l, g=G, precizi=True):
    """Lodītes ātrums pirms sadursmes, izmantojot impulsa nezūdamības likumu.

    Sadursme ir pilnīgi neelastīga (lodīte paliek svārsta uztvērējā):
    m_l v_l = (m_l + m_r) v  =>  v_l = (1 + m_r / m_l) v.
    Ar precizi=False izmanto mazo leņķu formulu v_l = (1 + m_r/m_l) s sqrt(g/l).
    """
    if precizi:
        v = atrums_pec_sadursmes(s, l, g)
    else:
        v = atrums_pec_sadursmes_mazi_lenki(s, l, g)
    return masu_koeficients(m_l, m_r) * v


def teoretiskais_atrums(H, beta=BETA_RIPO, g=G):
    """Lodītes ātrums pēc noripošanas no augstuma H, ja nav enerģijas zudumu.

    Enerģijas nezūdamība: m g H = m v^2 / 2 + I w^2 / 2 = m v^2 / 2 (1 + beta)
    =>  v = sqrt(2 g H / (1 + beta)).
    beta = 2/5 dod v = sqrt(10/7 g H)  (ripošana, protokolā v_{v+r}),
    beta = 0   dod v = sqrt(2 g H)     (slīdēšana, protokolā v_v).
    """
    H = np.asarray(H, dtype=float)
    return np.sqrt(2 * g * H / (1 + beta))


def efektivais_beta(v, H, g=G):
    """Efektīvais koeficients beta, kas izskaidro izmērīto ātrumu: beta = 2 g H / v^2 - 1.

    Tajā "ieslēgti" visi enerģijas zudumi un rotācijas enerģija.
    """
    return 2 * g * np.asarray(H, dtype=float) / np.asarray(v, dtype=float) ** 2 - 1


def nobide_no_lodes_atruma(v_l, m_l, m_r, l, g=G):
    """Apgrieztais uzdevums: maksimālā nobīde s, ja zināms lodītes ātrums v_l.

    v = v_l / (1 + m_r/m_l);  h = v^2 / (2 g);  s = sqrt(l^2 - (l - h)^2).
    """
    v = np.asarray(v_l, dtype=float) / masu_koeficients(m_l, m_r)
    h = v**2 / (2 * g)
    return np.sqrt(l**2 - (l - h) ** 2)


def energijas_dala_pec_sadursmes(m_l, m_r):
    """Kāda daļa lodītes kinētiskās enerģijas saglabājas pēc neelastīgās sadursmes.

    E_pēc / E_pirms = m_l / (m_l + m_r); pārējā daļa pārvēršas siltumā un deformācijā.
    """
    return m_l / (m_l + m_r)
