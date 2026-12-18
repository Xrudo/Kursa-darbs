# Lodītes kustības ātruma noteikšana ar ballistisko svārstu

**Kursa darbs** studiju kursā BM0175 „Python izmantošana inženiertehnisku uzdevumu analīzei, simulācijai un vizualizācijai” (RTU, 2026).

![Ballistiskā svārsta animācija](results/animations/ballistiskais_svarsts.gif)

## Projekta apraksts un mērķis

Projekta pamatā ir fizikas laboratorijas darbs Nr. 1.6.1 „Lodītes kustības ātruma noteikšana ar ballistisko svārstu”. Tajā lodīte noripo pa slīpu plakni no augstuma *H* = 10…50 cm un ietriecas ballistiskajā svārstā, kas iekārts uz četriem diegiem. No svārsta maksimālās nobīdes *s*, izmantojot impulsa un enerģijas nezūdamības likumus, aprēķina lodītes ātrumu pirms sadursmes.

**Mērķis:** ar Python apstrādāt visus laboratorijas darba mērījumus, noteikt lodītes ātrumu un tā kļūdu, salīdzināt to ar teorētisko ātrumu un noskaidrot, kāpēc tie atšķiras. Python šajā projektā:

- apstrādā visus 25 mērījumus un aprēķina kļūdas ar Stjūdenta koeficientu;
- aprēķina lodītes ātrumu ar precīzo un mazo leņķu formulu;
- pārbauda kļūdu pārneses formulu ar Monte Karlo metodi (200 000 paraugu);
- ar mazāko kvadrātu metodi pielāgo modeli un novērtē to ar χ² kritēriju;
- skaitliski risina svārsta kustības vienādojumu bez mazo leņķu tuvinājuma (`scipy.integrate.solve_ivp`);
- pēta svārsta masas ietekmi uz mērījuma precizitāti;
- izveido 10 grafikus un eksperimenta animāciju.

## Autori

- **Rūdolfs Berķis**
- **Martins Čižiks**

## Katra grupas dalībnieka ieguldījums

| Darbs | Rūdolfs Berķis | Martins Čižiks |
|---|:---:|:---:|
| Laboratorijas darba 1.6.1 mērījumi (protokols Nr. 5) | ✔ | ✔ |
| Protokola aizpildīšana un teorētiskais pamatojums | ✔ | ✔ |
| Datu pārrakstīšana CSV failos | ✔ | ✔ |
| Python koda izstrāde un pārbaude | ✔ | ✔ |
| Rezultātu analīze un secinājumi | ✔ | ✔ |
| Ziņojuma (LaTeX) un README sagatavošana | ✔ | ✔ |

Abi autori laboratorijas darbu veica kopā (abi norādīti protokolā kā darba izpildītāji), un projekta izstrādē abi ieguldīja līdzvērtīgu darbu. Python koda, ziņojuma un dokumentācijas sagatavošanā izmantots mākslīgā intelekta asistents Claude (Anthropic).

## Projekta faili un mapes

```
Kursa-darbs/
├── README.md                     – šis apraksts
├── requirements.txt              – nepieciešamās Python bibliotēkas
├── code/
│   └── ballistiskais_svarsts.ipynb  – galvenais projekta fails: visa analīze soli pa solim ar paskaidrojumiem
├── src/                          – Python moduļi, ko izmanto piezīmju grāmatiņa
│   ├── fizika.py                 – fizikālās sakarības (impulss, enerģija, ģeometrija, teorētiskais ātrums)
│   ├── apstrade.py               – datu nolasīšana, statistika, kļūdu pārnese, Monte Karlo, modeļa pielāgošana
│   ├── simulacija.py             – svārsta kustības vienādojuma skaitliskā risināšana
│   ├── grafiki.py                – visi grafiki
│   ├── animacija.py              – eksperimenta animācija (GIF)
│   └── palaist_analizi.py        – visas analīzes palaišana ar vienu komandu
├── data/
│   ├── eksperimentalie_dati.csv  – izmērītie augstumi H un nobīdes s1…s5 (no protokola, cm)
│   └── iekartas_parametri.csv    – lodītes un svārsta masa, diegu garums, mērinstrumentu kļūdas
├── results/
│   ├── rezultati.csv             – aprēķinu rezultātu tabula
│   ├── kopsavilkums.txt          – galveno rezultātu un pārbaužu kopsavilkums
│   ├── plots/                    – 10 grafiki (PNG)
│   └── animations/               – animācija (GIF) un tās ekrānšāviņi (PNG)
└── report/
    ├── projekta_zinojums.pdf     – projekta ziņojums (gatavs lasīšanai)
    ├── projekta_zinojums.tex     – ziņojuma LaTeX pirmkods
    └── generated/                – ar Python ģenerētās tabulas un skaitļi ziņojumam
```

Datu failos skaitļi rakstīti ar decimālpunktu (CSV formāta prasība), grafikos un ziņojumā – ar decimālkomatu.

## Nepieciešamā programmatūra un bibliotēkas

- **Python 3.10** vai jaunāks (pārbaudīts ar Python 3.14)
- Bibliotēkas (sk. `requirements.txt`):
  - `numpy` – masīvu aprēķini
  - `scipy` – Stjūdenta sadalījums, `curve_fit`, `linregress`, `solve_ivp`
  - `matplotlib` – grafiki un animācija
  - `pandas` – tabulas un CSV faili
  - `pillow` – GIF animācijas saglabāšana
  - `jupyter`, `nbconvert`, `ipykernel` – piezīmju grāmatiņas atvēršana un palaišana
- *(Pēc izvēles)* ziņojuma kompilēšanai: XeLaTeX, piemēram, [Tectonic](https://tectonic-typesetting.github.io/) vai Overleaf ar XeLaTeX kompilatoru. Gatavs PDF jau ir mapē `report/`.

## Kā palaist projektu

**1. Lejupielādēt projektu un uzstādīt bibliotēkas**

Windows (PowerShell):
```powershell
git clone https://github.com/Xrudo/Kursa-darbs.git
cd Kursa-darbs
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS:
```bash
git clone https://github.com/Xrudo/Kursa-darbs.git
cd Kursa-darbs
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2a. Atvērt galveno piezīmju grāmatiņu** (ieteicams – redzami visi soļi un paskaidrojumi):
```
jupyter notebook code/ballistiskais_svarsts.ipynb
```
Jupyter logā izvēlēties *Run → Run All Cells*. Piezīmju grāmatiņā rezultāti jau ir saglabāti, tāpēc tos var apskatīt arī bez palaišanas, piemēram, tieši GitHub vietnē.

**2b. Vai palaist visu analīzi ar vienu komandu:**
```
python src/palaist_analizi.py
```
Komanda aizņem ~40 s. Tā izdrukā rezultātu kopsavilkumu un no jauna izveido visus failus mapēs `results/` un `report/generated/`.

**3. (Pēc izvēles) Kompilēt ziņojumu:**
```
cd report
tectonic projekta_zinojums.tex
```

Lai analizētu citus mērījumus, pietiek nomainīt skaitļus failos `data/eksperimentalie_dati.csv` un `data/iekartas_parametri.csv` un palaist analīzi vēlreiz. Kods nav jāmaina.

## Rezultātu un secinājumu kopsavilkums

| H, cm | s̄ ± Δs, cm | v_l ± Δv_l, m/s | teorija (ripo) √(10gH/7), m/s | teorija (slīd) √(2gH), m/s | v_l / v_ripo |
|---:|---:|---:|---:|---:|---:|
| 10 | 2,66 ± 0,15 | 1,031 ± 0,058 | 1,184 | 1,401 | 87 % |
| 20 | 3,92 ± 0,14 | 1,520 ± 0,057 | 1,674 | 1,981 | 91 % |
| 30 | 4,64 ± 0,21 | 1,800 ± 0,084 | 2,050 | 2,426 | 88 % |
| 40 | 5,08 ± 0,14 | 1,971 ± 0,057 | 2,368 | 2,801 | 83 % |
| 50 | 5,56 ± 0,15 | 2,157 ± 0,060 | 2,647 | 3,132 | 81 % |

![Lodītes ātrums atkarībā no augstuma](results/plots/02_atrums_no_augstuma.png)

**Galvenie secinājumi**

1. Lodītes ātrums pirms sadursmes pieaug no **1,03 m/s** (H = 10 cm) līdz **2,16 m/s** (H = 50 cm). Relatīvā kļūda ir 2,8–5,7 %, un to gandrīz pilnībā nosaka nobīdes *s* nolasīšana.
2. Eksperimentālais ātrums ir **81–91 %** no teorētiskā ātruma ripošanai bez slīdēšanas. Starpība ir lielāka par mērījumu kļūdu, tātad tā ir sistemātiska. Sadursmes vietu sasniedz tikai 66–82 % no teorētiskās kinētiskās enerģijas.
3. Ātruma kvadrāts kļūdu robežās ir proporcionāls augstumam. Visus mērījumus apraksta modelis v = √(2gH/(1+β)) ar efektīvo koeficientu **β = 0,96 ± 0,06** (ideālai ripošanai β = 0,4; χ² = 6,4 ar 4 brīvības pakāpēm). Iespējamie zudumu cēloņi ir ripošana pa rievu vai sliedēm, berze un rādītāja pretestība.
4. Neelastīgajā sadursmē saglabājas tikai 9,2 % lodītes kinētiskās enerģijas, tāpēc ātrumu var noteikt tikai ar impulsa nezūdamības likumu.
5. **Aprēķinu pārbaudes:**
   - protokola aprēķina piemērs reproducēts precīzi (1,03132 m/s);
   - Monte Karlo kļūda sakrīt ar kļūdu pārneses formulu (starpība < 0,1 %);
   - mazo leņķu formula rada ≤ 0,065 % kļūdu;
   - simulācijā enerģija saglabājas ar precizitāti ~10⁻¹⁰.

Pilna analīze, kļūdu avoti un programmas ierobežojumi aprakstīti ziņojumā [`report/projekta_zinojums.pdf`](report/projekta_zinojums.pdf) un piezīmju grāmatiņā [`code/ballistiskais_svarsts.ipynb`](code/ballistiskais_svarsts.ipynb).
