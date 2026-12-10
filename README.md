# ABBA Almere — versie 2026.12

Dashboard voor analyse van rioolgemalen, waterhoogte, pompstatus, geschat debiet en neerslag uit Lizard.

## Snel starten (Windows)

Pak de volledige zip uit, open PowerShell in deze map en voer uit:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_abba.py
```

Gebruik `python` in plaats van `py -3.15` als je een andere compatibele Python-installatie gebruikt. Open http://localhost:8501. Stop met Ctrl+C. `runtime.txt` en `.python-version` vragen Python 3.15 aan; kies bij Streamlit Community Cloud ook expliciet Python 3.15 bij Advanced settings (herdeploy indien nodig). Deploy alle bestanden, inclusief `rain_analysis.py`.

Voer een Lizard API-key in via de sidebar of maak lokaal `.streamlit/secrets.toml` met:

```toml
LIZARD_API_KEY = "jouw-key"
```

Deel of commit dit bestand nooit. Een server-secret geeft bezoekers toegang via de ingestelde sleutel; beveilig de hosting met passende toegangscontrole.

## Dashboard gebruiken

1. Selecteer een gemaal op naam of code; de sortering volgt de keuze.
2. Kies een periode (standaard afgelopen zeven dagen, maximaal 31 dagen). Met de vier halve/hele-periodeknoppen verschuif je het venster en worden gegevens opgehaald. Reset met 'Terug naar afgelopen week'.
3. Controleer LT5, P1 en P2. P2 is standaard geselecteerd als de voorkeurslocatie herkenbaar P2 bevat. Controleer dat de statusreeksen echt bij het gemaal horen; kies geen P2 als die fysiek afwezig is.
4. Controleer A-peil, B-peil en oppervlakte. De defaults zijn geen gevalideerde vervanging voor ontbrekende metadata. A moet groter zijn dan B; oppervlakte moet positief zijn.
5. Bekijk draaiuren, starts en gemiddeld debiet per pomp-draaiuur. Sleep voor pan, gebruik het vergrootglas voor zoom. Pan/zoom wijzigt niet de API-periode. Scrollzoom staat aan.
6. Met 'Debietlijn clippen' begrens je alleen de grafiek en `output_plot`, niet de berekening, KPI’s of neerslaganalyse.
7. Open 'Neerslag en instroom → Statistische analyse'. Kies 15/30/60 minuten (default 60), maximale vertraging 6/12/24/48 uur (default 24) en rastereenheid. Controleer eerst bij Lizard of de rasterwaarden mm per 5 minuten of mm/uur zijn en of de timestamp het interval afsluit. Andere eenheden/tijdlabels vereisen aanpassing. De standaard mm/5 min is een aanname, geen bevestigde bronmetadata.
8. Bekijk de correlatiecurve, kies een vertraging, lees Pearson, Spearman, R² en aantal meetparen. De scatterplot gebruikt regen vóór de instroom met de geselecteerde vertraging. De tijdgrafiek toont beide onverschoven. Een positieve lag betekent dat de regen eerder valt. Hoge correlatie bewijst geen foutaansluiting. Kies bij voorkeur meerdere buien én droge dagen binnen 2–4 weken. Bij weinig geldige data verschijnt geen score.
9. Exporteer Excel. `meta` bevat periode/parameters, `KPIs` de bestaande KPI’s, `input_*` brondata, `output_reken` de ongeclipte ABBA-output en `output_plot` de grafiekdata. Extra bladen: `regen_instellingen`, `regen_tijdvakken`, `regen_correlatie`, indien beschikbaar `regen_regressie` en `regen_meetparen`. Tijden in Excel zijn UTC zonder timezone, in de app lokaal. De analyse gebruikt een aparte, strengere instroomschatting dan `output_reken`.

## Interpretatie

Pearson r loopt van -1 tot +1 (lineair), Spearman meet monotone samenhang op rangorde. R² is het kwadraat van Pearson bij de getoonde enkelvoudige regressie met intercept. Het is geen voorspellende validatie. De regressiehelling is m³/uur per mm per gekozen interval; vergelijk uitsluitend gelijke intervallen. Bij veel droge uren of weinig onafhankelijke buien kan de uitkomst misleidend zijn. De hoogste correlatie over veel geteste vertragingen kan toevallig hoog zijn. Er worden daarom geen p-waarden of causale conclusies getoond.

## Problemen

- 401: sleutel controleren; time-out: kortere periode kiezen.
- Geen regen: controleer locatiecoördinaten, toegang tot raster en periode.
- Geen correlatie: controleer dekking in Excel; selecteer langer venster of andere aggregatie. Lange pompbedrijfstijden kunnen tot onvoldoende betrouwbare vulmomenten leiden.
- Bij ontbrekende of onjuiste P2: controleer de bronreeks; nooit P1 als P2 gebruiken.
- Voor onderhoud en bekende beperkingen: zie `TECHNIEK.md`.

### Versie 2026.13
De gemaalkeuze gebruikt een vaste code en callback; bij wisselen worden de reekskeuzes per gemaal geïnitialiseerd. De neerslaganalyse toont richting en sterkte van Pearson r, de regressie-instroom bij nul regen, verandering per mm en indicatief effectief oppervlak. De percentages gelden voor 1 mm binnen het gekozen aggregatieinterval, niet noodzakelijk één uur. De indicatoren worden ook geëxporteerd.

### Versie 2026.14
Python 3.15 (standaard CPython, geen free-threaded build). Maak een nieuwe virtualenv, installeer de vastgelegde directe dependencies met `python -m pip install --only-binary=:all: -r requirements.txt`, controleer met `python -m pip check` en `python -m unittest discover -s tests -v`. Zie TECHNIEK.md voor beveiligingscontrole. De doelomgeving is nog niet integraal getest.
