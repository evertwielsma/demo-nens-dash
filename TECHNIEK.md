# Technische documentatie — 2026.12

## Structuur

- `streamlit_abba.py`: configuratie, API-client en caching, selectie, ABBA, grafieken, Excel, UI; hoofdentrypoint `main()`.
- `rain_analysis.py`: onafhankelijke statistische rekenfuncties zonder Streamlit/API.
- `requirements.txt`: oorspronkelijke dependencies met compatibiliteitsgrenzen en timezone-data.
- `runtime.txt`: Python 3.15 doelomgeving.
- `tests/test_rain_analysis.py`: synthetische regressietests; `python -m unittest discover -s tests -v` vanuit de projectmap.

## Datastroom

Lizard v4 → pumpstations → timeseries (locatieprefix) → LT5 events, P1/P2 status-events, locatie en metadata → ABBA → grafiek / KPI / export. Neerslag komt uit raster 730d6675-35dd-4a35-aa9b-bfb8155f9ca7 via puntquery EPSG:4326 op de LT5-coördinaat, interval 5m. API opvragen bevatten start/eindtijd in UTC. GET gebruikt retry en time-outs; paginering volgt `next`. Data-cache: 300 seconden, maximaal 128 entries per gecachete functie, token onderdeel van cachesleutel. Analyse gebruikt dezelfde opgehaalde data, geen extra calls. Periodeknoppen schrijven naar een pending state en passen widgets aan vóór creatie in volgende run.

## ABBA-berekening

Peil h wordt begrensd tussen B en A. Netto Q = oppervlakte × (h_i - h_(i-1)) / Δt × 3600 [m³/uur]. Positief = vulling, negatief = lediging. Versie 2026.12 corrigeert de volgorde van diff/filter waardoor ook het eerste geldige interval wordt meegenomen; resultaten kunnen iets wijzigen. `dt_s` en `within_abba` zijn toegevoegd voor audit en analyse. Pompstatus: bit 9 (nulgebaseerd), backward as-of koppeling. Vuldebietschatting uit twee dichtstbijzijnde positieve netto punten, inverse tijdsafstand; bestaande correctie Q_pomp = vuldebiet - Q_netto bij lediging en draaiende pomp blijft behouden. Interne pompdebieten zijn negatief, weergave positief.

## Statistische analyse

`analysis_inflow`: selecteer intervallen met beide waterstanden binnen A/B, niet-negatieve netto Q, meetgat ≤30 min, bekende status en beide pompen uit gedurende het interval. Bij geen P2 geselecteerd wordt aangenomen dat alleen P1 actief kan zijn. Status-event blijft geldig tot volgende event; onbekende initiële status leidt tot uitsluiting. Interpoleer lineair tussen betrouwbare vulpunten, uitsluitend als beide punten binnen 60 min liggen; geen extrapolatie. Dit is een afzonderlijke schatting, niet de legacy ABBA-vuldebietcorrectie. Voor intervallen met pompbedrijf is aanvoer dus geschat, geen directe meting.

`aggregate`: verdeel Q over volledige UTC tijdvakken volgens overlap van het werkelijke meetinterval [t-Δt,t), bereken tijdgewogen gemiddelde op beschikbare dekking. Vereis ≥80% dekking en meetgat ≤30 min. Regen wordt gesommeerd per tijdvak, of mm/uur eerst omgerekend naar mm/5 min door te delen door 12. Uitgangspunt is vijfminutenwaarden met eindtimestamp, volledig en op rastergrid. Negatieve en ontbrekende waarden worden niet als nul beschouwd; alleen tijdvakken met alle verwachte regenwaarden worden gebruikt. Deelperioden aan de randen worden overgeslagen. Parameters zijn startwaarden voor validatie, geen door Almere vastgestelde kwaliteitsnormen.

`lag_correlations`: verschuif de regelmatige regenreeks met k tijdvakken, zonder gaten dicht te trekken, en vergelijk met Q op tijdstip t. Per lag minimaal 24 geldige paren, minimaal vijf natte tijdvakken, variatie in beide variabelen. Pearson via pandas corr; Spearman via Pearson op gemiddelde rangen; regressie via NumPy polyfit. Geen extra SciPy nodig. Hoogste Pearson (niet absolute waarde) wordt als kandidaat voor positieve respons getoond, geen bewijs voor een echte transporttijd. Lag-afhankelijke dekking kan de rangorde beïnvloeden. Geen p-waarden: autocorrelatie en het zoeken over lags maken eenvoudige significantietoetsen onbetrouwbaar.

## Bekende beperkingen / vervolg

- Bestaande ABBA rekent bij gelijktijdige pompwerking hetzelfde totale ledigingsdebiet aan beide pompen toe. Daardoor kunnen KPI’s en pompvolumes worden overschat. Niet automatisch gewijzigd: individuele verdeling vraagt bedrijfskennis of pompcurves. Analyse gebruikt dit pompdebiet niet.
- Legacy vuldebietcorrectie kent geen maximale afstand tot vulpunten en valt terug op nul als er geen positieve punten zijn. Dit is behouden voor continuïteit; aanbevolen afzonderlijke validatie en kwaliteitsvlaggen. Ook legacy status vóór eerste event wordt nul en status op eindtijd wordt aan het interval gekoppeld; controleer overgangsmomenten en haal voorafgaand status-event op bij een volgende versie.
- De bestaande dagcumulatieve grafiek telt rasterwaarden direct op; verifieer bron-eenheid en tijdlabel. Nieuwe analyse heeft een eenheidskeuze, bestaande grafiek is niet aangepast. Eén rasterpunt is mogelijk niet representatief voor het hele bemalingsgebied.
- Metadata/defaults en statusbits zijn niet live geverifieerd. Fallback P1/P2-reeksselectie moet door gebruiker gecontroleerd worden. P2 default kiest alleen herkenbare P2-locatie; dubbele P1/P2 selectie wordt geblokkeerd.
- Bij zomer-/wintertijd kunnen lokale datum/tijd-inputs ambigu zijn; interne analyse is UTC. Geen aparte UI-keuze voor dubbele herfsturen.
- De analyse corrigeert nog niet voor droogweerprofiel, grondwater, seizoenen of verschillende buien. Volgende stap: droogweerprofiel per uur/weekday op basis van meerdere droge dagen, bereken regenafhankelijke extra instroom, volume per bui en validatie op onafhankelijke buien. Voor vergelijkingen over gemalen is bemalingsgebied-gemiddelde regen beter.
- Excel wordt vanaf 2026.14 via een uitgestelde downloadfunctie opgebouwd. Bij grotere datasets: tijdvakcache per dag en status-voorgeschiedenis. Voor nu blijft de 31-dagenlimiet behouden.
- Geen live Lizard- of browseracceptatietest uitgevoerd in deze omgeving; tests zijn synthetisch. Valideer bijv. gemaal 133_3 op droge/natte perioden, vergelijk originele en nieuwe ABBA-output, P2-selectie, pan-knoppen, clipping, export en regen-eenheid vóór productiegebruik.

### Interpretatie regressie (2026.13)
Indicatieve klassen voor |r|: [0,0.2) zeer zwak, [0.2,0.4) zwak, [0.4,0.6) matig, [0.6,0.8) sterk, [0.8,1] zeer sterk. Richting volgt het teken. Voor Q = b + a P met P in mm per interval van T minuten en Q in m³/uur: equivalent oppervlak = 1000 × a × T/60 m² (alleen bij positieve helling). Verandering bij 1 mm = 100 × a/b procent, alleen bij b > 0. De intercept is een regressieschatting, geen vastgesteld DWA-profiel. Het oppervlak is geen bewezen aangesloten oppervlak; de respons kan over meerdere intervallen uitgesmeerd zijn. Geen significantietoets of correctie voor dagelijks patroon; lagselectie kan samenhang overschatten.

### Beveiliging en runtime (2026.14)
Alle Lizard-requests worden beperkt tot HTTPS en het vaste API-host/path; redirects zijn uitgeschakeld. Een HTTP-sessie wordt per verzoek gemaakt en gesloten (geen cookies tussen gebruikers). Paginering stopt bij herhaling of 1000 pagina’s. Excel behandelt tekst niet als formule of hyperlink. XSRF en CORS blijven actief; foutdetails in de browser zijn uitgeschakeld. Gebruik persoonlijke read-only API-sleutels, geen gedeelde sleutel bij publiek bereikbare app; zet authenticatie vóór de app bij productie. TLS-verificatie blijft actief.
Directe dependencies zijn voorgestelde vaste versies, geen volledige transitieve lock. Maak na succesvolle installatie per doelplatform een lock met `python -m pip freeze > requirements-lock.txt`. Installeer `pip-audit` in een aparte auditomgeving en voer `pip-audit -r requirements-lock.txt` uit; herhaal regelmatig. Geen live CVE-scan of installatie van Python 3.15 beschikbaar tijdens deze revisie. 13 unit-tests uitgevoerd onder Python 3.13 met reeds aanwezige oudere NumPy/pandas. Geen browser- of Lizard-test.
