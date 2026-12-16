# Metrics Backlog

Metriques identifiees pour enrichir l'analyse trail running, classees par priorite.

## Implementees

- **Grade-Adjusted Pace (GAP)** — Allure equivalente plat via polynome de Minetti
- **Profil de performance par gradient** — Allure + FC par tranche de pente (-20% a +20%)
- **Efficiency Factor (EF)** — GAP moyen / FC moyenne, tendance sur footings (`vs efficiency`, `vs cycle`)
- **Decoupling aerobie (Pa:HR)** — `aerobic_decoupling_pct` dans `vs analyze` : ratio allure graduee normalisee (NGP) / FC, 1re vs 2e moitie (temps en mouvement), 10 premieres min exclues, >= 30 min restantes. `(r1 - r2) / r1 * 100`. Lu seulement sur sortie >= 1h non qualitative (< 5% = solide)
- **Training Stress Score (rTSS) + PMC** — `tss` / `intensity_factor` / `ngp` par activite (IF = NGP / allure seuil config, `rTSS = h * IF^2 * 100` ; hrTSS par reserve cardiaque pour velo/rando/sans GPS) ; `vs load` : CTL 42 j / ATL 7 j / TSB, rampe hebdo, fenetre d'affutage

## Top priorite

_(vide — les trois metriques ci-dessus sont implementees)_

## Haute valeur

- **Performance en descente** — Degradation descente 24.5% > montee sur ultra (etude PMC). Comparer allure descente debut vs fin de sortie longue.
- **Puissance estimee (sans capteur)** — GOVSS : `Power = vitesse * ECOR * masse`. ECOR baseline ~0.98 kJ/kg/km plat. Normalise l'effort sur tout terrain.
- **Pace Variability Index** — Ratio allure normalisee / allure moyenne. Plus c'est haut, plus le pacing est irregulier.

## Bonus (si donnees disponibles)

- **Stride dynamics** — Vertical oscillation (cible 5-10cm), GCT, L/R balance. Tracer degradation sur sorties longues = fatigue musculaire.
- **Categorisation des montees** — Detecter et categoriser les montees (Cat 5 a HC), tracker VAM par type dans le temps.
- **DFA alpha1** — Si RR intervals disponibles. Seuil aerobie a 0.75, anaerobique a 0.50.
- **Critical Speed / Power-Duration curve** — Vitesse critique = max soutenable ~30-60min. D' = reserve au-dessus. Guide prescription intensite.
- **Temperature / altitude correlation** — FIT enregistre la temperature. Correler avec derive FC et degradation allure.

## Sources

- TrainingPeaks: Normalized Graded Pace, Aerobic Decoupling, Efficiency Factor, TSS
- Fellrnr: Grade Adjusted Pace (polynome Minetti)
- PickleTech: Profil gradient individualise (analyse Kilian Jornet)
- Runalyze: GAP, categorisation montees, puissance estimee
- PMC: Downhill sections in trail ultramarathons (etude 16,518 athletes)
- Stryd: ECOR, analyse puissance course
- COROS: Advanced Running Metrics (stride dynamics)
