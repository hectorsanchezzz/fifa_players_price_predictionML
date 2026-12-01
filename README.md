# Predicció del Valor de Jugadors FIFA

Projecte de *Machine Learning* que estima el valor que un dataset de FIFA assigna a cada jugador (`value_euro`).

> El target **no és un preu de traspàs real**. Un residu gran no demostra que un jugador estigui infravalorat al mercat.

## Resultats

Model final: `HistGradientBoostingRegressor` ajustat, entrenat sobre `log(value_euro)` amb **quatre variables**: `overall_rating`, `potential`, `age` i posició principal.

| Test (3.540 jugadors) | R² | RMSE | MAE | MdAPE |
|---|---|---|---|---|
| **Model final** | **0,9942** | **437.919 €** | **67.404 €** | **1,7 %** |
| Baseline (mediana) | -0,0859 | 6.000.557 € | 2.052.754 € | 75,0 % |

MdAPE: error percentual absolut medià.

![Predicció vs. realitat](figures/08_avaluacio_test.png)

### Comparació de models

Validació creuada de 5 folds **només sobre el train** (14.159 jugadors), sense ajustar. Criteri de selecció: MAE.

| Model | R² | RMSE | MAE | MdAPE |
|---|---|---|---|---|
| HistGradientBoosting bàsic (log) | 0,9913 | 521.086 € | 92.660 € | 2,2 % |
| HistGradientBoosting (log) | 0,9903 | 553.655 € | 116.252 € | 2,8 % |
| Random Forest bàsic (log) | 0,9820 | 754.172 € | 129.994 € | 1,7 % |
| Random Forest (log) | 0,9813 | 757.922 € | 150.641 € | 3,0 % |
| Regressió lineal (log) | 0,8068 | 2.461.167 € | 509.080 € | 13,5 % |
| Regressió lineal | 0,6184 | 3.473.888 € | 1.896.659 € | 138,4 % |
| Baseline (mediana) | -0,1030 | 5.913.830 € | 2.161.641 € | 76,4 % |

"Bàsic" indica les quatre variables; la resta utilitza totes les variables (excepte la baseline, que no en fa servir cap). El candidat seleccionat s'ajusta amb `RandomizedSearchCV`: el MAE de validació baixa de 92.660 € a 73.698 € (aquesta última xifra és optimista, perquè és la que s'ha optimitzat).

**XGBoost:** el notebook l'afegeix a la comparació si està instal·lat, però els resultats publicats **s'han generat sense XGBoost**.

## Canvis respecte a la primera versió

- **Target:** els 255 jugadors sense `value_euro` s'eliminen. Abans rebien la mitjana, i alguns acabaven al test.
- **Alçades:** es corregeix una probable conversió errònia (152,40 → 177,80 i 154,94 → 180,34 cm). És una hipòtesi no verificada amb la font original i es pot desactivar.
- **Categories:** les etiquetes úniques de `body_type` s'agrupen, igual que les categories poc freqüents.
- **Validació:** el test se separa abans de l'EDA; els models es comparen amb validació creuada sobre el train.
- **Mètriques:** target en logaritme, MAE i MdAPE, baselines i errors per tram de valor.
- **Interpretabilitat:** importància per permutació en lloc de SHAP.

Les xifres antigues (XGBoost, R² 0,975) **no són directament comparables**: han canviat les dades i el protocol d'avaluació.

## Limitacions

- El test no és del tot verge: la idea del model de quatre variables va sorgir d'una auditoria prèvia sobre tot el dataset.
- És una sola partició de test, amb només 9 jugadors de més de 50 M€. En aquest tram l'error és més alt (MdAPE 4,8 %).
- La millor configuració té alguns paràmetres als extrems de la graella.
- No hi ha validació temporal ni comparació amb traspassos reals.
- L'origen i la llicència del dataset encara no estan documentats.

## Estructura

```
data/        fifa_players.csv
notebooks/   price_prediction.ipynb
figures/     gràfics generats pel notebook
reports/     informe i presentació de la primera versió
```

`reports/` es conserva com a registre de l'entrega original. **No reflecteix aquestes correccions.**

## Execució

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook price_prediction.ipynb
```

Executeu totes les cel·les en ordre. La comparació i l'ajust poden trigar uns quants minuts.

## Autors

Héctor Sánchez i Roger Garcia
