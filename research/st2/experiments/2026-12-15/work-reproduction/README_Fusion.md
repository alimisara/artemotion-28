# ST2 — fusion et votes auxiliaires

Extraire à la racine de alimisara/artemotion-28 au commit 035f0941657f428b7e19bc744e2cab86c646e2b8. Python 3.12, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0. Les annotations, les modules research et les vecteurs OpenCLIP du dépôt sont nécessaires.

## Rejouer la recherche sur train
Exécuter dans cet ordre, depuis la racine du dépôt.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python cv_st2.py cv
python panel_cv.py cv
python multi.py cv
python fusion.py cv
python stack.py select
python final_cv.py cv
```

Le premier script régénère le cache des plis du précédent travail. La recherche compare 62 variantes, puis une combinaison exploratoire par régression des logits. La combinaison a été écartée. Les scores sont des scores de sélection sur Train. La sélection donne le même poids à la moyenne hiérarchique sur toutes les langues et à celle excluant les langues présentes sur moins de 30 tableaux admissibles. Le second passage change les cinq plis et utilise douze masquages et douze initialisations pour choisir la durée de la variante retenue. Les deux passages utilisent les mêmes tableaux. Ils ne constituent pas deux tests indépendants.

## Modèle et évaluation
Le réseau prédit les probabilités de chaque langue à partir des votes révélés, de vecteurs OpenCLIP et de régressions à noyau ajustées sur les tableaux du pli d'entraînement. Ces régressions utilisent des cibles auxiliaires issues de tous les votes binaires disponibles sur ces tableaux. Les caractéristiques d'entraînement utilisent une prédiction leave-one-out des régressions avec centrage commun au pli. Le réseau pondère les groupes de moins de cinq votes par 0,35 n/5. Les scores ne portent que sur les groupes admissibles. Le fichier panel_run/locked.json fixe la durée finale.

Pour reproduire directement le ZIP avec les paramètres fournis, seule la première commande ci-dessous est nécessaire. La seconde calcule le score Dev sur le ZIP. Aucune prédiction de dot n'est utilisée. Dev a été consulté dans des expériences antérieures et ne constitue pas un test inédit.

```bash
python final_cv.py predict
python final_cv.py evaluate
```

Le score de corrélation est le diagnostic local du dépôt. Aucun envoi à Codabench.
