---
title: "Préparation à la soutenance ArtEmotion-28"
subtitle: "Multilingual Cross-Cultural Sentiment Prediction through Multi-Source Learning"
author: "Alimi Sara Gankou"
lang: fr
geometry: margin=23mm
fontsize: 11pt
mainfont: Liberation Serif
sansfont: Liberation Sans
monofont: DejaVu Sans Mono
---

# Argument scientifique

**Question principale.** Le transfert à partir de plusieurs langues révélées améliore-t-il la prédiction du sentiment pour une langue cible par rapport au mélange officiel qui utilise une seule source ?

Chaque proportion observée provient de votes d'annotation liés à une œuvre. La langue regroupe des annotations dans l'échantillon. Le modèle estime une probabilité de vote positif. Les modèles ST2 sont ajustés sur Train multilingue. Le swahili est un cas d'étude et définit le critère historique du choix de modèle.

| Décision ou mesure | Résultat à vérifier à l'oral |
|:---|:---|
| Choix par CV multilingue | Logistique binomiale, 0,669894 bit en moyenne. Première parmi les candidats dans chacun des trois plis. |
| Choix par CV swahili historique | Rétrécissement $\lambda=0{,}5$, 0,757506 bit. La logistique donne 0,757522. |
| Development global | Mélange 0,795384, logistique 0,731006 et CatBoost 0,727855 bit. |
| Development swahili | Mélange 0,848917, rétrécissement $\lambda=0{,}5$ 0,779415, logistique 0,792472 et CatBoost 0,773021 bit. |
| Portée | 2 320 triplets, 83 tableaux et 21 cibles. Swahili, 147 triplets, 28 tableaux et 20 sources. |

La logistique améliore 19 cibles. Les deux exceptions sont l'indonésien et le kirghiz. Présenter ce résultat comme une comparaison descriptive dans le support Development. L'intervalle global du contraste logistique moins mélange est [−0,087761, −0,039492] bit. L'intervalle CatBoost moins logistique recouvre zéro. Il s'agit d'incertitude conditionnelle aux ajustements, distincte de la dispersion entre graines d'entraînement.

# Plan de parole

Le script anglais intégral est fourni dans `ST2_Oral_Script_EN.md`. L'ordre du diaporama réserve 7 min 40 s jusqu'à l'écran des questions. S'exercer avec un chronomètre et marquer les transitions sur les images ou les légendes.

| Diapositive | Temps | Repère de défense |
|:---|:---|:---|
| 1. Question | 0:00–0:18 | L'apprentissage et la sélection primaire sont multilingues. |
| 2. Illustration ST2 | 0:18–0:50 | Chez Crivelli, quatre sources révèlent des parts de 0 à 1. Gold swahili 3/5, logistique 0,585. |
| 3. Couverture | 0:50–1:18 | Vingt-huit langues brutes, 25 admissibles en Train et 21 cibles Development. |
| 4. Masques | 1:18–1:55 | Chez Morandi, la cible reste à 3/5 sous trois jeux de sources. |
| 5. Mélange et rétrécissement | 1:55–2:33 | Le résidu compare chaque source à son propre a priori. |
| 6. Modèles ajustés | 2:33–3:11 | Les deux écritures pondérées correspondent à la perte binomiale des votes. |
| 7. Protocole | 3:11–3:48 | Former les plis par tableau, apprendre les a priori sur le sous-ensemble d'ajustement. |
| 8. Résultats | 3:48–4:40 | Logistique en CV, CatBoost sur Development. |
| 9. Retraits multilingues | 4:40–5:05 | Comparer le modèle complet et le modèle privé d'une source sur les mêmes tableaux. |
| 10. Swahili | 5:05–5:45 | Montrer les vingt partenaires, leurs effectifs et la référence zéro. |
| 11. Cas réels | 5:45–6:20 | Dürer, cible vietnamienne, gain de 0,685 bit. Rembrandt, cible swahilie, perte accrue de 0,520 bit. |
| 12. Conclusion | 6:20–6:45 | Les votes et les supports délimitent la portée des résultats. |
| 13. ST3 | 6:45–7:40 | L'image entre dans ST3. Le contraste corrèle les langues dans chaque tableau. |
| 14. Questions | Dès 7:40 | Utiliser les diapositives de réserve en fonction des demandes du jury. |

# Formules et sens des signes

Pour le groupe cible, $p=k/n$. Avec $q^*=\max(0{,}01,\min(0{,}99,q))$, la perte est $-[k\log_2 q^*+(n-k)\log_2(1-q^*)]/n$. Pour $p=0{,}6$ et $q=0{,}7$, elle est d'environ 1,004 bit. La désagrégation $L=H(p)+\mathrm{KL}(p\parallel q^*)$ sépare l'entropie empirique du coût prédictif excédentaire. Présenter la moyenne officielle en trois niveaux après la perte par triplet.

Le rétrécissement minimise $\sum_s(r_s-d)^2+\lambda d^2$. La dérivée donne $2(m+\lambda)d-2\sum_s r_s$ et la dérivée seconde est positive si $m+\lambda>0$. Pour la logistique, $k$ lignes positives équivalentes et $n-k$ lignes négatives équivalentes donnent $-k\ln q-(n-k)\ln(1-q)$. CatBoost encode le même terme avec cible $p$ et poids $n$. La dérivée par rapport au score $z$ lorsque $q=\sigma(z)$ vaut $nq-k$.

Pour un retrait apparié, $\Delta(s,t)=L_{\mathrm{sans}\,s}-L_{\mathrm{complet}}$ sur le même sous-ensemble. Un $\Delta>0$ indique que le retrait augmente la perte. Pour les comparaisons de modèles, le contraste est candidat moins référence. Une valeur négative favorise donc le candidat.

# Questions probables du jury

## Données et protocole

**1. Quelle est exactement la variable à prédire ?** La probabilité de vote positif pour une langue cible sur un tableau donné, comparée à $k$ votes positifs parmi $n$ votes évaluables. Le fichier exige une prévision par triplet tableau, source et cible.

**2. Quelle information entre dans ST2 ?** Les noms des langues sources et cible et les proportions positives révélées pour ce tableau. Le code exploite l'identifiant du tableau pour regrouper les sources. Les légendes et l'image servent à l'interprétation des données.

**3. Qu'est-ce qu'une annotation brute ?** Une ligne avec une émotion et une légende pour une image et une langue, accompagnée de métadonnées. Plusieurs lignes appartiennent à un groupe tableau–langue.

**4. Quelles émotions sont écartées ?** Toute valeur hors des huit émotions. Les quatre positives sont amusement, awe, contentment et excitement. Les quatre négatives sont anger, disgust, fear et sadness.

**5. Pourquoi impose-t-on cinq votes ?** La règle de la tâche définit les groupes admissibles après filtrage des émotions. Cela fixe un niveau minimal de support, avec une incertitude importante qui demeure à cinq votes. Les fréquences prennent alors les valeurs $0$, $0{,}2$, $0{,}4$, $0{,}6$, $0{,}8$ et $1$.

**6. Quels sont les effectifs bruts ?** Train contient 165 013 lignes et 1 572 tableaux. La validation publique en contient 8 732 et 86. Il y a 28 langues brutes dans chaque partition.

**7. Quels sont les effectifs après filtrage ?** On compte 152 447 votes binarisables dans Train et 8 057 dans la validation, puis 16 019 et 849 groupes admissibles. Le swahili fournit 993 et 55 groupes admissibles.

**8. Combien d'exemples servent à entraîner les modèles ST2 ?** Le mélange ajuste son poids sur 161 668 paires dirigées. Les méthodes multi-sources exploitent 25 125 lignes-cibles simulées, dont 1 568 cibles swahilies. La représentation logistique utilise 50 250 lignes pondérées et CatBoost utilise 25 125 cibles souples. Ces lignes proviennent de 1 553 tableaux avec au moins deux langues admissibles.

**9. Quels autres effectifs décrivent les masques ?** Trois masques sur chacun de ces tableaux donnent 4 659 scénarios, 22 878 lignes de source et 132 690 triplets après expansion. Les mêmes groupes peuvent réapparaître dans plusieurs masques.

**10. Où est le swahili dans l'apprentissage ?** Ses votes admissibles participent à l'apprentissage multilingue. Il peut être source ou cible dans les masques. La moyenne multilingue des trois plis sélectionne la régression binomiale. L'option historique sélectionne le rétrécissement à 0,5 selon la perte du swahili cible. Le run ST2 ne pondère pas différemment les votes swahilis dans l'ajustement.

**11. Pourquoi les plis sont-ils séparés par tableau ?** Un tableau porte plusieurs groupes et masques interdépendants. Regrouper l'œuvre et tous ses masques dans un pli empêche la réapparition des mêmes votes et du même tableau dans l'ajustement du pli.

**12. Pourquoi les a priori sont-ils recalculés ?** Une fréquence de langue calculée avec les votes du pli réservé contaminerait les variables et le mélange. Chaque pli utilise les tableaux qui servent à l'ajustement de ce pli.

**13. D'où viennent les 147 lignes du swahili ?** Il s'agit de triplets officiels dont la langue cible est Swahili, sur 28 tableaux et 20 partenaires Development. Plusieurs partenaires peuvent partager le même groupe cible et la même prédiction multi-source.

**14. Pourquoi 55 groupes de validation et 28 cibles ?** La validation publique forme les groupes à partir des annotations. Le fichier officiel ST2 choisit certaines langues comme sources et d'autres comme cibles. Les deux nombres viennent de constructions différentes.

## Méthodes

**15. Comment calculer l'a priori ?** Additionner les votes positifs de la langue puis diviser par la somme de ses votes retenus sur les groupes admissibles de Train. Le repli est l'analogue mutualisé entre langues.

**16. Comment le mélange officiel choisit-il son poids ?** Il teste les valeurs de 0 à 1 par pas de 0,05 sur les paires dirigées de Train, minimise la perte moyenne et utilise le même poids partout. La reproduction donne 0,55.

**17. Que signifie un résidu de 0 ?** La proportion de la source correspond à son taux d'entraînement. L'indicateur de présence distingue ce cas d'une langue absente.

**18. Pourquoi le rétrécissement dépend-il du nombre de sources ?** La minimisation quadratique pénalise les écarts à zéro. Le facteur croît vers un quand le nombre de résidus augmente. Cette règle suppose implicitement que chaque source supplémentaire apporte de l'information.

**19. Que se passe-t-il quand toutes les sources sont supprimées ?** Le rétrécissement retourne l'a priori cible, sous sa contrainte d'écrêtage. Les autres estimateurs manipulent aussi leur indicateur de nombre de sources, les valeurs de repli et la langue cible.

**20. Quelle est l'hypothèse binomiale ?** Conditionnellement au groupe et à sa probabilité, les votes ont la même probabilité positive et sont indépendants. En pratique, la diversité des personnes et une dépendance résiduelle peuvent produire de la surdispersion. La perte reste une mesure prédictive des votes observés.

**21. Pourquoi une cible fractionnaire dans CatBoost ?** La cible est la fraction positive. Pondérer son entropie croisée par $n$ donne les deux termes $-k\ln q$ et $-(n-k)\ln(1-q)$ de la vraisemblance binomiale.

**22. Que fait le paramètre $C$ de la logistique ?** Il représente l'inverse de la force de régularisation dans scikit-learn. Dans le run, $C=0{,}03$ stabilise les coefficients avec une pénalité L2. Les interactions permettent une pente propre à la cible.

**23. Pourquoi CatBoost peut-il améliorer la prévision ?** Les arbres peuvent apprendre des seuils, par exemple des réactions différentes lorsque le nombre de sources ou l'amplitude du résidu varie. Ces interactions sont estimées sur le train et sont susceptibles d'être instables lorsque le support est faible.

**24. Pourquoi retenir la régression binomiale alors que CatBoost gagne sur Development ?** La règle primaire est la moyenne multilingue sur les trois plis d'entraînement séparés par tableau. La logistique atteint 0,669894 bit contre 0,679732 pour CatBoost et gagne dans chaque pli. CatBoost obtient 0,727855 bit sur Development contre 0,731006 pour la logistique. Le contraste global apparié CatBoost moins logistique vaut −0,003151 bit et son intervalle à 95 % est [−0,010830, +0,004781]. Le palmarès Development décrit un autre ensemble d'œuvres.

## Évaluation et interprétation

**25. Pourquoi la perte dépasse-t-elle parfois 1 bit ?** Un modèle qui prédit toujours 0,5 donne exactement 1 bit. Une probabilité faible pour des votes effectivement observés peut coûter davantage. L'écrêtage borne la perte maximale par vote.

**26. Pourquoi une moyenne par source puis par cible ?** La moyenne par paire résume ses tableaux. La moyenne de paires empêche un partenaire fréquent de dominer sa cible. La macro-moyenne finale donne le même poids à chaque langue cible éligible.

**27. Quelle est la différence avec une moyenne de tous les votes ?** La pondération globale donne plus de poids aux cibles fréquentes et aux groupes fournis. La macro-moyenne représente un objectif entre langues et paires, tandis que l'ajustement binomial pondère les comptes de votes.

**28. À quoi sert l'entropie empirique ?** Elle donne une borne inférieure calculée à partir du gold et distingue la dispersion observée de l'excès d'erreur du modèle. Sa valeur varie avec l'échantillonnage des votes et le nombre d'annotations.

**29. Pourquoi mesurer JSD et Pearson ?** JSD compare deux distributions binaires et Pearson mesure la relation linéaire entre déplacements prédits et observés. Ces diagnostics apportent des vues complémentaires. La perte principale donne un sens à la probabilité attribuée aux votes.

**30. Que montre l'intervalle bootstrap ?** Le contraste global observé, logistique moins mélange, vaut $-0{,}0644$ bit. L'intervalle à 95 % est $[-0{,}0878, -0{,}0395]$. En swahili, le contraste historique rétrécissement moins mélange est $-0{,}0695$, avec l'intervalle $[-0{,}1351, -0{,}0103]$. L'effet est estimé sur des œuvres Development, conditionnellement aux modèles ajustés et au rééchantillonnage.

**31. Pourquoi ne pas rééchantillonner les 147 triplets ?** Les triplets d'une même œuvre partagent le gold et les variables. Le rééchantillonnage indépendant de lignes ferait passer certaines répétitions pour de nouvelles observations. Le bootstrap par tableau garde ces liens et restaure les poids par partenaire.

**32. Les résultats d'ablation indiquent-ils un effet culturel ?** Ils mesurent une variation de performance lorsqu'on retire une entrée au modèle, dans une configuration donnée. Les tableaux couverts et les autres sources diffèrent entre retraits. Il faudrait un plan d'échantillonnage adapté pour soutenir une interprétation causale.

**33. Pourquoi une perte swahilie plus forte ne suffit-elle pas à parler de difficulté intrinsèque ?** Le score combine le niveau de désaccord observé, le nombre de tableaux, la composition des sources et l'écart des prévisions. Changer ces facteurs peut changer le score à langue constante.

**34. Comment présenter une erreur réelle ?** Donner l'œuvre, les proportions révélées, le nombre de votes et la fréquence observée de la cible, puis les prévisions concurrentes. Identifier une cause statistique plausible et une lecture possible des légendes. Cette dernière demande encore une validation indépendante.

**35. Que vérifie-t-on avant une soumission ?** Le schéma et le nom de fichier dans le ZIP, l'unicité des triplets, la couverture exacte des lignes officielles et des probabilités finies dans $[0,1]$. Le score local se calcule après jointure des cibles publiques, distincte de la prédiction.

**36. Que signifie l'émulation du support Evaluation ?** Elle applique à Development le seuil d'au moins trois tableaux par paire, puis d'au moins cinq sources par cible. Elle analyse l'effet du support en l'absence de résultats officiels de la phase finale.

**37. Que dit le contrôle ST3 ?** À partir des prédictions archivées, l'a priori donne un contraste de 0,364394 et une perte swahilie de 0,980741 bit. La tête logistique à caractéristiques SigLIP 2 gelées donne 0,463830 et 0,835412. La tête résiduelle donne 0,430646 et 0,852085. Les 82 corrélations interlangues sont calculées au niveau du tableau. La référence CLIP des organisateurs donne 0,448 de contraste et 0,750 bit au niveau multilingue.

**38. Pourquoi distinguer le contraste ST3 de la perte ?** Le contraste compare l'ordre linéaire des langues pour une même image et peut rester élevé malgré un décalage global des probabilités. La perte vérifie les niveaux absolus et permet un diagnostic de calibration.

**39. Que change le recours à un encodeur gelé ?** Le réseau visuel fournit des caractéristiques fixes. L'ajustement concerne la tête logistique ou résiduelle. Le manifeste original confirme une exécution sur Tesla T4 et une tête résiduelle entraînée pendant 18 époques. Le score peut être recalculé à partir des prédictions archivées.

**40. Quel est le principal risque éthique ?** Transformer une estimation d'un vote dans un groupe collecté en affirmation générale sur une communauté linguistique. Les données et la disponibilité des groupes couvrent une population et des œuvres particulières.

## Approfondissements pour la comparaison multilingue

**41. Le mélange peut-il coïncider avec le rétrécissement ?** Pour une seule source, le facteur de rétrécissement vaut $1/(1+\lambda)$. Si les a priori source et cible coïncident et si le même écrêtage s'applique, le score prend la forme du mélange avec ce poids. Des a priori distincts ajoutent un terme de recentrage que le mélange ne reproduit pas en général.

**42. Comment vérifier le choix sans réentraîner ?** Recalculer la moyenne des trois lignes de chaque candidat dans le CSV de validation interne, utiliser la colonne globale et confirmer l'unicité de chaque paire candidat–pli. Le fichier de prévisions Development de la logistique existe déjà. L'archive de soumission ne nécessite ni réajustement ni recalcul à partir du gold.

**43. Pourquoi certains intervalles d'ablation sont-ils absents ?** Une estimation par paire peut reposer sur quelques œuvres. Le changement observé reste descriptif et le bootstrap est réservé aux paires qui atteignent le minimum de support annoncé. Un couple sans tableau commun reçoit une cellule sans estimation.

**44. Comment expliquer deux effets de retrait de signes différents pour une même source ?** Les langues cibles, les autres sources révélées et les tableaux diffèrent. Le modèle combine tous ces éléments. Le signe empirique exprime la qualité de la prévision conditionnelle dans le sous-ensemble de comparaison.

**45. Quelle différence fait l'émulation du support sur une conclusion ?** Elle change les paires et les cibles entrant dans la moyenne sur les mêmes données Development. Un résultat robuste peut subsister sous plusieurs filtres. L'évaluation finale dépend toutefois des tableaux et supports que les organisateurs retiennent.

**46. Les deux cas principaux prouvent-ils quelque chose sur le sens des peintures ?** Ils illustrent deux erreurs ou gains observés sur des configurations révélées. Les choix sont rétrospectifs. Les légendes constituent un contexte qualitatif et des hypothèses de lecture, avec le compte de votes et les prédictions pour évidence quantitative.

# Accès aux preuves

- Vérifier les moyennes et écarts types par pli avant de répéter les résultats globaux.
- Garder à disposition le tableau des supports et la matrice de retrait pour les questions sur une langue précise.
- Citer les résultats Codabench comme valeurs déclarées lorsque les enregistrements de la plateforme sont indisponibles.
- Ouvrir le rapport, les tableaux de cas et les manifestes sur la [branche de la révision](https://github.com/alimisara/artemotion-28/tree/research/st2-multilingual).
