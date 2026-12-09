---
title: "Préparation à la soutenance ArtEmotion-28"
subtitle: "ST2 et diagnostic du swahili"
author: "Alimi Sara Gankou"
lang: fr
geometry: margin=25mm
fontsize: 11pt
mainfont: Liberation Serif
sansfont: Liberation Sans
monofont: DejaVu Sans Mono
---

# Les preuves à garder sous la main

L'objectif est d'estimer une proportion de votes positifs en swahili ou dans une autre langue cible à partir de plusieurs proportions révélées pour la même œuvre. Chaque proportion source est recentrée par rapport à l'a priori de sa langue sur Train. L'estimateur par rétrécissement combine les résidus et applique un facteur qui augmente avec le nombre de sources. Les candidats sont entraînés sur des données multilingues. La perte du swahili détermine le choix interne.

La reproduction locale retient le rétrécissement à $\lambda=0{,}5$ dans les trois plis d'entraînement. Sur 28 tableaux Development à cible swahilie, la perte passe de $0{,}848917$ à $0{,}779415$ bit, soit une réduction de $8{,}19\,\%$. L'intervalle apparié à 95 % du changement modèle moins référence est $[-0{,}135086\,;\,-0{,}010289]$ bit. CatBoost obtient $0{,}727855$ bit en global et $0{,}773021$ en swahili sur Development. La sélection interne et la comparaison Development sont distinctes. Les fichiers Drive originaux confirment les pertes et les modèles des deux archives ST2. Les résultats de plateforme donnés dans le brief restent des valeurs déclarées et l'évaluation finale correspond à une autre phase.

# Enchaînement des diapositives

Les repères ci-dessous correspondent à la structure du brief. Les six séquences scientifiques totalisent environ 7 min 35 s et laissent un court délai pour les transitions. Une fois le discours répété à voix haute, garder une marge suffisante avant huit minutes. Préparer les équations, effectifs et conditions de support pour les cinq minutes de questions.

1. **Problème et données (0:00 à 1:30).** Utiliser la vignette réelle pour matérialiser le tableau partagé. Indiquer quelles valeurs sont révélées, où se trouve la cible cachée et comment les votes produisent la part. Donner le résultat principal à l'oral.
2. **Méthode (1:30 à 3:00).** Suivre le diagramme du mélange officiel à la combinaison de résidus. Donner l'interprétation de $m/(m+\lambda)$. Tracer mentalement la séparation Train et Development.
3. **Résultats (3:00 à 4:30).** Montrer l'unité « bits par vote ». Lire le contraste swahili, puis situer CatBoost dans la comparaison Development. Mentionner la nature appariée de l'intervalle.
4. **Analyse (4:30 à 6:00).** Indiquer le nombre de tableaux pour chaque retrait cité. Dans les cas concrets, pointer la proportion observée et la probabilité estimée. Décrire une hypothèse de lecture de l'image et une explication statistique concurrente.
5. **Limites et conclusion (6:00 à 7:00).** Expliquer que les langues et les annotations définissent une population observée. Revenir à l'intérêt méthodologique du recentrage et de la validation par tableau.
6. **Travail ST3 (7:00 à 7:35).** Expliquer le changement d'entrée et ce que mesure le contraste. Citer les scores archivés de SigLIP 2 et attribuer le résultat CLIP aux organisateurs.
7. **Questions.** Laisser le titre, le nom et le dépôt visibles. Utiliser les diapositives de réserve sur demande.

# Script anglais

## Slide 1

I study cross-language sentiment prediction for artworks. In this task, we receive the positive vote shares for some languages that annotated a painting. We use those shares to estimate how often annotators in a hidden target language selected a positive emotion. A share is built by mapping four emotions to positive and four to negative, then counting positive votes among the retained votes. The model uses the revealed shares and the language identifiers. The artwork and its captions illustrate the data behind those shares.

I focus on Swahili because it is my target language of interest in this multilingual challenge. The official Development input contains 2,320 source-target triples across 83 paintings. The Swahili subset contains 147 triples across 28 paintings. On that subset, the estimator chosen using training folds reduces log loss from 0.849 to 0.779 bits per vote.

## Slide 2

The organizer baseline blends one revealed source share with the target language's pooled training prior. Our estimator asks how far each source share sits above or below its own training prior. We average those residuals across the revealed languages. We then add the average residual to the target prior, after multiplying it by the number of sources divided by that number plus lambda. With few sources, the prediction stays closer to the target prior.

I also compare a regularized binomial logistic model and a CatBoost classifier. Both use features built from the revealed languages, and both use positive and negative vote counts during fitting. In training we simulate three masks for each eligible painting, revealing about half the eligible languages per mask. Entire paintings stay together in cross-validation. Each fold's training paintings determine its priors and fitted models. We select the candidate with the lowest average Swahili target loss across the three folds.

## Slide 3

Log loss evaluates the probability assigned to the observed positive and negative votes. It is in bits per vote. The score first averages over paintings for a source-target pair. It then averages across a target's source partners. The global score averages those target scores.

The selected shrinkage model improves the Swahili score by about 0.070 bits, or 8.2 percent relative to the baseline. The paired painting bootstrap interval for the change goes from minus 0.135 to minus 0.010 bits. In this procedure, both models are evaluated on the same resampled paintings. CatBoost has the lowest scores in the Development comparison, at 0.728 bits globally and 0.773 bits for Swahili. The reported comparison uses Development inputs. The final Evaluation phase is a separate assessment.

## Slide 4

To understand the role of individual sources, I remove one revealed language at a time from the selected shrinkage model. I compare the two predictions on the same affected paintings. Removing Vietnamese increases Swahili loss by 0.025 bits on 14 paintings. Removing Yoruba increases it by 0.021 bits on 15. Removing Indonesian lowers loss by 0.056 bits on six. The languages may be present on different paintings, with different accompanying sources, so each result is conditional on that subset.

When looking at individual errors, I compare the votes with the forecast and inspect the source shares and the artwork. A strong prediction can be wrong when the available sources disagree with the target votes. Looking at captions helps develop hypotheses about visual details or narratives that the annotators emphasised. A single example gives a hypothesis about these annotations.

## Slide 5

The central contribution is to replace a single-source blend with a transparent estimate that uses deviations from source-specific priors. The results suggest that this can improve probability estimates for the Swahili target on Development. The evaluation involves only 28 relevant artworks and most observed Swahili proportions come from five votes. Overlap across source partners and the sampling of annotators affect the evidence. Language labels also give limited information about each annotator's cultural background. Future work can repeat the experiment on independent paintings and test how estimates change when sources are weighted by reliability.

## Slide 6

In ST3, we receive the image and the target language. The primary score is a correlation across languages within each painting. On the 849 Development pairs, the frozen SigLIP 2 features with a logistic head achieved 0.464 contrast and 0.835 Swahili log loss. The residual head reached 0.431 contrast and 0.852 Swahili log loss. The organizer reports a CLIP contrast of 0.448. Our SigLIP 2 values come from local scoring of the archived Development predictions.

# Rappels de calcul

Pour un groupe observé, $p=k/n$. Écrêter $q$ à $q^*=\max(0{,}01,\min(0{,}99,q))$ puis calculer $-[k\log_2(q^*)+(n-k)\log_2(1-q^*)]/n$. Avec trois votes sur cinq et $q=0{,}70$, la perte vaut $1{,}004$ bit environ. L'entropie $H(p)$ mesure une borne empirique. L'excès est la divergence de Kullback–Leibler entre deux Bernoulli de paramètres $p$ et $q^*$. Le score quadratique par vote vaut $p(1-q)^2+(1-p)q^2$.

Pour le rétrécissement, poser $d_s=p_s-\pi_s$ et résoudre la minimisation de $\sum_s(d_s-u)^2+\lambda u^2$. La condition de premier ordre donne $(m+\lambda)u=\sum_s d_s$. Ajouter $u$ à l'a priori cible puis borner la valeur. Pour la régression, une ligne positive pondérée par $k$ et une ligne négative pondérée par $n-k$ donnent la perte du groupe. CatBoost obtient le même objectif de données avec une cible $k/n$ et le poids $n$.

Pour un retrait de langue, prendre la perte ablatée moins la perte complète. Pour le bootstrap candidat contre référence, utiliser la perte candidat moins la perte de référence. Les signes correspondent à des comparaisons différentes. Garder les tableaux appariés et recalculer la macro-moyenne à chaque réplication.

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

**10. Où est le swahili dans l'apprentissage ?** Ses votes admissibles participent à l'apprentissage multilingue. Il peut être source ou cible dans les masques. Le choix du modèle repose sur la perte du swahili cible en validation interne. Le run ST2 ne pondère pas différemment les votes swahilis dans l'ajustement.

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

**24. Pourquoi retenir le rétrécissement si CatBoost gagne sur Development ?** Le critère de sélection est la moyenne des pertes swahilies des trois plis internes. CatBoost gagne dans la comparaison descriptive de Development. Choisir après avoir vu Development ferait de ce jeu un outil de sélection supplémentaire.

## Évaluation et interprétation

**25. Pourquoi la perte dépasse-t-elle parfois 1 bit ?** Un modèle qui prédit toujours 0,5 donne exactement 1 bit. Une probabilité faible pour des votes effectivement observés peut coûter davantage. L'écrêtage borne la perte maximale par vote.

**26. Pourquoi une moyenne par source puis par cible ?** La moyenne par paire résume ses tableaux. La moyenne de paires empêche un partenaire fréquent de dominer sa cible. La macro-moyenne finale donne le même poids à chaque langue cible éligible.

**27. Quelle est la différence avec une moyenne de tous les votes ?** La pondération globale donne plus de poids aux cibles fréquentes et aux groupes fournis. La macro-moyenne représente un objectif entre langues et paires, tandis que l'ajustement binomial pondère les comptes de votes.

**28. À quoi sert l'entropie empirique ?** Elle donne une borne inférieure calculée à partir du gold et distingue la dispersion observée de l'excès d'erreur du modèle. Sa valeur varie avec l'échantillonnage des votes et le nombre d'annotations.

**29. Pourquoi mesurer JSD et Pearson ?** JSD compare deux distributions binaires et Pearson mesure la relation linéaire entre déplacements prédits et observés. Ces diagnostics apportent des vues complémentaires. La perte principale donne un sens à la probabilité attribuée aux votes.

**30. Que montre l'intervalle bootstrap ?** Le contraste apparié observé est approximativement $-0{,}0695$ bit, avec un intervalle 95 % de $[-0{,}1351\,;\,-0{,}0103]$. L'effet est estimé sur des œuvres Development, conditionnellement aux modèles ajustés et au rééchantillonnage.

**31. Pourquoi ne pas rééchantillonner les 147 triplets ?** Les triplets d'une même œuvre partagent le gold et les variables. Le rééchantillonnage indépendant de lignes ferait passer certaines répétitions pour de nouvelles observations. Le bootstrap par tableau garde ces liens et restaure les poids par partenaire.

**32. Les résultats d'ablation indiquent-ils un effet culturel ?** Ils mesurent une variation de performance lorsqu'on retire une entrée au modèle, dans une configuration donnée. Les tableaux couverts et les autres sources diffèrent entre retraits. Il faudrait un plan d'échantillonnage adapté pour soutenir une interprétation causale.

**33. Pourquoi une perte swahilie plus forte ne suffit-elle pas à parler de difficulté intrinsèque ?** Le score combine le niveau de désaccord observé, le nombre de tableaux, la composition des sources et l'écart des prévisions. Changer ces facteurs peut changer le score à langue constante.

**34. Comment présenter une erreur réelle ?** Donner l'œuvre, les proportions révélées, le nombre de votes et la fréquence observée de la cible, puis les prévisions concurrentes. Identifier une cause statistique plausible et une lecture possible des légendes. Cette dernière demande encore une validation indépendante.

**35. Que vérifie-t-on avant une soumission ?** Le schéma et le nom de fichier dans le ZIP, l'unicité des triplets, la couverture exacte des lignes officielles et des probabilités finies dans $[0,1]$. Le score local se calcule après jointure des cibles publiques, distincte de la prédiction.

**36. Que signifie l'émulation du support Evaluation ?** Elle applique à Development le seuil d'au moins trois tableaux par paire, puis d'au moins cinq sources par cible. Elle analyse l'effet du support en l'absence de résultats officiels de la phase finale.

**37. Que dit le contrôle ST3 ?** Le rapport historique montre un contraste de 0,3695 pour la tête résiduelle sur pixels contre 0,3644 pour l'a priori. La perte swahilie augmente de 0,0380 bit. L'intervalle du contraste recouvre zéro. Ces contrôles historiques sur pixels sont distincts du run SigLIP 2. Dans ce run, le classifieur logistique obtient 0,463830 de contraste et 0,835412 de perte swahilie, devant la tête résiduelle du même run.

**38. Pourquoi distinguer le contraste ST3 de la perte ?** Le contraste compare l'ordre linéaire des langues pour une même image et peut rester élevé malgré un décalage global des probabilités. La perte vérifie les niveaux absolus et permet un diagnostic de calibration.

**39. Que change le recours à un encodeur gelé ?** Le réseau visuel fournit des caractéristiques fixes. L'ajustement concerne la tête logistique ou résiduelle. Le manifeste original confirme une exécution sur Tesla T4 et une tête résiduelle entraînée pendant 18 époques. Le score peut être recalculé à partir des prédictions archivées.

**40. Quel est le principal risque éthique ?** Transformer une estimation d'un vote dans un groupe collecté en affirmation générale sur une communauté linguistique. Les données et la disponibilité des groupes couvrent une population et des œuvres particulières.

# Relances difficiles

- **Quelles différences pourrait produire un bootstrap par personne ?** Il répondrait à une question de variation des annotateurs, en supposant des identifiants et un mécanisme d'échantillonnage connus. L'intervalle actuel décrit la variation entre tableaux.
- **Les 20 partenaires swahilis ont-ils le même rôle ?** Ils reçoivent le même poids après moyenne interne, mais leur nombre de tableaux varie. Le filtre d'émulation en laisse 19. Une source à un tableau produit une mesure très instable.
- **Comment tester un gain qui résiste au support ?** Comparer plusieurs seuils définis à l'avance, mesurer le nombre de paires et de tableaux conservés, rapporter des contrastes appariés, puis reproduire sur un ensemble indépendant.
- **Comment apprendre des poids de fiabilité avec peu d'observations ?** Employer des coefficients de source régularisés ou partiellement mutualisés. Régler la pénalité sur des plis par tableau et comparer au rétrécissement uniforme avec la même mesure.
- **L'absence d'effet après retrait prouve-t-elle une source inutile ?** L'effet dépend des autres sources présentes. Deux sources redondantes peuvent chacune produire un faible effet individuel même si le retrait simultané dégrade fortement le score.
- **Quelles preuves apportent les artefacts Drive ?** Le manifeste, les empreintes d'entrée, les versions et les prévisions exactes. L'archive ST2 principale correspond au rétrécissement et l'autre à CatBoost. La preuve d'une soumission sur la plateforme nécessite aussi une trace Codabench.

# Dernière répétition

Repérer dans le rapport le tableau d'effectifs, les scores des plis et les trois niveaux d'agrégation. Refaire de tête un calcul simple de rétrécissement et de log loss. Garder la distinction entre résultat original documenté, reproduction, diagnostic et déclaration plateforme dans chaque réponse. Préparer à l'écran les chiffres de l'intervalle apparié, les effectifs d'ablation et les deux cas d'erreur du support oral.
