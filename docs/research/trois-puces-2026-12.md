# Exploiter les trois unités de calcul du duo Mac + iPad

Note du 14/12/2026, point de départ d'une session fraîche. Pommier était en pause depuis le 11/12
(voir `open-leads-2026-12.md`). Ce chantier le rouvre.

## Le but

Trouver le meilleur **arbitrage** pour faire travailler au maximum *toutes* les unités de calcul
du duo, et pas seulement les GPU :

- **MacBook Air M5 (16 Go)** : GPU avec un accélérateur neuronal par cœur, Neural Engine, CPU.
- **iPad Air M4 (12 Go)** : GPU sans accélérateur, Neural Engine, CPU.
- Les deux sont reliés par câble.

Modèle : **Qwen4-35B-A3B 4 bits, version multimodale** (`~/models/Qwen4-35B-A3B-4bit-vision`).

Le livrable final est un **tableau de placement** : pour chaque phase (lecture d'image, lecture
du prompt, génération), qui fait quoi sur chaque unité (GPU, Neural Engine, CPU) de chaque
appareil, avec les gains mesurés.

Trois mesures à suivre, avant et après chaque changement :
1. **Génération** : tokens par seconde.
2. **Premier token** sur un long prompt texte (1 000, 4 000 et 16 000 tokens).
3. **Premier token** sur une requête avec image.

Pour chacune : à froid, et après 2 à 3 minutes de charge, à cause de la chaleur.

## L'architecture de Qwen 4 (lue dans `config.json`)

- **40 couches**, organisées en blocs de 4 : 3 couches d'**attention linéaire** suivies d'une
  couche d'**attention complète** (`full_attention_interval 4`). Ça fait 30 couches linéaires
  et 10 couches complètes.
  - Attention linéaire : 16 têtes clés et 32 têtes valeurs de 128, convolution de 4, **état
    récurrent en float32** (`mamba_ssm_dtype`).
  - Attention complète : 16 têtes de 256 et 2 têtes KV. Un **indexeur** ne garde que 2 048
    positions (`indexer_budget`, compression ×4), et seulement 25 % de la tête reçoit la
    rotation de position.
- **Mélange d'experts dans chaque couche** :
  - 256 experts, dont 8 actifs par token, chacun de taille intermédiaire 512 ;
  - plus un **expert partagé** de 512 que tous les tokens traversent.
  - Les experts routés pèsent environ 32 milliards de paramètres, environ 1,1 milliard sont
    actifs par token.
- **Dimension cachée** : 2 048. **Vocabulaire** : 248 320 tokens.
- **Plongements n-grammes** : n = 3, table de base de 10 millions d'entrées. C'est la table
  d'environ 10 Go gardée sur SSD. On trouve aussi des plongements par couche (`ple_*`) et des
  hyper-connexions (`hc_count 4`).
- **Tête MTP** d'une couche : `~/models/qwen4-mtp-oQ4e`.
- **Encodeur d'images** : 27 couches denses, taille 1 152, MLP de 4 304, patchs de 16,
  fusion spatiale 2×2, sortie projetée en 2 048.

## Ce qu'on sait déjà (mesuré)

Les sources sont `hardware-yardstick-2026-12.md` et `ring-speed-2026-12.md`.

**Calcul brut** (milliards d'opérations par seconde) :

| | GPU fp16 | CPU fp32 |
|---|---|---|
| M5 | 10 560 | 2 100 |
| M3 | 3 110 | 1 500 |
| iPad M4 à froid | 3 070 | 1 910 |
| iPad M4 chaud | 1 930 | 1 910 |

- Le GPU de l'iPad perd 37 % en 35 secondes.
- Sur l'iPad chaud, le CPU fait jeu égal avec le GPU.

**Le Neural Engine travaille en parallèle sans gêner le GPU :**
- Whisper sur le Neural Engine : la charge GPU garde son débit. Le même Whisper sur le GPU lui
  fait perdre jusqu'à 45 %.
- Qwen3 1.7B converti pour le Neural Engine : 27,3 tk/s sur le M5 et 25,2 sur le M3.
  Avec le GPU chargé à fond, il garde 27,1 tk/s et le GPU ne ralentit pas.
- Sur les puces plus anciennes que le M5, le Neural Engine est relativement fort.
- Le premier chargement sur le Neural Engine prend de 38 à 93 s (compilation par le système),
  puis 0,2 à 0,4 s grâce au cache.

**L'anneau actuel :**
- Le duo sert 23 à 28 tk/s.
- Avec la tête MTP, 20 à 28 tk/s : les brouillons sont acceptés de 56 % (histoire) à
  94 % (liste).
- Sur le M5, 20 couches prennent environ 7 à 8 ms par token, soit environ 0,4 ms par couche.

## Mesures du 14/12/2026 (pistes 0 et 1)

Conditions : Mac sur batterie puis en charge à partir de 21 h 58, iPad branché, modèle **texte**
4 bits, Mac couches 0 à 22 (11,60 Go câblés), iPad couches 23 à 39 (8,71 Go). Une seule série,
deux essais par mesure.

### Piste 0 : banc de référence du duo

`python3 scripts/measure-speed.py --runs 2 --lengths 1000,4000,16000`, dans l'app.

| Mesure | À froid | Après 3 min de charge |
|---|---|---|
| Génération | 31,6 tk/s | 31,0 tk/s |
| Premier token, 1 023 tokens | 3,1 s | 2,7 s |
| Premier token, 4 036 tokens | 11,8 s | 10,9 s |
| Premier token, 16 019 tokens | 49,8 s | 54,3 s |

- **Par token** : Mac 13,3 ms pour 23 couches (seul, `pommier check-chunks --chunk-size 1`),
  iPad 17,2 à 17,8 ms pour 17 couches. La somme donne le débit observé : l'anneau ne coûte
  presque plus rien.
- **Lecture du prompt** : 340 à 370 tk/s quelle que soit la longueur, donc l'attention
  complète ne domine pas à 16 000 tokens. À 4 036 tokens : iPad 5,8 s, Mac seul 3,2 s, et
  environ 1,9 s que ni l'un ni l'autre n'explique (transfert par le câble ? non vérifié).
- **Une génération à 23 tk/s** juste après les lectures de 4 000 tokens, l'iPad gardant
  son rythme : le ralentissement était sur le Mac.
- **Mémoire de l'iPad** : 8,64 Go à 1 000 tokens, 8,68 Go à 4 000, 8,83 Go à 16 000 (pic
  9,22 Go). L'app s'est arrêtée à la fin de la quatrième lecture de 16 000 tokens. Cause
  probable : coupure mémoire par le système ; pas confirmée par un rapport d'arrêt.
- **Image** : le duo seul ne peut pas charger le modèle multimodal. L'origine réserve 2,0 Go
  pour l'encodeur (0,89 Go de poids et 1,1 Go de pic), ce qui repousse trop de couches vers
  l'iPad. Les essais avec image des 8 et 9/12 avaient un troisième appareil. Mesuré à part
  sur le M5 (`pommier check-vision`, couches 0 à 3) : l'encodeur prend 1,3 à 1,5 s pour une
  image de 1 260 tokens (`docs/release/screenshots/mac-light-1.png`, ramenée à 1 440 × 896).
- `pommier run` ne peut pas rejoindre une part chargée par l'app : la ligne de commande et
  l'app ne calculent pas la même identité de modèle. L'anneau complet n'a donc pas été
  remesuré hors de l'app.

### Piste 1 : coût d'un relais

`scripts/relay-cost.py` (Python, M5) et son jumeau Swift `pommier bench --relay <dossier>`
(M5) ou l'ordre `relay <dossier>` (iPad). Passe : 20 couches synthétiques de 9 experts
2 048 → 512 → 2 048 en 4 bits, un token.

| | M5 (Python) | M5 (Swift) | iPad M4 (Swift) |
|---|---|---|---|
| Passe entière | 3,6 ms | 6,6 ms | 6,9 ms |
| Arrêt et relance du GPU | 0,20 ms | 0,03 à 0,11 ms | 0,3 à 3,8 ms, irrégulier |
| Saut par le flux CPU de MLX | 0,20 ms | 0,04 ms | 0,2 à 0,8 ms |
| Un expert sur le flux CPU de MLX | 0,43 ms | 0,42 ms | 5,5 ms |
| Un expert, un token, Core ML sur CPU | 0,053 ms | 0,047 ms | 0,034 ms |
| Un expert × 512 tokens, Neural Engine | 1,08 ms | 0,47 ms | 0,54 ms |
| Appel au Neural Engine, un token | 0,17 ms | 0,15 ms | 0,2 à 1,6 ms, pas stable |

- **Tous les relais dépassent 0,1 ms** : pas de découpage par couche pendant la génération,
  ni sur le M5 ni sur l'iPad.
- **Core ML choisit l'unité lui-même.** Un expert pour un token reste sur le CPU quoi qu'on
  demande ; le Neural Engine ne le prend qu'à partir de 4 experts ou de 64 tokens.
- **Le flux CPU de MLX est 13 fois plus lent sur l'iPad** que sur le M5. Le même expert par
  Core ML sur le CPU de l'iPad prend 0,034 ms, mais avec sa propre copie des poids en fp16.
- **Passe compilée** (`mx.compile`, M5) : 2,98 ms, soit 319 Mo de poids lus à 107 Go/s, le
  débit de la mémoire. Décrire le calcul à chaque token coûte 0,27 ms en Swift et 0,37 ms en
  Python : le langage n'est pas le frein.
- **Non expliqué** : l'écart entre le banc Swift (6,6 ms) et le banc Python (3,6 ms) sur le
  M5 ; les temps d'un appel Core ML placé entre deux moitiés de passe dans le banc Swift
  (jusqu'à +5 ms pour un appel de 1,5 ms). Ne pas s'appuyer sur ces deux chiffres.

### Limite haute du Neural Engine (M5)

Un bloc de K experts côte à côte sur 512 tokens, en milliards d'opérations par seconde.

| Experts | Poids fp16 | Neural Engine | GPU (MLX) | CPU (Core ML) | Placement |
|---|---|---|---|---|---|
| 16 | 0,10 Go | 6 350 | 9 890 | 2 170 | Neural Engine |
| 64 | 0,40 Go | 2 790 | 6 860 | 1 600 | Neural Engine |
| 128 | 0,81 Go | 2 440 | 4 880 | 1 130 | partagé avec le CPU |
| 256 | 1,61 Go | 1 450 | 4 730 | 1 090 | partagé avec le CPU |

Pas de refus par le haut (256 experts se chargent en 11 s), mais le débit chute avec la
taille : le Neural Engine est fort sur les blocs d'environ 0,1 Go ou moins.

### Tenue en température du Neural Engine de l'iPad

Ordre `heat wide16-512.mlmodelc 16 512 120` : 16 experts × 512 tokens sans pause.

| | Neural Engine | GPU fp16 |
|---|---|---|
| Neural Engine seul, de 70 à 120 s | 6 315, sans baisse | |
| Les deux ensemble, de 20 à 126 s | 5 500 | 820 à 860 |
| Rappel du 10/12, GPU seul | | 3 070 à froid, 1 930 à chaud |

- Le Neural Engine de l'iPad tient plus de trois fois le débit de son GPU chaud, et ne
  baisse pas quand l'état thermique passe de 0 à 1.
- Les deux ensemble ne s'additionnent pas : le total retombe sur ce que le Neural Engine fait
  seul. Sur l'iPad, on choisit l'unité, on ne les cumule pas.
- Réserves : première minute irrégulière (2 600 à 4 500) sans cause identifiée ; le GPU seul
  n'a pas été refait le même soir.

### Décomposition par couche sur le M5

`pommier check-chunks --layers 0..<k` pour k croissant, la différence donnant le coût des
couches ajoutées. Prompt répétitif (le paragraphe intégré à la commande).

| Couches | Par token (200 tokens, un à la fois) | 2 048 tokens par paquets de 512 |
|---|---|---|
| 0 | 0,80 ms | 0,07 s |
| 0 à 1 | 3,0 ms | 0,20 s |
| 0 à 4 | 4,15 ms | 0,39 s |
| 0 à 7 | 5,55 ms | 0,59 s |
| 0 à 15 | 9,25 ms | 1,09 s |
| 0 à 22 | 12,95 ms | 1,54 s |

- **Une couche ordinaire** : 0,49 ms par token, très régulier de la couche 5 à la 22 ; en
  lecture, 31 µs par token et par couche. Pas de marche visible aux couches d'attention
  complète à contexte court.
- **La couche 1, qui porte la table n-grammes** (seule couche dans ce cas, donc toujours sur
  l'origine) : mesure affinée sur 1 000 tokens, environ 3,4 ms par token dans `check-chunks`
  avant correctif, contre 0,45 ms pour une couche ordinaire (la première estimation, +1,5 ms,
  était trop basse). Voir le correctif plus bas. En lecture, lignes déjà en mémoire :
  +0,066 s pour 2 048 tokens.
- **Première lecture d'un texte par la table** (2 000 tokens, processus neuf) : 0,56 à 2,18 s
  selon le texte, contre 0,06 à 0,14 s sans la couche 1. Cause probable : les défauts de page
  sur le fichier projeté en mémoire (32 000 lignes dispersées). Non prouvé : le même texte
  relu dans un autre processus reste lent (0,77 puis 1,24 s).
- Résolution de la mesure : 0,01 s, soit 0,05 ms par token ; les trois premières couches
  sont données à 0,3 ms près.

### Correctif : lecture directe de la table n-grammes (gain mesuré)

- **Cause trouvée** (`sample` du processus, puis le code de MLX) : chaque table adossée au
  fichier a son propre stream CPU, donc son thread. Pour un token, 16 tables × 3 lectures font
  48 relais entre threads ; quand ils s'accumulent au-delà de ce que MLX exécute à la fois, il
  interrompt le GPU et attend (`wait_for_capacity`). Mesure affinée : la couche 1 coûtait
  environ 3,4 ms par token dans `check-chunks`, contre 0,45 ms pour une couche ordinaire.
- **Correctif** (dans `Engine/patches/qwen4-stage.patch`) : pour 8 tokens ou moins, les lignes
  sont copiées directement depuis les fichiers projetés, un thread par table en un seul départ
  groupé, puis déquantifiées en une opération sur le GPU. `POMMIER_NGRAM_STREAMS=1` garde
  l'ancien chemin. La lecture par paquets n'est pas touchée.
- **Justesse** : somme de contrôle de l'état identique au chiffre près à l'ancien chemin, sur
  2 couches (trois textes) et sur 23 couches.
- **Gain sur le duo**, trois paires en alternance, quatre prompts différents par passe :
  ancien chemin 31,8 / 31,9 / 32,2 tk/s, nouveau 32,7 / 32,9 / 33,9 tk/s. Soit +0,8 à
  +1,7 tk/s (3 à 5 %), chaque valeur du nouveau au-dessus de chaque valeur de l'ancien.
- **Deux essais écartés** : tout le calcul des n-grammes sur le CPU (aucun gain, plus lent sur
  un gros paquet) ; la copie directe sur un seul thread (gain sur des lignes déjà en mémoire,
  perte de 2 à 3 tk/s sur des lignes jamais touchées, les défauts de page s'enchaînant).
- Le gain isolé (4 à 7 ms → 2,1 ms pour deux couches) est bien plus grand que le gain dans
  l'anneau : dans l'app, le GPU reste occupé entre les tokens, et l'ancien chemin y coûtait
  moins que dans `check-chunks`.

### Nuit du 14 au 15/12 : lecture en chevauchement, profil de l'iPad

**Lecture du prompt en chevauchement (gain mesuré, gardé).** Avant, l'origine attendait la
réponse de toute la chaîne avant de lire le paquet suivant : le temps de lecture était la somme
Mac + iPad. `PipelineOrigin.steps(chunks:window:)` envoie le paquet n+1 pendant que l'iPad
traite le paquet n (au plus 2 paquets en route, 8 Mo d'état en plus). `POMMIER_READ_WINDOW=1`
rétablit l'ancien comportement ; un prompt avec image lit toujours un paquet à la fois.
Deux paires en alternance, réponses identiques au caractère près :

| Prompt | Un paquet à la fois | En chevauchement | Gain |
|---|---|---|---|
| 1 013 tokens | 2,68 s | 1,79 s | −33 % |
| 4 026 tokens | 10,65 s | 6,25 s | −41 % |

Le temps de lecture est maintenant celui de l'appareil le plus lent, l'iPad : 5,9 s pour ses
17 couches à 4 026 tokens (82 µs par token et par couche, contre 31 sur le Mac). Test
automatique ajouté : `testOverlappedChunksGiveTheSameStepsAsOneAtATime`.

**Profil du dernier étage sur l'iPad** (`-POMMIER_PROFILE 1`, 200 tokens × 4) : 17 couches
12,5 à 13,5 ms (0,75 ms par couche), tête de sortie 3,4 à 3,7 ms, choix des candidats 1,2 ms.
Le profilage lui-même coûte environ 2 tk/s.

**Essai écarté : choisir les candidats sur le CPU.** Une passe sur les 248 320 scores au lieu
du tri complet sur le GPU : le poste « candidats » passe de 1,25 à 0,2 ms sous profilage, mais
hors profilage le débit ne bouge pas (35,5 contre 35,2 tk/s sur trois paires, dans le bruit).
Retiré du code.

**En génération, personne n'attend personne** : les deux appareils travaillent l'un après
l'autre, le temps par token est une somme (Mac ≈ 12 ms, câble ≈ 1 ms, iPad ≈ 16,5 ms). La
règle est donc de mettre chaque couche là où elle coûte le moins (Mac 0,5 ms, iPad 0,75 ms),
dans la limite de la mémoire du Mac. Demander 12,15 Go au lieu de 11,62 n'a pas suffi pour que
le plan donne une 24ᵉ couche au Mac (mémoire libre du Mac : 9 à 10 % pendant le test).

### Nuit du 14 au 15/12 : le Neural Engine était bridé par ses poids

Réflexion à plusieurs agents sur l'exploitation du Neural Engine : synthèse classée dans
`docs/research/ne-strategies-2026-12-15.md` (deux angles sur six arrêtés par un garde-fou du
modèle, non refaits : « appareil au repos » et « état de l'art du Neural Engine »).

**Seuils des tampons de commandes de MLX (idée classée première, écartée).** 23 couches du
Mac, 300 tokens un par un, cinq tours : 11,5 ms par token de 5 à 40 Mo et de 1 à 150
opérations par tampon (réglage par défaut : 40 / 40). Au-delà de 40 Mo, 60 à 90 % plus lent ;
à 100 000 Mo le GPU manque de mémoire. Rien à gagner.

**Format des poids sur le Neural Engine de l'iPad** (16 experts × 512 tokens, 60 s, mêmes
poids aléatoires ; `heat`). Débit stable sur la minute, état thermique 0 puis 1 :

| Format | Taille | Unité choisie | Débit | Écart au fp16 (poids aléatoires) |
|---|---|---|---|---|
| fp16 | 100,7 Mo | Neural Engine | 6 320 GFLOPS | 0 |
| 8 bits par canal | 50,5 Mo | Neural Engine | 12 180 GFLOPS | 1,8 % |
| 4 bits palettisé (une table par tenseur) | 25,2 Mo | Neural Engine | 14 800 à 15 900 GFLOPS | 17 % |
| 4 bits au format MLX (échelle par groupe de 64) | 28,4 Mo | CPU | 3 100 GFLOPS | 16 % (comme MLX) |

- Le Neural Engine était limité par la lecture des poids, pas par le calcul : en 8 bits il
  double, soit environ 5 fois le GPU de l'iPad dans MLX (2 300 GFLOPS).
- Le format exact de MLX n'est pas accepté par le Neural Engine (Mac et iPad) : il n'admet du
  4 bits qu'avec une échelle par canal de sortie ou une table par ligne ou par tenseur. Passer
  par lui impose donc de requantifier, sans identité au bit près avec MLX. Les écarts de la
  table sont mesurés sur des poids gaussiens, le pire cas pour 4 bits.
- Le CPU de l'iPad par Core ML (3 100 GFLOPS) dépasse le GPU par MLX sur cette forme.
- Les deux ensemble (Neural Engine + GPU par MLX) : le Neural Engine en 8 bits retombe à
  7 500 à 8 000, le GPU à 1 000. Toujours pas d'addition sur l'iPad.

**Anatomie d'une couche (lecture du code, non mesurée en temps)** : pour les 17 couches de
l'iPad, 149 MFLOP par token et par couche, dont projections de l'attention 43 %, experts
routés 34 %, les deux hyper-connexions 11 %, cœur de l'attention 6 %, expert partagé 4 %,
routeur 1 %. 59 % est dense, statique et sans état. C'est ce bloc-là, et non les experts, qui
peut aller sur le Neural Engine pendant la lecture du prompt.

**Formes réelles et aller-retour à l'échelle d'un paquet (iPad, 512 tokens, `chunkrelay`).**
Bloc A = mélange d'hyper-connexion puis projections d'entrée de l'attention (8 192 → 12 320
canaux, 43 GFLOP par paquet) ; bloc B = projection de sortie, seconde hyper-connexion, expert
partagé (4 096 → 2 048, 16 GFLOP). Poids aléatoires, tout est placé sur le Neural Engine.

| Bloc | Neural Engine seul | Débit | Aller-retour (total − NE − GPU) | Mémoire ajoutée |
|---|---|---|---|---|
| A, 8 bits | 5,25 ms | 8 190 GFLOPS | 1,3 à 1,9 ms | +77 Mo (fichier 42) |
| A, 4 bits palettisé | 3,76 ms | 11 440 GFLOPS | 1,0 à 1,9 ms | +53 Mo (fichier 21) |
| B, 8 bits | 1,64 ms | 9 840 GFLOPS | 0,5 à 0,7 ms | +31 Mo (fichier 16) |
| B, 4 bits palettisé | 1,28 ms | 12 570 GFLOPS | 0,5 ms | +23 Mo (fichier 8) |

- Sortie lue sans copie (mémoire alignée ou IOSurface donnée à Core ML) : 0,3 ms de moins sur A.
- Garder le GPU occupé pendant l'appel au Neural Engine triple tous les temps : à proscrire.
- Sur le M5, bloc B en 8 bits : 1,45 ms (11 100 GFLOPS), aller-retour 0,6 ms.
- Mémoire : environ 108 Mo par couche en 8 bits pour A + B (poids ≈ taille du fichier, le
  reste en tampons d'activation), soit 1,8 Go pour 17 couches contre 1,3 Go de marge.

**Parts de temps mesurées pendant la lecture** (`-POMMIER_PROFILE 1`, une évaluation forcée
entre les deux côtés de chaque couche, ce qui ralentit d'environ 15 %) :

| Appareil, paquet | Côté attention | Côté MoE |
|---|---|---|
| iPad, 256 tokens (17 couches, 4 026 tokens) | 12,4 ms | 12,7 ms |
| Mac, 256 tokens (23 couches, 2 048 tokens) | 5,95 ms | 6,0 ms |
| Mac, 512 tokens | 10,2 ms | 9,5 ms |

Le temps se partage à peu près comme le calcul (55 % / 45 % prévus). Estimation pour une
couche de l'iPad dont A et B passent sur le Neural Engine en 8 bits, paquets de 512 : 42 ms →
environ 27 ms (×1,4 à ×1,55). Toutes les couches : lecture de l'iPad 5,9 s → environ 3,9 s
pour 4 000 tokens, mais la mémoire ne le permet pas ; 8 couches sur 17 : environ 5,0 s
(−16 %) pour 0,7 à 0,85 Go. Non exact au bit près (8 bits par canal, fp16).

### Nuit du 14 au 15/12 : prototype réel des blocs denses sur le Neural Engine (écarté)

Prototype : `scripts/ane/convert-segment.py` convertit le segment A d'une couche à attention
linéaire (hyper-connexion de l'attention puis les quatre projections d'entrée, 31 opérations,
toutes placées sur le Neural Engine) ; `Engine/Sources/PommierEngine/NESegment.swift` l'appelle
pendant la lecture quand `POMMIER_NE_SEGMENT_DIR` est défini. Inactif par défaut.

- **Justesse (couche 0, M5, 2 048 tokens par paquets de 512)** : écart moyen à la passe unique
  3,3e-5 pour MLX seul, 1,9e-4 en 8 bits, 1,2e-4 en fp16. Face au calcul en float32, le segment
  fp16 est plus juste que le chemin bf16 de MLX (0,08 % contre 0,28 %).
- **Défaut du compilateur du Neural Engine** : `mul(t, t)` rendait un résultat 16 fois trop
  grand, `square(t)` est juste. Tout segment doit être vérifié numériquement à la conversion.
- **Sur le duo, couches 24, 25, 26 de l'iPad, paquets de 256** : la lecture de 4 026 tokens passe
  de 5,8 s à 6,3 s (8 bits) et 6,4 s (fp16), soit +10 ms par couche et par paquet. Une des
  deux réponses de test change. Mémoire : +0,18 Go (8 bits), +0,27 Go (fp16) pour trois couches.
- **Pourquoi** : (1) le vrai segment tourne à 4 200 GFLOPS en boucle serrée (3,6 ms pour 256
  tokens), deux fois moins que le bloc synthétique fait de seules convolutions ; (2) en
  situation l'appel prend 10 à 11 ms. Série `chunk[spacing]` du banc : dès que le thread
  appelant a attendu, même 5 ms, l'appel passe de 3,7 à 11,3 ms sur l'iPad (3,5 → 8,5 ms sur
  le M5) ; après 100 ms d'activité soutenue il revient à 4,7 ms. Un second thread qui garde le
  Neural Engine actif ne ramène qu'à 6,6 ms. Couper le maintien en activité du GPU n'y change
  rien (et fait passer la génération de l'iPad de 15 à 20 ms par token).
- **Bilan** : même sans ce ralentissement, le segment A serait à peu près à égalité avec MLX
  sur l'iPad. Écarté ; ne pas rouvrir sans un moyen de garder le Neural Engine à pleine vitesse
  entre deux appels espacés.

**Taille des paquets de lecture** (`POMMIER_CHUNK_SIZE`, à donner aux deux appareils) : à 512,
l'iPad lit 4 026 tokens en 5,2 à 5,3 s au lieu de 5,85 s (−10 %), pic mémoire 9,18 Go au lieu
de 9,03. Mais le premier token arrive plus tard : 6,5 s contre 6,25 s à 4 000 tokens, 2,03 s
contre 1,83 s à 1 000. Environ 1,3 s se perd hors du calcul de l'iPad, non expliqué. Valeur
384 : échec de la requête, non analysé. Le défaut reste 256.

### Tableau de placement au 15/12 (ce que les mesures soutiennent)

| Phase | Mac M5 | iPad M4 | Statut |
|---|---|---|---|
| Lecture d'image | Encodeur sur le GPU du Mac (1,3 à 1,5 s pour 1 260 tokens) | Rien | Mesuré sur le Mac seul ; le duo ne charge pas le modèle multimodal, faute de 2 Go sur l'origine |
| Lecture du prompt | GPU : couches 0 à 22, en avance d'un paquet sur l'iPad. CPU : lignes de la table n-grammes | GPU : couches 23 à 39 et tête | Mesuré : 6,25 s pour 4 000 tokens ; l'iPad fixe le temps |
| Génération | GPU : couches 0 à 22. CPU : lignes de la table (16 threads, lecture directe) | GPU : couches 23 à 39, tête, choix des candidats | Mesuré : 33 à 36 tk/s |
| Neural Engine | Aucun usage rentable trouvé | Aucun usage rentable trouvé | Voir ci-dessus : rapide isolé (jusqu'à 15 000 GFLOPS en 4 bits), perdant dans la chaîne |

Leviers gardés cette nuit : lecture en chevauchement (−41 % sur le premier token à 4 000
tokens), lecture directe de la table n-grammes (+3 à 5 % en génération). Écartés après mesure :
choix des candidats sur le CPU, seuils des tampons de MLX, blocs denses sur le Neural Engine,
paquets de 512. Non testés, classés dans `ne-strategies-2026-12-15.md` : deviner le token
suivant pour occuper le Mac pendant le tour de l'iPad (plafond théorique 59 tk/s), tête de
sortie sur le Mac, lecture anticipée des lignes de la table sur un prompt neuf, tête de sortie
sautée sur les paquets non finaux (1 %).

**Neural Engine et GPU du Mac en même temps (15/12 au matin, `pommier bench --heat`, bloc
16 experts × 512 tokens en 8 bits)** : Neural Engine seul 13 500 GFLOPS ; avec le GPU chargé,
Neural Engine 11 900 à 13 100 GFLOPS et GPU 9 260 à 9 560 GFLOPS, sur 45 s. **Sur le Mac, les
deux s'additionnent**, contrairement à l'iPad.

### Usage des experts de Qwen 4 (couches 0 à 22, 2 000 tokens par texte)

`pommier check-chunks --prompt-file <texte> --count-experts <fichier.json>`. Quatre textes :
français (README), anglais technique, Swift, Python. 16 000 choix par couche et par texte.

| Experts gardés par couche | Même texte | Appris sur les trois autres textes | Si l'usage était uniforme |
|---|---|---|---|
| 64 (un quart) | 75 % des appels | 51 % | 25 % |
| 128 (la moitié) | 93 % | 79 % | 50 % |
| 192 (trois quarts) | 99 % | 95 % | 75 % |

- Les 8 experts les plus choisis d'une couche prennent 23 à 28 % des appels.
- 227 à 242 des 256 experts d'une couche servent au moins une fois en 2 000 tokens.
- Un jeu de 64 experts relevé sur du français couvre 62 % de l'anglais, mais 35 à 40 % du
  code ; entre Swift et Python, 60 à 64 %.
- L'usage est donc nettement inégal, plus que sur les modèles précédents (62 % pour un
  quart), mais l'ensemble chaud dépend de la nature du texte.
- Limites : un seul texte par nature, 23 couches sur 40, pas de génération.

### Ce que ça change pour les pistes

- **2 (encodeur d'images)** : renforcée côté iPad, bloc fixe sur son unité la plus forte.
  Reste à voir la taille : 0,8 Go de poids est dans la zone où le débit chute.
- **4 (experts CPU + GPU par MLX)** : tombe sur l'iPad telle qu'écrite (flux CPU trop lent).
- **5 (expert partagé sur le Neural Engine)** : ouverte pour la lecture du prompt sur l'iPad,
  qui y prend plus de la moitié du temps.
- **6 (attention complète sur le Neural Engine)** : sa condition n'est pas remplie.
- **Nouvelle mesure à faire d'abord** : décomposer le temps d'une vraie couche (0,58 ms sur
  le Mac, environ 1,0 ms sur l'iPad) entre attention linéaire, routeur, experts et
  plongements. Les experts seuls sont à 0,15 ms au plancher de la mémoire.
- **Autre mesure gratuite** : compter quels experts Qwen 4 choisit sur nos prompts (aucune
  mesure publiée ; sur les modèles précédents, un quart des experts reçoit 62 % des appels,
  mais l'ensemble change avec le type de texte).

## Principes qui guident l'arbitrage

1. **La génération est limitée par la bande passante mémoire**, pas par le calcul. Les trois
   unités d'une même puce partagent la même mémoire. Ajouter de la puissance de calcul ne fait
   pas gagner de tk/s.
2. **La lecture du prompt et celle de l'image sont limitées par le calcul.** C'est là qu'une
   unité en plus peut vraiment faire gagner du temps.
3. **Sur une même puce, passer d'une unité à l'autre ne coûte rien en transfert** (mémoire
   partagée, quelques kilo-octets d'activations). En revanche, chaque relais coûte une
   **latence fixe** :
   - un arrêt et une relance du GPU, alors que MLX envoie aujourd'hui tout un token d'un bloc ;
   - un appel Core ML au Neural Engine.

   Cette latence se paie à chaque relais. Elle ne pèse rien par paquet de 512 tokens, mais elle
   peut tuer un découpage où l'on relaie à chaque couche pour chaque token.
4. **Le Neural Engine** :
   - veut des formes figées, calcule en fp16 et passe par une compilation Core ML ;
   - garde **sa propre copie des poids**, ce qui pèse lourd sur des appareils de 12 à 16 Go ;
   - gère mal les choix dynamiques (lectures par index).
5. **Le CPU** :
   - lit **les mêmes poids sans copie**, en passant par un flux CPU de MLX sur les mêmes
     tableaux, y compris en 4 bits ;
   - gère le dynamique et le fp32 ;
   - mais il est plus faible, sauf sur l'iPad chaud.
6. **La chaleur est partagée** entre les unités d'une même puce. Les faire tourner ensemble à
   fond peut les ralentir toutes, surtout sur l'iPad, qui n'a pas de ventilateur.

## Pistes à explorer, dans l'ordre

### 0. Banc de référence
Mesurer les trois indicateurs sur l'anneau actuel, avant tout changement. Script de base :
`scripts/measure-speed.py`. Prévoir une image de test fixe et des prompts de longueur fixe.

### 1. Le coût d'un relais (rapide, ça tranche plusieurs pistes)
Mesurer sur le M5, puis sur l'iPad :
- un appel Core ML vide sur le Neural Engine, puis un appel avec un petit bloc dense
  (2 048 → 512 → 2 048) ;
- un arrêt et une relance du GPU dans MLX (`mx.eval` au milieu d'une passe) ;
- une opération passée sur `mx.cpu` au milieu d'une passe GPU, avec la synchronisation entre
  les deux.

**Seuil de décision** : environ 0,4 ms par couche GPU. Si un relais coûte plus de 0,1 ms, on
oublie tout découpage par couche pendant la génération.

### 2. L'encodeur d'images sur le Neural Engine (premier candidat)
- Le convertir en Core ML (forme d'image fixe, fp16), en partant de `scripts/ane/llm_coreml.py`
  et `scripts/whisper/whisper_coreml.py`.
- **Vérifier la justesse** : comparer ses sorties à celles de MLX (écart relatif) et voir si
  la réponse sur l'image change.
- **Où le placer** : sur le Neural Engine du Mac, sur celui de l'iPad, ou le partager entre les
  deux. L'iPad n'a pas d'accélérateurs dans son GPU, et son Neural Engine est inoccupé.
- **Mesurer** : le premier token avec image, et la mémoire ajoutée (environ 0,4 milliard de
  paramètres en fp16, soit environ 0,8 Go).

### 3. Le CPU prépare les entrées pendant la lecture du prompt
- Pendant que le GPU calcule le paquet *n*, le CPU calcule les n-grammes, les plongements et les
  plongements par couche du paquet *n+1*, et précharge depuis le SSD ce qui manque.
- Mesurer le premier token à 1 000, 4 000 et 16 000 tokens.

### 4. Partager les experts entre le CPU et le GPU pendant la lecture du prompt
- C'est surtout prometteur sur l'**iPad**, où le CPU vaut le GPU quand il est chaud.
- Les experts du paquet sont répartis entre le GPU et le CPU (flux `mx.cpu`), sur les mêmes
  poids en 4 bits.
- **Mesurer la chaleur** : débit à froid et après 2 à 3 minutes, CPU seul, GPU seul, puis les
  deux.
- Gain espéré : presque ×2 sur l'iPad, environ 15 à 20 % sur le M5.
- **Seuil de décision** : si les deux ensemble chauffent au point de ne pas battre le GPU seul
  après deux minutes, on abandonne.

### 5. L'expert partagé sur le Neural Engine, en même temps que les experts routés
- Pendant la lecture du prompt seulement : c'est un vrai parallélisme à l'intérieur de la couche.
- Au mieux environ 10 % du temps des experts, puisqu'il représente 1 calcul sur 9.
- Ne vaut l'effort que si la piste 1 montre des relais bon marché.

### 6. Les 10 couches d'attention complète sur le Neural Engine, pour les longs contextes
- Leurs poids sont petits, donc les dupliquer coûte peu.
- La difficulté : le cache qu'elles produisent doit servir ensuite au GPU pour la génération.
- C'est un gros chantier. À ne faire que si la piste 0 montre que l'attention complète domine
  le premier token sur 16 000 tokens.

### 7. Un brouillon sur le Neural Engine pour la génération
C'est la seule piste qui peut augmenter les tk/s.
- Un petit modèle sur le Neural Engine propose 4 à 8 tokens pendant que le GPU vérifie le lot
  précédent.
- Dans l'anneau, il peut tourner pendant les temps morts : l'origine attend que l'iPad ait fini
  sa part.
- Trois inconnues à lever d'abord :
  1. un petit modèle qui partage le **tokenizer** de Qwen 4 (vocabulaire de 248 320) ;
  2. le **coût d'une vérification en lot** sur un mélange d'experts, à 1, 4 et 8 tokens,
     puisque plus de tokens réveillent plus d'experts ;
  3. le **taux d'acceptation**, à comparer à celui de la tête MTP.
- La mesure de l'inconnue 2 se fait sans rien télécharger, et c'est elle qui tranche.

## Pistes écartées (ne pas rouvrir sans fait nouveau)

- **Couper les couches entre le GPU et le Neural Engine pendant la génération.** Les couches
  passent l'une après l'autre, et la bande passante est partagée : le total ne baisse pas.
- **Les experts routés sur le Neural Engine.**
  - Il faudrait une deuxième copie des 256 experts × 40 couches au format Core ML, soit au
    moins 17 Go.
  - Un modèle Core ML ne se recharge pas à chaque token (0,2 s depuis le cache).
  - Le choix d'expert par index est mal géré par le Neural Engine.
- **L'attention linéaire sur le Neural Engine.** Son état est en fp32 alors que le Neural Engine
  calcule en fp16, et elle est séquentielle d'un paquet à l'autre.
- **Le choix des experts ou la tête de sortie hors du GPU.** Ce sont des calculs minuscules sur
  le chemin critique : les déplacer ajoute une synchronisation pour rien.
- **Calculer une même couche en parallèle sur les deux appareils** (`mx.distributed`). Déjà
  écarté le 11/12 : au moins 40 échanges par token pour environ 2,4 ms à gagner.

## Questions ouvertes

- Le Neural Engine de l'iPad M4 tient-il un encodeur de 0,8 Go sans dépasser le plafond de
  10 Go de l'app ?
- Le Neural Engine et le GPU d'une même puce se partagent-ils la bande passante au point que le
  GPU ralentit quand le Neural Engine lit beaucoup ? Le Qwen3 1.7B ne l'a pas montré sur M5, et
  ce n'est pas mesuré sur l'iPad.
- Core ML accepte-t-il des poids en 4 bits sur le Neural Engine sans les décompresser en fp16 en
  mémoire ?
