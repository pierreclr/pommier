# Puces Apple M1 à M6 : inventaire pour l'inférence MLX répartie (recherche au 08/12/2026)

Statut de chaque chiffre :
- **[V]** : vérifié sur une page Apple, URL dans les sources.
- **[S]** : source secondaire seulement.
- **[?]** : je ne l'ai pas trouvé, ou pas vérifié pendant cette recherche.

« BP » désigne la bande passante mémoire.

**Avertissements importants**
- **Pas de M4 Ultra.** Apple est passé du M3 Ultra (mars 2025) au M5 Ultra (août 2026).
- **Pas de M6 Pro, M6 Max ni M6 Ultra.** Aucune n'est annoncée. Selon une rumeur (Gurman, rapporté par MacRumors le 15/10/2026), elles ne sortiront pas et Apple passera aux M7 Pro/Max fin 2027.
- **Vocabulaire Apple en 2026.** Apple parle de « super cores » :
  - M5 de base : « 4 super + 6 efficiency » ;
  - M5 Pro/Max/Ultra : « super + performance », sans cœur d'efficacité ;
  - M6 : « 2 super + 4 performance + 6 efficiency ».
  Je reprends les termes d'Apple tels quels.

---

## M1 (5 nm [V])

| Puce | Annonce | CPU (P/E) | GPU | Accél. neuronaux dans le GPU | Neural Engine | Mémoire | BP | Thunderbolt / RDMA | Appareils |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 10/11/2020 [V] | 8 (4P/4E) [V] | 7 ou 8 [V] : MacBook Air 7 ou 8 ; MBP 13 et mini 8 [S] | Non | 16 cœurs [V] | 8–16 Go [V, Air] | Apple ne donne pas de chiffre. 68 Go/s [S, llama.cpp]. Apple dit que le M2 a « 50 % de plus que M1 » | TB3/USB4, 2 ports (Air) [V]. Pas de RDMA | MBA, MBP 13, mini, iMac 24 [S], iPad Pro 2021 (8/16 Go) [S], iPad Air 2022 (8 Go) [S] |
| M1 Pro | 18/10/2021 [V] | 8 (6P/2E) ou 10 (8P/2E) [V] | 14 ou 16 [V] | Non | 16 [V] | 16–32 Go [V] | 200 Go/s [V] | TB4, 3 ports (MBP 14) [V]. Pas de RDMA | MBP 14/16 |
| M1 Max | 18/10/2021 [V] | 10 (8P/2E) [V] | 24 ou 32 [V] | Non | 16 [V] | 32–64 Go [V] | 400 Go/s [V] | TB4 [V]. Pas de RDMA | MBP 14/16, Mac Studio 2022 [S] |
| M1 Ultra | 08/03/2022 [V] | 20 (16P/4E) [V] | 64 [V] ; 48 [S] | Non | 32 [V] | jusqu'à 128 Go [V] | 800 Go/s [V] ; UltraFusion 2,5 To/s [V] | TB4 [?]. Pas de RDMA | Mac Studio 2022 |

## M2 (5 nm de 2e génération [V])

| Puce | Annonce | CPU | GPU | Accél. GPU | NE | Mémoire | BP | TB / RDMA | Appareils |
|---|---|---|---|---|---|---|---|---|---|
| M2 | 06/06/2022 [V] | 8 (4P/4E) [V, MBA] | 8 ou 10 (MBA) [V] | Non | 16 [V], 15,8 TOPS [V] | 8–24 Go [V] | 100 Go/s [V] | TB3/USB4, 2 ports (MBA) [V]. Pas de RDMA | MBA 13/15, MBP 13, mini, iPad Pro 2022 (8/16 Go) [?], iPad Air 2024 [?], Vision Pro 1re génération (16 Go) [S] |
| M2 Pro | 17/01/2023 [V] | 10 (6P/4E) ou 12 (8P/4E) [V] | 16 ou 19 [V] | Non | 16 [V] | 16–32 Go [V] | 200 Go/s [V] | TB4, 3 ports (MBP 14) [V] | MBP 14/16, mini |
| M2 Max | 17/01/2023 [V] | 12 (8P/4E) [V] | 30 ou 38 [V] | Non | 16 [V] | 32–96 Go (96 Go seulement avec 38 cœurs GPU) [V] | 400 Go/s [V] | TB4 [V] | MBP, Mac Studio 2023 |
| M2 Ultra | 05/06/2023 [V] | 24 (16P/8E) [V] | 60 ou 76 [V] | Non | 32 [V], 31,6 TOPS | jusqu'à 192 Go [V] | 800 Go/s [V] | TB4 [?]. Pas de RDMA | Mac Studio 2023, Mac Pro 2023. Mac Pro arrêté en mars 2026 [S, Macworld] |

## M3 (3 nm [V])

| Puce | Annonce | CPU | GPU | Accél. GPU | NE | Mémoire | BP | TB / RDMA | Appareils |
|---|---|---|---|---|---|---|---|---|---|
| M3 | 30/10/2023 [V] | 8 (4P/4E) [V] | 8 ou 10 (MBA) [V] ; 9 (iPad Air M3) [S, page support Apple] | Non | 16 [V] | 8–24 Go [V] | 100 Go/s [V] | TB3/USB4, 2 ports (MBA) [V] | MBA, MBP 14, iMac [S], iPad Air 2025 (8 Go) [S] |
| M3 Pro | 30/10/2023 [V] | 11 (5P/6E) ou 12 (6P/6E) [V] | 14 ou 18 [V] | Non | 16 [V] | 18–36 Go [V] | 150 Go/s [V] | TB4, 3 ports [V] | MBP 14/16 |
| M3 Max | 30/10/2023 [V] | 14 (10P/4E) ou 16 (12P/4E) [V] | 30 ou 40 [V] | Non | 16 [V] | 36–96 Go (14 cœurs) ; 48–128 Go (16 cœurs) [V] | 300 ou 400 Go/s selon la version [V] | **TB4, donc pas de RDMA** (échec JACCL rapporté sur forum Apple [S]) | MBP, Mac Studio ? [?] |
| M3 Ultra | 05/03/2025 [V] | 28 (20P/8E) ou 32 (24P/8E) [V] | 60 ou 80 [V] | Non | 32 [V] | 96 Go à 512 Go au lancement [V]. 512 Go retiré en mars 2026, puis 256 Go retiré en mai 2026 selon la presse [S]. La page support liste encore 256 Go | 819 Go/s (« plus de 800 » dans le communiqué) [V] | **TB5 : 4 ports à l'arrière + 2 à l'avant, RDMA oui** [V] | Mac Studio 2025 |

## M4 (3 nm de 2e génération [V])

| Puce | Annonce | CPU | GPU | Accél. GPU | NE | Mémoire | BP | TB / RDMA | Appareils |
|---|---|---|---|---|---|---|---|---|---|
| M4 | 07/05/2024 [V] | 9 (3P/6E) ou 10 (4P/6E) [V] ; 8 (3P/5E) sur iPad Air M4 [V] | 10 (MBP, mini, iPad Pro) [V] ; 8 ou 10 (MBA) [V] ; 9 (iPad Air) [V] | **Non** | 16 [V], 38 TOPS [V] | 16–32 Go (Mac) [V]. iPad Pro : 8 Go (256/512 Go de stockage) ou 16 Go (1/2 To) [V]. iPad Air M4 (mars 2026) : 12 Go [V] | 120 Go/s [V] | Mac : TB4 [V]. iPad Pro : « TB3/USB4 » [V]. iPad Air M4 : USB 3 à 10 Gb/s [V]. Pas de RDMA | MBA, MBP 14, mini, iMac, iPad Pro 2024, iPad Air 2026 |
| M4 Pro | 30/10/2024 [V] | 12 (8P/4E) ou 14 (10P/4E) [V] | 16 ou 20 [V] | Non | 16 [V] | 24–64 Go [V] | 273 Go/s [V] | **TB5, 3 ports sur le mini, RDMA oui** (exemple pris par Apple dans la TN3205) [V] | mini, MBP |
| M4 Max | 30/10/2024 [V] | 14 (10P/4E) ou 16 (12P/4E) [V] | 32 ou 40 [V] | Non | 16 [V] | 36 Go (32 cœurs GPU) ; 48–128 Go (40 cœurs) [V]. 128 Go retiré du Studio en mai 2026 [S] | 410 ou 546 Go/s [V] | **TB5 : 4 ports à l'arrière sur le Studio, RDMA oui** [V] | MBP, Mac Studio 2025 |

**Mémoire physique des iPad**
- **iPad Pro M4 vendu avec 8 Go :** des démontages trouvent 2 puces de 48 Gbit, soit 12 Go physiques. Source : une analyse sur le forum MacRumors, reprise par Tom's Hardware en mai 2024 [S]. L'appareil ne rapporte que 8 Go, et Apple n'a rien confirmé.
- **iPad Air M4 :** Apple annonce 12 Go [V]. Vos 11,9 Go mesurés sont cohérents avec ce chiffre. Je n'ai trouvé aucun démontage.

## M5 (3 nm de 3e génération [V])

| Puce | Annonce | CPU | GPU | Accél. GPU | NE | Mémoire | BP | TB / RDMA | Appareils |
|---|---|---|---|---|---|---|---|---|---|
| M5 | 15/10/2025 [V] | 10 (4 super / 6 efficacité) [V] ; 9 (3 super / 6) sur iPad Pro 256/512 Go [V] | 10 [V] ; MBA 13 : 8 ou 10 [V] ; MBA 15 : 10 [V] | **Oui, 1 par cœur.** Apple : « plus de 4× la puissance de calcul GPU de pointe pour l'IA par rapport au M4 » [V] | 16 [V] | 16–32 Go (Mac) [V]. iPad Pro : 12 Go (256/512 Go) ou 16 Go (1/2 To) [V]. Vision Pro M5 : 16 Go [V] | 153 Go/s (+28 % sur le M4) [V] | TB4 sur MBP 14 M5 [S, pages support régionales] et MBA (2 ports) [V]. iPad Pro : « TB3/USB4 » [V]. **Pas de RDMA** | MBP 14 (oct. 2025), iPad Pro (oct. 2025), Vision Pro, MBA 13/15 (2026) |
| M5 Pro | 03/03/2026 [V] | 15 (5 super / 10 perf.) ou 18 (6 / 12) [V] | 16 ou 20 [V] | Oui, 1 par cœur [V] | 16 [V] | 24–48 Go (16 cœurs GPU) ; 24–64 Go (20 cœurs) [V] | 307 Go/s pour toutes les versions [V] | **TB5, 3 ports (MBP et mini), RDMA oui** (TB5 + macOS 26.2) [V] | MBP 14/16 (mars 2026), Mac mini (août 2026), MBP « PROLED XDR » (28/10/2026) |
| M5 Max | 03/03/2026 [V] | 18 (6 super / 12 perf.) [V] | 32 ou 40 [V] | Oui [V] | 16 [V] | 36 Go (32 cœurs GPU) ; 48–128 Go (40 cœurs) [V] | 460 Go/s (32 cœurs) ou 614 Go/s (40 cœurs) [V] | **TB5** : 3 ports (MBP), 4 ports à l'arrière (Studio) [V]. RDMA oui | MBP 14/16, Mac Studio (août 2026), MBP PROLED |
| M5 Ultra | 25/08/2026 [V] | 30 (10 super / 20 perf.) ou 36 (12 / 24) [V] | 64 ou 80 [V] | Oui [V] | 32 [V] | 96 Go (30 cœurs) ; 256 ou 512 Go (36 cœurs) [V] | 1,2 To/s pour les deux versions [V]. Liaison entre puces > 4,4 To/s [V]. Construction : 2 M5 Max à 2 puces chacun, soit 4 puces au total [V] | **TB5 : 4 ports à l'arrière + 2 à l'avant**, RDMA oui [V] | Mac Studio (dès 5 499 $ selon la presse [S]) |

Finesse de gravure : non précisée par Apple pour les M5 Pro, Max et Ultra. Le communiqué de mars 2026 parle de deux puces 3 nm de 3e génération pour Pro et Max [V].

## M6 (2 nm, « première puce 2 nm » d'Apple [V])

| Puce | Annonce | CPU | GPU | Accél. GPU | NE | Mémoire | BP | TB / RDMA | Appareils |
|---|---|---|---|---|---|---|---|---|---|
| M6 | 25/08/2026 (Mac mini) [V] ; MBP 14 et iMac le 27/10/2026 [V] | 12 (2 super / 4 perf. / 6 efficacité) [V] ; 10 (2/3/5) sur l'iMac d'entrée [V] | 12 [V] ; 10 sur l'iMac d'entrée [V] | Oui, 1 par cœur [V] | « Dual 16-core », soit 2 blocs de 16 = 32 cœurs [V] | 16, 24 ou 32 Go [V] ; iMac 10 cœurs limité à 24 Go [V] | **153 Go/s avec 16 Go ; 170 Go/s avec 24 ou 32 Go** [V, fiches mini et MBP]. iMac : « jusqu'à 170 » sans détail par configuration | **TB4 seulement** : 3 ports (mini, MBP), 2 ou 4 (iMac) [V]. **Pas de RDMA.** Apple vante le regroupement de Mac par TB5, mais seulement pour le mini M5 Pro [V] | Mac mini, MBP 14, iMac |
| M6 Pro / Max / Ultra | **N'existent pas** à ce jour. Rumeur : Apple n'en ferait pas et le MBP OLED garde les M5 Pro/Max [S, Gurman via MacRumors 15/10/2026] | | | | | | | | |

**Ce qu'Apple dit du M6 face au M5** [V] :
- jusqu'à 25 % plus rapide en lecture du contexte ;
- délai avant le premier jeton jusqu'à 1,3× plus court ;
- Neural Engine jusqu'à 1,9× plus rapide ;
- lecture du contexte jusqu'à 4,8× plus rapide que le M4 (mini, LM Studio).

---

## Fonctions utiles à l'apprentissage automatique

- **Accélérateurs neuronaux dans le GPU.** Ils arrivent avec les A19 / A19 Pro (sept. 2025) [S] puis le M5 (oct. 2025) [V]. Ils sont présents sur les M5, M5 Pro, M5 Max, M5 Ultra et M6. Aucune puce M1 à M4 n'en a.
  - Apple : « le premier jeton est limité par le calcul et tire pleinement parti des accélérateurs neuronaux ; les jetons suivants sont limités par la bande passante mémoire » [V].
- **Version de macOS.** MLX a besoin de **macOS 26.2 ou plus** pour exploiter les accélérateurs du M5 [V]. MLX passe par les TensorOps et Metal Performance Primitives de Metal 4 [V].
- **TensorOps.** Apple dit que les TensorOps fonctionnent sur toutes les générations de GPU Apple Silicon et n'accélèrent que là où le matériel existe [S, résumé d'une tech talk Apple].
  - Apple annonce des multiplications de matrices 4 à 8× plus rapides selon la précision [S].
  - FP4/FP8 et entiers 2 bits sont annoncés pour macOS/iOS 27 (WWDC26, session 330) [S].
- **RDMA sur Thunderbolt** [V, TN3205, publiée le 19/03/2026] :
  - macOS 26.2 ou plus, Mac Apple Silicon **avec TB5** ;
  - activation par `rdma_ctl enable` depuis le mode de récupération, ou dans Réglages selon la WWDC26 ;
  - « co-développé et optimisé pour MLX Distributed et JACCL » ;
  - limites : envoi/réception seulement, 10 paires de files au maximum, messages de 16 773 120 octets au maximum, pas de routage (l'application relaie les données dans un anneau) ;
  - désactiver le pont Thunderbolt si les Mac forment une boucle.
- **Puces compatibles RDMA :** M3 Ultra, M4 Pro, M4 Max, M5 Pro, M5 Max, M5 Ultra.
  - Pas de RDMA sur les M1 à M5 de base, le M6, le M3 Max ni les iPad.
  - L'iPad n'est jamais mentionné par Apple à ce sujet [?].
- **SME (instructions matricielles du CPU).** Non vérifié dans cette recherche [?].
- **AV1.** Décodage cité pour M5 Pro/Max et M6 [V]. Sans effet sur l'inférence.
- **Accélérateurs neuronaux dans le CPU de l'A20 Pro** [V]. Pour le M6, rien n'a été trouvé [?].

## Série A (secondaire)

| Puce | Cœurs GPU | Mémoire de l'appareil | Accél. dans le GPU |
|---|---|---|---|
| A17 Pro (iPhone 15 Pro) | 6 [?] | 8 Go [?] | Non |
| A18 / A18 Pro (iPhone 16 / 16 Pro) | A18 : 5 [?] ; A18 Pro : 6 [S] | 8 Go [?] | Non |
| **A18 Pro dans le MacBook Neo** | **5** [V] | 8 Go [V], BP 60 Go/s [V] | Non (Apple n'en liste pas) [V] |
| A19 (iPhone 17) | 5 [S] | 8 Go [S] | Oui [S] |
| A19 Pro (iPhone 17 Pro ; iPhone Air avec 5 cœurs GPU) | 6, ou 5 sur l'Air [S] | 12 Go [S] (Apple ne publie pas la mémoire des iPhone) | Oui ; Apple : « 4× la puissance de pointe de l'A18 Pro » [S] |
| A20 Pro (iPhone 18 Pro, 09/09/2026) | 7 [V] | non publié [?] | CPU : oui [V]. GPU : la presse dit oui (FP8 2×) mais le communiqué consulté ne le précise pas [S]. 2 nm, NE 2×16 [V], BP +50 % sur l'A19 Pro [V] |

**MacBook Neo** [V, communiqué Apple « Say hello to MacBook Neo » du 04/03/2026 et fiche technique]
- Sortie le 11/03/2026. Prix : 599 $, 499 $ en éducation.
- Puce **A18 Pro** : CPU 6 cœurs (2P/4E), **GPU 5 cœurs**, NE 16 cœurs, 60 Go/s.
- **8 Go** de mémoire, 256 ou 512 Go de stockage.
- Ports : 1 USB-C USB 3 à 10 Gb/s (affichage externe) et 1 USB-C USB 2 à 480 Mb/s. **Pas de Thunderbolt.**
- Sans ventilateur. Coloris : argent, blush, citrus, indigo.
- **Puces « recalées au tri » : affirmation de la presse, pas d'Apple** [S, Wccftech, Notebookcheck, iClarified]. L'iPhone 16 Pro a 6 cœurs GPU et le Neo 5, d'où la déduction de puces dont un cœur est désactivé. Apple ne dit pas que ce sont des puces déclassées.

---

## Mesures d'inférence publiées

**Apple, M5 contre M4** (« Exploring LLMs with MLX and the M5 », 19/11/2025) [V]
- Banc : MBP M5 24 Go contre MBP M4 configuré de façon similaire, `mlx_lm.generate`, contexte de 4096 jetons, 128 jetons générés.
- Le texte ne donne **que des rapports de vitesse**. Les valeurs absolues ne figurent que dans le graphique.

| Modèle | Accélération du 1er jeton | Accélération de la génération | Mémoire |
|---|---|---|---|
| Qwen3-1.7B bf16 | 3,57 | 1,27 | 4,40 Go |
| Qwen3-8B bf16 | 3,62 | 1,24 | 17,46 Go |
| Qwen3-8B 4 bits | 3,97 | 1,24 | 5,61 Go |
| Qwen3-14B 4 bits | 4,06 | 1,19 | 9,16 Go |
| gpt-oss-20b MXFP4 | 3,33 | 1,24 | 12,08 Go |
| Qwen3-30B-A3B 4 bits | 3,52 | 1,25 | 17,31 Go |

Seuls chiffres absolus du texte : premier jeton en moins de 10 s pour le 14B dense et en moins de 3 s pour le 30B MoE, sur M5.

**Apple, WWDC26 session 233** (MLX distribué) [V]
- 4 M3 Ultra en maillage complet.
- Qwen3.6-27B : « près de 3× » la vitesse de génération d'une seule machine.
- Kimi 2.6 (1 000 milliards de paramètres, 8 bits, environ 1 To de poids) : tient sur 4 machines.
- Affinage de Qwen3.5-9B : environ 180 jetons/s sur 1 machine contre environ 600 sur les quatre machines.

**Bancs indépendants** [S]
- **oMLX v0.5.7, 08/08/2026**, M5 Max 40 cœurs GPU / 128 Go, macOS 26.5, Qwen3.6-35B-A3B 4 bits :
  - contexte de 1k : lecture 3 717 jetons/s, génération 125,8 jetons/s, premier jeton 276 ms ;
  - contexte de 4k : lecture 4 314 jetons/s, génération 126,1 jetons/s.
- **Baobab Tech, 19/10/2026**, MBP M5 Max 128 Go, macOS 26.6, `mlx_lm.server` 0.32.2, Qwen3.6-35B-A3B 4 bits :
  - environ 107 à 118 jetons/s ;
  - 87 à 109 jetons/s selon le serveur, sans décodage spéculatif ;
  - jusqu'à 271 jetons/s avec MTP ;
  - dense 27B : environ 31 jetons/s sur secteur, environ 12 sur batterie ;
  - une seule mesure par configuration, écart jusqu'à 15 %.
- **llamaperf.com** (médianes communautaires, moteurs mélangés MLX et llama.cpp, Qwen3-30B-A3B 4 bits) :

| Machine | Génération | Lecture du contexte |
|---|---|---|
| M5 Max 48 Go | 149 jetons/s | 3 497 jetons/s |
| M5 Max 128 Go | 144 jetons/s | non publié |
| M5 Pro 64 Go | 98 jetons/s | non publié |
| M5 32 Go | 57 jetons/s | 1 063 jetons/s |

- **M3 Ultra 512 Go, DeepSeek R1 671B 4 bits MLX :** environ 16,5 à 19,9 jetons/s en génération. La lecture du contexte tombe à environ 60 jetons/s sur une invite de 13k jetons [S, Reddit et presse].
- **Table de référence toutes puces** (**llama.cpp, pas MLX** ; discussion GitHub #4167 ; LLaMA 7B Q4_0 ; lecture de 512 jetons / génération de 128 jetons, en jetons/s) :

| Puce (cœurs GPU) | BP | Lecture | Génération |
|---|---|---|---|
| M1 (8) | 68 | 118 | 14,2 |
| M1 Pro (16) | 200 | 266 | 36,4 |
| M1 Max (32) | 400 | 530 | 61,2 |
| M1 Ultra (64) | 800 | 1 030 | 83,7 |
| M2 (10) | 100 | 180 | 21,9 |
| M2 Pro (19) | 200 | 341 | 38,9 |
| M2 Max (38) | 400 | 671 | 66,0 |
| M2 Ultra (76) | 800 | 1 238 | 94,3 |
| M3 (10) | 100 | 187 | 21,3 |
| M3 Pro (18) | 150 | 342 | 30,7 |
| M3 Max (40) | 400 | 760 | 66,3 |
| M3 Ultra (80) | 800 | 1 471 | 92,1 |
| M4 (10) | 120 | 221 | 24,1 |
| M4 Pro (20) | 273 | 440 | 50,7 |
| M4 Max (40) | 546 | 886 | 83,1 |
| M5 (10) | 154 | 723 | 31,9 |
| M5 Pro (20) | 307 | 1 621 | 66,3 |
| M5 Max (40) | 614 | 3 220 | 119,9 |
| M5 Ultra (80) | 1 228 | 4 945 | 179,1 |
| M6 (12) | 170 | 989 | 35,7 |

- **Mesures MLX introuvables :** aucune pour M1 à M4 de manière homogène, ni pour l'iPad, le M6 ou le M5 Ultra.

## Règle empirique : bande passante et génération

- **Ce qu'Apple dit [V] :** la génération est limitée par la bande passante mémoire. La règle usuelle qui en découle : vitesse maximale (jetons/s) ≈ BP / octets de poids actifs lus par jeton. Je n'ai pas trouvé de formulation chiffrée par Apple.
- **Ce que donnent les chiffres d'Apple** (calcul de ma part) : la BP du M5 vaut 1,275× celle du M4, et la génération va de 1,19 à 1,27×. Le gain de génération suit donc presque exactement le gain de bande passante.
- **Ce que donne la table llama.cpp** (calcul de ma part) :
  - doubler la BP de 400 à 800 Go/s ne fait passer la génération que d'environ 61–66 à 84–94 jetons/s sur ce petit modèle ;
  - l'efficacité baisse donc sur les puces Ultra ;
  - avec environ 3,8 Go de poids (taille non vérifiée), le M1 atteint environ 80 % du plafond théorique, le M2 Ultra environ 45 %.

## Ce qu'on ne sait pas

1. **Bande passante du M1 de base.** Apple n'en publie pas. Le chiffre de 68 Go/s n'est que secondaire.
2. **Finesse de gravure des M5 Pro/Max/Ultra et du M1 Ultra.** Non précisée explicitement par Apple.
3. **Thunderbolt des M1 Ultra et M2 Ultra** (TB4 présumé). Je ne l'ai pas vérifié.
4. **M6 :**
   - BP exacte de l'iMac 10 cœurs avec 16 Go (« jusqu'à 170 », probablement 153) ;
   - organisation interne du Neural Engine « Dual 16-core » ;
   - accélérateurs neuronaux dans le CPU du M6 ;
   - mesures MLX indépendantes.
5. **M5 Ultra :**
   - pas de mesure MLX publiée fiable (quelques rapports llamaperf seulement) ;
   - disponibilité réelle de 512 Go face à la pénurie de mémoire vive : non vérifiée en décembre 2026 ;
   - pourquoi deux M5 Max de 16 cœurs NE chacun donnent seulement 32 cœurs : non expliqué.
6. **Mémoire physique des iPad Pro M5 (12 Go) et iPad Air M4.** Aucun démontage trouvé. Pour l'iPad Pro M4 « 8 Go », les 12 Go physiques viennent d'un seul forum et ne sont pas accessibles aux apps.
7. **Mémoire maximale qu'une app iPad peut allouer à MLX.** Je n'ai rien trouvé.
8. **RDMA sur iPad.** Non mentionné par Apple ; présumé impossible.
9. **SME du CPU M4/M5/M6** et intérêt pour MLX. Non vérifié.
10. **A20 Pro :** présence des accélérateurs neuronaux dans le GPU (la presse dit oui, le communiqué consulté ne le dit pas) et mémoire des iPhone 18 Pro.
11. **Valeurs absolues du graphique Apple M5/M4.** Absentes du texte de l'article.
12. **M6 Pro/Max, calendrier.** Seulement la rumeur Gurman : M7 Pro/Max fin 2027, M7 Ultra au premier semestre 2028.

## Sources (date)

**Apple : communiqués**
- M6 et M5 Ultra (25/08/2026) : https://www.apple.com/newsroom/2026/08/apple-introduces-m6-and-m5-ultra-for-a-big-leap-in-performance-and-ai-compute
- Mac mini M6 / M5 Pro (25/08/2026) : https://www.apple.com/newsroom/2026/08/apple-unveils-a-more-powerful-mac-mini-featuring-the-all-new-m6-and-m5-pro/
- MBP 14 M6 (27/10/2026) : https://www.apple.com/newsroom/2026/10/apple-introduces-the-new-14-inch-macbook-pro-with-m6/
- iMac M6 (27/10/2026) : https://www.apple.com/newsroom/2026/10/apple-unveils-new-imac-with-m6/
- MBP PROLED (28/10/2026) : https://www.apple.com/newsroom/2026/10/apple-unveils-groundbreaking-macbook-pro-with-proled-xdr-display/
- M5 Pro/Max (03/03/2026) : https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/
- MacBook Neo (04/03/2026) : https://www.apple.com/newsroom/2026/03/say-hello-to-macbook-neo/
- iPad Air M4 (03/2026) : https://www.apple.com/newsroom/2026/03/apple-introduces-the-new-ipad-air-powered-by-m4/
- iPhone 18 Pro / A20 Pro (09/09/2026) : https://www.apple.com/newsroom/2026/09/apple-debuts-iphone-18-pro-and-iphone-18-pro-max/
- M5 (15/10/2025) : https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/
- M3 Ultra (05/03/2025) : https://www.apple.com/newsroom/2025/03/apple-reveals-m3-ultra-taking-apple-silicon-to-a-new-extreme/
- M4 Pro/Max (30/10/2024) : https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/
- M4 (07/05/2024) : https://www.apple.com/newsroom/2024/05/apple-introduces-m4-chip/
- M3, M3 Pro, M3 Max (30/10/2023) : https://www.apple.com/newsroom/2023/10/apple-unveils-m3-m3-pro-and-m3-max-the-most-advanced-chips-for-a-personal-computer/
- M2 Ultra (05/06/2023) : https://www.apple.com/newsroom/2023/06/apple-introduces-m2-ultra/
- M2 Pro/Max (17/01/2023) : https://www.apple.com/newsroom/2023/01/apple-unveils-m2-pro-and-m2-max-next-generation-chips-for-next-level-workflows/
- M2 (06/06/2022) : https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities/
- M1 Ultra (08/03/2022) : https://www.apple.com/newsroom/2022/03/apple-unveils-m1-ultra-the-worlds-most-powerful-chip-for-a-personal-computer/
- M1 Pro/Max (18/10/2021) : https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/
- M1 (10/11/2020) : https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/

**Apple : fiches techniques** (consultées le 08/12/2026)
- Pages produit : https://www.apple.com/mac-mini/specs/ · https://www.apple.com/mac-studio/specs/ · https://www.apple.com/macbook-pro/specs/ · https://www.apple.com/imac/specs/ · https://www.apple.com/ipad-pro/specs/ · https://www.apple.com/ipad-air/specs/ · https://www.apple.com/apple-vision-pro/specs/ · https://www.apple.com/macbook-neo/specs/
- Pages support :
  - MBA 13 M5 : https://support.apple.com/126320
  - MBA 15 M5 : https://support.apple.com/126321
  - Mac Studio 2025 : https://support.apple.com/en-us/122211
  - MBP 14 M3 Pro/Max : https://support.apple.com/en-us/117736
  - MBP 14 2021 : https://support.apple.com/en-us/111902
  - MBA M1 : https://support.apple.com/en-us/111883
  - MBP 14 2023 : https://support.apple.com/en-us/111340
  - MBA M2 : https://support.apple.com/en-us/111867
  - MBA M3 : https://support.apple.com/en-us/118551
  - MBP 14 M4 : https://support.apple.com/en-us/121552
  - Mac mini 2024 : https://support.apple.com/en-us/121555
  - MBA M4 : https://support.apple.com/en-us/122209
  - iPad Pro M4 : https://support.apple.com/en-us/119892
  - MBP 14 M5 (pages régionales) : https://support.apple.com/125405

**Apple : apprentissage automatique et développeurs**
- Exploring LLMs with MLX and the M5 (19/11/2025) : https://machinelearning.apple.com/research/exploring-llms-mlx-m5
- TN3205, RDMA sur Thunderbolt (publiée le 19/03/2026, révisée le 13/04/2026) : https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt
- WWDC26 session 233 : https://developer.apple.com/videos/play/wwdc2026/233/
- WWDC26 session 330 (via résumé de recherche) : https://developer.apple.com/videos/play/wwdc2026/330/
- Tech talk 111432 (via résumé de recherche) : https://developer.apple.com/videos/play/tech-talks/111432

**Sources secondaires**
- Table llama.cpp (discussion ouverte le 22/11/2023, mise à jour en continu) : https://github.com/ggml-org/llama.cpp/discussions/4167
- oMLX (08/08/2026) : https://omlx.ai/benchmarks/performance/nx08c47t
- Baobab Tech (19/10/2026) : https://baobabtech.ai/posts/local-moe-m5-max-qwen-gemma-speed
- llamaperf (08/12/2026) : https://llamaperf.com/mac/m5
- Tom's Hardware, iPad Pro M4 à 12 Go physiques (05/2024) : https://www.tomshardware.com/tablets/ipads/m4-ipad-pros-with-8gb-of-ram-may-actually-have-12gb-teardowns-reveal-possible-apple-hijinks
- MacRumors, M7 et pas de M6 Pro/Max (15/10/2026) : https://www.macrumors.com/2026/10/15/macbook-pro-m7-late-2027/
- MacRumors, 512 Go retirés (05/03/2026) : https://www.macrumors.com/2026/03/05/mac-studio-no-512gb-ram-upgrade
- MacRumors, nouvelles coupes de mémoire (05/05/2026) : https://macrumors.com/2026/05/05/apple-mac-studio-mac-mini-ram-cuts
- MacRumors, A19 contre A19 Pro (09/2025) : https://www.macrumors.com/2025/09/09/iphone-17-a19-chip/
- Wccftech, A18 Pro déclassé du MacBook Neo (2026) : https://wccftech.com/macbook-neo-a18-pro-slower-than-iphone-16-pro-soc/
- Macworld, Mac Pro arrêté : https://www.macworld.com/article/2320613/new-mac-pro-release-date-specs-price-m4-m5.html
- Forum Apple, M3 Max TB4 et RDMA : https://discussions.apple.com/thread/256279343
