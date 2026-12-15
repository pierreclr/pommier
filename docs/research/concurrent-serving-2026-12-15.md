# Servir plusieurs conversations à la fois dans l'anneau : proposition, 15/12/2026

Note de travail locale (non suivie par git). Proposition d'architecture, avec les gains
attendus calculés à partir des mesures de `trois-puces-2026-12.md`. Rien n'est encore construit.

## Le constat

En génération, chaque token traverse le Mac puis l'iPad, l'un après l'autre :

| Étape | Temps par token |
|---|---|
| Mac, couches 0 à 22 + câble | ≈ 13 ms |
| iPad, couches 23 à 39 + tête de sortie + candidats | ≈ 17 ms |
| Total, une conversation | ≈ 30 ms, soit 33 à 36 tk/s |

Le Mac calcule donc 43 % du temps et l'iPad 57 %. Le reste, ils attendent.

Cette attente coûte déjà. Un GPU au repos baisse sa fréquence : c'est pour ça que Pommier le
maintient actif avec de petits calculs inutiles entre deux tokens. Mesuré le 15/12 : sans ce
maintien, l'iPad passe de 15 à 20 ms par token. L'alternance a un avantage, les puces chauffent
moins ; les deux appareils n'ont pas de ventilateur.

Aujourd'hui le serveur traite les requêtes une par une : une seconde requête attend que la
première ait fini sa réponse (`PipelineOrigin` refuse un appel qui en chevauche un autre ; le
serveur les met en file). Chaque étage n'a qu'un seul cache de conversation.

## L'idée

C'est le principe de DeepSeek (de mémoire : deux micro-lots en vol pour que le calcul de l'un
recouvre la communication de l'autre, et lecture des prompts séparée de la génération) appliqué
à notre anneau : **deux conversations en vol**. Pendant que l'iPad calcule le token de A, le Mac
calcule celui de B, puis ils échangent.

Une seule conversation n'y gagne rien : chaque token dépend du précédent. C'est déjà ce qu'on a
fait le 14/12 pour la lecture d'un prompt (le Mac lit le paquet suivant pendant que l'iPad
traite le précédent, −41 %). Il s'agit d'étendre ce chevauchement à la génération, entre
conversations.

## Architecture proposée

1. **Emplacements de conversation sur chaque étage.** Chaque étage garde N caches (N = 2 pour
   commencer) : l'état récurrent des couches à attention linéaire et le cache des couches à
   attention complète. Le message `forward` porte un numéro d'emplacement ; `reset` vise un
   emplacement. Les messages restent traités dans l'ordre d'arrivée sur chaque étage, ce qui
   suffit.
2. **Un ordonnanceur à l'origine.** Il remplace le verrou `busy` de `PipelineOrigin` : une file
   de travaux prêts (token suivant de A, token suivant de B, paquet de prompt de C) ; dès que
   l'étage du Mac est libre, il prend le prochain selon une priorité.
3. **Le serveur accepte deux requêtes à la fois** au lieu de les mettre en file, avec une limite
   (N) et la file au-delà.
4. **Placement selon le mode.** Avec une conversation, on minimise la somme des étages (c'est la
   règle actuelle). Avec deux, c'est l'étage le plus lent qui fixe le débit : il faut équilibrer.
   La tête de sortie (3,4 ms sur l'iPad) passe alors sur le Mac.
5. **Lecture du prompt d'une nouvelle requête pendant qu'une autre génère.** Intercaler des
   paquets de prompt entre les tokens de la conversation en cours. Un paquet de 256 tokens
   occupe le Mac 0,18 s et l'iPad 0,36 s : en paquets entiers, A s'arrête pendant ce temps.
   Il faut choisir une règle (voir « Décision à prendre »).
6. **Encodeur d'images sur le Neural Engine du Mac.** Mesuré le 15/12 au matin : sur le Mac,
   le Neural Engine et le GPU **s'additionnent** (Neural Engine 12 000 à 13 000 GFLOPS en
   8 bits pendant que le GPU tient 9 500 GFLOPS ; seul, le Neural Engine fait 13 500). Sur
   l'iPad ils se gênent. Un encodeur sur le Neural Engine du Mac lit l'image de B pendant que
   le GPU génère pour A, sans le ralentir. L'encodeur tourne sans interruption pendant 1 à 2 s,
   donc le ralentissement des appels espacés ne le touche pas.
7. **Le CPU du Mac** lit les lignes de la table n-grammes pour toutes les conversations
   (c'est déjà en place pour une), et lit en avance celles du prompt de la requête suivante
   pendant que la conversation en cours génère.

## Gains attendus (calculés, non mesurés)

Avec deux conversations, un étage de temps a et un de temps b : chaque conversation avance d'un
token toutes les max(a + b, 2 × max(a, b)) ms.

| Situation | Chaque conversation | Total | Rapport au total d'aujourd'hui |
|---|---|---|---|
| Aujourd'hui, 1 conversation (a = 13, b = 17) | 33 tk/s | 33 tk/s | ×1 |
| Aujourd'hui, 2 requêtes | la 2ᵉ attend la fin de la 1ʳᵉ | 33 tk/s | ×1 |
| 2 conversations en vol, placement actuel | 29 tk/s (34 ms) | 59 tk/s | ×1,75 |
| 2 conversations, tête sur le Mac (a ≈ 15, b ≈ 14) | 33 tk/s (30 ms) | 66 tk/s | ×2 |

- **Image** : aujourd'hui l'encodage (1,3 à 1,5 s sur le GPU du Mac) se fait avant la lecture
  du prompt et bloque tout. Sur le Neural Engine du Mac, il se fait en parallèle de la
  génération d'une autre conversation. Gain pour la conversation déjà en cours : elle n'est plus
  interrompue. Gain pour celle qui envoie l'image : à mesurer (vitesse du Neural Engine sur
  l'encodeur réel inconnue ; sur les blocs d'essai, 12 000 GFLOPS contre 9 500 pour le GPU).
- **Mémoire d'une seconde conversation** : iPad 25 Mo fixes + 10 Ko par token (65 Mo à 4 000
  tokens, 185 Mo à 16 000) ; Mac 36 Mo + 10 Ko par token. La marge de l'iPad (1,3 Go, moins
  pendant une longue lecture) le permet pour deux conversations.

## Ce qui peut réduire le gain

- **La chaleur.** Les puces passent d'environ 50 % du temps actives à environ 90 %. Sans
  ventilateur, le GPU de l'iPad peut baisser : sous charge combinée avec le Neural Engine, il est
  tombé de 2 300 à 800 GFLOPS en une minute. Le GPU seul sur dix minutes n'a pas été mesuré.
  C'est la première chose à mesurer.
- **Une seule conversation reste à 33 tk/s.** Pour elle, le temps mort se récupère autrement :
  en devinant le token suivant pendant le tour de l'autre appareil. Les deux idées utilisent
  le même temps libre : quand deux conversations tournent, il n'en reste plus pour deviner.
- **L'encodeur sur le Neural Engine** n'est pas exact au bit près (fp16 ou 8 bits au lieu de
  bf16) ; en fp16, le segment testé cette nuit était plus proche du calcul exact que MLX. Et la
  mémoire du Mac reste le frein pour charger le modèle multimodal sur le duo (il manque environ
  2 Go à l'origine) : à revérifier, car les poids sur le Neural Engine ne passent peut-être pas
  par la même enveloppe.

## Décision à prendre

Quand une nouvelle requête arrive pendant qu'une autre génère, qui passe en premier ?

- **Priorité à la nouvelle** : sa lecture de prompt passe en paquets entiers ; la conversation
  en cours s'arrête pendant 0,4 s par paquet de 256 tokens (6 s pour 4 000 tokens).
- **Priorité à celle en cours** : la lecture de la nouvelle ne se fait que dans les temps morts
  (environ 9 tokens de prompt par token généré, limité par l'iPad) ; la conversation en cours
  ne ralentit pas, mais la nouvelle attend environ 13 s son premier token pour 4 000 tokens.
- **Partage** : des paquets de 32 à 64 tokens intercalés, les deux avancent à mi-vitesse.

## Plan

Cible fixée le 15/12 : 50/50 entre le Mac et l'iPad, démonstration sur ce
seul duo (pas d'algorithme général de placement).


1. **Prototype minimal pour mesurer** : deux emplacements de cache par étage, le numéro
   d'emplacement dans le protocole, et une commande de banc qui génère deux réponses en
   alternance. Mesurer le débit total et sa tenue sur dix minutes (chaleur).
2. Si le gain tient : ordonnanceur à l'origine et serveur à deux requêtes.
3. Placement équilibré quand deux conversations tournent (tête de sortie sur le Mac).
4. Encodeur d'images sur le Neural Engine du Mac : convertir, mesurer vitesse, justesse et
   mémoire.
5. Règle de lecture des prompts selon la décision ci-dessus.

## Mesures du 15/12 (étapes 1 et 3 du plan)

Code en place, non commité : deux emplacements de cache par étage, protocole filaire 4
(`slot`, `headAtOrigin`, message `lastState`), `PipelineOrigin.interleave`, banc
`InterleaveBench` (intents `pair [slots] [seconds] [answer tokens] [window seconds]` et
`head 1|0|auto`). Tests Mesh : 76 sur 76.

Justesse : pour un même prompt, la somme de contrôle de la réponse est la même à une et à
deux conversations, tête de sortie sur l'iPad, sur le Mac ou partagée (4 prompts, 64 à 68
réponses par série).

Duo M5 (couches 0..<23) + iPad (23..<40) sur câble, deux conversations, dix minutes,
départ après une dizaine de minutes de repos :

| Tête de sortie | Moyenne | 0 à 30 s | Dernières minutes | Mac / iPad par passe en fin |
|---|---|---|---|---|
| sur l'iPad | 45,8 tk/s | 57,5 | 42 à 44 | 15 à 16,5 / 21 à 22 ms |
| sur le Mac | 43,3 tk/s | 56,3 | 38,5 à 42 | 20,9 / 12,1 ms |
| partagée passe par passe (`head auto`) | 43,7 tk/s | 52,1 | 39 à 43 | 20,6 / 20,8 ms |

- Une conversation, 60 s, appareils tièdes : 32,4 tk/s ; deux : 36,0 tk/s. À froid le
  gain est bien plus net (57 tk/s à deux).
- L'équilibre 50/50 est atteint avec la tête partagée, sans gain de débit : le Mac qui
  reçoit plus de travail chauffe et ralentit d'autant (état thermique 1 après une minute).
  Sur la durée la limite est la chaleur des deux appareils, pas la répartition ; déplacer
  une couche n'apporterait rien de plus.
- La tête sur le Mac coûte 3,0 à 3,8 ms (limitée par la mémoire), et soulage l'iPad de
  2 à 3 ms à une conversation.
- Mémoire : Mac 11,6 à 11,8 Go, iPad 8,6 à 8,7 Go, inchangée à deux conversations.
- Câble Thunderbolt contre l'ancien câble vers l'iPad : latence 0,57 à 0,77 ms contre
  0,46 à 0,62 ms, pas de gain.
- Non mesuré : dix minutes à une seule conversation sur le duo.

Référence « une seule machine » : MacBook Air M3 24 Go, modèle entier en deux étages
locaux (0..<20 et 20..<40, `pommier node` + `pommier run` sur 127.0.0.1), une conversation.

- À froid, 400 tokens : 30,8 tk/s (15,5 + 16,5 ms par token).
- Sur la durée : 23,4 tk/s en moyenne sur 8 637 tokens (6 min 10 s, fin sur stop token),
  21,3 + 20,6 ms en fin ; stabilisé vers 22 à 25 tk/s dès la deuxième minute (estimé
  d'après la taille du texte toutes les 30 s).
- Mémoire : 20,3 Go épinglés sur 24, 44 à 48 % de mémoire libre, swap 1 à 1,2 Go.
- Condition : `sudo sysctl iogpu.wired_limit_mb=21500`. Sans cela, le second étage plante
  (« Insufficient Memory » de Metal) quand les poids sont épinglés, et le débit tombe à
  3,4 tk/s avec `POMMIER_NO_WIRED=1`.
- Non mesuré : le M3 à deux conversations.

## Trio M5 + M3 + iPad, 15/12

Câblage en étoile : Thunderbolt M5–M3 (0,70 à 0,86 ms), câble M5–iPad (0,49 à 0,79 ms). Le
saut M3 → iPad passe par un relais TCP dans l'app du M5 (`StageRelay`, intent `relay-host
<adresse du M5 sur le pont Thunderbolt>`) : 0,91 à 1,38 ms, contre 7,55 ms par le Wi-Fi. Le
découpage est fixé à la main (intent `split id:couches,…`), quatre emplacements de
conversation par étage. Tête de sortie sur l'iPad.

Découpage 18 / 13 / 9 (M5 0..<18, M3 18..<31, iPad 31..<40 + tête). Mémoire : M5 9,2 Go,
M3 6,8 Go, iPad 4,9 Go.

| Conversations en vol (20 à 30 s, appareils tièdes) | Total | Par conversation | M5 / M3 / iPad par passe |
|---|---|---|---|
| 1 | 28,3 tk/s | 28,3 | 10,5 / 8,7 / 9,2 ms |
| 2 | 63,5 tk/s | 31,7 | 9,6 / 8,1 / 11,0 ms |
| 3 | 93,3 tk/s | 31,1 | 9,9 / 8,1 / 9,2 ms |
| 4 | 78,9 tk/s | 19,7 | 9,6 / 8,1 / 11,9 ms |

Dix minutes à trois conversations, départ tiède (état thermique 1, pas de repos avant) :
86,6 tk/s sur les 30 premières secondes, 68 tk/s à une minute, 56 à 57 tk/s stabilisés,
60,1 tk/s en moyenne (36 084 tokens, 90 réponses). En fin de série : M5 16,6 ms, M3 10,4 ms,
iPad 14,3 ms, tour de 52,6 ms.

Découpage 15 / 16 / 9, cinq minutes à la suite, appareils chauds (M5 7,8 Go, M3 8,2 Go) :
55,9 tk/s en moyenne, 44 à 57 tk/s selon la fenêtre, plus irrégulier. Le M5 reste à 14,4 ms
avec trois couches de moins et le M3 monte à 15 à 20 ms : à chaud, chaque appareil finit
vers 14 à 16 ms par passe quel que soit son nombre de couches. La limite sur la durée est
la chaleur des trois appareils (tous sans ventilateur), pas le découpage ; 18 / 13 / 9 est
gardé.

Justesse : dans chaque configuration, un même prompt donne la même somme de contrôle à 1,
2, 3 ou 4 conversations. Les sommes diffèrent d'un découpage à l'autre (duo, 18/13/9,
15/16/9) ; non étudié (l'endroit où les réponses divergent n'a pas été cherché).

Non mesuré : le trio après dix minutes de repos, le trio à une et deux conversations sur
dix minutes, la tête de sortie sur un Mac dans le trio.

## Vrai rythme, services annexes et épreuve opencode (15/12, après-midi)

### Vrai rythme (salves de 14 s, repos de 28 s, trois conversations)

- Anneau seul : 85,3 / 95,2 / 95,9 tk/s (32 par conversation ; M5 9,6 ms, M3 8,1 ms, iPad 8,5 ms par
  passe). Les pauses suffisent à tenir la vitesse à froid, là où dix minutes sans pause tombent à
  56–57 tk/s. Trois salves suivantes écartées : des `swift test` tournaient sur le M5.
- Encodeur d'images sur le GPU du M3, une image de 1 240 tokens par salve : 2,98 s par image, étage
  du M3 inchangé (8,1–8,3 ms).
- Encodeur Whisper (large-v3-turbo, Core ML) cadencé sur le Neural Engine de l'iPad, un passage
  toutes les 3,3 s : 85,7 et 90,0 tk/s sur deux salves (iPad 10,0–10,6 ms). Deux salves précédentes
  à 13 et 16 tk/s, juste après une réouverture de l'anneau, cause non établie. La compilation du
  modèle pour le Neural Engine (77–99 s) ralentit l'iPad tant qu'elle dure. Série à refaire avec
  WhisperKit et un vrai enregistrement, sur l'iPad puis sur le M3.
- Marge pendant une salve : M5 87 % de CPU libre et 23 % de mémoire libre, M3 91 % et 61 %.
- Puissance du trio lue sur le M5 (qui alimente les deux autres) : 25,9 W au repos sans modèle,
  27–54 W pendant la série ; le compteur ne se rafraîchit que toutes les 30–60 s.

### Encodeur d'images en Core ML (scripts/ane/convert-vision.py)

Sur le M5, image 1 408×896 (1 232 tokens) : Neural Engine 3,44 s (compilation 98,6 s), GPU Core ML
1,47 s. Erreur relative 9,7 % sur le Neural Engine contre 0,74 % sur le GPU. Non retenu en l'état.
La mesure sur le M3, lancée pendant qu'il servait son étage avec `iogpu.wired_limit_mb=21500`, a
figé la machine (panique « watchdog timeout », 13:44). À refaire anneau déchargé, plafond par défaut.

### Serveur à plusieurs conversations (API de l'app, trio)

- 1 requête 32,3 tk/s ; 3 requêtes 93,2 tk/s (9,6 s chacune contre 9,3 s seule) ; la quatrième
  attend son tour. Réponse identique seule ou à trois.
- Un contexte de 3 939 tokens ajoute environ 0,03 Go sur le M3 et sur l'iPad (≈ 8 Mo par millier de
  tokens et par appareil). Lecture : 3 939 tokens en 8,9 s (≈ 440 tokens/s).
- Seize contextes gardés par étage, trois générations de front ; `usage.prompt_tokens_details.
  cached_tokens`, `prompt_cache_key`, `DELETE /v1/contexts[/key]`, capacité dans `/health`.

### Épreuve opencode : trois agents, un pommier en Three.js

opencode 2.5.1, fournisseur « pommier » déclaré dans `opencode.json` (API locale du M5). Trois agents
en parallèle, un fichier chacun, mêmes tâches aux deux passes.

| | Passe 1 | Passe 2 |
|---|---|---|
| Version | tool calls corrigés, reprise entre les tours | + début de prompt partagé |
| Durée | 242 s | 179 s |
| Appels | 15 | 13 |
| Tokens de prompt, dont cache | 113 267, 68 % | 94 294, 96 % |
| Temps de lecture | 111 s | 12,6 s |
| Lecture initiale par agent | 26–27 s | 0,8–1,5 s |
| Tokens générés | 8 513 | 7 267 |
| Résultat | page correcte du premier coup | page blanche (erreur à l'exécution dans `sway`) |

Défauts révélés et corrigés : marqueurs `<tool_call>` effacés au décodage de l'anneau ; pas de
reprise après un tour d'appel d'outil (le client réécrit l'appel avec un autre découpage en tokens :
le tour généré est maintenant comparé par son texte) ; anneau resté en Wi-Fi quand il est ouvert
avant la découverte des câbles (réouverture automatique à l'apparition d'un câble).

Début de prompt partagé : 30 des 40 couches ont un état récurrent qui ne se rembobine pas, donc un
contexte ne se coupe pas ; chaque étage garde un repère (copie de son état) à la fin du premier bloc
et à l'endroit où un prompt quitte celui d'un autre slot. Une lecture partie d'un repère donne mot
pour mot la réponse d'une lecture complète découpée au même endroit (vérifié deux fois, 580
caractères) ; elle peut différer d'une lecture découpée autrement (arrondis).

Restent ouverts : le premier prompt ne pose pas de repère utilisable par le deuxième ; trois agents
lancés ensemble ne partagent rien sans une lecture préalable ; un relais créé avant que sa cible
écoute met le pipeline en pause jusqu'à réouverture ; une réponse coupée par `max_tokens` au milieu
d'un appel d'outil fait relire tout le contexte.

### Passes 3 à 5 et encodeur d'images sur le M3 (15/12, fin d'après-midi)

- Passe 3 (TypeScript, typage strict et test d'exécution que chaque agent doit faire passer) :
  117 s, 23 appels, 95 % des tokens de prompt servis par le cache, 4 767 tokens générés, les trois
  contrôles passés du premier coup, trois agents de front 81 % du temps.
- Critique visuelle par le modèle (photo de référence + capture, deux images, 2 362 tokens) : 11 s de
  lecture avec l'encodeur sur le M5, 31,8 tk/s. Il compte 6 pommes sur la capture (17 dans le code) ;
  avec une fiche de faits tirée du test, il signale lui-même ce qui est dans le code mais invisible.
- Passe 4 (les trois agents appliquent la critique) : 440 s, 44 appels, 12 264 tokens. Passe 5
  (seconde critique) : 296 s, 27 appels, 88 % de cache, 7 195 tokens, une requête en attente sur
  51 relevés. M5 à 8 % de mémoire libre avec la tour de vision (10,1 Go pour l'app).
- Encodeur d'images déplacé sur le M3 (intent `vision mac-154a9e7e`, protocole v6) : M5 9,21 Go
  sans la tour (24 % de mémoire libre), M3 7,69 Go (60 % libre). Deux images (2 225 tokens) encodées
  en 5,2–6,4 s sur le M3, transfert 0,02–0,03 s ; réponse à 31–32 tk/s. La réponse diffère de celle
  obtenue avec l'encodage sur le M5 après 67 caractères (GPU différents), les deux sont cohérentes.
- L'app rouvre seule ses connexions quand un câble apparaît après l'ouverture (vérifié : « pipeline
  reopened: a cable now carries… », liens à 0,5–1,6 ms).

### Repères réguliers, attente d'une lecture en cours, passe 6 (15/12, 16 h)

- Un repère tous les 1 024 tokens pendant la première lecture d'un prompt (7 par conversation au
  plus, 63 Mo chacun sur l'ensemble de l'anneau, 16 au total). La deuxième conversation reprend
  3 072 tokens sur 3 650 (1,15 s de lecture au lieu de 5,8 s) ; avant, seule la troisième partageait.
- Une conversation qui arrive pendant qu'une autre lit le même début attend son repère (1,5 à 5,2 s
  selon le décalage) puis repart de là. Réponse identique à un départ depuis une lecture finie, six
  essais sur six ; trois conversations lancées ensemble, quatre fois : les réponses ne dépendent que
  de l'ordre d'arrivée.
- Passe 6 (relecture de code : erreur de signe dans le tronc, totaux du feuillage faux hors de
  8 branches ; test durci sur les deux) : trois agents lancés ensemble, anneau à froid, sans agent
  de chauffe. 719 s, 61 appels, 86 % des tokens de prompt servis par le cache, 321 s de lecture,
  21 338 tokens générés, `npm run check` vert. Les deux agents suivants ont attendu 12,9 et 14,6 s
  puis repris 7 168 tokens.
- Défaut ouvert : 14 appels sur 61 ont relu la conversation depuis la fin du début partagé
  (7 168 à 7 567 tokens gardés, 2 700 à 7 200 relus, 7 à 19 s) au lieu de reprendre où elle s'était
  arrêtée. Cause non trouvée (seize contextes gardés et tous pris ; réécriture du tour par le client ?).
- Relais en échec reconstruit : couvert par les tests unitaires seulement, le cas ne s'est pas
  présenté sur les appareils.
