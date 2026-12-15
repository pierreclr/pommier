<p align="center"><img src="Design/pommier-icon-256.png" width="128" alt="Icône de Pommier : un pommier dessiné en pistes de circuit qui pousse sur une puce"></p>

# Pommier

*[Read in English](README.en.md)*

**Mettez en commun la mémoire de vos appareils Apple pour faire tourner un modèle de langage qu'aucun d'eux ne pourrait charger seul.**

Un modèle de 35 milliards de paramètres demande environ 20 Go de mémoire. Un MacBook Air de 16 Go ne peut pas le charger. Un iPad de 12 Go non plus. Ensemble, si : Pommier découpe le modèle en tranches de couches, en confie une à chaque appareil, et fait passer le calcul d'un appareil à l'autre pour chaque token.

Pommier est une preuve de concept au service d'une IA locale et frugale : utiliser le matériel qu'on a déjà, garder ses données chez soi, ne rien télécharger d'inutile.

> **État : prototype précoce, construit en une journée.** Le moteur et les chiffres ci-dessous sont réels et mesurés. L'app fonctionne de bout en bout sur trois appareils : découverte, « frapper à la porte », téléchargement, service. Les liaisons ne sont pas encore chiffrées. Ne l'exposez pas hors d'un réseau de confiance.

**Mesures du 15 décembre 2026.** Trois appareils reliés par câbles (MacBook Air M5 16 Go, MacBook Air M3 24 Go, iPad Air M4 12 Go) servent Qwen4-35B-A3B en 4 bits : 32 tk/s pour une conversation, 93 tk/s au total pour trois conversations en même temps. La démarche et la démonstration sont sur la page du projet : <https://pierreclr.github.io/pommier/>. Le détail des mesures est dans [docs/research/concurrent-serving-2026-12-15.md](docs/research/concurrent-serving-2026-12-15.md). Les tableaux plus bas datent d'avant ces mesures et gardent leurs conditions d'origine.

<p align="center">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/app-trio-dark.png">
<img src="docs/assets/app-trio-light.png" width="760" alt="L'app Pommier sur un Mac : l'adresse de l'API locale, trois appareils avec leurs couches et leur mémoire prêtée, et le modèle en service.">
</picture>
</p>

*L'app telle qu'elle tourne aujourd'hui, sur trois appareils : un MacBook Air M5, un iPad Air M4 relié par câble et un MacBook Air M3 en Wi-Fi. Capture réelle, 10,6 tokens par seconde mesurés sur la dernière réponse.*

## Pourquoi

Nos appareils personnels embarquent des puces remarquables qui restent au repos presque toute la journée. Un iPad récent a un processeur d'ordinateur portable et 12 Go de mémoire, et beaucoup ne s'en servent que quelques heures par semaine. Les centres de données font tourner leurs puces à pleine charge jour et nuit ; les machines de nos sacs et de nos bureaux ne font presque rien la plupart du temps. C'est de la puissance de calcul déjà fabriquée, déjà payée, et perdue.

Dans le même temps, des modèles ouverts de taille modeste suffisent largement aux tâches modestes : tri de documents, brouillons de réponses, secrétariat. Ces tâches partent pourtant chaque jour vers des modèles de pointe hébergés sur des grappes immenses, dont elles n'ont pas besoin.

Pommier défend une autre voie, à petite échelle : mettre en commun ce qu'on possède déjà, faire tourner un modèle à la mesure de la tâche, garder ses données chez soi. Le matériel progresse vite, et les modèles qui tiennent sur quelques appareils personnels seront de plus en plus capables. Partager la mémoire entre appareils est une façon de rendre cela frugal.

### L'idée derrière ce prototype

Pommier est une preuve de concept, et aussi un petit manifeste technique. Les modèles de pointe méritent d'être utilisés pour les problèmes difficiles. La plupart du travail quotidien n'en a pas besoin, et une part croissante tournera en local. Si l'IA locale est l'avenir d'une bonne partie de ces usages, il faut la penser *distribuée* dès le départ.

Une organisation qui possède déjà un parc de machines récentes possède une grappe d'inférence dont elle ne se sert pas. Ce qui compte, ce sont les puces et les liaisons entre elles : des puces Apple récentes à mémoire rapide, sur un bon réseau filaire. Un tel parc peut servir un modèle convenable pour les tâches du quotidien sans centre de données, sans ressources brûlées à l'autre bout du monde, et en rentabilisant un matériel qui tourne très peu.

Une machine seule ne peut héberger un modèle comme celui-ci qu'en lui étant consacrée, ou en étant mise à genoux. Réparti sur plusieurs machines, chacune donne une part et reste utilisable. Aucun des trois appareils sur lesquels ce projet a été construit ne peut décemment contenir le modèle seul. Ensemble, si.

**Ce que ce prototype démontre, et ce qu'il ne démontre pas.** Il démontre qu'un modèle modeste se répartit sur quelques machines sans amputer leur usage quotidien : chacune prête une part de sa mémoire et reste utilisable. C'est le point principal. Qwen 4 n'est qu'un exemple ; la même approche vise, à terme, des modèles bien plus gros, de ceux qui demandent plusieurs centaines de gigaoctets de mémoire et qu'aucune machine de bureau ne contient seule. Un parc mixte de quelques machines bien dotées pourrait en héberger un. Rien de cela n'est mesuré ici. Une réserve est déjà connue : chaque machine ajoutée ajoute un saut réseau par token, donc mieux vaut peu de machines, sauf sur un réseau très rapide.

C'est aussi un pari sur l'évolution du matériel. Les puces personnelles gagnent en puissance chaque année et sont de plus en plus conçues pour les réseaux de neurones. C'est grâce à l'open source et aux modèles ouverts qu'une IA réplicable, frugale et proche de ceux qui s'en servent devient possible ; ce projet y apporte une petite pierre.

C'est pourquoi la v0.1 est volontairement étroite : un modèle, trois types de liaison, des limites connues. Elle démontre une approche. La [feuille de route](ROADMAP.md) dit où elle pourrait aller.

## Ce qu'il fait

- **Fait tourner un modèle sur plusieurs appareils.** Les Mac et les iPad à puce de série M hébergent chacun une suite de couches du modèle.
- **Chaque appareil ne télécharge que sa tranche**, directement depuis Hugging Face. Un iPad qui héberge 17 couches sur 40 récupère 8,7 Go, pas 31 Go.
- **Décide qui héberge quoi.** Le placement suit la mémoire prêtée par chaque appareil et le débit mémoire de sa puce : les puces rapides reçoivent plus de couches.
- **Sert une API locale au format d'OpenAI**, à laquelle brancher n'importe quel outil qui parle ce format.
- **Rien d'autre.** Pommier héberge l'inférence. Ce n'est ni une app de conversation, ni un harness d'agents.

## À quoi s'attendre

Mesures sur de vrais appareils avec Qwen 4 35B-A3B, 4 bits, 40 couches. Vitesse de génération à chaud ; la lecture de la question est bien plus rapide (environ 167 tk/s sur la paire Mac et iPad).

| Parc | Liaison | Vitesse | Temps par token |
|---|---|---|---|
| MacBook Air M5 16 Go (23 couches) + iPad Air M4 12 Go (17 couches) | Câble USB-C | 19 à 30 tk/s | Mac 22 à 25 ms, iPad 22 à 26 ms, réseau 1,1 ms |
| Les mêmes Mac et iPad | Liaison directe sans fil, sans câble (celle d'AirDrop) | 13,5 à 15,2 tk/s | Mac 21 à 24 ms, iPad 22 à 23 ms, réseau 23 à 27 ms |
| MacBook Air M5 16 Go (23 couches) + MacBook Air M3 24 Go (17 couches) | Wi-Fi | 14,5 à 14,8 tk/s | M5 24 à 26 ms, M3 26 à 27 ms, réseau 17 ms |
| MacBook Air M5 16 Go (12 couches) + iPad Air M4 12 Go (11 couches) + MacBook Air M3 24 Go (17 couches) | Câble USB-C, puis Wi-Fi | 13,3 à 13,6 tk/s | M5 15 ms, iPad 14 ms, M3 26 ms, câble 1,1 ms, Wi-Fi 18 à 19 ms |

Les lignes ci-dessus ont été mesurées avec le moteur seul. Par l'app, de la découverte jusqu'à l'API locale, sur les trois mêmes appareils ne prêtant qu'une partie de leur mémoire (7 Go, 8,8 Go et 8 Go) :

| Verger (app, de bout en bout) | Liaison | Vitesse | Temps par token |
|---|---|---|---|
| MacBook Air M5 (20 couches) + MacBook Air M3 (20 couches) | Wi-Fi | 13,8 tk/s | non détaillé |
| MacBook Air M5 (13 couches) + iPad Air M4 (17 couches) + MacBook Air M3 (10 couches) | Câble USB-C, puis Wi-Fi | 10,7 à 11,6 tk/s | M5 26 ms, iPad 24 ms, M3 22 ms, réseau 10 ms en médiane, 74 ms au 95e centile |
| Les trois mêmes, avec l'encodeur d'images (9 + 17 + 14 couches) (mesure antérieure, une seule conversation) | Câble USB-C, puis Wi-Fi | 8,1 à 8,5 tk/s | M5 25 ms, iPad 22 ms, M3 34 ms, réseau 19 ms en médiane, 131 ms au 95e centile |

Dans ce dernier verger, une capture d'écran de 1280 × 800 (1 036 tokens de contexte) a été lue en 7,3 s et son texte restitué correctement.

Trois leçons de ces essais, toutes dans le code désormais : un appareil qui reçoit plus qu'il ne prête s'effondre (l'iPad mettait 127 ms par token avec 18 couches et 24 ms avec 17, donc le placement compte la mémoire d'exécution d'une part, pas seulement ses poids) ; le lien direct sans fil ne doit pas être mélangé à la borne Wi-Fi (le même trio tournait à 2,1–2,6 tk/s quand un saut l'empruntait, avec un aller-retour Wi-Fi à 112 ms en moyenne pendant la génération) ; et rechercher ou s'annoncer en Wi-Fi pair-à-pair perturbe la radio (28 ms d'aller-retour moyen vers la borne avec des pointes à 357 ms, contre 3,4 ms une fois que l'app arrête les deux pendant qu'elle sert).

Tous les chiffres, appareil par appareil, avec la méthode pour ajouter les vôtres : [`docs/measurements/`](docs/measurements/README.md) (en anglais).

**Les liaisons rapides ne sont pas encore testées.** Le seul câble mesuré est un câble USB-C ordinaire entre un Mac et un iPad. Ni Thunderbolt entre deux Mac, ni Ethernet sur un commutateur n'ont été essayés : c'est pourtant là que l'approche devrait donner le meilleur d'elle-même.

**Le réseau est la partie à améliorer.** Pommier fonctionne d'emblée sans câble : les appareils se trouvent et se parlent en direct, sans borne Wi-Fi. Ce saut sans fil coûte aujourd'hui 17 à 27 ms par token, contre environ 1 ms par câble : une paire sans fil tourne donc à peu près aux deux tiers de la vitesse d'une paire câblée. Pour les meilleures performances aujourd'hui, reliez les appareils directement (USB-C ou Thunderbolt) ou placez-les sur un réseau filaire rapide. Un transport sans fil plus rapide est le premier point de la feuille de route ; la v0.1 ne s'y attaque pas.

Mémoire occupée : 11,6 Go sur l'appareil qui héberge les 23 premières couches (plus une table de 11,5 Go qui reste sur le disque), 8,8 Go sur celui qui héberge les 17 dernières. À trois appareils la charge se répartit : 6,3 Go sur le M5 (12 couches), 6,0 Go sur l'iPad (11 couches), 8,8 Go sur le M3. Trois appareils vont ici moins vite que deux, parce que le troisième ajoute une liaison Wi-Fi et la puce la plus lente ; le gain, c'est la mémoire laissée libre sur chaque machine.

**Soyons lucides sur la vitesse.** Une seule machine avec assez de mémoire et une puce plus rapide battra un parc de petites : des bancs indépendants donnent plus de 100 tk/s à un M5 Max seul sur un modèle de cette taille. Pommier ne rend pas rapide un matériel modeste. Il lui permet de faire tourner un modèle qu'il ne pourrait pas faire tourner du tout.

Deux choses fixent la vitesse :

1. **Le débit mémoire de chaque puce.** Le temps par couche le suit de près : 0,96 ms par couche à 153 Go/s (M5), 1,30 ms à 120 Go/s (M4), 1,55 ms à 100 Go/s (M3). Les appareils calculent l'un après l'autre, donc les temps s'additionnent ; un appareil lent ne coûte que pour les couches qu'il héberge.
2. **La liaison entre appareils.** Seuls 16 Ko passent par token : le débit ne compte pas, la latence fait tout. Un simple câble de charge USB-C donne environ 1 ms par token ; le Wi-Fi en a donné 17 sur un bon réseau.

## Comment ça marche

<p align="center"><img src="docs/assets/how-it-works.svg" width="820" alt="Trois appareils en anneau : chacun fait tourner ses couches et transmet un état de 16 Ko au suivant ; le dernier renvoie le token suivant au premier."></p>

- Le premier appareil transforme les tokens en un état et fait tourner ses couches.
- Chaque appareil suivant reçoit l'état, fait tourner ses couches et le transmet.
- Le dernier choisit le token suivant et le renvoie au premier.
- Chaque appareil garde sa part de la mémoire de conversation : seul l'état du nouveau token voyage.

Le calcul repose sur [MLX](https://github.com/ml-explore/mlx), la bibliothèque de calcul d'Apple pour ses puces.

## Ce qu'il faut

- **Pour prêter du calcul :** un Mac ou un iPad à puce de série M (M1 ou plus récente).
- **Pour utiliser un parc sans y contribuer :** n'importe quel appareil capable d'appeler l'API.
- macOS 14 ou plus récent, iPadOS 17 ou plus récent. Les accélérateurs neuronaux du GPU (M5 et suivantes) demandent macOS 26.2 pour être exploités par MLX.
- Sur iPad, l'app doit rester à l'écran : iPadOS coupe le GPU en arrière-plan. Pommier garde l'écran allumé tant qu'un modèle tourne.

## Modèles pris en charge

| Modèle | Quantification | Mémoire nécessaire | État |
|---|---|---|---|
| Qwen 4 35B-A3B | 4 bits | environ 20 Go, plus 11,5 Go sur disque | Mesuré sur deux et trois appareils |

**Un seul modèle, exprès.** La v0.1 ne prend en charge que ce modèle, pour n'avoir qu'une chose à maintenir en état de marche. Si l'approche tient pour lui, elle peut tenir pour d'autres. La lecture d'images fonctionne : l'appareil en tête de chaîne encode l'image (0,9 Go de mémoire en plus chez lui, environ 1 Go de plus pendant l'encodage) et le reste de la chaîne ne change pas. Une image de 640×480 coûte 300 tokens de question, une capture d'écran en Full HD environ 1 200. Sur un Mac de 16 Go qui héberge 23 couches, c'est à la limite : une image de 300 tokens est passée, une de 1 000 a manqué de mémoire ; donnez moins de couches à cet appareil quand vous utilisez des images.

Le découpage dépend de l'architecture du modèle : les familles s'ajoutent une à une. Les modèles MoE (mixture of experts) dont les tables restent sur disque s'y prêtent le mieux, car peu de mémoire est sollicitée par token.

## Organisation du dépôt

| Dossier | Contenu | État |
|---|---|---|
| `Core/` | Types partagés : appareils, modèles, placement, protocole du contrôleur | Fait, testé |
| `Engine/` | Fait tourner une tranche de couches avec MLX | Fonctionne, a servi aux mesures ci-dessus |
| `ModelStore/` | Télécharge une tranche par requêtes partielles ; liste et supprime les tranches | Fait, testé |
| `Mesh/` | Chaîne entre appareils : protocole réseau, transport, détection du câble | Fonctionne, testé |
| `Orchard/` | Plan de contrôle : découverte, « frapper à la porte », placement, plan | Fonctionne, testé |
| `Runtime/` | Relie le moteur à la chaîne sur un appareil | Fonctionne |
| `API/` | Serveur local compatible OpenAI | Fonctionne, testé |
| `UI/` | Interface SwiftUI pour Mac et iPad | Fonctionne |
| `App/` | L'app Mac, l'app iPad et un outil en ligne de commande | Fonctionne |
| `Design/` | Icône et langage visuel | Icône faite |
| `scripts/` | Fabrique l'image disque pour Mac ; page de discussion pour essayer un parc (`scripts/chat/`) | |
| `docs/` | Documentation de référence, schémas, et études datées dans `docs/research/` (en anglais). Point d'entrée : [`docs/README.md`](docs/README.md) | |

## Limites connues

- **Pas de chiffrement pour l'instant.** Un appareil ne rejoint le parc qu'après qu'on a accepté son « toc toc », mais les appareils se parlent ensuite en clair sur le réseau local, et l'identité d'un appareil est déclarée, pas prouvée. Les liaisons chiffrées et authentifiées par les outils du système d'Apple sont sur la feuille de route. D'ici là, à n'utiliser que sur un réseau de confiance.
- **Les liaisons sans fil sont lentes et irrégulières.** Chaque saut sans fil ajoute 17 à 27 ms par token, surtout à cause de pointes de latence. Le montage le plus propre est filaire : tous les appareils en Ethernet sur un commutateur, ou en Thunderbolt entre Mac. Quelques Mac de bureau sur le commutateur d'une entreprise devraient rendre le coût du réseau négligeable (environ 1 ms par saut mesuré en USB-C ; Ethernet et Thunderbolt ne sont pas encore mesurés). Le gigabit suffit pour la génération ; un lien plus rapide ne sert qu'à la lecture de très longues questions, où environ 16 Ko par token de la question traversent chaque saut.
- **Une demande à la fois.** Le token suivant est tiré au hasard parmi les plus probables (température 0,7, top-p 0,8, top-k 20, sauf si la demande fixe `temperature`, `top_p`, `top_k`, `presence_penalty` ou `seed`) : la même question ne reçoit donc pas toujours la même réponse ; `temperature: 0` ou un `seed` la rend reproductible.
- **La réflexion du modèle est coupée sauf demande** (`reasoning_effort` : `low`, `high` ou `xhigh`). Elle améliore les réponses aux questions difficiles et les ralentit beaucoup : le modèle peut réfléchir pendant des milliers de tokens.
- **La première demande après le chargement paie une mise en route** de plusieurs secondes sur le premier appareil.
- **Un appareil à court de mémoire cale.** Avec 23 couches sur un Mac de 16 Go, la mémoire libre tombe vers 10 % et une demande après une pause peut attendre plusieurs secondes.
- **La prise en charge de Qwen 4 dépend d'une demande de fusion non intégrée** de `mlx-swift-lm`, plus un petit correctif dans `Engine/patches/`.
- **Les builds iPad ne se téléchargent pas directement** : Apple impose TestFlight ou l'App Store.

## Compiler

Le moteur demande Xcode (les shaders Metal se compilent par `xcodebuild`, pas par SwiftPM seul).

```sh
cd Engine && ./fetch-deps.sh     # récupère mlx-swift-lm à la révision épinglée et applique le correctif
cd ../Core && swift test
cd ../ModelStore && swift test
```

L'app Mac (il faut [XcodeGen](https://github.com/yonaskolb/XcodeGen)) :

```sh
cd App && xcodegen generate
cd .. && scripts/make-dmg.sh     # produit build/Pommier-0.1.dmg, signé ad hoc
```

L'app iPad se compile depuis `App/Pommier.xcodeproj` (cible `PommierNode`) avec votre propre équipe de signature.

**Essayer.** Ouvrez l'app sur deux appareils du même réseau, ou reliés par un câble USB-C. Sur l'un, cliquez « Frapper » à côté de l'autre ; acceptez sur l'autre. Puis « Installer » et « Démarrer » : chaque appareil télécharge sa part du modèle depuis Hugging Face, et l'app affiche l'adresse de l'API locale. Aucune version compilée n'est distribuée pour l'instant ; la publication sur l'App Store est en préparation (`docs/release/app-store.md`).

**Discuter avec le parc.** Une fois le parc en service, une petite page de discussion permet de l'essayer et affiche sous chaque réponse le délai avant le premier token et le débit :

```sh
python3 scripts/chat/server.py   # ouvre http://127.0.0.1:11480/
```

Elle affiche le Markdown, accepte une image collée ou glissée, et propose un menu pour le niveau de réflexion et un panneau **Sampling** (température, top-p, top-k, pénalité de présence, seed) pour essayer des réglages sans écrire de requête.

## Contribuer

Ce projet est né en une journée. Si vous pouvez faire mieux, faites-le : d'autres familles de modèles, des liaisons plus rapides, un meilleur placement, des mesures sur des puces que nous n'avons pas. Ouvrez un ticket avec votre appareil, sa puce, sa mémoire et les chiffres mesurés.

Une grande partie de ce code a été écrite avec un agent de programmation, et les contributions faites de la même façon sont bienvenues : chaque paquet est petit, a ses propres tests et se travaille isolément. Dites dans la demande de fusion ce que vous avez vérifié sur de vrais appareils et ce que vous n'avez pas vérifié.

## Licence

Licence Apache 2.0. Voir [LICENSE](LICENSE).
