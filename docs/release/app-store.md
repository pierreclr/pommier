# Releasing on the App Store (Mac and iPad)

State on 2026-12-09: version 0.1 (build 3, with sampling and the share-your-measurements section) is in App Store Connect for both platforms and has been submitted for review; release is manual. 

## What is ready in the repository

| Item | Where |
|---|---|
| Sandbox entitlements for the Mac App Store build (sandbox, outgoing and incoming network) | `App/Mac/Pommier-AppStore.entitlements` |
| Memory entitlements for the iPad app | `App/Node/PommierNode.entitlements` |
| Privacy manifest: no tracking, no data collected, free disk space read to show it | `App/Shared/PrivacyInfo.xcprivacy` |
| Local network and Bonjour declarations, export compliance (`ITSAppUsesNonExemptEncryption` = false: the app only uses the system's HTTPS), app category | `App/project.yml` |
| Version and build number in one place (`MARKETING_VERSION`, `CURRENT_PROJECT_VERSION`) | `App/project.yml` |
| Archive and export script, no upload | `scripts/archive-app-store.sh` |

The disk image for direct download stays unsandboxed (`scripts/make-dmg.sh`). The two Mac builds keep their data in different places: `~/Library/Application Support/Pommier` for the disk image, the app's container for the App Store build. Slices downloaded by one are not seen by the other.

## What the account holder has to do

These steps change the Apple developer account, so they are done by its owner, or with their explicit agreement.

1. **Register one App ID** for both apps (default `app.pommier`; use an identifier you own), with *Increased Memory Limit* and *Extended Virtual Addressing* enabled. One identifier makes the store list the Mac and iPad apps as a single app.
2. **Create one app record in App Store Connect** with the iOS and macOS platforms, category Developer Tools (Utilities as second).
3. **Run the archive script**:
   ```sh
   POMMIER_TEAM_ID=<team id> scripts/archive-app-store.sh
   ```
   Xcode creates the distribution certificates and profiles on first run. The results land in `build/app-store/`.
4. **Upload** `Pommier.pkg` and `PommierNode.ipa` with Transporter.
5. **Fill in the listing** (texts below), the privacy answers (*Data Not Collected*), the age rating, the price (free), and the review notes.
6. **TestFlight first.** Install the TestFlight builds on real devices and run an orchard before submitting for review.

## Before the first submission

- [ ] The sandboxed Mac build forms an orchard with an iPad and serves a request (see "Verified" below).
- [x] Screenshots at the sizes the store asks for, in `docs/release/screenshots/`: three for the Mac (2560 × 1600, cut from one real capture of the window content) and two for the iPad (13-inch format made from real captures of an 11-inch iPad Air). All show a real three-device orchard.
- [ ] The repository is public, so the support and marketing links work.
- [ ] A privacy policy page (one is required even when nothing is collected). A `PRIVACY.md` in the repository is enough.
- [ ] The model's licence is stated in the README.
- [ ] The development command-line switches are harmless in a store build, or removed.

## Risks at review

- **A reviewer with one device cannot form an orchard.** One iPad or one small Mac cannot load the model alone. The review notes must say so and point to a video; the app must look sane alone (it does: it shows the device, the model, and "knock at a door").
- **Large download.** A device fetches up to about 20 GB from Hugging Face after install. Say it in the description and in the notes. The app shows the size before downloading.
- **"Beta" wording.** The store refuses apps presented as tests or demos. Describe a working, narrow tool ("version 0.1, one model") and keep "proof of concept" for the project behind it.
- **Model output.** The app serves a local API and shows no generated text itself, which keeps it out of the rules on user-facing generated content. If a chat page is ever added, that changes.
- **Local server in the sandbox.** Listening on a local port is allowed with the incoming-network entitlement, and the notes should explain why it is there.

## Listing texts

**Name**: Pommier

**Subtitle** (30 characters max)
- FR: `Un modèle, plusieurs appareils`
- EN: `One model, several devices`

**Promotional text** (170 max)
- FR: `Mettez en commun la mémoire de vos Mac et iPad pour faire tourner en local un modèle de langage qu'aucun ne peut charger seul.`
- EN: `Pool the memory of your Macs and iPads to run, locally, a language model that none of them can load alone.`

**Description, FR**

```
Pommier met en commun la mémoire de vos Mac et iPad à puce Apple pour faire tourner un modèle de langage qu'aucun d'eux ne peut charger seul.

Le modèle est découpé en tranches de couches. Chaque appareil télécharge et héberge sa tranche, et le calcul passe d'un appareil à l'autre pour chaque token. Vos données restent chez vous.

• Chaque appareil choisit combien de mémoire il prête, et reste utilisable.
• Un appareil rejoint le parc en « frappant à la porte » : vous acceptez ou refusez.
• Pommier décide qui héberge quoi, selon la mémoire prêtée et la vitesse de chaque puce.
• Le parc sert une API locale compatible OpenAI : vos outils habituels s'y branchent.
• Fonctionne par câble USB-C, sur le même Wi-Fi, ou en liaison directe sans fil. Le câble est le plus rapide.

Version 0.1 : un seul modèle (Qwen 4 35B-A3B, 4 bits, texte et images), téléchargé depuis Hugging Face à la première utilisation (jusqu'à 20 Go répartis entre les appareils). Il faut au moins deux appareils à puce M pour le faire tourner. Les liaisons ne sont pas encore chiffrées : à utiliser sur un réseau de confiance.

Pommier est l'application d'un projet open source, une preuve de concept en faveur d'une IA locale, frugale et distribuée. Code, mesures et feuille de route : https://github.com/pierreclr/pommier
```

**Description, EN**

```
Pommier pools the memory of your Apple silicon Macs and iPads to run a language model that none of them can load alone.

The model is cut into slices of layers. Each device downloads and hosts its slice, and the computation passes from device to device for every token. Your data stays at home.

• Each device chooses how much memory it lends, and stays usable.
• A device joins by knocking at the door: you accept or decline.
• Pommier decides who hosts what, from the memory lent and the speed of each chip.
• The orchard serves a local OpenAI-compatible API, so your usual tools can use it.
• Works over a USB-C cable, on the same Wi-Fi, or over a direct wireless link. The cable is the fastest.

Version 0.1: one model (Qwen 4 35B-A3B, 4-bit, text and images), downloaded from Hugging Face on first use (up to 20 GB spread over the devices). At least two M-series devices are needed to run it. Links are not encrypted yet: use it on a network you trust.

Pommier is the app of an open-source project, a proof of concept for local, frugal, distributed AI. Code, measurements and roadmap: https://github.com/pierreclr/pommier
```

**Keywords** (100 characters max)
- FR: `IA locale,LLM,modèle de langage,MLX,inférence,distribué,mémoire,open source,API,hors ligne`
- EN: `local AI,LLM,language model,MLX,inference,distributed,memory,open source,API,offline`

**Support URL**: `https://github.com/pierreclr/pommier/issues` · **Marketing URL**: `https://github.com/pierreclr/pommier` · **Privacy policy URL**: `https://github.com/pierreclr/pommier/blob/main/PRIVACY.md`

**Copyright**: the name of the person or organisation publishing the app.

## Review notes (to paste, in English)

```
Pommier lets several Apple silicon devices on the same local network run one language model together. It is the app of an open-source project: https://github.com/pierreclr/pommier

What you need to know to review it:
- One device alone cannot run the model: at least two M-series devices (Mac or iPad) with about 20 GB of memory between them are required. On a single device the app shows the device, the model and the other devices found nearby, and nothing more happens. A short video of a full run is here: <VIDEO_URL>
- With two devices: open the app on both, click "Knock" next to the other device, accept on the other device, then "Install" and "Start". Each device downloads its part of the model from huggingface.co (up to 20 GB in total).
- Local network permission is required: devices find each other with Bonjour and exchange the model's intermediate state over TCP on the local network. Nothing is sent to any server of ours; we have none.
- The Mac app listens on a local port (11435) to serve an OpenAI-compatible API to other apps on the same Mac. This is the purpose of the app and the reason for the incoming-network entitlement.
- The iPad app asks for the increased memory limit because it holds several gigabytes of model weights. It keeps the screen awake while it serves, because iPadOS stops GPU work in the background.
- No account, no sign-in, no purchase, no data collected.
```

## Verified

Fill in with the date and the devices each time.

| Check | Result |
|---|---|
| Sandboxed Mac build compiles with the App Store entitlements | yes, 2026-12-08, MacBook Air M5 |
| Sandboxed Mac build starts, listens on its control port and finds the other devices | yes, 2026-12-08: it saw an iPad Air M4 and a MacBook Air M3 |
| Sandboxed Mac build joins an orchard, downloads a slice and serves a request | not verified yet |
| iPad archive exports for the store | not verified yet (needs the account) |
| Upload accepted by App Store Connect | not done |
