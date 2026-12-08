# Low-latency links between nearby Apple devices: research notes (2026-12-08)

Workload: one sequential request/response per token. About 16 KiB goes one way and a few bytes come back, 15 to 30 times a second, for minutes. Devices: MacBook Air M3, MacBook Air M5, iPad Air M4.

Tags:
- **[D]** documented by Apple (URL given)
- **[T]** reported by a third party or a forum user (URL given)
- **[I]** my own inference. Treat it as a hypothesis to test.

---

## Short answer

1. **The tails come from the radio being off-channel, not from TCP.** Apple's peer-to-peer Wi-Fi (AWDL) and the access-point (AP) link share one radio. The radio hops between the AP channel and AWDL's "social" channels (6, 44, 149). Packets wait for the peer's next availability window. AirDrop discovery and active browsing make this worse. On iPad, 802.11 power-save adds ~100 ms buffering at the AP. An Apple engineer says peer-to-peer Wi-Fi "often introduces significant latency — hundreds of milliseconds", and that this also hits infrastructure traffic [D-forum, Apple DTS].
2. **AWDL has a hidden "realtime mode" that removes the choppiness, but apps cannot turn it on.** The system enables it for Universal Control and Sidecar [T]. Apple DTS confirms there is no API to trigger it. The only documented low-latency path is Wi-Fi Aware with `.realtime` [D].
3. **Wi-Fi Aware cannot link a Mac and an iPad today.** It works on iPhone and iPad only; macOS reports it as unsupported [D]. A `nan0` interface appeared in macOS 27 betas, but Apple still points to `WACapabilities.supportedFeatures` as the only valid check [T/D]. It is a real option for iPad↔iPad or iPad↔iPhone, and it needs user pairing (DeviceDiscoveryUI) plus an entitlement.
4. **Nothing else in the Apple toolbox beats a plain `NWConnection` without a cable:**
   - Multipeer Connectivity runs on the same AWDL and is deprecated in Xcode 27.
   - Bluetooth LE moves 0.2–0.6 Mbit/s, so 16 KiB takes 200+ ms.
   - Macs cannot host a hotspot from an app.
   - Thunderbolt RDMA needs Thunderbolt 5, and both MacBook Airs have Thunderbolt 4.
5. **No open-source P2P stack helps for a two-device local hop.** They all end up on the same radio, and most cannot use AWDL at all from BSD sockets. They solve NAT traversal and overlay routing, not radio scheduling.
6. **Do these first** (all cheap):
   - Stop the `NWBrowser` once connected (Apple documents that a running peer-to-peer browse hurts the connection).
   - Turn AirDrop off and disconnect both devices from any AP while using AWDL.
   - Try a Universal Control or Sidecar session as a user-side realtime trigger.
   - Check `netstat -s -p tcp` for retransmit timeouts. XNU adds a 200 ms slop to the retransmit timer.
   - Then measure per path, and pick the path by its rolling p95 of real token round trips.

---

## 1. Why AWDL and infrastructure Wi-Fi have latency tails, and what reduces them

### Mechanisms

- **Channel hopping between the AP channel and AWDL channels.**
  - AWDL nodes announce a sequence of 16 availability windows. Each window is on the AP channel, on a social channel (6, 44 or 149), or off. Between windows the radio can go elsewhere [T, academic: Stute et al., MobiCom'18, https://arxiv.org/abs/1808.03156].
  - Apple DTS explains that while the station is on a temporary channel "it can't be on the channel it's using to communicate with the AP, and thus you see spikes in latency" [D-forum, via search summary of https://developer.apple.com/forums/thread/819926 and the related AWDL threads].
  - A developer measured ~30–50 ms interruptions about once a second on router Wi-Fi from AWDL polling. Moving the router to channel 149 fixed it [T, https://developer.apple.com/forums/thread/819926].
  - IIJ's 2025 research found latency bouncing between 3 and 90 ms, attributed to AWDL listening for AirDrop on the social channels 6, 44 and 149 [T, https://www.theregister.com/2025/10/23/apple_airdrop_awdl_latency_research/].
  - In an APNIC talk, a channel change brought max RTT from 92.4 ms down to 9.9 ms [T, https://conference.apnic.net/58/assets/files/APNZ606/awdl-apnic58_1725341937.pdf].
- **Apple's own warning.** Quinn (DTS), June 2024: "Peer-to-peer Wi-Fi often introduces *significant* latency to traffic — hundreds of milliseconds — and that's not just limited to peer-to-peer traffic but it also affects infrastructure traffic. That's why peer-to-peer is disabled by default." Also: "If both devices are on the same infrastructure Wi-Fi, the best connection is likely to be via that infrastructure Wi-Fi" [D-forum, https://developer.apple.com/forums/thread/751839].
- **AWDL "realtime mode".** A developer streaming Mac→iPad over `includePeerToPeer` with `serviceClass = .interactiveVideo` found the stream choppy until the OS "elevated" AWDL to realtime mode. That happened when Universal Control started; logs showed `wifip2pd ... Realtime mode updated true`. A visionOS developer saw the same with a Mac Virtual Display session. Apple DTS: there is no documented way to trigger it; Wi-Fi Aware `.realtime` is the only documented option [T + D-forum, https://developer.apple.com/forums/thread/819926].
  - [I] This matches your numbers well. A 6.8 ms median with a 169 ms p95 on AWDL, and 22 ms per token under real load, looks like a non-realtime AWDL schedule where a packet often waits for the peer's next window.
- **Active browsing and AirDrop discovery.**
  - TN3213: "If you enable peer-to-peer Wi-Fi, it's critical to stop network operations as soon as you're done with them … if you're browsing for services with peer-to-peer Wi-Fi enabled and the user picks a service, stop the browse operation immediately … Otherwise, the ongoing browse operation might affect the performance of your connection." The same note says enabling peer-to-peer "can reduce network performance both for your app and for other apps on the device" [D, https://developer.apple.com/documentation/technotes/tn3213-moving-from-multipeer-connectivity-to-network-framework].
  - On a macOS 27.2 beta, a user found that turning AirDrop off (with AWDL still up) stopped catastrophic latency spikes, and that `ifconfig awdl0 down` stopped them entirely. This is a single-user report on a beta [T, https://developer.apple.com/forums/thread/847171].
- **Power save (mostly iPad).** In 802.11 power save, the client wakes periodically (~100 ms) and the AP buffers frames until then. Enterprise Wi-Fi admins see this on iPads [T, https://community.meraki.com/t5/Wireless/Wireless-Latency-in-Apple-iPads/m-p/260833; https://community.ruckuswireless.com/t5/Wireless-Questions-and-Best/High-latency-on-Apple-devices-vs-Windows/m-p/26982]. I found no Apple document on DTIM or power-save behaviour.
  - [I] At 15–30 messages per second the radio should mostly stay awake. Power save explains idle-ping tails (your 40-ping tests) better than it explains tails during generation.
- **Bluetooth coexistence.** On iPadOS 26.x, a user saw periodic Wi-Fi ping spikes when Bluetooth was on (Apple Pencil). Apple Support gave a temporary profile that fixed it [T, https://developer.apple.com/forums/thread/820836]. Apple's accessory guidelines say Bluetooth sniff mode "enables better antenna sharing with Wi-Fi" [D, Accessory Design Guidelines §56.3, https://developer.apple.com/accessories/Accessory-Design-Guidelines.pdf]. That confirms Wi-Fi and Bluetooth time-share the antenna.
- **Scanning.** Background scans, from location services or from looking for known networks, are a plausible extra source of off-channel time [I]. I found no Apple document quantifying them.

### What reduces the tails

| Lever | Expected effect | Status |
|---|---|---|
| Stop `NWBrowser` (peer-to-peer enabled) as soon as connected; do not keep a peer-to-peer `NWListener` advertising more than needed | Removes browse-induced degradation | **[D]** TN3213 |
| Turn AirDrop off (Mac: Control Center → AirDrop off; iPad: Receiving Off) | Fewer discovery-driven channel visits | [T] (thread 847171, IIJ research) |
| Disconnect both devices from any AP while using AWDL (on a train: do not join the train Wi-Fi) | No infra-channel slots, so AWDL can stay on its social channel | [I], supported by the AWDL schedule papers and by the Wi-Fi Aware availability figure below |
| Put both devices on an AP on channel 149 (US) or 44 (EU), 5 GHz | AWDL and infra share a channel, so less hopping | [T] (many reports, 819926, APNIC) |
| Keep a Universal Control or Sidecar session active between the Mac and iPad | Triggers AWDL realtime mode | [T] (819926). Not an API; Apple will not support it |
| Keep traffic flowing (small keep-alive every ~10 ms between tokens) | Avoids power-save buffering on the iPad | [T] (works for cellular modem power-save, https://developer.apple.com/forums/thread/835887); [I] for Wi-Fi |
| `serviceClass = .interactiveVideo` or `.interactiveVoice` | Higher Wi-Fi access category (WMM queue), so shorter channel-access delay when the radio is on-channel. Does **not** fix off-channel time | **[D]** for semantics; already shown insufficient on AWDL ([T] 819926) |
| `.responsiveData` | "medium-delay tolerant, inelastic flow, and bursty". Likely maps to best effort over the air | [D] semantics, [I] mapping |
| `requiredInterfaceType` / `prohibitedInterfaceTypes` / `requiredInterface` | Pin a path so you can measure each one separately | [D] API. Whether `awdl0` reports as `.wifi` or `.other` is [I]; check `path.availableInterfaces` at runtime. Interface names are not API [D-forum, Quinn] |
| `multipathServiceType` | Not usable here. On macOS, MPTCP is client-side only [T, https://mptcp.dev/macOS.html]. Enabling it is reported to break peer-to-peer `NWConnection`s [T, https://developer.apple.com/forums/thread/750541] | skip |
| TCP Fast Open | Only saves the handshake on a new connection. Irrelevant for one long-lived connection | [I] |
| Delayed ACK, slow-start restart | Current XNU source: CUBIC only resets cwnd after idle ≥ 3 minutes (`TCP_CC_CWND_NONVALIDATED_PERIOD`), so there is no restart between tokens. Initial window is 10 segments. Delayed ACK mode 3 ("streaming detection"), and PUSH-flagged segments are ACKed immediately. So TCP adds nothing per token beyond the radio | [D-source] https://github.com/apple-oss-distributions/xnu/blob/main/bsd/netinet/tcp_output.c, tcp_cc.h, tcp_cc.c (main branch; shipping build may differ) |
| **TCP retransmission timeout** | XNU adds `net.inet.tcp.rexmt_slop` = 200 ms to the RTO of established connections (`TCPTV_REXMTSLOP`). Any loss not repaired by fast retransmit or tail-loss probe costs ≥ 200 ms, the same order as your p95s | [D-source] tcp_timer.h / tcp_subr.c; [I] that it explains part of your tail. **Check with `netstat -s -p tcp`** |
| UDP instead of TCP for 16 KiB | One 16 KiB datagram becomes ~12 IP fragments, and losing any fragment drops the whole message. You need your own timer and retransmit, but it can be 10–20 ms instead of 200+ ms. Does not fix off-channel time | [I] |
| QUIC streams or datagrams | Apple recommends QUIC as the default reliable protocol [D, TN3213]. QUIC datagrams must fit one packet (~1.2–1.4 KB), so 16 KiB needs ~12 datagrams plus app-level loss handling. Streams behave like TCP but loss recovery is in user space (PTO without XNU's 200 ms slop: [I], unverified). Wi-Fi Aware + QUIC is not supported before iOS 27 [D, TN3213] | try after the radio fixes |

---

## 2. Wi-Fi Aware (WiFiAware framework)

- **Platforms.** iOS 26+ and iPadOS 26+ [D, https://developer.apple.com/documentation/wifiaware].
  - Supported hardware: iPhone 12 and later; iPad 10th gen and later; **iPad Air 4th gen and later (so iPad Air M4: yes)**; iPad Pro 11" 3rd gen and later; iPad Pro 12.9" 5th gen and later; iPad mini 6th gen and later [D, same page].
  - Mac: some symbols are tagged Mac Catalyst. Quinn (DTS), May 2026: "macOS doesn't currently support Wi-Fi Aware … if you query [the `wifiAware` feature] on the Mac then you'll find that it's not present". The framework ships on macOS only so iOS apps can launch on Apple silicon Macs [D-forum, https://developer.apple.com/forums/thread/827887].
  - macOS 27 beta exposes a `nan0` interface. Apple's reply only points to `WACapabilities.supportedFeatures` as the canonical check [T + D-forum, https://developer.apple.com/forums/thread/834091].
  - Apple's Accessory Design Guidelines dated 2026-10-30 still say "supported starting in iOS 26.0 and iPadOS 26.0", with no macOS [D, ADG §55].
  - **Conclusion: no Mac↔iPad Wi-Fi Aware today.**
- **Pairing.**
  - DeviceDiscoveryUI (`DevicePicker` on the subscriber, `DevicePairingView` on the publisher) for app-to-app and Apple-to-Apple pairing. AccessorySetupKit is aimed at hardware makers [D, WWDC25 session 228, https://developer.apple.com/videos/play/wwdc2025/228/; https://developer.apple.com/documentation/wifiaware/building-peer-to-peer-apps].
  - The user enters a PIN shown by the other device. After that, `WAPairedDevice.allDevices` lists the peers, and connections are encrypted at the Wi-Fi layer [D].
- **Requirements.**
  - Entitlement `com.apple.developer.wifi-aware` with `Publish` and/or `Subscribe`.
  - Info.plist `WiFiAwareServices` dictionary declaring each service (e.g. `_myservice._tcp`) as `Publishable` and/or `Subscribable`.
  - Uses the new Network framework Swift API (`NetworkListener`, `NetworkBrowser`, `NetworkConnection`) with `.wifiAware { $0.performanceMode = .realtime }.serviceClass(.interactiveVideo)` [D, building-peer-to-peer-apps].
  - Both sides must use the same performance mode; a mismatch is "undefined" [D, https://developer.apple.com/documentation/wifiaware/wapublisherlistener/datapathparameters].
- **Modes, documented on-air behaviour** [D, ADG §55.6, pp. 329–330]:
  - **Bulk**: "radio adapts its availability based on transmit/receive activity". Committed availability is "primarily limited to the social channel". This is the default.
  - **Realtime**: "radio maintains high availability for fast packet exchange". Committed availability spans the social channel plus *both* devices' infrastructure channels. It "requires synchronized availability between peers".
  - Figure 55-1 shows 512 TU maps. When **neither device is associated to an AP (case 0-0), every slot sits on channel 149 (5 GHz) / 6 (2.4 GHz)**. When the devices are associated to different infra channels, slots are split between 149, I1 and I2.
  - [I] So for minimum latency, **disconnect from APs or put both on the same AP channel**. The same logic very likely applies to AWDL.
  - Apple warns that realtime drains the battery and costs other Wi-Fi users throughput [D, https://developer.apple.com/documentation/wifiaware/waperformancemode/realtime].
- **Access categories.** `WAAccessCategory` maps from `serviceClass`:
  - `.bestEffort`, `.background`
  - `.interactiveVideo`: "low-latency for moderate throughput flows"
  - `.interactiveVoice`: "very low-latency for low-throughput flows"
  - [D, https://developer.apple.com/documentation/wifiaware/waaccesscategory]
  - [I] With 16 KiB × 30/s ≈ 4 Mbit/s, `.interactiveVideo` fits; `.interactiveVoice` may throttle bursts.
- **Telemetry.**
  - `WAPerformanceReport.transmitLatency[accessCategory]`, plus signal strength and throughput capacity [D, https://developer.apple.com/documentation/wifiaware/waperformancereport].
  - New in iOS 27: `WAPerformanceForecast.unavailabilityLatencyCeiling`, "the highest forecasted packet latency due to this device's unavailability" [D, https://developer.apple.com/tutorials/data/documentation/wifiaware/waperformanceforecast]. That is exactly the tail metric you care about, available before you commit to a path.
- **Published latency numbers.** None found, from Apple (WWDC25 228 gives none) or from third parties.
  - Related throughput reports: Wi-Fi Aware throughput roughly halves when the iPhone is also associated to an AP, consistent with time-sharing [T, https://developer.apple.com/forums/thread/836279].
  - DTS: in bulk mode "allocations ramp up as there's more traffic"; realtime behaviour is per ADG Figure [D-forum, https://developer.apple.com/forums/thread/818708].
- **Verdict for this workload** [I]:
  - A realistic AWDL replacement **only between iPads and iPhones**.
  - It is the only documented way to get a realtime peer-to-peer schedule and to see the tail (forecast) from the API.
  - It costs a one-time PIN pairing per device pair, an entitlement, a service declaration, and a port to the new `NetworkConnection` API (TCP or UDP; QUIC only from iOS 27).
  - It does nothing for the Mac legs until macOS supports it.

---

## 3. Other Apple options

| Option | Fit | Notes |
|---|---|---|
| **Multipeer Connectivity** | No | Same peer-to-peer Wi-Fi underneath, so it "won't help" for latency (Quinn) [D-forum, 819926]. Deprecated in Xcode 27 [D, TN3213]. |
| **Bluetooth LE L2CAP (CoreBluetooth)** | No | Real iOS/macOS throughput is ~200–600 kbit/s at a 15 ms connection interval. macOS reportedly gets about half the airtime iOS does. Apps cannot set connection or L2CAP CoC parameters as central [T, https://developer.apple.com/forums/thread/774487, /774300, /723218, /845711]. 16 KiB ≈ 131 kbit, so ≥ 200 ms per token [I]. |
| **Thread** | No | 802.15.4 at 250 kbit/s, and there is no general app data API (ThreadNetwork only shares credentials) [I]. |
| **Mac-hosted network / hotspot** | No for an app | Apple DTS: "There's no supported way" to put a Mac into Host AP mode. The infrastructure exists only for the user-level Internet Sharing feature [D-forum, https://developer.apple.com/forums/thread/759297]. Internet Sharing over Wi-Fi needs an upstream connection and is user-configured. Reports on Tahoe are mixed [T, https://discussions.apple.com/thread/256193207]. In any case it is still infrastructure Wi-Fi with the Mac as AP; the AP-side Mac would carry its own AWDL and scan duty [I]. |
| **Personal Hotspot (iPhone or cellular iPad)** | Fallback only | Gives an AP with no external router, but it is a phone radio in power-saving mode and needs cellular [I]. Worth a measurement, not a default. |
| **USB-C cable Mac↔iPad** | Best | You measured 0.7 ms median / 0.8 ms p95. iPad Air M4 has USB 3 at 10 Gb/s, not Thunderbolt [D, https://www.apple.com/ipad-air/specs/]. I found no Apple documentation that iPadOS joins a "Thunderbolt Bridge"; the IP link you see is Apple's USB networking [I]. |
| **Thunderbolt Mac↔Mac** | Best for the two Macs | IP over Thunderbolt Bridge is documented [D, https://support.apple.com/guide/mac-help/mchld53dd2f5/mac]. RDMA over Thunderbolt (much lower latency, `ibverbs`, MLX JACCL) needs macOS 26.2+ and **Thunderbolt 5**, plus enabling with `rdma_ctl enable` in Recovery [D, TN3205, https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt]. MacBook Air M5 has Thunderbolt 4 [D, https://www.apple.com/macbook-air/specs/], so **no RDMA on either Air**. A recovery-mode step is not something a normal app can ask for anyway. Vendor-reported Thunderbolt Bridge vs Wi-Fi: 4 ms vs 25 ms for display streaming [T, https://astropad.com/blog/thunderbolt-bridge/]. |
| **USB-C Ethernet adapters** | Works, but needs a switch or a direct cable | iPads with USB-C accept iPadOS-compatible Ethernet adapters [T, Apple Community https://discussions.apple.com/thread/255785462]. Gives ~sub-ms like the cable [I]. On a train, two adapters and one cable is no better than one USB-C cable. |
| **Wi-Fi 6E / 7** | Helps infra only | MacBook Air M5 and iPad Air M4 support all Wi-Fi 7 features, including 6 GHz where regulators allow [D, https://support.apple.com/en-us/148165]. MacBook Air M3 supports Wi-Fi 6E (6 GHz) [D, https://support.apple.com/en-us/102285]. [I] An uncrowded 6 GHz AP reduces contention, but AWDL still has to visit 5 GHz social channels, so cross-band hopping remains while AWDL is active. I found nothing documenting AWDL or Wi-Fi Aware on 6 GHz; ADG Figure 55-1 shows Wi-Fi Aware keeping its data slots on 149 even when the infra link is on 6 GHz. |

---

## 4. Open-source P2P and mesh projects

Common constraint: TN3151 says Apple peer-to-peer Wi-Fi is supported by Network framework (and Foundation streams), and "the on-the-wire protocol … is not documented for third-party use" [D, https://developer.apple.com/documentation/technotes/tn3151-choosing-the-right-networking-api]. A library built on BSD sockets does not get AWDL for free. Yggdrasil needed a fake `NetService` advertisement to wake AWDL plus `SO_RECV_ANYIF`, and it could not use `awdl0` from an iOS VPN extension [T, https://yggdrasil-network.github.io/2019/08/19/awdl.html]. None of these projects can reach Wi-Fi Aware, which is Network-framework-only [D].

| Project | Licence | Local / AWDL / Wi-Fi Aware | Latency story | Would it beat `NWConnection` for one hop? |
|---|---|---|---|---|
| rust-libp2p / swift-libp2p | MIT (rust) / MIT (swift) [I, licences not re-checked] | mDNS on the LAN; no AWDL unless you write a Network-framework transport | Adds multistream, Noise and Yamux on top of TCP or QUIC | **No**: more framing and crypto over the same radio. swift-libp2p 0.5.0 (Aug 2026) is still maturing [T, https://swiftpackageregistry.com/1amageek/swift-libp2p] |
| iroh | Apache-2.0 / MIT [D-repo, https://github.com/n0-computer/iroh] | QUIC with hole-punching and relays; mDNS local discovery is opt-in and LAN-only [T, https://docs.iroh.computer/connecting/local-discovery] | No published LAN latency | **No**: solves NAT traversal and dial-by-key. Useful only if you later want internet fallback |
| WebRTC data channels | BSD-3 | ICE host candidates on LAN interfaces; whether `awdl0` is enumerated is unclear | SCTP over DTLS over UDP; congestion control tuned for the internet | **No**: heavier stack, same radio |
| Tailscale magicsock / WireGuard | BSD-3 | Overlay over existing IP; on iOS it runs in a Network Extension (which cannot use `awdl0` [T, Yggdrasil post]) | Direct LAN path ≈ underlying path plus encryption | **No**: solves NAT and identity across the internet |
| ZeroTier | Core/agent MPL-2.0 since 1.16 (Aug 2025), controller source-available [T, https://docs.zerotier.com/changelog/2025/08/21/zt1-v1.16.0] | Overlay, needs a controller or roots for setup | Same as above | **No** |
| Yggdrasil | LGPL-3 [I, not re-checked] | Has used AWDL on macOS (105–147 Mbit/s iperf); not on iOS | No latency data | **No**, but its AWDL write-up is the best public notes on raw-socket AWDL |
| exo | Apache-2.0 [D-repo, https://github.com/exo-explore/exo] | Automatic discovery (current README mentions a Zenoh namespace); Wi-Fi/Ethernet or Thunderbolt; RDMA over TB5 | "99% lower latency" with RDMA (marketing) | **Learn from it, don't reuse it**: Mac-only, Python plus Rust; its low latency comes from TB5 RDMA, which your Airs lack |
| MLX distributed (ring / JACCL) | MIT | Ring = TCP sockets; JACCL = RDMA over TB5, needs a full mesh [T, https://www.mintlify.com/ml-explore/mlx/guides/distributed; D, WWDC26 233 https://developer.apple.com/videos/play/wwdc2026/233/] | JACCL is "an order of magnitude lower latency than ring" | Not applicable to iPad or Wi-Fi |
| apple/swift-nio-transport-services | Apache-2.0 | It *is* Network framework underneath, so it supports `includePeerToPeer` | Same as `NWConnection` | Equal at best; useful only if you want the SwiftNIO programming model |
| apple/swift-nio-quic | Apache-2.0 [T, https://github.com/apple/swift-nio-quic (mirror seen)] | QUIC in Swift on top of NIO | Unmeasured | Only interesting if you need QUIC with custom loss recovery. Otherwise use Network framework's `QUIC()` |

Blunt summary [I]: for a two-device hop, every one of these adds bytes and CPU and still sits on the same radio schedule. The bottleneck is MAC-layer scheduling, which only Apple's stack (AWDL realtime, Wi-Fi Aware realtime) controls. Plain `NWConnection` or `NetworkConnection` is the right base.

---

## 5. Experiments, cheapest first

For every experiment, measure the **real workload**, not ICMP ping:
- 16 KiB request plus tiny reply at the real cadence (15–30 Hz).
- ≥ 2,000 samples per condition (≈ 1–2 min).
- Record p50 / p95 / p99 / max, the count of round trips over 50 ms, and the path actually used (`connection.currentPath` interfaces, local and remote endpoint).

Forty pings give a p95 that rests on 2 samples. Write the results to a CSV per run so the conditions can be compared.

| # | Experiment | Expected effect | How to measure / detect |
|---|---|---|---|
| 0 | **Instrument**: log per-token RTT and interface; on the Mac run `log stream --predicate 'process == "wifip2pd"'` to see `Realtime mode updated true/false` ([T] log line from 819926); snapshot `netstat -s -p tcp` before and after each run | Baseline, plus a way to see AWDL mode and TCP retransmit timeouts | Retransmit-timeout and TLP counter deltas per run |
| 1 | **Cancel `NWBrowser` (and the peer-to-peer `NWListener` re-advertising, if possible) once the connection is ready** | Fewer peer-to-peer discovery slots, lower tail. Apple documents this [D, TN3213] | AWDL p95 before vs after |
| 2 | **AirDrop off on both devices** | Fewer off-channel discovery visits [T] | AWDL and infra p95 |
| 3 | **Disconnect both from any AP** (Mac: Wi-Fi menu → Disconnect, or turn off Auto-Join; iPad: forget or disable Auto-Join on the train network) while using AWDL | AWDL stays on its social channel; expect a large p95 drop [I, by analogy with ADG Fig. 55-1 case 0-0] | AWDL p95; check the Mac's channel with Option-click Wi-Fi menu or `wdutil info` |
| 4 | **Start Universal Control (or Sidecar) between the Mac and iPad, then run generation over AWDL** | AWDL realtime mode; expect per-token cost near the ping median (~7 ms or less) [T, 819926] | wifip2pd log shows realtime true; per-token p95. If it works, document it as a user tip, not an app feature |
| 5 | **`serviceClass` sweep**: `.bestEffort`, `.responsiveData`, `.interactiveVideo`, `.interactiveVoice` on AWDL and infra | Small change in the median, little in the tail (tail = off-channel) [I] | p50 and p95 per class |
| 6 | **Keep-alive filler**: a 64-byte packet every ~10 ms in both directions during generation | Removes iPad power-save waits [I] | p95 on infra; check battery cost |
| 7 | **AP on 5 GHz channel 149 (or 44 in EU), both devices on it, `includePeerToPeer` false everywhere** | Best case for infra Wi-Fi; compare with your earlier 17–19 ms per token [T] | infra p95; also test a 6 GHz AP with the Air M5 and iPad Air M4 |
| 8 | **TCP vs UDP-with-own-retransmit vs QUIC stream** on the winning path | Only helps if step 0 shows retransmit timeouts. Then UDP or QUIC removes the 200 ms RTO slop [I] | p99 and max; loss counters |
| 9 | **Hedging**: send each request on two paths (AWDL and infra) and take the first reply | Limited, because both share one radio [I]. Try only if 1–8 leave a clear gap | p95 vs single path; airtime doubles |
| 10 | **Mac↔Mac (M3 ↔ M5) over Thunderbolt Bridge cable** | ~sub-ms; confirms the cable baseline for the two Macs [D feature, I numbers] | p50 and p95 |
| 11 | **Wi-Fi Aware iPad↔iPad or iPad↔iPhone, `.realtime` + `.interactiveVideo`**, plus read `WAPerformanceForecast.unavailabilityLatencyCeiling` (iOS 27) | Expect the steadiest wireless option between iOS devices [D design, I magnitude] | Your RTT plus `transmitLatency`; compare bulk vs realtime |
| 12 | **On each Mac (macOS 27), log `WACapabilities.supportedFeatures`** | Expect empty today [D-forum]; a one-line check per OS update | Startup log |
| 13 | Personal Hotspot from an iPhone as the "AP", both devices joined | Probably worse than AWDL done right [I] | p95 |

### Recommended default link policy [I]

1. **Wired if present**: USB-C Mac↔iPad, Thunderbolt Bridge Mac↔Mac. Detect it via `path.availableInterfaces` (`.wiredEthernet` / `.other`) and pin it with `requiredInterface`.
2. **Wi-Fi Aware `.realtime` + `.interactiveVideo`** for iOS↔iOS legs, after the one-time pairing.
3. **Between infra Wi-Fi and AWDL, do not hard-code an order; measure.**
   - When **no AP is shared**, the default on a train, use AWDL. Stop browsing after connecting, tell users to turn AirDrop off and not to join the train Wi-Fi, and offer the Universal Control tip.
   - When a **good AP is shared** (same 5 or 6 GHz channel, STA-to-STA allowed), use infra with `includePeerToPeer = false` on *every* listener, browser and connection. Apple says peer-to-peer hurts infra traffic, and infra is "generally better" when it works [D-forum, 751839].
4. **Selection rule.**
   - Keep a rolling window (e.g. the last 200 token round trips) per active path.
   - Run a low-rate probe (1 Hz, 16 KiB) on the standby path only while not generating, so the probe does not steal airtime.
   - Switch when the standby path's p95 is ≥ 25% better for 2 consecutive windows (hysteresis).
   - Never run a peer-to-peer browse during generation.
5. **Show the user the chosen path and its p95.** Several of the best fixes (AirDrop, AP disconnect, Universal Control, cable) are user actions an app cannot take.

---

## Could not verify

- Any published **latency** numbers (ms) for Wi-Fi Aware realtime vs bulk, from Apple or third parties.
- Whether **macOS 27.x** (current release) reports `wifiAware` in `WACapabilities.supportedFeatures`. Only the beta `nan0` interface and Apple's "check supportedFeatures" reply were found. A Developer ID provisioning gap is reported in https://developer.apple.com/forums/thread/853064 (could not read; HTTP 429).
- Whether AWDL ever uses 6 GHz channels.
- Whether `awdl0` appears as `NWInterface.InterfaceType.wifi` or `.other` in `NWPath`.
- The exact trigger for AWDL realtime mode, and whether it persists after Universal Control goes idle.
- Whether Network framework's QUIC loss recovery avoids XNU's 200 ms RTO slop (it runs in user space, but its timers are undocumented).
- The XNU TCP observations come from the `main` branch of apple-oss-distributions/xnu, not from the exact shipping macOS 27 / iPadOS 27 build.
- Licences for rust-libp2p, swift-libp2p and Yggdrasil were not re-checked on their repositories.
- Apple documentation on iPadOS power-save / DTIM behaviour and on Bluetooth–Wi-Fi coexistence scheduling (none found).
- Whether iPadOS supports a Thunderbolt Bridge or IP over USB as a documented feature (the USB-C link works per your measurement; the mechanism is undocumented).
