import Foundation

/// The built-in test page served at `GET /`: one self-contained HTML file, no external assets.
/// Disable it with `ServerConfiguration.testPageEnabled = false`.
enum TestPage {
    static let contentSecurityPolicy =
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"

    /// A simplified version of the project icon: an apple tree drawn as circuit traces.
    static let iconPaths = """
    <g fill="none" stroke="currentColor" stroke-width="22" stroke-linecap="round" stroke-linejoin="round">
    <path d="M512 830V170"/><path d="M540 830V540l60-60V300l80-80"/><path d="M484 830V540l-60-60V300l-80-80"/>
    <path d="M568 830V600l110-110v-70l110-110"/><path d="M456 830V600L346 490v-70L236 310"/>
    <path d="M624 830V700l120-120h118"/><path d="M400 830V700L280 580H162"/>
    <rect x="352" y="830" width="320" height="76" rx="14"/>
    <path d="M432 906v38M512 906v38M592 906v38"/></g>
    <g fill="currentColor"><circle cx="512" cy="170" r="36"/><circle cx="680" cy="220" r="36"/><circle cx="344" cy="220" r="36"/>
    <circle cx="788" cy="310" r="36"/><circle cx="236" cy="310" r="36"/><circle cx="862" cy="580" r="36"/><circle cx="162" cy="580" r="36"/></g>
    """

    static let iconSVG = """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="100 100 824 880" color="#000">\(iconPaths)</svg>
    """

    static let html = """
    <!doctype html>
    <html lang="en">
    <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="color-scheme" content="light dark">
    <title>Pommier</title>
    <link rel="icon" href="/favicon.svg" type="image/svg+xml">
    <style>
    :root { --fg: #000; --bg: #fff; --muted: #6b6b6b; --line: #000; --soft: #f2f2f2; }
    @media (prefers-color-scheme: dark) { :root { --fg: #fff; --bg: #000; --muted: #9a9a9a; --line: #fff; --soft: #161616; } }
    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; }
    body { background: var(--bg); color: var(--fg); font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
      display: flex; flex-direction: column; }
    header { display: flex; align-items: center; gap: 12px; padding: 12px 20px; border-bottom: 1.5px solid var(--line); }
    header svg { width: 34px; height: 34px; color: var(--fg); flex: none; }
    header h1 { font-size: 17px; font-weight: 600; margin: 0; letter-spacing: .02em; }
    header .model { color: var(--muted); font-size: 13px; font-family: ui-monospace, Menlo, monospace; }
    header .spacer { flex: 1; }
    button, select, input { font: inherit; color: var(--fg); background: var(--bg); border: 1.5px solid var(--line);
      border-radius: 8px; padding: 6px 12px; }
    button { cursor: pointer; }
    button:hover:not(:disabled) { background: var(--fg); color: var(--bg); }
    button:disabled { opacity: .35; cursor: default; }
    button:focus-visible, select:focus-visible, textarea:focus-visible, input:focus-visible { outline: 2px solid var(--fg); outline-offset: 2px; }
    main { flex: 1; overflow-y: auto; padding: 24px 20px; }
    .log { max-width: 760px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
    .empty { color: var(--muted); text-align: center; margin-top: 12vh; }
    .empty svg { width: 96px; height: 96px; color: var(--fg); opacity: .9; display: block; margin: 0 auto 14px; }
    .msg { white-space: pre-wrap; overflow-wrap: anywhere; }
    .user { align-self: flex-end; max-width: 85%; border: 1.5px solid var(--line); border-radius: 14px 14px 4px 14px; padding: 8px 14px; }
    .assistant { align-self: flex-start; max-width: 100%; border-left: 1.5px solid var(--line); padding: 2px 0 2px 14px; }
    .assistant pre { white-space: pre; overflow-x: auto; background: var(--soft); border: 1px solid var(--line); border-radius: 8px;
      padding: 10px 12px; margin: 8px 0; font: 13px/1.45 ui-monospace, Menlo, monospace; }
    .assistant .error { color: var(--fg); font-weight: 600; }
    details.reasoning { color: var(--muted); margin-bottom: 6px; white-space: pre-wrap; }
    details.reasoning summary { cursor: pointer; font-size: 13px; }
    .stats { color: var(--muted); font-size: 12px; font-family: ui-monospace, Menlo, monospace; margin-top: 6px; white-space: normal; }
    .cursor::after { content: "▍"; animation: blink 1s steps(1) infinite; }
    @keyframes blink { 50% { opacity: 0; } }
    footer { border-top: 1.5px solid var(--line); padding: 12px 20px 16px; }
    form { max-width: 760px; margin: 0 auto; display: flex; flex-direction: column; gap: 8px; }
    textarea { width: 100%; min-height: 64px; max-height: 40vh; resize: vertical; font: inherit; color: var(--fg); background: var(--bg);
      border: 1.5px solid var(--line); border-radius: 10px; padding: 10px 12px; }
    .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .row label { color: var(--muted); font-size: 13px; }
    .row .spacer { flex: 1; }
    #keyRow[hidden] { display: none; }
    </style>
    </head>
    <body>
    <header>
      <svg viewBox="100 100 824 880" aria-hidden="true">\(iconPaths)</svg>
      <h1>Pommier</h1>
      <span class="model" id="model"></span>
      <span class="spacer"></span>
      <button type="button" id="newChat"></button>
    </header>
    <main id="scroller"><div class="log" id="log" aria-live="polite"></div></main>
    <footer>
      <form id="form">
        <div class="row" id="keyRow" hidden>
          <label for="key" id="keyLabel"></label>
          <input id="key" type="password" autocomplete="off" spellcheck="false">
        </div>
        <textarea id="input" rows="2"></textarea>
        <div class="row">
          <label for="effort" id="effortLabel"></label>
          <select id="effort"></select>
          <span class="spacer"></span>
          <button type="button" id="stop" disabled></button>
          <button type="submit" id="send"></button>
        </div>
      </form>
    </footer>
    <script>
    "use strict";
    const french = (navigator.language || "en").toLowerCase().startsWith("fr");
    const T = french ? {
      lang: "fr", send: "Envoyer", stop: "Arrêter", newChat: "Nouvelle conversation", placeholder: "Votre message…",
      empty: "Posez une question au verger.", effort: "Réflexion", off: "désactivée", low: "faible", high: "élevée", xhigh: "très élevée",
      reasoning: "Réflexion", stopped: "(arrêté)", key: "Clé d’API", keyNeeded: "Ce serveur demande une clé d’API.",
      tokensPerSecond: "jetons/s", prompt: "lecture", network: "réseau", error: "Erreur : "
    } : {
      lang: "en", send: "Send", stop: "Stop", newChat: "New conversation", placeholder: "Your message…",
      empty: "Ask the orchard a question.", effort: "Reasoning", off: "off", low: "low", high: "high", xhigh: "extra high",
      reasoning: "Reasoning", stopped: "(stopped)", key: "API key", keyNeeded: "This server requires an API key.",
      tokensPerSecond: "tokens/s", prompt: "prompt", network: "network", error: "Error: "
    };
    const $ = (id) => document.getElementById(id);
    document.documentElement.lang = T.lang;
    $("send").textContent = T.send; $("stop").textContent = T.stop; $("newChat").textContent = T.newChat;
    $("input").placeholder = T.placeholder; $("effortLabel").textContent = T.effort; $("keyLabel").textContent = T.key;
    for (const level of ["off", "low", "high", "xhigh"]) {
      const option = document.createElement("option"); option.value = level; option.textContent = T[level]; $("effort").append(option);
    }
    $("key").value = sessionStorage.getItem("pommier-key") || "";
    if ($("key").value) $("keyRow").hidden = false;

    let history = [];
    let controller = null;
    let modelId = "";

    function showEmpty() {
      const log = $("log"); log.textContent = "";
      const empty = document.createElement("div"); empty.className = "empty";
      empty.innerHTML = document.querySelector("header svg").outerHTML;
      empty.append(T.empty); log.append(empty);
    }
    showEmpty();

    function headers() {
      const result = { "Content-Type": "application/json" };
      const key = $("key").value.trim();
      if (key) { result["Authorization"] = "Bearer " + key; sessionStorage.setItem("pommier-key", key); }
      return result;
    }

    async function loadModel() {
      try {
        const response = await fetch("/v1/models", { headers: headers() });
        if (response.status === 401) { $("keyRow").hidden = false; return; }
        const body = await response.json();
        modelId = (body.data && body.data[0] && body.data[0].id) || "";
        $("model").textContent = modelId;
      } catch (error) { /* The page still works; the model name is cosmetic. */ }
    }
    loadModel();

    // Assistant text is always inserted as text nodes, never as HTML. Only fenced code blocks
    // get their own element.
    function renderText(element, text) {
      element.textContent = "";
      const parts = text.split("```");
      parts.forEach((part, index) => {
        if (index % 2 === 0) {
          // Blank lines around a code block are already given by the block's margins.
          if (index > 0) part = part.replace(/^\\n+/, "");
          if (index < parts.length - 1) part = part.replace(/\\n+$/, "");
          if (part) element.append(document.createTextNode(part));
          return;
        }
        const newline = part.indexOf("\\n");
        const code = newline >= 0 && /^[\\w+#.-]*$/.test(part.slice(0, newline)) ? part.slice(newline + 1) : part;
        const pre = document.createElement("pre"); const codeElement = document.createElement("code");
        codeElement.textContent = code.replace(/\\n$/, ""); pre.append(codeElement); element.append(pre);
      });
    }

    function addMessage(role) {
      const element = document.createElement("div"); element.className = "msg " + role; $("log").append(element);
      return element;
    }

    function scrollDown() { const s = $("scroller"); s.scrollTop = s.scrollHeight; }

    function formatStats(m) {
      if (!m) return "";
      const parts = [];
      if (m.tokens_per_second) parts.push(m.tokens_per_second.toFixed(1) + " " + T.tokensPerSecond);
      if (m.prompt_read_seconds !== undefined) parts.push(T.prompt + " " + m.prompt_read_seconds.toFixed(2) + " s");
      for (const device of m.devices || []) parts.push(device.name + " " + device.ms_per_token.toFixed(1) + " ms");
      if (m.network_ms_per_token !== null && m.network_ms_per_token !== undefined) parts.push(T.network + " " + m.network_ms_per_token.toFixed(1) + " ms");
      return parts.join(" · ");
    }

    function setBusy(busy) {
      $("send").disabled = busy; $("stop").disabled = !busy; $("input").disabled = busy;
      if (!busy) $("input").focus();
    }

    async function send(text) {
      if (!history.length) $("log").textContent = "";
      history.push({ role: "user", content: text });
      renderText(addMessage("user"), text);
      const box = addMessage("assistant");
      const details = document.createElement("details"); details.className = "reasoning"; details.hidden = true;
      const summary = document.createElement("summary"); summary.textContent = T.reasoning;
      const thought = document.createElement("div"); details.append(summary, thought);
      const answer = document.createElement("div"); answer.className = "cursor";
      const stats = document.createElement("div"); stats.className = "stats";
      box.append(details, answer, stats);
      scrollDown();

      let content = "", reasoning = "", measurements = null;
      controller = new AbortController();
      setBusy(true);
      try {
        const response = await fetch("/v1/chat/completions", {
          method: "POST", headers: headers(), signal: controller.signal,
          body: JSON.stringify({ model: modelId, messages: history, stream: true,
                                 stream_options: { include_usage: true }, reasoning_effort: $("effort").value })
        });
        if (!response.ok) {
          if (response.status === 401) $("keyRow").hidden = false;
          let message = response.status + " " + response.statusText;
          try { message = (await response.json()).error.message; } catch (e) {}
          if (response.status === 401) message = T.keyNeeded;
          throw new Error(message);
        }
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          let end;
          while ((end = buffer.indexOf("\\n\\n")) >= 0) {
            const event = buffer.slice(0, end); buffer = buffer.slice(end + 2);
            for (const line of event.split("\\n")) {
              if (!line.startsWith("data: ")) continue;
              const data = line.slice(6);
              if (data === "[DONE]") continue;
              const chunk = JSON.parse(data);
              if (chunk.error) throw new Error(chunk.error.message);
              if (chunk.pommier) measurements = chunk.pommier;
              const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
              if (!delta) continue;
              if (delta.reasoning_content) { reasoning += delta.reasoning_content; details.hidden = false; thought.textContent = reasoning; }
              if (delta.content) { content += delta.content; renderText(answer, content); }
              scrollDown();
            }
          }
        }
        stats.textContent = formatStats(measurements);
      } catch (error) {
        if (error.name === "AbortError") {
          stats.textContent = T.stopped;
        } else {
          const line = document.createElement("div"); line.className = "error"; line.textContent = T.error + error.message;
          answer.after(line);
        }
      } finally {
        answer.classList.remove("cursor");
        if (content) history.push({ role: "assistant", content: content });
        else history.pop();
        controller = null;
        setBusy(false);
        scrollDown();
      }
    }

    $("form").addEventListener("submit", (event) => {
      event.preventDefault();
      const text = $("input").value.trim();
      if (!text || controller) return;
      $("input").value = "";
      send(text);
    });
    $("input").addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("form").requestSubmit(); }
    });
    $("stop").addEventListener("click", () => { if (controller) controller.abort(); });
    $("newChat").addEventListener("click", () => { if (controller) controller.abort(); history = []; showEmpty(); $("input").focus(); });
    $("input").focus();
    </script>
    </body>
    </html>
    """
}
