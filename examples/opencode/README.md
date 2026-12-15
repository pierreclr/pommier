# Coding agents on a Pommier orchard, with opencode

[opencode](https://opencode.ai) is an open source coding agent. It speaks the OpenAI format, so it needs no adapter to use Pommier: one configuration file declares the orchard as a provider.

> **Warning.** [`apple-tree/opencode.json`](apple-tree/opencode.json) allows the agents to **edit any file and run any shell command without asking** (`permissions`: `edit` and `shell` on `*`). That is what lets three agents work unattended, and it means a local model runs commands on your machine with your rights. Run this only in a copy of the folder that you can throw away, on a machine or an account where that is acceptable, and read what the agents did before keeping it. Remove the `permissions` block to be asked at each step.

## The bridge

```json
"providers": {
  "pommier": {
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": { "baseURL": "http://127.0.0.1:11435/v1" },
    "models": { "qwen4": { "modelID": "mlx-community/Qwen4-35B-A3B-4bit",
                           "limit": { "context": 32768, "output": 8192 } } }
  }
}
```

- `baseURL` is the address the Pommier app shows for its local API.
- `limit.output` matters: with 4,096 an agent's answer was cut in the middle of a file.
- Then `opencode run -m pommier/qwen4 "..."`. Tested with opencode 2.5.1 on 15 December 2026.

What Pommier does for an agent, without any setting: tool calls, a conversation that resumes between two turns instead of being read again, and a prompt start shared between agents (every opencode agent begins with the same 7,500 tokens of tool descriptions; they are read once). The orchard serves one conversation per device at a time: with three devices, launch three agents; a fourth waits its turn.

## The example: three agents, one apple tree

[`apple-tree/`](apple-tree/) is the project as it stood before the sixth pass described on the [project page](https://pierreclr.github.io/pommier/): the specification and its revisions, a strict TypeScript setup, a test, and the three files the agents had written so far. `run.sh` launches the sixth pass: three agents in parallel, one file each, each with a check command it must make pass.

```sh
cp -R examples/opencode/apple-tree /tmp/apple-tree && cd /tmp/apple-tree
./run.sh
python3 -m http.server --directory docs 8000   # then open http://127.0.0.1:8000
```

On three devices (MacBook Air M5, MacBook Air M3, iPad Air M4) that pass took 12 minutes and 61 calls, with 86 % of the prompt tokens served from the cache. The result is in [`docs/demo/apple-tree/`](../../docs/demo/apple-tree/).

What made the agents reliable was less the model than the harness around it: a written specification per agent, one file per agent, strict types, and a check command whose output the agent reads and fixes against. Without it, one pass out of two produced a page that ran.

To use it for a project of your own: keep `opencode.json`, write your specification, and give each agent a command that says whether its part is right.
