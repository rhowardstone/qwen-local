# qwen-local

One script to get Qwen3 running locally — with a chat UI and optional Claude Code integration.

**What it does:**
- Detects your GPU and picks the best Qwen3 model that fits in your VRAM
- Installs [Ollama](https://ollama.com) if needed
- Downloads your chosen model (with your approval)
- Starts a zero-dependency chat UI in your browser
- Wires up [Claude Code](https://claude.ai/code) to run against your local model — free, offline, no API key

---

## Quickstart

```bash
git clone https://github.com/rhowardstone/qwen-local
cd qwen-local
bash setup.sh
```

That's it. Follow the prompts.

---

## Requirements

| Platform | Requirements |
|----------|-------------|
| **Linux** | curl, GPU drivers (NVIDIA/AMD optional) |
| **macOS** | Homebrew, Apple Silicon or NVIDIA eGPU |
| **Windows** | WSL2 with Ubuntu — run everything inside WSL |

No Python, Node, Docker, or package manager needed beyond the above.

---

## Model guide

The script auto-picks based on your VRAM, but here's the full picture:

| Model | Download | Min VRAM | Speed | Quality |
|-------|----------|----------|-------|---------|
| `qwen3:1.7b` | 1.4 GB | 2 GB | ⚡⚡⚡⚡ | ★★☆☆ |
| `qwen3:4b` | 2.6 GB | 3 GB | ⚡⚡⚡ | ★★★☆ |
| `qwen3:8b` | 5.2 GB | 6 GB | ⚡⚡ | ★★★★ ← sweet spot |
| `qwen3:14b` | 9.3 GB | 10 GB | ⚡ | ★★★★½ |
| `qwen3:32b` | 20.5 GB | 24 GB | 🐢 | ★★★★★ |

**Apple Silicon** uses unified memory — a 32 GB M3 can run `qwen3:14b` comfortably.

If your VRAM is smaller than the model, Ollama will offload layers to RAM — it still works, just slower.

---

## Chat UI

The script starts a local web server and opens `chat.html`. Features:

- Streaming responses with live token counter
- **Thinking mode** — see Qwen3's chain-of-thought (collapsible)
- **Thinking budget** — cap reasoning tokens so it doesn't spiral (default: 1024)
- KaTeX math rendering
- Syntax-highlighted code blocks with copy button
- Multi-turn conversation history
- Model picker (all your Ollama models)

To start it manually later:

```bash
cd qwen-local
python3 -m http.server 8080
# open http://localhost:8080/chat.html
```

---

## Claude Code integration

The setup script builds a `qwen-local` Ollama model (your chosen Qwen3 with a 32k+ context window) and writes `.env.qwen-local`, which points Claude Code at it:

```bash
source .env.qwen-local && claude
```

Or inline:

```bash
ANTHROPIC_BASE_URL=http://localhost:11434 \
ANTHROPIC_AUTH_TOKEN=ollama ANTHROPIC_API_KEY= \
ANTHROPIC_MODEL=qwen-local CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 \
claude
```

**What this does:** Claude Code normally calls `api.anthropic.com`. Setting `ANTHROPIC_BASE_URL` redirects those calls to your local Ollama instance instead. `ANTHROPIC_MODEL` (plus the `ANTHROPIC_DEFAULT_*_MODEL` vars in the env file) makes every request use `qwen-local` rather than whatever Claude model your account defaults to. Requires Ollama ≥ 0.14.0 (the script handles this).

**Why a separate `qwen-local` model?** Claude Code's system prompt and tool definitions are ~15k tokens. Ollama's default context is 4k, so it silently truncates the prompt and the model answers nonsense. `qwen-local` bakes in `num_ctx 32768` (65536 with 20 GB+ VRAM).

**Honest expectations:**

| Task | qwen3:8b | qwen3:14b |
|------|----------|-----------|
| Explaining code | ✅ Great | ✅ Great |
| Writing functions | ✅ Good | ✅ Great |
| Multi-file refactors | ⚠️ Inconsistent | ✅ Good |
| Autonomous agentic tasks | ⚠️ Unreliable | ✅ Usable |

For serious agentic work, `qwen3:14b` is the minimum. `qwen3:8b` is excellent for chat and single-function tasks.

---

## Manual setup (if you skipped the script)

```bash
printf 'FROM qwen3:8b\nPARAMETER num_ctx 32768\n' > Modelfile
ollama create qwen-local -f Modelfile
```

Then use the inline env vars above.

---

## Uninstall

```bash
# 1. Restore Claude Code to Anthropic (unset the local redirect)
unset ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN ANTHROPIC_API_KEY ANTHROPIC_MODEL \
      ANTHROPIC_DEFAULT_OPUS_MODEL ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL \
      ANTHROPIC_SMALL_FAST_MODEL CLAUDE_CODE_SUBAGENT_MODEL CLAUDE_CODE_MAX_CONTEXT_TOKENS \
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC
rm -f .env.qwen-local

# 2. Remove the local model (and any old claude-* aliases from earlier versions)
ollama rm qwen-local
ollama rm claude-sonnet-4-6 claude-opus-4-5 claude-haiku-4-5 2>/dev/null

# 3. Remove the models (frees disk space)
ollama rm qwen3:8b
ollama rm qwen3:14b
```

> **Important:** step 1 must happen in every shell where you previously ran `source .env.qwen-local`. If you open a new terminal instead, those vars were never set there — just skip it. Without unsetting them, Claude Code will keep pointing at Ollama even after the aliases are deleted, and you'll get "model not found" errors.

> Note: `ANTHROPIC_API_KEY=` is blanked in the env file so a real key in your shell isn't sent to Ollama. If you normally use an API key, open a fresh terminal to go back to Anthropic.

Ollama itself: see [ollama.com/docs](https://ollama.com).

---

## Troubleshooting

**"There's an issue with the selected model (claude-…)"** — Claude Code is asking Ollama for a Claude model it doesn't have. Re-run `bash setup.sh` (older versions didn't set `ANTHROPIC_MODEL`), then `source .env.qwen-local` in the same shell. If you picked a model with `/model` inside a session, pick `qwen-local` again or restart `claude`.

**Replies are gibberish / ignore your question** — the context window is too small and the prompt is being truncated. Check `ollama ps`: the CONTEXT column for `qwen-local` should be 32768 or higher.

**Ollama install fails with "requires zstd"** — `sudo apt-get install zstd` (the script now does this for you).

**"Cannot connect to Ollama"** — run `ollama serve` in a separate terminal.

**Very slow generation** — your model is larger than your VRAM; it's offloading to RAM. Try a smaller model.

**Claude Code still uses Anthropic** — make sure `ANTHROPIC_BASE_URL` is exported in the same shell you launch `claude` from. Check with `echo $ANTHROPIC_BASE_URL`.

**WSL2 GPU not detected** — ensure you have [WSL2 with GPU support](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gpu-compute) and NVIDIA drivers installed on the Windows side.
