# OpenCall

**Call your PC agent from your phone browser. Talk. It listens, thinks (via
your local OpenCode), and talks back. When it needs your approval, it rings
you.** Completely free — no Twilio, no phone number, no subscription.

WebRTC voice media is end-to-end encrypted (DTLS-SRTP) between phone and PC.
The free signaling relay (ntfy.sh) only carries connection setup (SDP
offer/answer) — never your voice.

## How it works

```
Phone browser (docs/index.html)
   │  WebRTC audio (encrypted media)        signaling via ntfy.sh (free)
   ▼                                          ▲
agent.py  ── faster-whisper (local STT) ──▶ text
          ── `opencode run` (your local OpenCode) ──▶ reply text
          ── Piper TTS (local voice) ──▶ spoken back on the call
```

- **You call the agent:** tap CALL AGENT in the page → speak a task → the
  bridge transcribes, asks your local `opencode` CLI, speaks the answer.
  Transcripts land in `inbox/`; spoken replies use a local Piper voice.
- **Agent calls you:** write text to `outbox.txt` (any OpenCode session can
  do this) → bridge signals the phone app → tap ANSWER → it speaks that
  text first, then listens. This is the "I hit a problem, need approval" path.

## Setup (PC side, once)

```powershell
pip install -r requirements.txt
python -m piper.download_voices en_US-lessac-medium
python agent.py
```

On first run the agent creates `config.json` with a **secret topic** and
prints your pairing link — treat it like a password:

```
Pairing link (open on your phone): https://shreyankggowda23ai-debug.github.io/opencall/docs/?t=opencall-<secret>
```

Open that link on your phone browser → **Add to Home Screen** → tap
**CALL AGENT** → allow microphone. That's the whole setup. First call
downloads the Whisper `base` model (~140 MB) once; after that it's offline
except the free signaling relay and any model calls OpenCode itself makes.

Options (env/config): `OPENCALL_MODEL=tiny|small` for speed/accuracy,
`fake_agent: true` in config.json replies with an echo instead of calling
OpenCode (useful for testing the call path alone).

## Honest limits

- This is a **bridge**, not a second brain: replies come from your local
  OpenCode CLI per utterance (seconds, not instant-human). It speaks
  "Got it, working on it" first while the agent thinks.
- Call *media* is E2E-encrypted WebRTC; the signaling relay sees only
  connection metadata (SDP fingerprints, timing), never audio.
  The secret topic in your pairing link is the capability — don't share it.
- NAT: public STUN + a free TURN fallback are configured; very strict
  carrier NATs can still fail to connect — then both sides opening the
  page on the same Wi-Fi always works.
- Agent tool use has the same trust level as sitting at OpenCode yourself.

## License

MIT — see `LICENSE`. No accounts, no telemetry, no phone-home.
