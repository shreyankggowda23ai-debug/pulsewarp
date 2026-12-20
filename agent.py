#!/usr/bin/env python3
"""PulseWarp bridge: talk to your OpenCode agent over a phone call.

Architecture (all free, no PSTN/Twilio):
  Phone browser (docs/index.html PWA) --WebRTC (encrypted media)--> this bridge
  Signaling (SDP offer/answer, call requests) via free ntfy.sh topics
  Incoming voice -> VAD endpointing -> faster-whisper (local) -> text
  Text -> `opencode run` (your local OpenCode, your subscription) -> reply
  Reply -> Piper TTS (local voice) -> spoken back on the call

Proactive calls: drop text into outbox.txt and the bridge signals the
phone app ("call-request"); when you answer, it speaks that text first.

Honesty notes: call *media* is end-to-end encrypted (WebRTC DTLS-SRTP).
The free signaling relay only carries connection setup (SDP), never audio.
This is NOT a security sandbox for the agent's tool use - same trust model
as sitting at OpenCode yourself.
"""
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
INBOX_DIR = ROOT / "inbox"
OUTBOX_FILE = ROOT / "outbox.txt"
MODEL_NAME = os.environ.get("OPENCALL_MODEL", "base")
VOICE_PATH = ROOT / "en_US-lessac-medium.onnx"
SAMPLE_RATE = 16000
SILENCE_END_S = 0.8

try:
    import numpy as np
    import av
    from aiortc import RTCPeerConnection, RTCSessionDescription, RTCIceCandidate, MediaStreamTrack
    from aiortc.contrib.media import MediaStreamError
except ImportError as e:
    print(f"Missing dependency ({e}).\nInstall with:  pip install -r requirements.txt")
    sys.exit(1)


def load_config():
    if CONFIG_PATH.exists():
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    else:
        cfg = {}
    env_topic = os.environ.get("PULSEWARP_TOPIC", "").strip()
    if env_topic:
        cfg["topic"] = env_topic  # test override: must never overwrite the real pairing topic
    if not cfg.get("topic"):
        cfg["topic"] = "pulsewarp-" + uuid.uuid4().hex[:16]
    cfg.setdefault("workdir", r"C:\Users\shrey\Documents\Default Project")
    cfg.setdefault("fake_agent", False)
    if os.environ.get("PULSEWARP_FAKE_AGENT") == "1":
        cfg["fake_agent"] = True
    if not env_topic:
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


# ---------------------------------------------------------------- STT / TTS
_whisper = None
_whisper_lock = threading.Lock()


def get_whisper():
    global _whisper
    with _whisper_lock:
        if _whisper is None:
            from faster_whisper import WhisperModel
            _whisper = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    return _whisper


def stt(samples):
    if samples is None or len(samples) == 0:
        return ""
    segs, _info = get_whisper().transcribe(samples, beam_size=1, vad_filter=True,
                                           temperature=0, condition_on_previous_text=False)
    return " ".join(s.text for s in segs).strip()


_piper_voice = None


def tts_samples(text):
    """Text -> float32 samples at 22050 Hz via local Piper voice (or zeros)."""
    global _piper_voice
    if _piper_voice is None:
        if not VOICE_PATH.exists():
            print("Piper voice missing - replies will be text-only. Run: python -m piper.download_voices en_US-lessac-medium", flush=True)
            return np.zeros(16000, dtype=np.float32)
        from piper import PiperVoice
        _piper_voice = PiperVoice.load(str(VOICE_PATH))
    chunks = []
    for chunk in _piper_voice.synthesize(text):
        arr = getattr(chunk, "audio_float_array", None)
        if arr is None:
            arr = np.frombuffer(chunk.audio_int16_array, dtype=np.int16).astype(np.float32) / 32768.0
        chunks.append(np.asarray(arr, dtype=np.float32))
    if not chunks:
        return np.zeros(16000, dtype=np.float32)
    return np.concatenate(chunks)


def resample_to(samples, src_rate, dst_rate):
    if src_rate == dst_rate or len(samples) == 0:
        return samples
    n_dst = int(round(len(samples) * dst_rate / src_rate))
    xp = np.linspace(0, len(samples) - 1, num=n_dst)
    return np.interp(xp, np.arange(len(samples)), samples).astype(np.float32)


# ---------------------------------------------------------------- agent brain
def agent_reply(text, cfg):
    """Ask the local OpenCode CLI. Returns spoken-length reply text."""
    if cfg.get("fake_agent"):
        return f"I heard you. You said: {text}"
    try:
        proc = subprocess.run(
            ["opencode", "run", "--format", "json", text],
            cwd=cfg.get("workdir") or None,
            capture_output=True, text=True, encoding="utf-8", errors="backslashreplace",
            timeout=240,
        )
    except Exception as e:
        return f"Sorry, I could not reach my coding engine just now. Error: {type(e).__name__}."
    reply = ""
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        part = (ev.get("part") or {}) if isinstance(ev, dict) else {}
        if part.get("type") == "text" and part.get("text"):
            reply = part["text"]
    if not reply:
        raw = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout or "")
        reply = raw.strip()[-1200:] or "I ran into a problem and have no detailed reply."
    reply = " ".join(reply.split())
    if len(reply) > 700:  # keep spoken replies call-sized
        cut = reply[:700]
        reply = cut[: cut.rfind(".") + 1] if "." in cut else cut
    return reply


# ---------------------------------------------------------------- audio tracks
class QueueAudioTrack(MediaStreamTrack):
    """Outbound speech track: plays queued 48 kHz samples, silence when idle."""

    kind = "audio"

    def __init__(self):
        super().__init__()
        self._queue = []
        self._time = 0

    def push_text(self, text):
        samples = tts_samples(text)
        samples48 = resample_to(samples, 22050, 48000)
        self._queue.append(samples48)
        print(f"[speak] queued {len(samples48)} samples for: {text[:60]}", flush=True)

    async def recv(self):
        chunk = np.zeros(960, dtype=np.float32)
        if self._queue:
            data = self._queue[0]
            take = min(len(data), 960)
            chunk[:take] = data[:take]
            rest = data[take:]
            if len(rest):
                self._queue[0] = rest
            else:
                self._queue.pop(0)
        frame = av.AudioFrame.from_ndarray(
            (np.clip(chunk, -1, 1) * 32767).astype(np.int16).reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = 48000
        frame.pts = self._time
        frame.time_base = av.time_base if hasattr(av, "time_base") else None
        from fractions import Fraction
        frame.time_base = Fraction(1, 48000)
        self._time += 960
        return frame


def frame_to_16k(frame):
    # proper band-limited resample via PyAV (linear interp garbles speech)
    rs = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    outs = []
    for cf in rs.resample(frame):
        a = np.asarray(cf.to_ndarray())
        if a.ndim == 2:
            a = a[0] if a.shape[0] == 1 else a.mean(axis=0)
        outs.append(a.flatten().astype(np.float32) / 32768.0)
    return np.concatenate(outs) if outs else np.zeros(0, dtype=np.float32)


# ---------------------------------------------------------------- bridge
def _make_peer():
    servers = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["turn:openrelayproject.net:80", "turn:openrelayproject.net:443",
                  "turns:openrelayproject.net:443"],
         "username": "openrelayproject", "credential": "openrelayproject"},
    ]
    try:
        from aiortc import RTCConfiguration, RTCIceServer
        return RTCPeerConnection(RTCConfiguration(
            iceServers=[RTCIceServer(urls=s["urls"], username=s.get("username"),
                                     credential=s.get("credential")) for s in servers]))
    except Exception:
        return RTCPeerConnection(iceServers=servers)


class Bridge:
    def __init__(self, cfg):
        self.cfg = cfg
        self.pc = None
        self.speak_track = QueueAudioTrack()
        self.transcripts = []          # (when, text) heard on calls
        self.pending_speak = ""        # outbox text to say at call start
        self._greeted = False
        self._loop = None
        self._audio_tasks = []
        self._pending_candidates = []   # phone candidates arrived too early: flush after remote desc
        self._remote_ready = False
        self._cand_count = 0
        self._last_offer_hash = ""
        self._last_answer_payloads = []
        self._last_offer_at = 0.0
        self._offer_parts = {}

    async def handle_offer(self, sdp, sdp_type):
        self._greeted = False
        self._remote_ready = False
        if self.pc is not None:
            try:
                await self.pc.close()
            except Exception:
                pass
        self.pc = _make_peer()
        self.pc.addTrack(self.speak_track)

        # NOTE: aiortc never emits "icecandidate" events, so bridge candidates
        # cannot trickle - they ride inline in the answer SDP (see below).

        @self.pc.on("track")
        def on_track(track):
            if track.kind == "audio":
                task = asyncio.ensure_future(self._consume(track))
                self._audio_tasks.append(task)

        @self.pc.on("iceconnectionstatechange")
        async def on_ice():
            if self.pc and self.pc.iceConnectionState == "connected" and not self._greeted:
                self._greeted = True
                txt, self.pending_speak = self.pending_speak, "PulseWarp connected. I can hear you - speak your task."
                self.speak_track.push_text(txt)

        await self.pc.setRemoteDescription(RTCSessionDescription(sdp, sdp_type))
        self._remote_ready = True
        queued, self._pending_candidates = self._pending_candidates, []
        for cand in queued:
            try:
                await self.pc.addIceCandidate(RTCIceCandidate.fromJSON(cand))
            except Exception:
                pass
        if queued:
            print(f"[signal] flushed {len(queued)} early phone candidate(s)", flush=True)
        answer = await self.pc.createAnswer()
        await self.pc.setLocalDescription(answer)
        # Candidates must be inline in this SDP (no trickle from aiortc), so
        # wait - bounded - for gathering to produce them before answering.
        for _ in range(50):
            if self.pc.iceGatheringState == "complete":
                break
            await asyncio.sleep(0.1)
        ld = self.pc.localDescription
        print(f"[call] answer SDP: {len(ld.sdp)} bytes, {ld.sdp.count('a=candidate:')} candidate(s), gather={self.pc.iceGatheringState}", flush=True)
        return {"type": ld.type, "sdp": ld.sdp}

    async def _consume(self, track):
        buffer = []
        silence = 0.0
        speech = False
        frames_seen = 0
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(track.recv(), timeout=0.5)
                    samples = frame_to_16k(frame)
                except TimeoutError:
                    samples = np.zeros(320, dtype=np.float32)  # sender silent/ended: feed silence so endpointing still fires
                frames_seen += 1
                buffer.append(samples)
                rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
                if frames_seen % 100 == 0:
                    print(f"[audio] frames={frames_seen} rms={rms:.4f} speech={speech} buffered={sum(len(b) for b in buffer)}", flush=True)
                if not speech and sum(len(b) for b in buffer) > SAMPLE_RATE * 2:
                    buffer = buffer[-50:]  # trim idle silence (bounded memory)
                if rms > 0.004:
                    speech = True
                    silence = 0.0
                elif speech:
                    silence += len(samples) / SAMPLE_RATE
                    if silence >= 1.1:
                        utterance = np.concatenate(buffer) if buffer else None
                        buffer = []
                        speech = False
                        silence = 0.0
                        if utterance is not None and len(utterance) >= SAMPLE_RATE // 2:
                            asyncio.ensure_future(self._handle_utterance(utterance))
        except MediaStreamError:
            pass
        except Exception as e:
            print("audio consume ended:", e, flush=True)
        # flush any buffered speech when the track ends (hangup mid-sentence)
        if speech and buffer:
            utterance = np.concatenate(buffer)
            if len(utterance) >= SAMPLE_RATE // 2:
                asyncio.ensure_future(self._handle_utterance(utterance))

    async def _handle_utterance(self, samples):
        peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
        if 0 < peak < 0.9:
            samples = samples * (0.9 / peak)  # AGC: quiet phone mics -> full level
        text = await asyncio.to_thread(stt, samples)
        if not text:
            return
        self.transcripts.append((time.strftime("%H:%M:%S"), text))
        INBOX_DIR.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        (INBOX_DIR / f"task-{stamp}.txt").write_text(text, encoding="utf-8")
        print(f"[heard] {text}", flush=True)
        if not self.cfg.get("fake_agent"):
            self.speak_track.push_text("Got it, working on it.")
        reply = await asyncio.to_thread(agent_reply, text, self.cfg)
        print(f"[reply] {reply[:200]}", flush=True)
        self.speak_track.push_text(reply)


# ---------------------------------------------------------------- signaling
def ntfy_publish(topic, payload):
    body = json.dumps(payload).encode("utf-8")
    if len(body) > 4000:
        # ntfy.sh converts >4096-byte POST bodies into file attachments;
        # the subscriber then gets placeholder text, not our JSON.
        print(f"[ntfy] WARNING payload is {len(body)} bytes (>4KB relay limit) - peer will not parse it", flush=True)
    for attempt, delay in enumerate([0, 5, 15]):
        if delay:
            time.sleep(delay)
        req = urllib.request.Request(
            f"https://ntfy.sh/{topic}", data=body,
            headers={"Content-Type": "text/plain", "User-Agent": "pulsewarp"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=10).read()
            return
        except Exception as e:
            print(f"ntfy publish failed (attempt {attempt + 1}, {len(body)} bytes):", e, flush=True)


def bridge_publish(topic, payload):
    """Publish a bridge-originated signal. The 'from' tag lets both sides
    ignore their own messages echoed back by the shared relay topic."""
    ntfy_publish(topic, dict(payload, **{"from": "bridge"}))


def ntfy_subscribe_loop(topic, on_message):
    """Persistent WebSocket subscription (one connection - no reconnect
    storm hammering the free relay into HTTP 429). Runs its own event loop."""
    async def _loop():
        from aiohttp import ClientSession
        try:
            from aiohttp import WSMsgType
        except ImportError:
            from aiohttp import WSMessageType as WSMsgType
        delay = 5
        while True:
            try:
                async with ClientSession() as session:
                    async with session.ws_connect(f"wss://ntfy.sh/{topic}/ws") as ws:
                        print("[ntfy] signaling connected", flush=True)
                        delay = 5
                        async for msg in ws:
                            if msg.type != WSMsgType.TEXT:
                                continue
                            try:
                                ev = json.loads(msg.data)
                            except Exception:
                                continue
                            if ev.get("event") == "message":
                                on_message(ev.get("message", ""))
            except Exception as e:
                print(f"ntfy ws retry in {delay}s:", e, flush=True)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 120)

    asyncio.run(_loop())


def outbox_watcher(cfg, bridge):
    """When outbox.txt appears: store it to speak, and signal the phone app."""
    last_seen = None
    while True:
        time.sleep(2)
        if OUTBOX_FILE.exists():
            try:
                txt = OUTBOX_FILE.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if txt and txt != last_seen:
                last_seen = txt
                bridge.pending_speak = txt
                bridge_publish(cfg["topic"], {"type": "call-request", "reason": "approval-or-update"})
                print("[outbox] queued to speak on next call:", txt[:120], flush=True)
                try:
                    OUTBOX_FILE.unlink()
                except OSError:
                    pass


async def amain(cfg):
    bridge = Bridge(cfg)
    bridge._loop = asyncio.get_running_loop()

    def on_signal(msg):
        try:
            data = json.loads(msg)
        except Exception:
            print(f"[signal] non-JSON message ignored ({len(msg)} bytes): {msg[:40]!r}", flush=True)
            return
        if not isinstance(data, dict) or data.get("from") == "bridge":
            return  # our own echo from the shared relay topic
        kind = data.get("type")
        if kind == "ping":
            print("[signal] ping -> pong", flush=True)
            bridge_publish(cfg["topic"], {"type": "pong"})
        elif kind == "candidate" and data.get("candidate"):
            bridge._cand_count += 1
            if bridge.pc is not None and bridge._remote_ready:
                pc = bridge.pc
                cand = data["candidate"]

                async def add_cand():
                    try:
                        await pc.addIceCandidate(RTCIceCandidate.fromJSON(cand))
                    except Exception:
                        pass
                asyncio.run_coroutine_threadsafe(add_cand(), bridge._loop)
                print(f"[signal] candidate #{bridge._cand_count} applied", flush=True)
            else:
                bridge._pending_candidates.append(data["candidate"])
                print(f"[signal] candidate #{bridge._cand_count} queued (remote not ready yet)", flush=True)
        elif kind == "offer" and data.get("sdp"):
            if data.get("parts"):  # chunked offer: reassemble before responding
                bridge._offer_parts[data["part"]] = data["sdp"]
                print(f"[signal] offer part {data['part'] + 1}/{data['parts']}", flush=True)
                if len(bridge._offer_parts) < data["parts"]:
                    return
                data = dict(data, sdp="".join(bridge._offer_parts[i] for i in range(data["parts"])))
                bridge._offer_parts = {}

            async def respond():
                sdp = data["sdp"]
                offer_hash = hashlib.sha256(sdp.encode()).hexdigest()
                now = time.time()
                if (offer_hash == bridge._last_offer_hash and bridge._last_answer_payloads
                        and bridge.pc is not None
                        and bridge.pc.iceConnectionState not in ("failed", "closed")
                        and now - bridge._last_offer_at < 60):
                    print("[call] duplicate offer - resending cached answer", flush=True)
                    for p in bridge._last_answer_payloads:
                        bridge_publish(cfg["topic"], dict(p))
                    return
                print(f"[call] incoming offer ({len(sdp)} bytes) - connecting", flush=True)
                ans = await bridge.handle_offer(sdp, data.get("sdpType", "offer"))
                full = ans["sdp"]
                single = {"type": "answer", "sdp": full, "sdpType": ans["type"]}
                if len(json.dumps(single).encode()) <= 4000:
                    payloads = [single]
                else:
                    # ntfy.sh turns >4096-byte messages into file attachments,
                    # so a big answer SDP is relayed in ordered chunks.
                    chunks = [full[i:i + 3000] for i in range(0, len(full), 3000)]
                    payloads = [{"type": "answer", "part": i, "parts": len(chunks),
                                 "sdpType": ans["type"], "sdp": c} for i, c in enumerate(chunks)]
                bridge._last_offer_hash = offer_hash
                bridge._last_answer_payloads = payloads
                bridge._last_offer_at = time.time()
                for p in payloads:
                    bridge_publish(cfg["topic"], p)
                print(f"[call] answer sent: {len(full)} bytes in {len(payloads)} message(s)", flush=True)
            asyncio.run_coroutine_threadsafe(respond(), bridge._loop)

    threading.Thread(target=ntfy_subscribe_loop, args=(cfg["topic"], on_signal), daemon=True).start()
    threading.Thread(target=outbox_watcher, args=(cfg, bridge), daemon=True).start()
    threading.Thread(target=get_whisper, daemon=True).start()  # preload model

    pages = "https://shreyankggowda23ai-debug.github.io/pulsewarp/"
    print("PulseWarp bridge listening.", flush=True)
    print(f"Pairing link (open on your phone): {pages}?t={cfg['topic']}", flush=True)
    print("Waiting for calls (signaling topic is secret - treat the link like a password).", flush=True)
    await asyncio.Event().wait()


def main():
    cfg = load_config()
    try:
        asyncio.run(amain(cfg))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
