#!/usr/bin/env python3
"""Loopback test: simulated phone peer <-> OpenCall Bridge in one process.

Feeds a TTS wav as the phone's mic track, verifies the bridge transcribes
it, and that spoken reply audio arrives back at the phone peer.
Usage: python tests/loopback_test.py <test.wav>
"""
import asyncio
import sys
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent as oc  # noqa: E402
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack  # noqa: E402
from aiortc.contrib.media import MediaStreamError  # noqa: E402
import av  # noqa: E402


def load_wav_48k(path):
    with wave.open(path, "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return oc.resample_to(a, sr, 48000)


class FileAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, samples48):
        super().__init__()
        self._samples = samples48
        self._idx = 0
        self._time = 0

    async def recv(self):
        if self._idx >= len(self._samples):
            raise MediaStreamError
        chunk = np.zeros(960, dtype=np.float32)
        take = min(960, len(self._samples) - self._idx)
        chunk[:take] = self._samples[self._idx:self._idx + take]
        self._idx += take
        frame = av.AudioFrame.from_ndarray(
            (np.clip(chunk, -1, 1) * 32767).astype(np.int16).reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = 48000
        frame.pts = self._time
        frame.time_base = Fraction(1, 48000)
        self._time += 960
        return frame


async def wait_ice(pc, timeout=10):
    for _ in range(timeout * 10):
        if pc.iceGatheringState == "complete":
            return
        await asyncio.sleep(0.1)


async def main(wav_path):
    cfg = {"topic": "loopback-test", "workdir": str(Path(__file__).resolve().parent.parent), "fake_agent": True}
    bridge = oc.Bridge(cfg)
    phone = RTCPeerConnection()
    phone.addTrack(FileAudioTrack(load_wav_48k(wav_path)))

    heard = {"frames": 0, "loud": 0}

    @phone.on("track")
    def on_track(track):
        async def consume():
            while True:
                try:
                    frame = await track.recv()
                except MediaStreamError:
                    return
                raw = frame.to_ndarray()
                arr = raw.astype(np.float32)
                if raw.dtype == np.int16:
                    arr = arr / 32768.0
                arr = arr.flatten()
                heard["frames"] += 1
                if len(arr) and np.max(np.abs(arr)) > 0.01:
                    heard["loud"] += 1
        asyncio.ensure_future(consume())

    offer = await phone.createOffer()
    await phone.setLocalDescription(offer)
    await wait_ice(phone)
    answer = await bridge.handle_offer(phone.localDescription.sdp, phone.localDescription.type)
    await phone.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))

    for _ in range(150):
        if bridge.transcripts:
            break
        await asyncio.sleep(0.2)
    if not bridge.pc:
        pass
    transcripts = [t for _when, t in bridge.transcripts]
    print("TRANSCRIPTS:", transcripts)
    for _ in range(100):
        if heard["loud"] > 5:
            break
        await asyncio.sleep(0.2)
    print(f"PHONE RECEIVED: frames={heard['frames']} loud_frames={heard['loud']}")
    # STT (incl. cold model load) may finish after the first snapshot: poll again.
    for _ in range(150):
        if bridge.transcripts:
            break
        await asyncio.sleep(0.2)
    transcripts = [t for _when, t in bridge.transcripts]
    ok = any("dictation" in t.lower() for t in transcripts) and heard["loud"] > 5
    print("LOOPBACK", "PASS" if ok else "FAIL")
    try:
        await phone.close()
    finally:
        if bridge.pc:
            await bridge.pc.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1])))
