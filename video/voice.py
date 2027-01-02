"""The voice: made up, described in words (Qwen3-TTS, free, on the graphics card). No real person's voice is copied.
python video/voice.py OUTDIR [voice number ...]   reads video/script.txt"""
import os, sys, time
import soundfile as sf, torch
from qwen_tts import Qwen3TTSModel
LINES = [x.strip() for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "script.txt")) if x.strip()]
VOICES = [
    "A veteran British television commentator at a very quiet snooker match, male, in his sixties. Hushed, low, warm and close to the microphone. Utterly deadpan, dry understatement, unhurried, never excited, crisp Received Pronunciation.",
    "An elderly English documentary narrator, male, about seventy, deadpan and mildly disappointed by everything. Calm deep voice, refined British accent, dry wit, measured pace with small pauses, no theatrics at all.",
    "A dry-humoured British woman in her fifties narrating a serious nature documentary about something ridiculous. Low, composed, deadpan voice, precise Received Pronunciation, faintly amused, steady pace.",
    "A polite robot speaking about itself. Synthetic, even, level male voice with almost no melody, every word clearly separated and precisely pronounced, slightly metallic, calm, brisk, completely deadpan. No emotion, no breathing.",
    "A small, earnest robot speaking about itself. Light, slightly high, androgynous synthetic voice, flat intonation, crisp short syllables, brisk pace, very polite and very literal, completely deadpan.",
]
if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    for i in [int(a) for a in sys.argv[2:]] or range(len(VOICES)):
        torch.manual_seed(i); t = time.time(); w, rate = m.generate_voice_design(text="\n\n".join(LINES).replace("TabPFN", "Tab P F N"), language="English", instruct=VOICES[i])   # all at once, so the voice stays the same
        sf.write("%s/voice%d.wav" % (out, i), w[0], rate); print(i, "%.1f s of speech in %.0f s" % (len(w[0]) / rate, time.time() - t), flush=True)
