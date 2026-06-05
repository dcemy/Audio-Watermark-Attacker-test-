import torch
import torchaudio
import soundfile as sf
from audioseal import AudioSeal

INPUT = "watermarked.wav"
OUTPUT = "clean_output.wav"

detector = AudioSeal.load_detector("audioseal_detector_16bits")
generator = AudioSeal.load_generator("audioseal_wm_16bits")

wm_audio, sr = torchaudio.load(INPUT)

if wm_audio.shape[0] > 1:
    wm_audio = wm_audio.mean(dim=0, keepdim=True)

wm_audio = wm_audio.unsqueeze(0)  # batch dim

with torch.no_grad():
    result, score = detector(wm_audio, sample_rate=sr)
    print(f"[BEFORE] Watermark score: {score.mean().item():.4f}")

with torch.no_grad():
    watermark_signal = generator.get_watermark(wm_audio, sr)
    clean = wm_audio - 0.9 * watermark_signal

with torch.no_grad():
    result2, score2 = detector(clean, sample_rate=sr)
    print(f"[AFTER]  Watermark score: {score2.mean().item():.4f}")

clean_np = clean.squeeze().numpy()
sf.write(OUTPUT, clean_np, sr)
print(f"Done: {OUTPUT}")