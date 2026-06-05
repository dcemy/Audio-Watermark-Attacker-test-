import torch
import torchaudio

from audioseal import AudioSeal

detector = AudioSeal.load_detector("audioseal_detector_16bits")

def adversarial_attack(audio_tensor, steps=200, eps=0.001):
    perturb = torch.zeros_like(audio_tensor, requires_grad=True)
    optimizer = torch.optim.Adam([perturb], lr=0.0005)
    
    for step in range(steps):
        optimizer.zero_grad()
        attacked = audio_tensor + perturb
        
        result, score = detector(attacked, sample_rate=16000)
        loss = score.mean()  # Score'u sıfıra çek
        
        loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            perturb.clamp_(-eps, eps)
    
    return (audio_tensor + perturb).detach()