import torchaudio as ta
import torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS


model = ChatterboxMultilingualTTS.from_pretrained(device='cpu')

text = """Aaj aakashe ektu alada lagche,
Haway jeno notun kichur aabhaash.
Cholar pothe theme daraleo bhoy nei,
Karon protita shokal notun shuru niye ashe.
Purono dukkho aste aste jhore jay,
Moner bhitor asha abar jole othe.
Choto choto swapno gulo chokhe bhore,
Nijer poth nijei abar khuje pete hoy."""

wav = model.generate(text, language_id='hi',
                     audio_prompt_path='voices\cartesia_audio_ba_slow.wav',
                     exaggeration=0.7,
                     cfg_weight=0.78,
                     temperature=0.8)

ta.save("output/output_ba_slow_in_1.wav", wav, model.sr)
