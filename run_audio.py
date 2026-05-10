import sys
import torch
import librosa
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel


BASE_MODEL_ID = "openbmb/MiniCPM-o-2_6"
ADAPTER_PATH = "./MAviS/MAviS-Chat/"


if len(sys.argv) < 2:
    print("Usage: python run_audio.py path/to/audio.wav")
    sys.exit(1)


audio_path = sys.argv[1]


print("Loading base model...")
base_model = AutoModel.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
    init_vision=False,
    init_audio=True,
    init_tts=False,
)


print("Loading MAviS LoRA adapter...")
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
)
model.eval()


print("Loading tokenizer from BASE model...")
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True,
)


print("Loading audio...")
audio_input, sr = librosa.load(
    audio_path,
    sr=16000,
    mono=True,
)

print("audio shape:", audio_input.shape)
print("sampling rate:", sr)


task_prompt = (
    "Please listen to the audio snippet carefully and transcribe the content. "
    "If the sound is not speech, summarize the main content of the audio."
)

msgs = [
    {
        "role": "user",
        "content": [task_prompt, audio_input],
    }
]


print("Running inference...")
with torch.inference_mode():
    result = model.chat(
        msgs=msgs,
        tokenizer=tokenizer,
        sampling=True,
        max_new_tokens=128,
        temperature=0.3,
        generate_audio=False,
    )


print("\n=== MAviS-Chat audio output ===")
print(result)
