import sys
import torch
import numpy as np
from PIL import Image
from transformers import AutoModel, AutoProcessor
from peft import PeftModel


BASE_MODEL_ID = "openbmb/MiniCPM-o-2_6"
ADAPTER_PATH = "./MAviS/MAviS-Chat/"

if len(sys.argv) < 2:
    print("Usage: python run_image.py path/to/bird.jpg")
    sys.exit(1)

image_path = sys.argv[1]

print("Loading base model...")
base_model = AutoModel.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
    init_vision=True,
    init_audio=False,
    init_tts=False,
)

print("Loading MAviS LoRA adapter...")
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
)
model.eval()

print("Loading processor from BASE model...")
processor = AutoProcessor.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True,
)

# MiniCPM-o image processor の正規化設定を強制的に一次元へ補正
if hasattr(processor, "image_processor"):
    ip = processor.image_processor

    ip.mean = np.array(0.5, dtype=np.float32)
    ip.std = np.array(0.5, dtype=np.float32)

    # 念のため config 系も潰す
    if hasattr(ip, "norm_mean"):
        ip.norm_mean = 0.5
    if hasattr(ip, "norm_std"):
        ip.norm_std = 0.5

    print("processor class:", processor.__class__)
    print("image_processor class:", ip.__class__)
    print("mean:", ip.mean, "shape:", np.array(ip.mean).shape)
    print("std:", ip.std, "shape:", np.array(ip.std).shape)

image = Image.open(image_path).convert("RGB")

question = (
    "What species of bird is shown in this image? "
    "Describe its key physical features and possible habitat."
)

msgs = [
    {
        "role": "user",
        "content": [image, question],
    }
]

print("Running inference...")
with torch.inference_mode():
    result = model.chat(
        image=None,
        msgs=msgs,
        tokenizer=processor.tokenizer,
        processor=processor,
    )

print("\n=== MAviS-Chat output ===")
print(result)
