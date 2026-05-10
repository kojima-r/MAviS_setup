# MAviS-Chat をローカル / conda 環境で動かす手順

この手順は、`MAviS-Chat` をローカルの conda 環境で動かすためのセットアップメモです。

`MAviS-Chat` は単体のフルモデルではなく、`openbmb/MiniCPM-o-2_6` をベースモデルとして使う LoRA adapter です。  
そのため、推論時は **ベースモデルを明示的にロードし、その上に MAviS-Chat の adapter を載せる**形にします。

---

## 最小セットアップまとめ

まずは動かすだけなら、以下を順番に実行してください。

```bash
conda create -n mavis-chat python=3.10 -y
conda activate mavis-chat

pip install --upgrade pip

pip install torch==2.6.0 torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu124

pip install \
  transformers==4.49.0 \
  peft==0.12.0 \
  accelerate \
  datasets==3.2.0 \
  tokenizers==0.21.0 \
  safetensors \
  pillow \
  numpy \
  librosa \
  soundfile \
  vector-quantize-pytorch==1.18.5 \
  vocos==0.1.0 \
  decord \
  moviepy

sudo apt-get update
sudo apt-get install -y git-lfs wget
git lfs install

mkdir -p ~/BirdModel
cd ~/BirdModel

git clone https://github.com/yevheniia-uv/MAviS.git
cd MAviS/MAviS-Chat
git lfs pull

cd ~/BirdModel

wget https://upload.wikimedia.org/wikipedia/commons/thumb/b/bc/Kolkrabe.jpg/250px-Kolkrabe.jpg -O bird.jpg
```

次に、`run_image.py` を実行します。

```bash
cd ~/BirdModel
conda activate mavis-chat

python run_image.py bird.jpg
```

---

## 前提環境

以下のような環境を想定しています。

```bash
Ubuntu 22.04 などの Linux
NVIDIA GPU
CUDA 12.x
conda / miniconda
git
git-lfs
wget
```

Python は `3.10` を使用します。

---

## セットアップ手順

### 1. conda 環境の作成

```bash
conda create -n mavis-chat python=3.10 -y
conda activate mavis-chat
```

---

### 2. PyTorch のインストール

CUDA 12.4 環境の場合は以下を実行します。

```bash
pip install --upgrade pip

pip install torch==2.6.0 torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu124
```

CUDA バージョンが異なる場合は、自分の環境に合わせて PyTorch のインストールコマンドを変更してください。

---

### 3. Transformers / PEFT などのインストール

```bash
pip install \
  transformers==4.49.0 \
  peft==0.12.0 \
  accelerate \
  datasets==3.2.0 \
  tokenizers==0.21.0 \
  safetensors \
  pillow \
  numpy
```

追加で、MiniCPM-o 系で必要になりやすい依存も入れます。

```bash
pip install \
  librosa \
  soundfile \
  vector-quantize-pytorch==1.18.5 \
  vocos==0.1.0 \
  decord \
  moviepy
```

---

### 4. MAviS リポジトリの取得

`adapter_model.safetensors` を取得するため、`git-lfs` を使います。

```bash
sudo apt-get update
sudo apt-get install -y git-lfs wget

git lfs install
```

作業ディレクトリへ移動して、リポジトリを clone します。

```bash
mkdir -p ~/BirdModel
cd ~/BirdModel

git clone https://github.com/yevheniia-uv/MAviS.git
cd MAviS/MAviS-Chat

git lfs pull
```

adapter ファイルが取得できているか確認します。

```bash
ls -lh adapter_model.safetensors
```

---

### 5. サンプル画像の取得

動作確認用に、Wikimedia Commons からサンプル画像を取得します。

```bash
cd ~/BirdModel

wget https://upload.wikimedia.org/wikipedia/commons/thumb/b/bc/Kolkrabe.jpg/250px-Kolkrabe.jpg -O bird.jpg
```

---

### 7. 推論の実行

```bash
cd ~/BirdModel
conda activate mavis-chat

python run_image.py bird.jpg
```

正常に進む場合、以下のようなログが出ます。

```text
Loading base model...
Loading MAviS LoRA adapter...
Loading processor from BASE model...
processor class: ...
image_processor class: ...
mean: 0.5 shape: ()
std: 0.5 shape: ()
Running inference...

=== MAviS-Chat output ===
...
```

`mean` と `std` の shape が以下のように `()` になっていれば、スカラーとして扱われています。

```text
mean: 0.5 shape: ()
std: 0.5 shape: ()
```
本来は[0.5, 0.5, 0.5]ですが，現状内部で３チャンネルに拡張されてしまうので，
バグ回避のためこのようにしています
---

## ディレクトリ構成の例

この手順では、以下のような構成を想定しています。

```text
~/BirdModel/
├── MAviS/
│   └── MAviS-Chat/
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       ├── tokenizer_config.json
│       └── ...
├── bird.jpg
└── run_image.py
```

この場合、`run_image.py` から見た adapter の相対パスは以下になります。

```python
ADAPTER_PATH = "./MAviS/MAviS-Chat/"
```

---

## 注意事項

### `adapter_config.json` は基本的に書き換えない

`MAviS-Chat/adapter_config.json` の中で、`base_model_name_or_path` がローカルパスになっている場合があります。

例：

```json
"base_model_name_or_path": "./image_audio_extended_full"
```

この手順では、`adapter_config.json` は基本的に書き換えません。

代わりに、`run_image.py` 内で以下のように base model を明示的にロードします。

```python
BASE_MODEL_ID = "openbmb/MiniCPM-o-2_6"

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

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
)
```

先に base model をロードしてから adapter を載せるため、通常は `adapter_config.json` の `base_model_name_or_path` を変更する必要はありません。

---

### processor は adapter 側から読まない

以下のように adapter path から processor を読むと、設定の不整合が起きる場合があります。

```python
processor = AutoProcessor.from_pretrained(
    ADAPTER_PATH,
    trust_remote_code=True,
)
```

推奨は、processor を必ず base model から読むことです。

```python
processor = AutoProcessor.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True,
)
```

---

### `transformers==4.44.2` について

MiniCPM-o-2.6 側では `transformers==4.44.2` が案内されている場合があります。

しかし、`transformers==4.44.2` にすると、環境によっては `flash_attn` が必要になり、インストールの難易度が上がります。

そのため、この手順では以下を使用します。

```bash
transformers==4.49.0
```

あわせて、モデルロード時には以下を指定します。

```python
attn_implementation="sdpa"
```

---

### `mean/std` の broadcast error について

以下のようなエラーが出る場合があります。

```text
ValueError: operands could not be broadcast together with shapes (392,504,3) (3,3)
```

これは、MiniCPM-o の image processor 内部で `mean/std` の shape が画像配列と合わなくなっていることが原因です。

この手順では、以下の workaround で回避します。

```python
ip.mean = np.array(0.5, dtype=np.float32)
ip.std = np.array(0.5, dtype=np.float32)
```

`[0.5, 0.5, 0.5]` のような配列ではなく、スカラーにしている点に注意してください。

---

## 実装上のポイント

* MAviS-Chat は `openbmb/MiniCPM-o-2_6` 用の LoRA adapter です。
* `adapter_config.json` は基本的に書き換えません。
* `run_image.py` 内で base model を明示的に指定します。

```python
BASE_MODEL_ID = "openbmb/MiniCPM-o-2_6"
ADAPTER_PATH = "./MAviS/MAviS-Chat/"
```

* base model は以下で読み込みます。

```python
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
```

* LoRA adapter は以下で載せます。

```python
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
)
```

* processor は adapter path ではなく、base model から読みます。

```python
processor = AutoProcessor.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True,
)
```

* `model.chat()` には `processor=processor` を明示的に渡します。

```python
result = model.chat(
    image=None,
    msgs=msgs,
    tokenizer=processor.tokenizer,
    processor=processor,
)
```

