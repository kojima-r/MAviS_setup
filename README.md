# MAviS-Chat 動作補助リポジトリ

このリポジトリは、[yevheniia-uv/MAviS](https://github.com/yevheniia-uv/MAviS) で公開されている **MAviS-Chat** をローカルの conda 環境で動かすための **補助スクリプト集** です。

`MAviS-Chat` 単体はフルモデルではなく、`openbmb/MiniCPM-o-2_6` をベースモデルとして使う **LoRA adapter** です。  
そのため、推論時は **ベースモデルを明示的にロードし、その上に MAviS-Chat の adapter を載せる**形にする必要があります。本リポジトリは、その典型的なロード手順と、画像／音声入力の最小推論サンプルを提供します。

## このリポジトリに含まれるもの

| ファイル | 用途 |
| --- | --- |
| `run_image.py` | 画像入力に対する MAviS-Chat の推論サンプル |
| `run_audio.py` | 音声入力に対する MAviS-Chat の推論サンプル |
| `bird.jpg`    | 画像推論の動作確認用サンプル画像 |
| `test.wav`    | 音声推論の動作確認用サンプル音声 |
| `README.md`   | 本手順書 |

`MAviS-Chat` の adapter 本体（`adapter_model.safetensors` 等）は本リポジトリには含まれていません。後述の手順で本家リポジトリから取得してください。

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

# 本リポジトリ（補助スクリプト）の取得
mkdir -p ~/BirdModel
cd ~/BirdModel
git clone <this-repo-url> MAviS
cd MAviS

# MAviS-Chat 本家リポジトリの取得（adapter 本体）
git clone https://github.com/yevheniia-uv/MAviS.git
cd MAviS/MAviS-Chat
git lfs pull
cd ../..
```

サンプル画像／音声は本リポジトリに同梱されています（`bird.jpg`, `test.wav`）。

画像推論：

```bash
cd ~/BirdModel/MAviS
conda activate mavis-chat

python run_image.py bird.jpg
```

音声推論：

```bash
cd ~/BirdModel/MAviS
conda activate mavis-chat

python run_audio.py test.wav
```

---

## 前提環境

以下のような環境を想定しています。

```text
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

追加で、MiniCPM-o 系で必要になりやすい依存も入れます（音声入力を扱う `run_audio.py` でも使います）。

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

### 4. 本リポジトリ（補助スクリプト）の取得

`run_image.py` / `run_audio.py` 等を含む本リポジトリを取得します。

```bash
sudo apt-get update
sudo apt-get install -y git-lfs wget
git lfs install

mkdir -p ~/BirdModel
cd ~/BirdModel

git clone <this-repo-url> MAviS
cd MAviS
```

> `<this-repo-url>` は本リポジトリの clone URL に置き換えてください。

---

### 5. MAviS-Chat 本家リポジトリの取得（adapter 本体）

`adapter_model.safetensors` を取得するため、`git-lfs` を使います。

本リポジトリ直下で、本家 MAviS を clone します。

```bash
cd ~/BirdModel/MAviS

git clone https://github.com/yevheniia-uv/MAviS.git
cd MAviS/MAviS-Chat

git lfs pull
```

adapter ファイルが取得できているか確認します。

```bash
ls -lh adapter_model.safetensors
```

---

### 6. サンプルデータ

動作確認用のサンプルは本リポジトリに同梱されています。

* `bird.jpg` … 画像推論用サンプル（Wikimedia Commons から取得した鳥画像）
* `test.wav` … 音声推論用サンプル

別の画像で試す場合は、たとえば以下のように追加で取得できます。

```bash
cd ~/BirdModel/MAviS
wget https://upload.wikimedia.org/wikipedia/commons/thumb/b/bc/Kolkrabe.jpg/250px-Kolkrabe.jpg -O kolkrabe.jpg
```

---

### 7. 推論の実行

#### 7.1 画像推論（`run_image.py`）

```bash
cd ~/BirdModel/MAviS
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

本来は `[0.5, 0.5, 0.5]` ですが、現状内部で 3 チャンネルに拡張されてしまうため、バグ回避のためスカラーにしています（詳細は後述の注意事項を参照）。

#### 7.2 音声推論（`run_audio.py`）

```bash
cd ~/BirdModel/MAviS
conda activate mavis-chat

python run_audio.py test.wav
```

`run_audio.py` では以下のような流れで動作します。

* base model を `init_vision=False, init_audio=True, init_tts=False` でロード
* `librosa` で 16 kHz / モノラルに統一して読み込み
* `model.chat()` に音声配列とプロンプトを渡し、テキスト応答を生成（`generate_audio=False`）

正常に進む場合、以下のようなログが出ます。

```text
Loading base model...
Loading MAviS LoRA adapter...
Loading tokenizer from BASE model...
Loading audio...
audio shape: (N,)
sampling rate: 16000
Running inference...

=== MAviS-Chat audio output ===
...
```

---

## ディレクトリ構成の例

この手順では、以下のような構成を想定しています（外側の `MAviS/` が本リポジトリ、内側の `MAviS/` が本家 MAviS リポジトリです）。

```text
~/BirdModel/
└── MAviS/                       # ← 本リポジトリ（補助スクリプト）
    ├── README.md
    ├── run_image.py
    ├── run_audio.py
    ├── bird.jpg
    ├── test.wav
    └── MAviS/                   # ← 本家 MAviS リポジトリ（git clone したもの）
        └── MAviS-Chat/
            ├── adapter_config.json
            ├── adapter_model.safetensors
            ├── tokenizer_config.json
            └── ...
```

この場合、`run_image.py` / `run_audio.py` から見た adapter の相対パスは以下になります。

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

代わりに、`run_image.py` / `run_audio.py` 内で以下のように base model を明示的にロードします。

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

なお、`run_audio.py` のように音声を扱う場合は `init_vision=False, init_audio=True` のようにロード時のフラグを切り替えます。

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

### `mean/std` の broadcast error について（画像推論）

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

### 音声入力時の注意（音声推論）

* `run_audio.py` は `librosa.load(..., sr=16000, mono=True)` で **16 kHz / モノラル** に変換してから渡しています。サンプリングレートやチャンネル数が異なる音声をそのまま渡すと、モデル側の前処理と合わずに失敗することがあります。
* 音声入力では `processor` ではなく `tokenizer` を直接渡しています（`AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)`）。
* 応答の音声合成は行わない設定にしています（`generate_audio=False`）。TTS まで使う場合は `init_tts=True` などを別途有効化してください。

---

## 実装上のポイント

* MAviS-Chat は `openbmb/MiniCPM-o-2_6` 用の LoRA adapter です。
* `adapter_config.json` は基本的に書き換えません。
* `run_image.py` / `run_audio.py` 内で base model を明示的に指定します。

```python
BASE_MODEL_ID = "openbmb/MiniCPM-o-2_6"
ADAPTER_PATH = "./MAviS/MAviS-Chat/"
```

* base model は以下で読み込みます（画像か音声かでフラグが変わります）。

```python
# 画像推論（run_image.py）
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

```python
# 音声推論（run_audio.py）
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
```

* LoRA adapter は以下で載せます。

```python
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
)
```

* 画像推論では processor を adapter path ではなく base model から読み、`model.chat()` に明示的に渡します。

```python
processor = AutoProcessor.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True,
)

result = model.chat(
    image=None,
    msgs=msgs,
    tokenizer=processor.tokenizer,
    processor=processor,
)
```

* 音声推論では tokenizer を base model から読み、音声配列を `msgs` の `content` に含めて渡します。

```python
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True,
)

msgs = [
    {"role": "user", "content": [task_prompt, audio_input]},
]

result = model.chat(
    msgs=msgs,
    tokenizer=tokenizer,
    sampling=True,
    max_new_tokens=128,
    temperature=0.3,
    generate_audio=False,
)
```

---

## ライセンス・クレジット

* 本リポジトリは、`MAviS-Chat` をローカルで動作させるための補助スクリプト集です。
* `MAviS-Chat` 本体および adapter のライセンス・引用情報は、本家リポジトリ [yevheniia-uv/MAviS](https://github.com/yevheniia-uv/MAviS) を参照してください。
* ベースモデル `openbmb/MiniCPM-o-2_6` のライセンスについては、Hugging Face 上の該当モデルカードを確認してください。
