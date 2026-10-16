## このマニュアルの使い方

全21フェーズ・7章と最終課題を約3.5〜4.5ヶ月（平日夜1時間＋週末4〜6時間）で進め、最終的に「Latent DiT ＋ CFG ＋ Flow Matching ＋ テキスト条件付け」をゼロから自作し、画像以外のデータにも応用できる状態を目指します。環境は **Windows ＋ NVIDIA GPU ＋ uv** のローカル構成を前提とし、各Phaseの合否は自動テスト（pytest）と数値指標（FID など）で判定します。

### 章ごとの目安

| 章 | Phase | 所要時間の目安 | 計算資源 |
| --- | --- | --- | --- |
| 第0章 環境構築 | — | 1〜2時間 | Windows PC |
| 共通基盤A・B（テスト・評価・実験管理） | — | 半日（以降の全Phaseで使う） | Windows PC |
| 第1章 PyTorchと基礎構造 | 1〜5 | 2〜3週間 | CPUで可 |
| 第2章 Transformer部品 | 6〜8 | 2週間 | CPUで可（Phase 8はGPU推奨） |
| 第3章 拡散の数学（2D点群） | 9〜10 | 1〜2週間 | CPUで可 |
| 第4章 U-Net拡散 | 11〜12 | 1〜2週間 | GPU |
| 第5章 DiT | 13〜14 | 2週間 | GPU |
| 第6章 Latent・CFG・DDIM | 15〜17 | 2〜3週間 | GPU |
| 第7章 発展（現代の主流手法） | 18〜21 | 3〜4週間 | GPU |
| 最終課題 実データ PPG-DaLiA での検証 | — | 2〜3週間 | GPU |

<div id="roadmap-slot"></div>

第2章のTransformer部品は第5章と第7章のDiTで、第3章の拡散アルゴリズムは第4章以降と最終課題でそのまま再利用します。全Phaseの合否は、土台となる自動テストと評価指標で判定します。

### 各Phaseの読み方

どのPhaseも同じ5項目で書いています。上から順に読み、「クリア条件」を満たすまで次へ進まないのが原則です。

- **ゴール**：そのPhaseで何ができるようになるか（1行）
- **学ぶこと**：概念と、使うPyTorchの主要API
- **成果物**：作るファイル名（例：`src/attention.py`）。後のPhaseで部品として再利用します
- **クリア条件**：対応する `tests/test_phaseNN.py` がすべて通ること（共通基盤A）に加え、図や FID などの数値基準（共通基盤B）
- **つまずきポイント**：初学者がハマりやすい箇所と対処

各章の最後には「確認問題」（紙での導出・説明・計算）があります。テストが通っても、確認問題に答えられなければ理解は不十分です。

### 進め方の原則

1. 着手前に、そのPhaseの「クリア条件」とテストコードを読んで到達点を把握する。
2. 写経（既存コードの書き写し）は1回まで。2回目は何も見ずに書き直す。
3. 実装は `src/` に置き、`uv run pytest tests/test_phaseNN.py -v` がすべて通るまで次へ進まない。
4. GPUを使う学習は、始める前に1ステップの時間とVRAMを計測し、学習時間を見積もる（共通基盤B）。
5. 実験ごとに `experiments.md` へ設定と結果を1行で記録し、時系列課題の結果は `rppg_scoreboard.md` に記録する。
6. 章の終わりに確認問題を紙で解く。1つのPhaseに想定の2倍以上かかったら、付録Aを確認してから先へ進む。

## 第0章 環境構築（Windows + uv）

このマニュアルは Windows 11 と NVIDIA GPU を載せた手元PCで、uv が管理する仮想環境を使う前提で書いています。所要時間は1〜2時間で、最後の `uv run pytest tests/test_env.py` が通れば準備完了です。

### 前提とするPC

| 項目 | 最低 | 推奨 |
| --- | --- | --- |
| OS | Windows 10 64bit | Windows 11 64bit |
| GPU | NVIDIA RTX 3060（VRAM 8GB） | VRAM 12GB以上（RTX 3060 12GB、RTX 4070以上） |
| メモリ | 16GB | 32GB |
| 空きディスク | 30GB（データセット・チェックポイント込み） | 100GB（SSD） |

Phase 1〜10 はGPUがなくても進められます。GPUがない場合は、手順3の pyproject.toml で CUDA 版の指定を外せばCPU版が入ります。

### 手順1：NVIDIA ドライバの確認

1. NVIDIA 公式サイト（または NVIDIA App）から最新の Game Ready / Studio ドライバを入れる。
2. PowerShell で `nvidia-smi` を実行し、右上の **CUDA Version** を確認する。これは「このドライバが対応できるCUDAの上限」です。
3. 12.8 以上（13.x を含む）なら手順3の設定（cu128）をそのまま使えます。12.6〜12.7 ならドライバの更新がおすすめです。更新できない場合は `pyproject.toml` の `cu128` を3か所とも `cu126` に置き換えます。

**CUDA Toolkit と cuDNN の個別インストールは不要です。** PyTorch の CUDA 版パッケージに必要なランタイムが同梱されています。むしろ別途入れたToolkitとの混同がトラブルの原因になります。

### 手順2：必要なツールのインストール

PowerShell を開き、次を1行ずつ実行します（winget は Windows 11 に標準搭載）。

```powershell
winget install --id Git.Git -e
winget install --id Microsoft.VisualStudioCode -e
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

PowerShell を **開き直して** `uv --version` と `git --version` がどちらも表示されればOKです。

### 手順3：リポジトリの取得と依存関係のインストール

作業フォルダは **`C:\dev\dl-roadmap` のように、日本語・空白を含まず、OneDrive の同期対象外の場所** に置きます。日本語パスやOneDrive同期はデータセット読み込みやキャッシュで不具合の原因になります。

```powershell
mkdir C:\dev; cd C:\dev
git clone <このリポジトリのURL> dl-roadmap
cd dl-roadmap
uv sync
```

`uv sync` は、リポジトリに含まれる `pyproject.toml` と `uv.lock`（バージョン固定）に従って `.venv` を作り、依存関係をまとめて入れます。Python 3.12 が無ければ uv が自動で用意します。初回は数GBのダウンロードで10分前後かかります。

`pyproject.toml` の要点は次のとおりです（すでに設定済みなので書き換えは不要）。

```toml
[project]
requires-python = ">=3.12,<3.13"
dependencies = [
  "torch>=2.7", "torchvision>=0.22", "numpy", "scipy", "matplotlib", "scikit-learn",
  "tqdm", "einops", "imageio", "tensorboard",
  "torchmetrics[image]",   # FID 評価用（torch-fidelity も入る）
  "transformers",          # Phase 20 の CLIP テキストエンコーダ
]

[dependency-groups]
dev = ["pytest", "ipykernel", "ipywidgets"]

# PyTorch だけを NVIDIA CUDA 版の配布元から取得する
[tool.uv.sources]
torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32'" }]
torchvision = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32'" }]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

- `explicit = true` によって、CUDA版の配布元は torch と torchvision にだけ使われ、他のパッケージは通常の PyPI から入ります。
- 何も指定しないと Windows では **CPU版の torch が入る** ため、この設定が最重要です。
- 2026年10月時点で、Windows の cu128 配布元から入るのは torch 2.11 です。このロードマップの全Phaseはこの版で動作を確認しています。`nvidia-smi` の CUDA Version が 13.x のPCでも cu128 版はそのまま動きます。
- GPUがないPCでは `[tool.uv.sources]` と `[[tool.uv.index]]` の2ブロックを削除して `uv sync` します。
- 新しいパッケージが必要になったら `uv add パッケージ名` で追加します（`pyproject.toml` と `uv.lock` が更新されます）。

### 手順4：VS Code の設定

1. VS Code で `C:\dev\dl-roadmap` フォルダを開く。
2. 右下に出る「推奨拡張機能」の案内から「Python」「Jupyter」をインストールする。
3. インタープリタは `.vscode/settings.json` で `.venv` を既定にしてある。表示されない場合は `Ctrl+Shift+P` →「Python: Select Interpreter」→ `.\.venv\Scripts\python.exe` を選ぶ。
4. ノートブック（`.ipynb`）を開いたら、右上の「カーネルの選択」でも同じ `.venv` を選ぶ。

ターミナルでは仮想環境の有効化（`Activate.ps1`）は不要です。**すべて `uv run` を頭に付けて実行** すれば、自動的に `.venv` が使われます。有効化しようとして「スクリプトの実行が無効」と出る問題もこれで避けられます。

### 手順5：動作確認

`tests/test_env.py` は用意済みです。中身は次のとおりです。

```python
import shutil
import pytest
import torch

# nvidia-smi が無い ＝ NVIDIA ドライバが無い PC は CPU 構成として扱う
HAS_NVIDIA = shutil.which("nvidia-smi") is not None
pytestmark = pytest.mark.skipif(not HAS_NVIDIA, reason="NVIDIA GPU が見つからないため CPU 構成として扱います")

def test_torch_is_cuda_build():
    # '+cpu' なら CPU 版が入っている（pyproject.toml の [tool.uv.sources] を見直す）
    assert torch.version.cuda is not None, f"CPU版です: {torch.__version__}"

def test_gpu_available():
    assert torch.cuda.is_available(), "GPUが見えません（ドライバを確認）"
    print("GPU:", torch.cuda.get_device_name(0))

def test_autograd_on_gpu():
    x = torch.randn(1024, 1024, device="cuda", requires_grad=True)
    (x @ x.T).sum().backward()
    assert x.grad.shape == x.shape
```

```powershell
uv run pytest tests/test_env.py -v
```

3件すべて `PASSED` なら準備完了です（GPUのないPCでは3件とも `SKIPPED`）。失敗したら付録Aのトラブル対処表を確認します。
続けて `uv run pytest` で全体を流し、`failed` や `error` が出ないことを確かめます（まだ実装していない Phase は `skipped` になります）。

### Windows 固有の注意点

| 症状・場面 | 原因 | 対処 |
| --- | --- | --- |
| `.py` スクリプトで DataLoader が止まる、同じ処理が何度も走る | Windows は子プロセスを spawn 方式で起動する | 学習スクリプトの本体を `if __name__ == "__main__":` の下に置く |
| ノートブックで `num_workers>0` にすると失敗する | ノートブック内で定義した関数・クラスを子プロセスに渡せない | ノートブックでは `num_workers=0`。速度が必要な学習は `scripts/` の `.py` で実行 |
| `torch.compile` が失敗する | Windows では追加の環境整備が必要 | このロードマップでは使わない（使わなくても全Phaseを完了できる） |
| ファイル保存で文字化け | 既定の文字コードが UTF-8 でない場合がある | `open(..., encoding="utf-8")` を常に指定 |
| GPUメモリが解放されない | ノートブックのカーネルがメモリを保持し続ける | 「カーネルの再起動」を実行。`nvidia-smi` で使用量を確認 |

### フォルダ構成

探索・可視化はノートブック、長い学習は `scripts/` のスクリプト、再利用する部品は `src/`、合否判定は `tests/` に置きます。雛形・テスト・ノートブックはすべて用意済みです。

```text
C:\dev\dl-roadmap\
├── pyproject.toml / uv.lock   # 依存関係（uv.lock でバージョン固定）
├── docs\                # このマニュアル（roadmap.html と正本の roadmap.md）
├── notebooks\           # phase01_numpy.ipynb 〜 phase21_lora.ipynb、final_dalia.ipynb
├── src\                 # 自分で実装する部品（雛形から始める）
│   ├── basics.py          # Phase 1, 2
│   ├── mlp.py             # Phase 3
│   ├── cnn.py             # Phase 4
│   ├── lstm.py            # Phase 5
│   ├── attention.py       # Phase 6
│   ├── transformer.py     # Phase 7
│   ├── patch.py           # Phase 8, 13
│   ├── vit.py             # Phase 8
│   ├── diffusion.py       # Phase 9, 10, 17, 18
│   ├── unet.py            # Phase 11
│   ├── dit.py             # Phase 14, 17, 20
│   ├── vae.py             # Phase 15
│   ├── flow.py            # Phase 19
│   ├── lora.py            # Phase 21
│   ├── utils.py           # （完成済み）シード固定・チェックポイント・計測・EMA
│   ├── fid.py             # （完成済み）FID の計算
│   ├── paths.py           # （完成済み）フォルダのパス
│   ├── rppg_data.py       # （完成済み）合成データ rppg_v1
│   ├── rppg_eval.py       # （完成済み）時系列の評価関数
│   └── dalia_data.py      # （完成済み）実データ PPG-DaLiA
├── tests\               # Phaseごとの自動テスト（共通基盤A）
├── scripts\             # データ準備、FID の動作確認、長い学習の雛形（train_template.py）
├── experiments.md       # 実験記録
├── rppg_scoreboard.md   # 時系列トラックのスコアボード
├── data\                # データセット（自動ダウンロード）
├── runs\                # TensorBoard ログ
├── checkpoints\         # 学習途中の保存
└── outputs\             # 図・GIF・評価値
```

各ノートブックの先頭には「共通セットアップ」のセルがあり、次のことをまとめて行います。ノートブックを開いたら最初に実行します。

- 作業フォルダをリポジトリ直下に移し、`src` を読み込めるようにする（`from src.attention import MultiHeadAttention` のように書ける）
- `%autoreload 2` を有効にする（`src/` を編集すると、カーネルを再起動しなくても読み直される）
- グラフの日本語が文字化けしないようにフォントを設定し、シードを固定して `device` を用意する

### 共通の再現性設定（`src/utils.py`）

`src/utils.py` は完成済みです。シード固定とデバイス選択は次のとおりです。

```python
import random, numpy as np, torch

def seed_everything(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

## 準備編：数学の前提とデバッグの鉄則

数学は「全部を先に学ぶ」のではなく、下表の「初めて必要になるPhase」の直前に該当項目だけ復習すれば十分です。ただし表の3分野からは逃げないこと。ここを曖昧にすると第3章以降で必ず止まります。

### 必要な数学と、初めて使うPhase

| 分野 | 項目 | 初めて必要になるPhase | どこで効くか |
| --- | --- | --- | --- |
| 線形代数 | 行列積、転置、次元の読み方 | Phase 1 | すべてのShape計算 |
| 線形代数 | ブロードキャスト | Phase 2 | バイアス加算、時間埋め込みの加算 |
| 微積分 | 連鎖律（チェーンルール） | Phase 2 | `backward()` の中身 |
| 線形代数 | QKᵀ と (B, L, D) の変形 | Phase 6 | Attention |
| 確率・統計 | ガウス分布、平均と分散、独立なガウスの和 | Phase 9 | 順方向ノイズ付加 |
| 確率・統計 | 再パラメータ化トリック | Phase 9 / 15 | q\_sample、VAE |
| 確率・統計 | KLダイバージェンス | Phase 15 | VAEの損失 |

再パラメータ化トリックは、拡散モデルとVAEの両方の土台になる式です。

```latex
z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
```

乱数 ε をネットワークの外に出すことで、μ と σ に勾配が流れるようになります。

### デバッグの鉄則

1. **ダミー順伝播テスト**：学習ループを書く前に、必ずダミー入力でShapeを確認する。
2. **1バッチ過学習テスト**：同じ1バッチだけを数百回学習させ、Lossがほぼ0まで下がるか確かめる。下がらなければモデルか損失関数のバグです。
3. **Shapeをコメントで書く**：各行の右に `# (B, N, D)` のようにテンソルの形を書く習慣をつける。
4. **小さく始める**：最初は画像サイズ・層数・ステップ数を最小にして、全体が1周回ることを優先する。

```python
model = MyModel().to(device)
x = torch.randn(2, 1, 28, 28, device=device)   # (B, C, H, W)
t = torch.randint(0, 1000, (2,), device=device) # 拡散モデルの場合
out = model(x, t)
print(out.shape)  # 入力と同じ (2, 1, 28, 28) になるか
```

### 学習率とメモリ不足（OOM）の目安

| 対象 | 最適化手法 | 学習率の基準 |
| --- | --- | --- |
| 分類・時系列（Phase 3〜8） | Adam | 1e-3 |
| 拡散モデル（Phase 10以降） | AdamW | 1e-4 |
| VAE（Phase 15） | Adam | 1e-3 |

- `CUDA out of memory` が出たら、コードを疑う前に **バッチサイズを半分** にし、次に **画像解像度を半分** にする。
- 推論・可視化のコードは必ず `with torch.no_grad():` で囲む。囲み忘れはOOMの典型原因です。
- Phase 12 以降は bfloat16 の混合精度（`torch.autocast`）で、速度とメモリを改善できる（RTX 30 系以降が対応。使い方は共通基盤B）。

## 共通基盤A：雛形コードと自動テスト

クリア条件は「目視」ではなく、**Phaseごとのテストがすべて通ること** で判定します。各Phaseでは、まず関数の入出力（雛形）を決め、テストを書き写し、テストが緑になるまで実装します。主観に頼らず、詰まった箇所もテスト名で特定できます。

### 1Phaseの作業の流れ

1. `src/` の雛形を読む：関数名・引数・戻り値の Shape だけが書かれ、本体は `raise NotImplementedError` になっている（用意済み）。
2. 対応する `tests/test_phaseNN.py` を読み、何が確かめられるかを把握する（用意済み）。
3. `uv run pytest tests/test_phaseNN.py -v` を実行し、すべて `FAILED` になることを確認する（テスト自体が動いている証拠）。
4. 1つずつ実装し、すべて `PASSED` にする。
5. 学習が必要なPhaseは、ノートブックで学習してチェックポイントを `checkpoints/` に保存し、`slow` 印のテストで性能を判定する。
6. 最後に `uv run pytest -m "not slow"` で、過去Phaseのテストも含めて壊していないことを確認する。

テストファイルを指定せずに全体を実行したときは、まだ実装していない関数のテストは `FAILED` ではなく `SKIPPED`（未実装）と表示されます（`tests/conftest.py` の設定）。これにより、全体実行では「着手済みの Phase を壊していないか」だけを確認できます。ファイルを指定して実行すると、未実装は従来どおり `FAILED` になります。

雛形の例（`src/attention.py`）：

```python
import torch
import torch.nn as nn

def scaled_dot_product_attention(q, k, v, mask=None):
    """q, k, v: (B, h, L, d)。mask: (L, L) の bool、True の位置だけ参照する。
    戻り値: (出力 (B, h, L, d), Attention重み (B, h, L, L))"""
    raise NotImplementedError

class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, D) -> (B, L, D)
        raise NotImplementedError
```

### Phase別テスト対応表

各テストファイルが確かめる内容です。`slow` は学習済みチェックポイントを使う性能テストで、学習後に実行します。

| Phase | テストファイル | 対象（`src/`） | 主な確認内容 | 印 |
| --- | --- | --- | --- | --- |
| 0 | test\_env.py | — | CUDA版torch、GPU認識、GPU上の逆伝播（NVIDIA GPU が無いPCでは SKIP） | |
| 1 | test\_phase01.py | basics.py | (N, D) → (B, C, H, W) → (B, H, W, C) の変形が `np.moveaxis` と一致、時系列の窓分割 |  |
| 2 | test\_phase02.py | basics.py | y = x²、y = sin(x²) の `.grad` が手計算の式と一致 |  |
| 3 | test\_phase03.py | mlp.py | make\_moons で学習後のテスト精度 0.95 以上 |  |
| 4 | test\_phase04.py | cnn.py | 出力 Shape (B, 10)・(B, 3)、保存済みCNN（`checkpoints/phase04_cnn.pt`）のMNISTテスト精度 0.95 以上 | slow |
| 5 | test\_phase05.py | lstm.py | 出力 Shape、`batch_first=True`、保存済みLSTM（`checkpoints/phase05_lstm.pt`）の予測MSEが 0.01 未満 | slow |
| 6 | test\_phase06.py | attention.py | 標準実装と出力一致、重みの行和が1、マスク位置の重みが0、全パラメータに勾配、層の名前（q\_proj など） |  |
| 7 | test\_phase07.py | transformer.py | Block を重ねてもShape不変、sinusoidal の t=0 行が sin=0・cos=1、Pre-LN |  |
| 8 | test\_phase08.py | patch.py, vit.py | patchify の Shape (B, 49, 16)、ViT出力 (B, 10)、1D ViT出力 (B, 3) |  |
| 9〜10 | test\_phase09\_10.py | diffusion.py | ᾱ\_t の単調減少、q\_sample の平均と分散、理想モデルで逆過程が x₀ に戻る |  |
| 11 | test\_phase11.py | unet.py | U-Net の入出力Shape一致、パラメータ数、t が違えば出力が変わる、1D U-Net |  |
| 12 | test\_phase12.py | — | `save_metric("phase12_fid", fid)` で記録した FID が 20 以下（共通基盤B） | slow |
| 13〜14 | test\_phase13\_14.py | patch.py, dit.py | patchify↔unpatchify の完全一致（1D 含む）、初期状態で DiT Block が恒等写像、DiT出力がゼロ |  |
| 15 | test\_phase15.py | vae.py | 再パラメータ化の平均・分散、μ=0・logσ²=0 で KL=0、潜在の Shape |  |
| 16 | test\_phase16.py | — | `checkpoints/phase16_latents.pt` のスケーリング後の潜在の標準偏差が 0.8〜1.2 | slow |
| 17 | test\_phase17.py | diffusion.py, dit.py | w=0 で条件なし予測、w=1 で条件付き予測と一致、DDIM が決定論的で理想モデルなら x₀ に戻る |  |
| 18 | test\_phase18.py | diffusion.py | cosine の ᾱ\_t が単調減少、v から x₀ と ε を正しく復元できる |  |
| 19 | test\_phase19.py | flow.py | 補間の両端が x₀ とノイズに一致、理想速度でEulerサンプラーが x₀ に戻る |  |
| 20 | test\_phase20.py | dit.py | Cross-Attention の出力Shape、テキストを変えると出力が変わる、バッチ間で混ざらない |  |
| 21 | test\_phase21.py | lora.py | LoRA 適用直後は元の層と出力一致、学習可能パラメータ数 = r × (入力 + 出力)、merge 後も出力一致 |  |
| 時系列 | test\_rppg\_data.py | rppg\_data.py | 同じシードで同じデータ、各クラス2,000本、正解脈波の心拍推定が ±3 bpm 以内 |  |
| 時系列 | test\_dalia\_data.py | dalia\_data.py | 窓とラベルの数が一致、被験者の重複なし、座位で基準線の誤差が小さい（データ準備前は SKIP） |  |

### 共通設定（`tests/conftest.py`）

用意済みの `conftest.py` は、次の内容に「全体実行では未実装を SKIP にする」設定を加えたものです。

```python
import pytest, torch

@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)  # どのテストも同じ乱数で始める

def pytest_collection_modifyitems(config, items):
    if not torch.cuda.is_available():
        skip = pytest.mark.skip(reason="GPUなし")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip)
```

### テストコード例1：Attention（`tests/test_phase06.py`）

```python
import torch, torch.nn.functional as F
from src.attention import scaled_dot_product_attention, MultiHeadAttention

def test_matches_pytorch_reference():
    q, k, v = (torch.randn(2, 4, 10, 16) for _ in range(3))
    out, w = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5)
    assert w.shape == (2, 4, 10, 10)
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 10), atol=1e-5)

def test_mask_blocks_future():
    q, k, v = (torch.randn(1, 1, 5, 8) for _ in range(3))
    mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    _, w = scaled_dot_product_attention(q, k, v, mask=mask)
    assert torch.all(w[..., ~mask] == 0)

def test_mha_shape_and_grad():
    mha = MultiHeadAttention(dim=64, num_heads=4)
    x = torch.randn(2, 10, 64)
    y = mha(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert all(p.grad is not None for p in mha.parameters())
```

### テストコード例2：拡散の順方向・逆方向（`tests/test_phase09_10.py`）

逆過程は「正解のノイズを返す理想のモデル（oracle）」で検証します。サンプラーの式が正しければ、学習をしなくても x₀ に戻ります。式の係数ミスを学習前に発見できるのが利点です。

```python
import torch
from src.diffusion import make_linear_schedule, q_sample, p_sample_loop

T = 1000

def test_schedule():
    ab = make_linear_schedule(T)["alpha_bars"]
    assert ab.shape == (T,)
    assert torch.all(ab[1:] < ab[:-1])
    assert ab[0] > 0.999 and ab[-1] < 1e-3

def test_q_sample_statistics():
    s = make_linear_schedule(T)
    x0 = torch.full((20000, 2), 0.5)
    t = torch.full((20000,), 300, dtype=torch.long)
    xt = q_sample(x0, t, torch.randn_like(x0), s)
    ab = s["alpha_bars"][300]
    assert torch.allclose(xt.mean(0), ab.sqrt() * 0.5 * torch.ones(2), atol=0.02)
    assert torch.allclose(xt.var(0), (1 - ab) * torch.ones(2), atol=0.03)

def test_reverse_with_oracle_recovers_x0():
    s = make_linear_schedule(T)
    ab = s["alpha_bars"]
    x0 = torch.tensor([[0.3, -0.7]])
    def oracle(x, t):  # 正解ノイズを返す理想のモデル
        a = ab[t].view(-1, 1)
        return (x - a.sqrt() * x0) / (1 - a).sqrt()
    out = p_sample_loop(oracle, (1, 2), s)
    assert torch.allclose(out, x0, atol=0.05)
```

`src/diffusion.py` の関数の約束（以降のPhaseもこの形で統一）：

- `make_linear_schedule(T)` → `{"betas", "alphas", "alpha_bars"}` の辞書（各 Shape (T,)）
- `q_sample(x0, t, noise, sched)` → x\_t（t は (B,) の long、0〜T−1）
- `p_sample_loop(model, shape, sched, device="cpu")` → 生成結果。`model(x, t)` がノイズを返す

### テストコード例3：Unpatchify と AdaLN-Zero（`tests/test_phase13_14.py`）

```python
import torch
from src.patch import patchify, unpatchify
from src.dit import DiTBlock, DiT

def test_roundtrip_is_exact():
    x = torch.randn(4, 3, 32, 32)
    p = patchify(x, patch=4)                      # (B, N, p*p*C)
    assert p.shape == (4, 64, 48)
    assert torch.equal(unpatchify(p, patch=4, channels=3, size=32), x)

def test_first_patch_is_top_left():
    x = torch.arange(64, dtype=torch.float).view(1, 1, 8, 8)
    assert torch.equal(patchify(x, patch=4)[0, 0], x[0, 0, :4, :4].reshape(-1))

def test_block_is_identity_at_init():             # ゲート α のゼロ初期化
    blk = DiTBlock(dim=128, num_heads=4)
    x, c = torch.randn(2, 64, 128), torch.randn(2, 128)
    assert torch.allclose(blk(x, c), x)

def test_dit_output_is_zero_at_init():             # 最終層のゼロ初期化
    model = DiT(img_size=32, patch=4, in_ch=3, dim=128, depth=4, num_heads=4)
    x, t = torch.randn(2, 3, 32, 32), torch.randint(0, 1000, (2,))
    y = model(x, t)
    assert y.shape == x.shape and torch.all(y == 0)
```

その他のPhaseのテストも、対応表の「主な確認内容」をそのまま `assert` に書き下したものが `tests/` に用意されています。実装の前にテストを読み、何を満たせばよいかを把握してください。余裕があれば、自分でテストを1つ追加してみることも仕様を理解する良い練習になります。

## 共通基盤B：評価指標・計算資源・実験管理

生成モデルの品質は FID（Fréchet Inception Distance、低いほど本物の画像に近い）で数値化し、学習時間とVRAMは毎回実測して記録します。数値で比べられれば、「設定を変えて良くなったのか」を感覚ではなく事実で判断できます。

### 1. FID の計算（`src/fid.py`）

`torchmetrics` の実装を使います（`src/fid.py` に用意済み）。初回だけ Inception の重みを自動ダウンロードします。Phase 12 の前に `uv run python scripts/eval_fid.py` を実行すると、MNIST の訓練画像とテスト画像の FID（本物どうしなので小さい値）を測り、計算環境が動くことを確かめられます。

```python
import torch
from torchmetrics.image.fid import FrechetInceptionDistance

def to_rgb01(x):  # [-1, 1] → [0, 1]、1チャンネルなら3チャンネルに複製
    x = ((x + 1) / 2).clamp(0, 1)
    return x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x

@torch.no_grad()
def compute_fid(real_loader, sample_fn, n=10_000, batch=250, device="cuda"):
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    seen = 0
    for x, _ in real_loader:                       # 本物（テストデータ）
        fid.update(to_rgb01(x).to(device), real=True)
        seen += len(x)
        if seen >= n:
            break
    for _ in range(n // batch):                    # 生成画像
        fid.update(to_rgb01(sample_fn(batch)).to(device), real=False)
    return fid.compute().item()
```

- FIDは **枚数で値が変わります**。比較は必ず同じ枚数（標準は10,000枚）で行います。試行錯誤中は2,000枚で速く測り、節目だけ10,000枚で測る運用が現実的です。
- DDPM の 1,000 ステップで 10,000 枚を生成すると、RTX 4060 Laptop（8GB）で bf16 を使っても約1.5時間かかります（MNIST の U-Net の場合。DiT ではさらに長い）。生成は `torch.autocast` で囲み、夜間などにまとめて実行します。Phase 17 の DDIM（50ステップ）以降は同じ枚数を数分で生成できます。
- 生成は必ず EMA の重みで行います。
- 測った値は `from src.utils import save_metric; save_metric("phase12_fid", fid)` のように記録します。`slow` 印のテスト（Phase 12）はこの値で合否を判定します。
- 論文の値とは計算条件（枚数・実装・前処理）が違うため、直接比較しません。比べる相手は「自分の前回の値」です。

### 2. Phase別の評価方法と合格の目安

目安は小規模モデル・短時間学習を前提とした **概算** です。初回の値を記録し、改善できたかを見ることを優先します。

| Phase | 評価方法 | 合格の目安（概算） |
| --- | --- | --- |
| 12 U-Net × MNIST | FID（10,000枚、テストデータと比較） | 20 以下 |
| 14 DiT × CIFAR-10 | FID（10,000枚） | 100 を切る（理想は 60 以下） |
| 15 VAE | 再構成画像の FID と MSE | Phase 16 の「品質の下限」として記録 |
| 16 Latent DiT | FID と、1エポックあたりの学習時間 | Phase 15 の再構成FIDとの差が小さく、学習時間が Phase 14 より短い |
| 17 CFG | w ごとの FID とクラス一致率 | w を上げると一致率が上がり、FID が途中から悪化する曲線が描ける |
| 18〜19 | 同じモデル・同じステップ数で FID を比較 | 少ないサンプリングステップで Phase 17 と同等以上 |

**クラス一致率** は、生成画像を別途学習した分類器（MNIST なら Phase 4 の CNN、CIFAR-10 なら精度80%程度の小さなCNN）に判定させ、指定クラスと一致した割合です。Phase 17 では w = 0, 1, 1.5, 2, 3, 5, 7 で FID とクラス一致率を測り、横軸 w の折れ線グラフにまとめます。「指示への忠実さ」と「多様性・自然さ」のトレードオフが目で確認できます。

### 3. 推奨モデル設定と所要時間の目安

RTX 3060 12GB・bf16 混合精度での **概算** です。GPUにより2〜3倍前後します。最初の1回は必ず下の計測コードで自分の環境の値を取り、表を書き換えてください。

| Phase | 推奨設定 | バッチ | 学習量 | VRAM目安 | 時間目安 |
| --- | --- | --- | --- | --- | --- |
| 12 U-Net × MNIST | 基本ch 64、倍率 (1, 2, 2, 2)、各段 ResBlock×2 | 128 | 20エポック | 3GB前後 | 30分〜1時間 |
| 14 DiT × MNIST（動作確認） | D=256、深さ8、ヘッド4、パッチ4 | 128 | 2万ステップ | 3GB前後 | 30分前後 |
| 14 DiT × CIFAR-10 | D=384、深さ12、ヘッド6、パッチ4（64トークン） | 128 | 10万ステップ | 6GB前後 | 3〜6時間 |
| 15 畳み込みVAE | 32×32×3 → 8×8×4 | 128 | 30エポック | 3GB前後 | 30分〜1時間 |
| 16 Latent DiT | Phase 14 と同じ、パッチ2（16トークン） | 256 | 10万ステップ | 4GB前後 | 1〜2時間 |
| 17 条件付き＋CFG | Phase 16 ＋ クラス埋め込み | 256 | 10万ステップ | 4GB前後 | 1〜2時間 |
| 19 Flow Matching | Phase 17 と同じモデル | 256 | 10万ステップ | 4GB前後 | 1〜2時間 |
| 20 テキスト条件 | Phase 17 ＋ Cross-Attention | 256 | 10万ステップ | 5GB前後 | 2〜3時間 |
| 21 LoRA 微調整 | r=8、Attention の Q・V に適用 | 64 | 5,000ステップ | 3GB前後 | 10〜20分 |

混合精度は RTX 30 系以降なら bfloat16 を使い、`GradScaler` は不要です。

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = F.mse_loss(model(xt, t), eps)
loss.backward()
```

1ステップの時間とピークVRAMの計測（学習前に必ず実行）：

```python
import time, torch

def measure(step_fn, n=50):
    step_fn()                                   # 初回は準備処理が入るので除外
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(n):
        step_fn()
    torch.cuda.synchronize()
    sec = (time.perf_counter() - t0) / n
    gb = torch.cuda.max_memory_allocated() / 2**30
    print(f"{sec*1000:.1f} ms/step, peak {gb:.2f} GB")
    return sec, gb
```

`ms/step × 総ステップ数` で学習時間を見積もり、VRAMが上限の8割を超えるならバッチを下げます。

### 4. 実験管理：TensorBoard とチェックポイント

実験名は `phase14_D384_L12_bs128_lr1e-4` のように設定を含めます。後から見て、何を変えた実験かが分かるようにするためです。

```python
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

writer = SummaryWriter("runs/phase14_D384_L12_bs128_lr1e-4")
writer.add_scalar("train/loss", loss.item(), step)
if step % 5000 == 0:
    imgs = (sample_fn(64) + 1) / 2
    writer.add_image("samples", make_grid(imgs, nrow=8), step)
```

長い学習は `scripts/train_template.py` をコピーして .py で実行します（`__main__` ガード・チェックポイントからの再開・TensorBoard への記録・bf16 混合精度を組み込み済み）。PowerShell で `uv run tensorboard --logdir runs` を実行し、ブラウザで http://localhost:6006 を開きます。

チェックポイントの保存と再開（`src/utils.py` に用意済み。`ema` と `opt` は省略可）。一時ファイルに書いてから置き換えるので、保存中に止まっても前回分が壊れません。

```python
import os, torch

def save_ckpt(path, step, model, ema, opt):
    tmp = path + ".tmp"
    torch.save({"step": step, "model": model.state_dict(),
                "ema": ema.state_dict(), "opt": opt.state_dict()}, tmp)
    os.replace(tmp, path)

def load_ckpt(path, model, ema, opt, device):
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"])
    return ck["step"]  # この次のステップから再開する
```

実験ごとに1行、`experiments.md` に記録を残します。

| 日付 | Phase | 設定の要点 | ステップ数 | ms/step | ピークVRAM | FID | メモ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 例：10/20 | 14 | D384 L12 bs128 lr1e-4 | 100k | 150 | 5.8GB | 72 | EMA 0.9999 で改善 |

## 時系列トラック（裏のメインテーマ）：rPPG 脈波の復元と生成

画像の本編と並行して、**同じ時系列データ（合成の `rppg_v1` と実データの PPG-DaLiA）を全Phaseで使い回す** 課題を解きます。題材は、体の動きで汚れた脈波です。前半（Phase 1〜16）は正解の波形が分かる合成データ rppg\_v1 で仕組みを確かめ、後半（Phase 17〜21）と最終課題は公開の実データ PPG-DaLiA で勝負します。体動や照明の変化で汚れた脈波から、きれいな脈波を復元すること、そして脈波そのものを生成することを目標にします。データを固定するので、分類→復元→生成とモデルが進化するたびに、性能がどう変わるかを1枚のスコアボードで比較できます。

> **コラム：rPPG とは**
>
> 心臓が拍動するたびに顔の皮膚の血液量がわずかに変わり、カメラ映像の色（主に緑成分）がごく小さく揺れます。この揺れを時系列として取り出したものが rPPG（remote photoplethysmography）です。指先の脈波計（接触式 PPG）と同じ形の波形が理想ですが、実際には頭の動きや照明の変化がその何倍もの大きさで重なります。車室内のドライバーモニタリングでは、走行中の振動や対向車・街灯の光が避けられないため、「汚れた信号からどこまで正しい脈波を取り戻せるか」が実用上の中心課題になります。

### 共通データ rppg\_v1：rPPG 脈波＋体動ノイズ

生理学的な成り立ちに沿って合成した信号を使います。きれいな脈波（正解）、心拍数、呼吸数、ノイズの種類がすべて分かっているため、復元や生成の結果が「正しいか」を数値で検証できます。

- **形式**：観測信号 `X` が (N, 2, L) = (6000, 2, 256)、正解の脈波 `Y` が (6000, 1, 256)。後半で使う実データ PPG-DaLiA の心拍数の正解（8秒ごと）に合わせて 32 Hz、長さ 256 点（ちょうど 8 秒）。
  - チャンネル0：観測された rPPG（脈波＋ノイズ）
  - チャンネル1：顔追跡から得られる頭の動き（体動の参照信号）
- **脈波の形**：1拍を「収縮期の山」と「拡張期の小さな山」の2つのガウス山で表す。2つの山の間にできるくぼみ（重複切痕）が脈波らしさの目印になる。
- **生理学的な変調**：心拍数 50〜110 bpm、呼吸 0.15〜0.35 Hz（9〜21 回/分）。呼吸によって、心拍が吸気で速まる揺らぎ（呼吸性洞性不整脈、±3 bpm）、振幅の変化、基線の揺れが生じる。
- **ノイズの種類（クラス）**：各 2,000 本。心拍数の分布はどのクラスも同じなので、**心拍数ではクラスを見分けられない**。
  - 0 = 静止：小さなセンサ雑音だけ
  - 1 = 頭部の動き：ゆっくりした揺れと突発的な動き。チャンネル1の動きと連動する
  - 2 = 照明変化：街灯やトンネルを通過するときのような周期的な明るさの変化。頭は動かない
- **固定ルール**：シード0で一度だけ生成して `data/rppg/rppg_v1.pt` に保存し、以後は作り直さない（作り直すと比較が無意味になる）。変更したくなったら `rppg_v2` として別に作る。

```python
# src/rppg_data.py
import numpy as np, torch

FS, L = 32, 256

def smooth(x, sigma):
    k = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
    return np.convolve(x, k / k.sum(), mode="same")

def pulse_shape(phase):
    """1拍の形。phase は拍の中の位置（0〜1）"""
    systolic = np.exp(-((phase - 0.18) ** 2) / (2 * 0.06 ** 2))
    diastolic = 0.45 * np.exp(-((phase - 0.45) ** 2) / (2 * 0.09 ** 2))
    return systolic + diastolic

def make_sample(cls, rng):
    t = np.arange(L) / FS
    hr, rr = rng.uniform(50, 110), rng.uniform(0.15, 0.35)
    resp = np.sin(2 * np.pi * rr * t + rng.uniform(0, 2 * np.pi))
    inst_hr = hr + 3 * resp                               # 呼吸性洞性不整脈
    phase = (np.cumsum(inst_hr / 60 / FS) + rng.uniform()) % 1
    clean = pulse_shape(phase) * (1 + 0.1 * resp) + 0.15 * resp  # 振幅変調と基線の揺れ
    motion = 0.02 * rng.standard_normal(L)
    noise = 0.05 * rng.standard_normal(L)                 # センサ雑音
    if cls == 1:                                          # 頭部の動き
        sway = smooth(rng.standard_normal(L), 12) * 6
        jerks = np.zeros(L)
        jerks[rng.integers(0, L, rng.integers(1, 4))] = rng.choice([-1, 1], 3)[:1] * rng.uniform(2, 4)
        motion = sway + smooth(jerks, 2) * 4
        noise += rng.uniform(0.6, 1.2) * motion
    elif cls == 2:                                        # 照明変化
        period = rng.uniform(1.0, 3.0)
        light = (np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi)) > 0.6).astype(float)
        noise += rng.uniform(0.8, 1.5) * smooth(light, 2)
    noisy = clean + noise
    x = np.stack([noisy, motion]).astype(np.float32)
    return x, clean[None].astype(np.float32), {"cls": cls, "hr": hr, "rr": rr}

def build_rppg_v1(path="data/rppg/rppg_v1.pt", n_per_class=2000, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys, metas = [], [], []
    for cls in range(3):
        for _ in range(n_per_class):
            x, y, m = make_sample(cls, rng)
            xs.append(x); ys.append(y); metas.append(m)
    perm = rng.permutation(len(xs))
    X, Y = torch.tensor(np.stack(xs))[perm], torch.tensor(np.stack(ys))[perm]
    meta = {k: torch.tensor([metas[i][k] for i in perm]) for k in ("cls", "hr", "rr")}
    n_test = len(X) // 5
    torch.save({"X": X, "Y": Y, **meta, "n_test": n_test,
                "x_mean": X[n_test:].mean(dim=(0, 2), keepdim=True), "x_std": X[n_test:].std(dim=(0, 2), keepdim=True),
                "y_mean": Y[n_test:].mean(), "y_std": Y[n_test:].std()}, path)
```

- 先頭の `n_test`（1,200本）がテスト、残り4,800本が訓練です。統計量は訓練データだけで計算しています。
- モデルには `(X - x_mean) / x_std`、`(Y - y_mean) / y_std` で標準化した値を入れ、評価の前に元の単位へ戻します。
- `build_rppg_v1()` は保存済みのファイルがあれば作り直しません。`load_rppg_v1()` で読み込み、`split()` で訓練とテストに分け、`normalize_x()`・`normalize_y()`・`denormalize_y()` で標準化と復元を行います（いずれも `src/rppg_data.py` に用意済み）。
- `tests/test_rppg_data.py` で、(1) 同じシードなら完全に同じデータになる、(2) 各クラス2,000本、(3) 正解の脈波 `Y` に `estimate_hr`（下記）をかけると正解の心拍数と ±3 bpm 以内で一致する（95%以上の信号で）、を確認します。

### 共通評価関数（`src/rppg_eval.py`）

復元・生成系のPhaseはすべて、次の同じ関数で評価します（用意済み）。`src/rppg_eval.py` には、このほか基準線の `bandpass`、3指標をまとめて計算する `restoration_metrics`、識別スコアの `discriminative_score`、山の高さの比の `peak_height_ratio` も入っています。

```python
import numpy as np
from scipy.signal import welch
FS = 32

def estimate_hr(x, nfft=2048):
    """脈波 (L,) のスペクトルの山から心拍数 [bpm] を推定（0.7〜3.0 Hz の範囲）"""
    x = (x - x.mean()) * np.hanning(len(x))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    p = np.abs(np.fft.rfft(x, nfft)) ** 2
    band = (f >= 0.7) & (f <= 3.0)
    return float(60 * f[band][p[band].argmax()])

def hr_mae(pred, true_hr):
    """(N, L) の脈波群から推定した心拍数と正解との平均絶対誤差 [bpm]"""
    return float(np.mean([abs(estimate_hr(p) - h) for p, h in zip(pred, true_hr)]))

def pulse_snr(x, hr, nfft=2048):
    """心拍の基本周波数と2倍音の周りの電力 ÷ それ以外の電力 [dB]（大きいほど脈波がきれい）"""
    f = np.fft.rfftfreq(nfft, 1 / FS)
    p = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), nfft)) ** 2
    f0 = hr / 60
    sig = (np.abs(f - f0) < 0.1) | (np.abs(f - 2 * f0) < 0.2)
    band = (f >= 0.5) & (f <= 4.0)
    return float(10 * np.log10(p[sig & band].sum() / p[~sig & band].sum()))

def waveform_corr(pred, clean):
    """復元波形と正解波形の相関係数の平均（1 に近いほど形が一致）"""
    return float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(pred, clean)]))

def psd_distance(real, fake):
    """生成用：平均対数パワースペクトルの差（小さいほど良い）"""
    _, a = welch(real, fs=FS, nperseg=128, axis=-1)
    _, b = welch(fake, fs=FS, nperseg=128, axis=-1)
    return float(np.sqrt(((np.log(a.mean(0) + 1e-12) - np.log(b.mean(0) + 1e-12)) ** 2).mean()))
```

指標は課題の種類で使い分けます。

| 課題の種類 | 使うPhase | 主な指標（合成 rppg\_v1） | 主な指標（実データ PPG-DaLiA） |
| --- | --- | --- | --- |
| 分類（ノイズの種類） | 3, 4, 8 | テスト正解率 | — |
| 復元（観測 → きれいな脈波） | 5, 7, 17, 18, 19 | 心拍MAE \[bpm\]、波形相関、脈波SNR \[dB\] | 心拍MAE \[bpm\]、脈波SNR \[dB\]（正解心拍数を使う） |
| 生成（ノイズ → 脈波） | 10, 12, 14, 16, 20, 21 | PSD距離、心拍数分布の一致、識別スコア | 同左＋指定心拍数との誤差、TSTR |

- **識別スコア**：本物と生成を半々に混ぜ、見分ける小さな1D CNNを学習させたテスト正解率から 0.5 を引いた絶対値。0 に近いほど見分けられない。
- **心拍数分布の一致**：生成した脈波から推定した心拍数のヒストグラムと、本物の心拍数のヒストグラムを重ねて比べる。
- **PSD距離を実データで使うとき**：PPG-DaLiA は 64 → 32 Hz の間引きで約 10 Hz 以上がほぼ 0 なので、`psd_distance(real, fake, band=(0.5, 4.0))` のように心拍の帯域に限って比べる（全帯域だと高周波のわずかな雑音で距離が 5〜8 に跳ね上がり、脈波の形の良し悪しを表さない）。

### 基準線：古典的な帯域通過フィルタ

深層学習を始める前に、古典的な方法の成績を記録しておきます。観測信号に心拍の帯域（0.7〜3.0 Hz）だけを通すフィルタをかけるだけの方法です。以後のどの復元モデルも、まずこの基準線を超えることが最低条件になります。

```python
from scipy.signal import butter, filtfilt

def bandpass(x, lo=0.7, hi=3.0, fs=32, order=3):
    b, a = butter(order, [lo, hi], btype="band", fs=fs)
    return filtfilt(b, a, x)
```

> **コラム：フィルタで取れないノイズ**
>
> 照明の周期が 1〜3 秒なら、その周波数（0.33〜1 Hz）は心拍の帯域と一部重なります。頭の動きも同様です。周波数の帯域だけで分けられないノイズを、波形の形と体動の参照信号から見分けて取り除くことが、学習モデルを使う理由です。基準線の成績をクラス別に見ると、どのノイズが帯域フィルタにとって難しいかが分かります。

### 実データ PPG-DaLiA（Phase 17 以降）

PPG-DaLiA は、15名が日常の活動（座る、階段、テーブルサッカー、自転車、**運転**、昼食、歩行、デスクワーク）をしている間の記録です。手首の脈波と加速度、胸の心電図が同時に記録されており、心電図から求めた心拍数が正解として付いています。体動ノイズと動きの参照信号がそろっているので、rppg\_v1 と同じ「脈波＋体動の参照」の形でそのまま扱えます。

| 項目 | 内容 |
| --- | --- |
| 提供元 | UCI Machine Learning Repository（データセット番号 495） |
| ライセンス | CC BY 4.0（出典を明記すれば社内利用・改変が可能） |
| 規模 | 被験者15名、data.zip 約2.7 GB |
| 使う信号 | 手首の脈波 BVP（64 Hz）、手首の3軸加速度（32 Hz） |
| 正解 | 心電図から求めた心拍数（8秒の窓ごと、2秒ずつずらして付与） |
| 合成データとの違い | **きれいな正解波形はない**。評価は心拍数の誤差が中心になる |

> **やること：PPG-DaLiA の準備**
>
> 1. PowerShell で `uv run python scripts/prepare_dalia.py` を実行する。UCI から ppg+dalia.zip（約2.7GB）を取得し、被験者1人分ずつ展開して、脈波を 64 Hz → 32 Hz に間引き、加速度の大きさを動きの参照信号にして、8秒（256点）の窓に切り出す（下のコード）。全部を一度に展開すると約24GBになるため、1人分ずつ展開しては消す。
> 2. `data/dalia/readme.pdf` で、被験者ごとのファイル（S1〜S15）の中身と、心拍数ラベル・活動ラベルの並び方を確認する。
> 3. 分割は **被験者単位**（訓練 S1〜S10、検証 S11〜S12、テスト S13〜S15。`src/dalia_data.py` の `select()`）。同じ人の窓が訓練とテストの両方に入ると、成績が実力以上に良く見える。
> 4. 結果は `data/dalia/dalia_v1.pt`（全15名・64,697窓）に保存され、rppg\_v1 と同じく以後は作り直さない。`uv run pytest tests/test_dalia_data.py -v` で確認する。
> 5. 帯域通過フィルタの基準線で心拍MAEを測り、スコアボードに実データの基準線として記録する（目安：テスト被験者の全体で約9 bpm、座位で約1 bpm、歩行・階段で約20 bpm）。

```python
# src/dalia_data.py
import pickle, numpy as np, torch
from scipy.signal import decimate

def load_subject(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")   # Python 2 時代の pickle のため
    bvp = decimate(d["signal"]["wrist"]["BVP"][:, 0], 2)    # 64 → 32 Hz
    acc = d["signal"]["wrist"]["ACC"]                       # 32 Hz, (T, 3)
    mag = np.linalg.norm(acc, axis=1); mag -= mag.mean()      # 動きの大きさ
    hr = d["label"]                                           # 8秒窓ごとの心拍数
    return bvp, mag, hr, d["activity"][:, 0]

def windows(bvp, mag, hr, act, L=256, step=64):
    xs, hrs, acts = [], [], []
    for i, h in enumerate(hr):                 # 窓 i は 2秒（64点）ずつずれる
        s = i * step
        if s + L > min(len(bvp), len(mag)):
            break
        xs.append(np.stack([bvp[s:s + L], mag[s:s + L]]))
        hrs.append(h); acts.append(act[int((s + L / 2) / 32 * 4)])   # 活動ラベルは 4 Hz
    return np.array(xs, np.float32), np.array(hrs, np.float32), np.array(acts)
```

- キー名やラベルの並びは、実際のファイル（2026年10月取得）で上のコードと一致することを確認済みです（`signal/wrist/BVP` 64 Hz、`signal/wrist/ACC` 32 Hz、`label` は8秒窓・2秒ずらし、`activity` 4 Hz）。
- `tests/test_dalia_data.py` で、(1) 窓の数と心拍ラベルの数が一致する、(2) 被験者の重複がない、(3) 安静（座位）の窓では帯域通過フィルタ＋`estimate_hr` の誤差が小さい、を確認する。
- 成果物や資料に使うときは、データセット名・作成者・ライセンス（CC BY 4.0）を明記する。

> **コラム：合成データから実データへ**
>
> 合成データでは正解の波形もノイズの種類も分かっているので、「モデルの仕組みが正しく動いているか」を確かめるのに向いています。一方、実データの脈波は人によって形が違い、ノイズも合成より複雑です。合成で学習したモデルを実データにそのまま使うと、性能が落ちるのが普通です。その落ち幅（ドメインギャップ）を測り、どう埋めるかを考えるのが後半の主題です。

### スコアボード（`rppg_scoreboard.md`）

Phaseを終えるたびに1行追加します。同じデータ・同じ評価関数なので、行どうしを直接比較できます。

| Phase | 課題 | モデル（パラメータ数） | 主な指標 | 値 | 学習時間 | 気づき |
| --- | --- | --- | --- | --- | --- | --- |
| 基準線 | 復元 | 帯域通過フィルタ | 心拍MAE / 波形相関 / SNR | 記入する | — | クラス2で誤差が大きい |
| 例：5 | 復元 | LSTM（0.2M） | 心拍MAE / 波形相関 / SNR | 記入する | 5分 | 突発的な動きの直後に崩れる |

### Phase別の課題一覧

詳細は各Phaseの「時系列課題」にあります。

| Phase | データ | 時系列課題 | スコアボードに記録する指標 |
| --- | --- | --- | --- |
| 1 | 合成 | rppg\_v1 を生成・可視化し、窓分割の変形を練習 | クラス別の平均心拍数 |
| 2 | 合成 | 脈波の周波数を勾配降下で推定 | 心拍数の推定誤差 \[bpm\] |
| 3 | 合成 | MLP でノイズの種類を分類、帯域フィルタの基準線を記録 | 正解率、基準線の各指標 |
| 4 | 合成 | 1D CNN で分類し「判定器」として保存 | 正解率 |
| 5 | 合成 | LSTM で脈波を復元（教師あり） | 心拍MAE・波形相関・SNR |
| 6 | 合成 | パッチ単位の Attention を可視化 | — |
| 7 | 合成 | Transformer で脈波を復元 | 心拍MAE・波形相関・SNR |
| 8 | 合成 | 1D ViT で分類、パッチ長を比較 | 正解率 |
| 9 | 合成 | 心拍がノイズに埋もれる t を測る | t |
| 10 | 合成 | MLP 拡散で脈波を生成 | PSD距離・心拍数分布・識別スコア |
| 11〜12 | 合成 | 1D U-Net で生成 | 同上 |
| 13〜14 | 合成 | 1D DiT で生成 | 同上＋学習時間 |
| 15 | 合成 | 1D VAE で圧縮・復元 | 波形相関・重複切痕の再現 |
| 16 | 合成 | 潜在空間で 1D DiT | 生成の指標＋学習時間 |
| 17 | 合成 → 実 | 観測信号を条件にした拡散による復元＋CFG＋DDIM。合成で学習し PPG-DaLiA にそのまま適用 | 復元の指標（合成・実） |
| 18 | 合成 → 実 | cosine スケジュール＋v-prediction で復元を学習し直す | 同上 |
| 19 | 合成 → 実 | Flow Matching による復元 | ステップ数別の復元の指標 |
| 20 | 実 | 心拍数と活動を文章や数値で指定して実脈波を生成 | 指定心拍数との誤差 \[bpm\] |
| 21 | 合成 → 実 | 合成で事前学習した生成モデルを LoRA で少数の被験者に適応 | 生成の指標、TSTR |

## 第1章 PyTorchと基礎構造（Phase 1〜5）

この章のゴールは、2次元・3次元・4次元テンソルの意味を説明でき、PyTorchで学習ループを何も見ずに書けることです。CPUだけで完結します。

### Phase 1：Python + NumPy の配列操作（目安 2〜3日）

- **ゴール**：多次元配列の形を自由に変えられる。
- **学ぶこと**：`ndarray` の `shape` / `ndim`、スライス、`reshape`、`transpose`、軸を指定した `sum` / `mean`、ブロードキャスト。
- **成果物**：`phase01_numpy.ipynb`、`src/basics.py`（`flat_to_image`・`to_channels_last`・`window_1d`）
- **クリア条件**：(N, D) = (64, 784) の配列を (B, C, H, W) = (64, 1, 28, 28) に変形し、さらに (B, H, W, C) へ軸を入れ替えられる。
- **つまずきポイント**：`reshape` はデータの並び順を変えず、`transpose` は並び順を変えます。両者の違いを、小さな配列を `print` して目で確認してください。

> **やること**
>
> 1. `notebooks/phase01_numpy.ipynb` を開き、カーネルに `.venv` を選んで、先頭の共通セットアップのセルを実行する。
> 2. `np.arange(24).reshape(2, 3, 4)` を作り、`reshape` と `transpose` の結果を `print` して並び順の違いを確かめる。
> 3. 下の「手計算」を紙で解き、コードで答え合わせする。
> 4. (64, 784) → (64, 1, 28, 28) → (64, 28, 28, 1) の変形を書く。
> 5. `src/basics.py` を実装し、`uv run pytest tests/test_phase01.py -v` をすべて通す。
> 6. 時系列課題に進む。

> **手計算：要素はどこへ動くか**
>
> 形が (2, 3, 4) の配列 `a = np.arange(24).reshape(2, 3, 4)` について答える。
>
> 1. `a[1, 2, 3]` の値は？（ヒント：1 × 12 ＋ 2 × 4 ＋ 3）
> 2. `b = a.transpose(0, 2, 1)` の形は？ 同じ値は `b` のどの位置にあるか？
>
> 答え：(1) 23　(2) 形 (2, 4, 3)、位置 `b[1, 3, 2]`

> **時系列課題（rppg\_v1）**：`build_rppg_v1()` でデータを生成して保存する。クラスごとに3本ずつ、観測信号・正解の脈波・頭の動きを上下3段に並べて描く。次に (N, 2, 256) を長さ16の窓に分け、(N, 2, 16, 16) → (N, 16, 32) に変形する（Phase 8・13 の1次元 Patchify の予習）。チャンネルごとの平均と標準偏差を `axis` 指定とブロードキャストで計算し、保存済みの `x_mean`・`x_std` と一致することを確かめる。記録：クラス別の平均心拍数（どのクラスもほぼ同じになるはず）。

### Phase 2：Tensor と自動微分（目安 3〜4日）

- **ゴール**：`backward()` が何を計算しているかを説明できる。
- **学ぶこと**：`torch.tensor`、`requires_grad`、`.to(device)`、`backward()`、`.grad`、`torch.no_grad()`、`optimizer.zero_grad()` が必要な理由（勾配は累積される）。
- **成果物**：`phase02_autograd.ipynb`、`src/basics.py`（`grad_of_square`・`grad_of_sin_square`）
- **クリア条件**：次の2問を手計算し、PyTorchの `.grad` と一致することを確認する。
  1. y = x²（x = 3 のとき dy/dx = 6）
  2. y = sin(x²)（連鎖律で dy/dx = 2x·cos(x²)）
- **つまずきポイント**：`zero_grad()` を忘れると勾配が足し算され続けます。わざと忘れて値の変化を観察すると理解が深まります。

> **やること**
>
> 1. 下の「手計算」の2問を紙で解く。
> 2. `x = torch.tensor(3.0, requires_grad=True)` から始めて `y.backward()` を実行し、`x.grad` を手計算と照合する。
> 3. `zero_grad()` をわざと呼ばずに2回 `backward()` し、勾配が足し算されることを観察する。
> 4. `tests/test_phase02.py` を通す。
> 5. 時系列課題に進む。

> **手計算：勾配を紙で求める**
>
> 1. y = x² のとき、x = 3 での dy/dx
> 2. y = sin(x²) のとき、x = 1.5 での dy/dx（連鎖律：外側の微分 × 内側の微分）
>
> 答え：(1) 2x = 6　(2) 2x·cos(x²) = 3 × cos(2.25) ≈ −1.885

> **時系列課題（rppg\_v1）**：クラス0（静止）の正解の脈波1本に、A·sin(2πft + φ) ＋ B·sin(4πft + ψ)（基本波と2倍音）を当てはめる。各パラメータを `requires_grad=True` のテンソルにして二乗誤差を `backward()` で最小化し、60 × f を保存済みの正解 `hr` と比べる。f の初期値が遠いと局所解に落ちることを観察し、FFT のピーク周波数を初期値にすると解決することを確かめる。記録：心拍数の推定誤差 \[bpm\]。

### Phase 3：ニューラルネットワーク基礎（MLP）（目安 3〜4日）

- **ゴール**：データ準備 → モデル → 損失 → 最適化の学習ループを自力で書ける。
- **学ぶこと**：`nn.Module`、`nn.Linear`、活性化関数、`Dataset` / `DataLoader`、`CrossEntropyLoss`、`train()` / `eval()` の切り替え。
- **データ**：`sklearn.datasets.make_moons`（推奨）または Iris
- **成果物**：`phase03_mlp.ipynb`、`src/mlp.py`（`MLP`・`train_classifier`・`accuracy`）
- **クリア条件**：エポックごとのTrain Loss曲線（右肩下がり）と、決定境界の図を描画できる。
- **つまずきポイント**：`CrossEntropyLoss` には Softmax 前の値（logits）を渡します。モデル側で Softmax をかけると学習が遅くなります。

> **やること**
>
> 1. `make_moons(n_samples=2000, noise=0.2)` でデータを作り、`TensorDataset` と `DataLoader` に入れる。
> 2. 2 → 32 → 32 → 2 の MLP を `nn.Module` で書く。
> 3. 学習ループ（順伝播 → 損失 → `zero_grad` → `backward` → `step`）を何も見ずに書く。
> 4. エポックごとの Loss 曲線と決定境界を描く。
> 5. `tests/test_phase03.py` を通す。
> 6. 時系列課題に進み、帯域通過フィルタの基準線をスコアボードの1行目に記録する。

> **時系列課題（rppg\_v1）**：(1) ノイズの種類（3クラス）を MLP で分類する。入力を (a) 標準化した2チャンネルの生波形 512次元 と (b) 各チャンネルの FFT 振幅スペクトル の2通りで比べ、どちらが有利かとその理由を考える。(2) テストデータ全体に帯域通過フィルタ（時系列トラックの基準線）をかけ、心拍MAE・波形相関・脈波SNR をクラス別に計算する。記録：テスト正解率（2通り）、基準線の各指標。

### Phase 4：CNN と 2D画像表現（目安 4〜5日）

- **ゴール**：4次元テンソル (B, C, H, W) と畳み込みの出力サイズを計算できる。
- **学ぶこと**：`nn.Conv2d`、`nn.MaxPool2d`、`torchvision.datasets.MNIST`、`transforms.ToTensor()`、出力サイズの式。
- **データ**：MNIST
- **成果物**：`phase04_cnn_mnist.ipynb`、`src/cnn.py`（`MNISTCNN`・`RPPGClassifier1d`）
- **クリア条件**：自作CNNでテスト精度95%以上（2層CNNなら98%前後が出るのが普通）。
- **つまずきポイント**：畳み込み後の全結合層の入力サイズを間違えやすい。次の式で計算するか、ダミー入力を通して `print(x.shape)` で確認します。

> **やること**
>
> 1. 下の「手計算」で、自分のCNNの各層の出力 Shape を先に紙に書く。
> 2. `torchvision.datasets.MNIST(root="data", download=True)` でデータを取得する。
> 3. 2層CNNを書き、ダミー入力 `torch.randn(2, 1, 28, 28)` を通して Shape が紙と一致するか確かめる。
> 4. 学習してテスト精度を測り、`checkpoints/phase04_cnn.pt` に保存する。
> 5. `uv run pytest tests/test_phase04.py -v` を通す（slow テストを含む）。
> 6. 時系列課題に進む。

> **手計算：出力サイズを追いかける**
>
> 入力 (B, 1, 28, 28) に、Conv2d(1→32, k=3, padding=1) → MaxPool2d(2) → Conv2d(32→64, k=3) → MaxPool2d(2) を順に通す。各段の Shape と、平坦化した後の次元数を求める。
>
> 答え：(B, 32, 28, 28) → (B, 32, 14, 14) → (B, 64, 12, 12) → (B, 64, 6, 6)、平坦化すると 64 × 6 × 6 = 2,304

```latex
H_{out} = \left\lfloor \frac{H_{in} + 2P - K}{S} \right\rfloor + 1
```

（K：カーネルサイズ、P：パディング、S：ストライド）

> **時系列課題（rppg\_v1）**：`Conv1d` で 1D CNN を作り、ノイズの種類を3クラス分類する。正解率が Phase 3 の MLP を上回ることを確認し、混同行列で誤りの多いクラスを調べる。さらに頭の動きのチャンネルを0にして評価し、クラス1（頭部の動き）の正解率がどれだけ落ちるかを確かめる。このモデルを **判定器** として `checkpoints/rppg_judge.pt` に保存する（以降の識別スコアやクラス一致率で使い続ける）。目安：テスト正解率 0.95 以上（概算）。記録：テスト正解率（動きチャンネルあり・なし）。

### Phase 5：RNN / LSTM と系列データ（目安 4〜5日）

- **ゴール**：3次元テンソル (B, L, D) と、隠れ状態による時系列情報の保持を理解する。
- **学ぶこと**：`nn.RNN` と `nn.LSTM`（`batch_first=True`）、勾配消失・爆発、LSTMのゲート機構。
- **データ**：サイン波などの合成波形（ノイズを少し加えると実践的）
- **成果物**：`phase05_lstm_sine.ipynb`、`src/lstm.py`（`SineLSTM`）、`checkpoints/phase05_lstm.pt`
- **クリア条件**：過去50ステップの波形から未来のサイン波を予測し、予測と正解を重ねたグラフで位相・振幅がほぼ一致する。
- **つまずきポイント**：`nn.LSTM` の既定は (L, B, D) の順です。必ず `batch_first=True` を指定します。勾配爆発対策として、`loss.backward()` と `optimizer.step()` の間に `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` を入れます。

> **やること**
>
> 1. サイン波（周期・振幅をランダムに変えたもの）を (B, L, 1) の形で作る。
> 2. `nn.LSTM(batch_first=True)` で、過去50ステップから次の1ステップを予測するモデルを書く。
> 3. `clip_grad_norm_` を入れて学習し、予測と正解を重ねたグラフを描く。
> 4. `tests/test_phase05.py` を通す。
> 5. 時系列課題に進む。ここで作る復元モデルが、以降の拡散モデルと比べる「教師あり復元」の基準になる。

LSTMのゲート機構は次の式で表されます（σ はシグモイド、⊙ は要素ごとの積）。

```latex
\begin{aligned}
f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f) \\
i_t &= \sigma(W_i [h_{t-1}, x_t] + b_i) \\
o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o) \\
\tilde{c}_t &= \tanh(W_c [h_{t-1}, x_t] + b_c) \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
```

セル状態 c が足し算で更新されるため、長い系列でも勾配が消えにくくなります。

- **関連論文**：Long Short-Term Memory（Hochreiter & Schmidhuber, 1997）

> **時系列課題（rppg\_v1）**：LSTM で脈波を復元する。入力は標準化した観測信号 (B, 256, 2)、出力は正解の脈波 (B, 256, 1)、損失は MSE。双方向 LSTM（`bidirectional=True`）も試す。テストデータで心拍MAE・波形相関・脈波SNR をクラス別に測り、帯域通過フィルタの基準線と比べる。頭の動きのチャンネルを外した場合も試し、参照信号の価値を数値で示す。記録：心拍MAE・波形相関・SNR（全体・クラス別、動きチャンネルあり・なし）。

> **コラム：教師ありの復元が苦手なこと**
>
> MSE で学習した復元モデルは、ノイズに完全に埋もれた区間で「ありうる脈波の平均」を出力します。平均をとると拍の位置がずれた波形どうしが打ち消し合うため、その区間の出力は平らで小さな波になりがちです。一方、Phase 17 の拡散モデルは「ありうる脈波の1つ」を描くので、拍の形を保ったまま埋めます。何度も生成して出力がばらつく区間は、信頼できない区間だと分かります。この違いを、Phase 5 と Phase 17 の結果を並べて確かめるのがトラックの山場の1つです。

### 第1章 確認問題

- **導出**：y = sin(x²) の微分を連鎖律で求め、計算グラフ上で `backward()` が出力側から順に局所微分を掛けていく様子を図に描け。
- **計算**：入力 (B, 1, 28, 28) に Conv2d(1→32, k=3, padding=1) → MaxPool2d(2) → Conv2d(32→64, k=3) → MaxPool2d(2) を通した出力 Shape を手計算せよ（答え：(B, 64, 6, 6)）。
- **説明**：`optimizer.zero_grad()` を呼ばないと何が起きるか、勾配の累積という言葉を使って説明せよ。
- **説明**：LSTM のセル状態が「足し算」で更新されることが、勾配消失を防ぐ理由を説明せよ。

## 第2章 Transformer コンポーネントの構築（Phase 6〜8）

この章のゴールは、RNNの限界（並列計算できない・長距離の情報を忘れる）を踏まえ、Attention・Transformer Block・ViTを `nn.MultiheadAttention` に頼らず自作することです。ここで作る部品は第5章のDiTでそのまま再利用します。

### Phase 6：Attention 機構の完全理解（目安 4〜5日）

- **ゴール**：Scaled Dot-Product Attention と Multi-Head Attention を自作できる。
- **学ぶこと**：Q・K・V の意味、次の式、ヘッド分割のためのテンソル変形。
- **成果物**：`src/attention.py`（`MultiHeadAttention` クラス）、`phase06_attention.ipynb`
- **クリア条件**：(B, L, D) = (2, 10, 64)、ヘッド数4のダミー入力で出力が (2, 10, 64) になり、Attention Map (B, h, L, L) をヒートマップで可視化できる。さらに PyTorch 標準の `F.scaled_dot_product_attention` と出力が一致する（`torch.allclose` で確認）。
- **つまずきポイント**：√d\_k で割るのは、内積の値が大きくなりすぎて Softmax の勾配が消えるのを防ぐためです。ヘッド分割では `view` の後に `transpose` が必要で、`transpose` 後に `view` を使うとエラーになるため `reshape` か `.contiguous().view` を使います。

> **やること**
>
> 1. 下の「手計算」で、√d\_k で割らないと何が起きるかを先に確かめる。
> 2. `src/attention.py` の雛形と `tests/test_phase06.py` を読み、テストがすべて FAILED になることを確認する。
> 3. `scaled_dot_product_attention` を実装し、標準実装との一致テストを通す。
> 4. ヘッド分割（`view` → `transpose`）の各段の Shape をコメントに書きながら `MultiHeadAttention` を実装し、全テストを通す。
> 5. ダミー入力の Attention Map をヒートマップで描く。
> 6. 時系列課題に進む。

> **手計算：Softmax の飽和**
>
> d\_k = 64 で、q と k の各成分が平均0・分散1のとき、内積 q·k の標準偏差は √64 = 8 です。
>
> 1. ロジットが \[8, 0, 0\] のとき、Softmax の最大要素は？（e⁸ ≈ 2,981）
> 2. √d\_k = 8 で割って \[1, 0, 0\] にしたときは？（e ≈ 2.718）
>
> 答え：(1) 2,981 ÷ 2,983 ≈ 0.9993（ほぼ一点だけを参照し、勾配がほぼ0になる）　(2) 2.718 ÷ 4.718 ≈ 0.576（他の位置にも重みが残り、勾配が流れる）

```latex
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
```

Multi-Head Attention のテンソル変形の流れ：

```text
(B, L, D) --Linear--> Q, K, V 各 (B, L, D)
          --view-->   (B, L, h, D/h)
          --transpose--> (B, h, L, D/h)
          --Attention--> (B, h, L, D/h)
          --transpose + reshape--> (B, L, D) --Linear--> 出力
```

> **時系列課題（rppg\_v1）**：観測信号 (2, 256) を長さ16の窓16個（トークン）に分け、線形層で埋め込んでから Phase 6 の Attention に通す。ノイズの種類の分類で軽く学習させたあと Attention Map を描き、突発的な頭の動きや明るさの段差を含む窓に参照が集まるかを観察する。記録：なし（図を `outputs/` に保存）。

### Phase 7：Transformer Block と位置エンコーディング（目安 3〜4日）

- **ゴール**：Attention を組み込んだ Transformer Block を完成させる。
- **学ぶこと**：LayerNorm、FFN（Linear → GELU → Linear、中間次元は4倍）、残差接続（Skip Connection）、Sinusoidal Positional Encoding。
- **成果物**：`src/transformer.py`（`TransformerBlock`、`sinusoidal_embedding` 関数）、`phase07_transformer.ipynb`
- **クリア条件**：Block を6段重ねても入出力Shapeが一致し、位置エンコーディングの行列をヒートマップで描くと縞模様が確認できる。
- **つまずきポイント**：原論文は Post-LN（残差の後に正規化）ですが、ViT・DiTは学習が安定する **Pre-LN**（`x = x + attn(norm(x))`）を使います。このロードマップでは Pre-LN で統一してください。

> **やること**
>
> 1. `src/transformer.py` に `sinusoidal_embedding` を実装し、位置エンコーディングの行列をヒートマップで描いて縞模様を確かめる。
> 2. FFN（Linear → GELU → Linear）と Pre-LN の `TransformerBlock` を実装する。
> 3. Block を6段重ねても入出力の Shape が変わらないことを確かめる。
> 4. `tests/test_phase07.py` を通す。
> 5. 時系列課題に進む。

```latex
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/D}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/D}}\right)
```

この同じ関数を、第3章以降では「位置」の代わりに「拡散ステップ t」の埋め込みとして再利用します。

- **関連論文**：Attention Is All You Need（Vaswani et al., 2017）

> **時系列課題（rppg\_v1）**：Phase 5 と同じ復元課題を Transformer で解く。観測信号を長さ16の窓（16トークン）に分け、TransformerBlock を重ねて、各トークンからその窓のきれいな脈波16点を出力する。LSTM と、パラメータ数を揃えて比べる。位置エンコーディングを外すと性能がどう落ちるかも試す。記録：心拍MAE・波形相関・SNR（LSTM との比較、位置エンコーディングあり・なし）。

### Phase 8：ミニ ViT による画像の系列化（目安 4〜5日）

- **ゴール**：画像を (B, C, H, W) → (B, N, D) の系列に変換し、Transformerで分類する。
- **学ぶこと**：Patchify（パッチ分割）、パッチ埋め込み（`nn.Conv2d(C, D, kernel_size=p, stride=p)` で実装すると簡単）、CLSトークン、学習可能な位置埋め込み。
- **データ**：MNIST（パッチサイズ 4×4 → 28/4 = 7 なので N = 49 パッチ）
- **成果物**：`src/patch.py`（`patchify`）、`src/vit.py`（`ViT`・`ViT1d`）、`phase08_vit_mnist.ipynb`
- **クリア条件**：自作ViTで学習が回り、テスト精度95%以上（CNNより収束が遅いのは正常）。
- **つまずきポイント**：ViTは小さなデータで過学習しやすく、CNNより精度が出にくい性質があります。精度が伸びなくても Phase 4 と比べて落ち込まず、「帰納バイアスの差」として理解すれば十分です。
- **関連論文**：An Image is Worth 16x16 Words（Dosovitskiy et al., 2020）

> **やること**
>
> 1. `src/patch.py` に `patchify` を実装し、(B, 1, 28, 28) が (B, 49, 16) になることを確かめる。
> 2. パッチ埋め込み（`nn.Conv2d(1, D, kernel_size=4, stride=4)`）、CLSトークン、学習可能な位置埋め込みを組み合わせてミニ ViT を作る。
> 3. Phase 7 の `TransformerBlock` を `import` して重ねる。
> 4. MNIST で学習し、Phase 4 の CNN と精度・学習時間を比べる。
> 5. `tests/test_phase08.py` を通す。
> 6. 時系列課題に進む。

> **時系列課題（rppg\_v1）**：1次元版の Patchify（(B, C, L) → (B, L/p, p·C)）で「1D ViT」を作り、ノイズの種類を分類する。パッチ長 p = 8・16・32 で正解率と1エポックの時間を比べ、Phase 4 の 1D CNN とも比べる。記録：テスト正解率（パッチ長ごと）。

### 第2章 確認問題

- **導出**：q と k の各成分が平均0・分散1で独立のとき、内積 q·k の分散が d\_k になることを示し、√d\_k で割る理由を説明せよ。
- **計算**：(B, L, D) = (2, 10, 64)、ヘッド数4の Multi-Head Attention で、Q の作成から出力までの各段の Shape を書け。
- **説明**：Pre-LN と Post-LN の違いと、層を深くしたときに Pre-LN が安定する理由を説明せよ。
- **説明**：ViT が小規模データで CNN に負けやすい理由を「帰納バイアス」という言葉で説明せよ。

## 第3章 拡散モデルのアルゴリズム：1Dトイデータ（Phase 9〜10）

この章では画像を一切使わず、2次元の点群だけで「ノイズを足す数学」と「ノイズを取り除く学習」を完成させます。ここで作る `src/diffusion.py` は第4〜6章でネットワークを差し替えるだけで使い回します。CPUで数分〜十数分で学習が終わります。

### Phase 9：順方向プロセスとノイズスケジュール（目安 3〜4日）

- **ゴール**：任意のステップ t のノイズ付きデータを1回の計算で作れる。※学習はまだ行わない。
- **学ぶこと**：β\_t（線形スケジュール：1e-4 → 0.02、T = 1000）、α\_t = 1 − β\_t、ᾱ\_t = α\_1 α\_2 … α\_t（`torch.cumprod`）、一括ノイズ付加関数 `q_sample`。
- **データ**：Swiss Roll（`sklearn.datasets.make_swiss_roll` の第0列と第2列を使い、10で割って値域を約 \[−1, 1\] に揃える）
- **成果物**：`src/diffusion.py`（`make_linear_schedule`・`extract`・`q_sample`）、`phase09_forward.ipynb`
- **クリア条件**：t = 0, 100, 250, 500, 999 の点群を横に並べて描画し、渦巻きが徐々にガウスノイズの円に崩れていく様子が確認できる。
- **つまずきポイント**：ᾱ\_t は形が (T,) なので、バッチ (B, …) に掛けるときは `ab[t].view(-1, 1, 1, 1)` のように次元を足してブロードキャストさせます。この処理を `extract` 関数として1つ作っておくと後の章で楽になります。

> **やること**
>
> 1. `src/diffusion.py` に `make_linear_schedule` と、係数をバッチの形に合わせる `extract` を実装する。
> 2. `q_sample` を実装し、`tests/test_phase09_10.py` の `test_schedule` と `test_q_sample_statistics` を通す。
> 3. 下の「手計算」で、信号とノイズが同じ大きさになる t を見積もる。
> 4. Swiss Roll を t = 0, 100, 250, 500, 999 で並べて描く。
> 5. 時系列課題に進み、手計算の値と脈波での実測値を比べる。

> **手計算：信号とノイズが並ぶ t**
>
> β\_t が小さいとき、ᾱ\_t = ∏(1 − β\_s) ≈ exp(−Σβ\_s) と近似できます。線形スケジュール（β を 1e-4 から 0.02 まで 1,000 段で増やす）で、信号の係数 √ᾱ\_t とノイズの係数 √(1 − ᾱ\_t) が等しくなる t（ᾱ\_t = 0.5）を求める。
>
> 1. Σβ\_s ≈ 1e-4 · t ＋ (0.02 − 1e-4) · t² ÷ (2 × 999) と表せることを確かめる。
> 2. これが ln 2 ≈ 0.693 になる t を、二次方程式で解く。
>
> 答え：t ≈ 259。全体の約4分の1で、もう信号とノイズが同じ大きさになる。コードで `(ab < 0.5).nonzero()[0]` を調べて答え合わせする。

```latex
q(x_t \mid x_0) = \mathcal{N}\left(x_t;\ \sqrt{\bar{\alpha}_t}\, x_0,\ (1 - \bar{\alpha}_t) I\right)
\quad\Longleftrightarrow\quad
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon,\ \ \epsilon \sim \mathcal{N}(0, I)
```

右側の形は、準備編で学んだ再パラメータ化トリックそのものです。

> **時系列課題（rppg\_v1）**：同じ `q_sample` で標準化した正解の脈波 `Y` にノイズを加え、t = 0, 50, 100, 200, 400, 999 の波形を並べて描く。さらに各 t で x\_t を元の単位に戻して `estimate_hr` をかけ、推定心拍数が正解から ±5 bpm 以上ずれる信号が半数を超える最初の t を求める。手計算の t ≈ 259 より前か後かを確かめ、周期的な信号はスペクトルで見るとノイズに強い理由を考える（Phase 18 で cosine スケジュールと比較する）。記録：心拍が読めなくなる t。

### Phase 10：逆方向プロセスと生成ループ（目安 4〜5日）

- **ゴール**：ノイズ予測モデル ε\_θ(x\_t, t) を学習し、純粋なノイズから Swiss Roll を生成する。
- **学ぶこと**：時間 t の埋め込み（Phase 7の sinusoidal 関数を流用）、MLPによるノイズ予測、MSE損失、サンプリングループ。
- **成果物**：`src/diffusion.py` に `diffusion_loss`・`p_sample_loop` を追加、`phase10_ddpm_2d.ipynb`、`outputs/swissroll.gif`
- **クリア条件**：ランダムノイズから Swiss Roll が復元される過程を GIF（`imageio`）で出力できる。
- **つまずきポイント**：(1) 最終ステップ（t = 0 への遷移）ではノイズ z を足さない。(2) t のインデックスは 0〜T−1 で統一する。(3) Lossは0.2前後で横ばいになりますが、そこで止めないこと。Swiss Roll ではバッチ512で3万ステップほど、学習率を cosine で下げながら学習すると渦巻きの形が締まります（8,000ステップ程度で学習率を下げないままだと、ぼやけた円盤にしかなりません）。生成結果の見た目で判断します。

> **やること**
>
> 1. 共通基盤Aの「理想モデル（oracle）」テストを読み、`p_sample_loop` を実装して通す（学習なしで式の正しさを確かめる）。
> 2. 時間 t の埋め込み（Phase 7 の sinusoidal）を使う MLP のノイズ予測モデルを書く。
> 3. 学習ループの骨格（下のコード）を使って Swiss Roll で学習する。
> 4. ノイズから Swiss Roll が復元される過程を `outputs/swissroll.gif` に保存する。
> 5. `tests/test_phase09_10.py` をすべて通す。
> 6. 時系列課題に進む。

学習で最小化する損失：

```latex
L = \mathbb{E}_{x_0, t, \epsilon}\left[\ \left\| \epsilon - \epsilon_\theta\left(\sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon,\ t\right) \right\|^2\ \right]
```

生成時の1ステップ（t = T から 1 まで繰り返す。σ\_t² = β\_t、t = 1 のときは z = 0）：

```latex
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\, \epsilon_\theta(x_t, t) \right) + \sigma_t z, \quad z \sim \mathcal{N}(0, I)
```

学習ループの骨格：

```python
for x0 in loader:
    t = torch.randint(0, T, (x0.size(0),), device=device)
    eps = torch.randn_like(x0)
    xt = q_sample(x0, t, eps)
    loss = F.mse_loss(model(xt, t), eps)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
```

- **関連論文**：Denoising Diffusion Probabilistic Models / DDPM（Ho et al., 2020）

> **時系列課題（rppg\_v1）**：Swiss Roll で使った MLP の入力を、標準化した正解の脈波 256 次元に変えて学習し、1,200本を生成する。テストデータの正解脈波1,200本と比べて、PSD距離・心拍数分布の重なり・識別スコアを計算する。たぶん「拍はあるが形が崩れ、雑音が残る」脈波になる。それが生成課題の **出発点（基準線）** です。記録：PSD距離・識別スコア・心拍数分布の図。

### 第3章 確認問題

- **導出**：1ステップの式 x\_t = √α\_t x\_{t−1} + √β\_t ε から、q(x\_t | x₀) の閉形式を帰納法で導け（独立なガウス分布の和は分散が足し算になる性質を使う）。
- **導出**：理想のモデルなら、t = 1 から t = 0 への最後のステップで x₀ に厳密に戻ることを、ᾱ₁ = α₁ を使って確かめよ（共通基盤Aのテスト例2の根拠）。
- **説明**：x₀ を直接予測させず、ノイズ ε を予測させる利点を、予測対象のスケールが t によらず一定であることから説明せよ。

## 第4章 U-Netベースの画像拡散モデル（Phase 11〜12）

この章では、第3章のMLPを2D畳み込みのU-Netに差し替え、MNISTの手書き数字を生成します。ここからローカルのNVIDIA GPUを使います。所要時間とVRAMの目安は共通基盤Bの表を参照してください。

### Phase 11：U-Net 構造と Timestep Embedding（目安 4〜5日）

- **ゴール**：画像と時間 t を受け取り、同じShapeのノイズ予測を返すU-Netを作る。※学習はまだ行わない。
- **学ぶこと**：
  - エンコーダ（解像度を半分にしながらチャンネルを増やす）→ ボトルネック → デコーダ（解像度を戻す）と、同じ解像度どうしを結ぶSkip Connection（`torch.cat` でチャンネル方向に連結）
  - ResBlock：GroupNorm → SiLU → Conv2d を2回、入力を足し戻す
  - 時間注入：t → sinusoidal埋め込み → MLP → 各ResBlockで `nn.Linear` によりチャンネル数に射影し、(B, C, 1, 1) に変形して特徴マップに足す
- **成果物**：`src/unet.py`（`UNet`・`UNet1d` クラス）、`phase11_unet.ipynb`
- **クリア条件**：入力 x = (8, 1, 32, 32)、t = (8,) で出力が (8, 1, 32, 32) になる。パラメータ数を `sum(p.numel() for p in model.parameters())` で表示し、数百万程度に収まっている。
- **つまずきポイント**：MNISTの28×28は3回半分にすると割り切れません。`transforms.Pad(2)` で **32×32 にパディング** すると、32 → 16 → 8 → 4 ときれいに縮小できます。

> **やること**
>
> 1. ResBlock（GroupNorm → SiLU → Conv2d を 2 回、入力を足し戻す）を書き、時間埋め込みを (B, C, 1, 1) にして足す処理を入れる。
> 2. エンコーダ（32 → 16 → 8 → 4）、ボトルネック、デコーダを書き、同じ解像度どうしを `torch.cat` でつなぐ。
> 3. 入力 x = (8, 1, 32, 32)、t = (8,) で出力が (8, 1, 32, 32) になることを確かめ、パラメータ数を表示する。
> 4. `tests/test_phase11.py` を通す。
> 5. 時系列課題に進む。

> **時系列課題（rppg\_v1）**：`Conv2d` を `Conv1d` に置き換えた 1D U-Net を作る。入力の長さ 256 を 256 → 128 → 64 → 32 と3回縮小し、元に戻す。入力チャンネル数 `in_ch` を引数にしておき、生成用（in\_ch = 1）と、Phase 17 で使う復元用（x\_t に観測信号2チャンネルを重ねた in\_ch = 3）の両方で使えるようにする。`test_phase11.py` に「(8, 1, 256) → (8, 1, 256)」と「(8, 3, 256) → (8, 1, 256)」のテストを追加する。記録：なし（パラメータ数をメモ）。

### Phase 12：画像拡散モデルの学習と生成（目安 4〜5日）

- **ゴール**：Phase 10 のアルゴリズムと Phase 11 のU-Netを統合し、ノイズから数字画像を生成する。
- **学ぶこと**：画素値の正規化（\[0, 1\] → \[−1, 1\]）、AdamW（lr = 1e-4）、重みのEMA（指数移動平均）、チェックポイント保存。
- **データ**：MNIST（32×32にパディング）
- **成果物**：`phase12_unet_mnist.ipynb`、`outputs/mnist_samples.png`（8×8のグリッド画像）
- **クリア条件**：完全なノイズから生成した64枚のうち、大半が人の目で数字と読める。
- **つまずきポイント**：
  1. 正規化を忘れて \[0, 1\] のまま学習すると、生成画像が灰色にぼやけます。表示するときは `(x + 1) / 2` で戻します。
  2. 生成結果は **EMAの重み** で出すと明らかにきれいになります（減衰率 0.999 程度）。
  3. 数エポックで判断しない。Lossが下がり切った後も、見た目は学習を続けるほど改善します。

> **やること**
>
> 1. MNIST を `transforms.Pad(2)` で 32×32 にし、画素値を \[−1, 1\] に正規化する。
> 2. 学習の前に共通基盤Bの `measure` で1ステップの時間とVRAMを測り、学習時間を見積もる。
> 3. AdamW（lr = 1e-4）と EMA で学習し、数エポックごとに `save_ckpt` で保存する。
> 4. EMA の重みで64枚を生成し、`outputs/mnist_samples.png` に保存する。
> 5. 10,000枚で FID を測り、`save_metric("phase12_fid", fid)` と `experiments.md` に記録して、`uv run pytest tests/test_phase12.py -v` を通す。
> 6. 時系列課題に進む。

EMAの最小実装：

```python
ema = copy.deepcopy(model).eval()
@torch.no_grad()
def update_ema(ema, model, decay=0.999):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(p, alpha=1 - decay)
```

> **時系列課題（rppg\_v1）**：1D U-Net で正解の脈波の生成モデルを学習し、Phase 10 の MLP と同じ評価をする。本物と生成の波形を並べた図と、平均パワースペクトルを重ねた図を作る。さらに1拍ごとに「拡張期の山の高さ ÷ 収縮期の山の高さ」を測り、その分布が本物と重なるかを確かめる（重複切痕の形が再現できているかの目安）。記録：PSD距離・識別スコア・山の高さの比・学習時間。

### 第4章 確認問題

- **説明**：時間埋め込みを (B, C) から (B, C, 1, 1) に変形して特徴マップに足すと、全画素に同じ値が足される。これがブロードキャストでどう実現されるか説明せよ。
- **実験**：U-Net の Skip Connection を外すと生成結果がどう変わるか予想してから、実際に外して FID を比べよ。
- **説明**：EMA の重みで生成すると画像がきれいになる理由を、学習中の重みの揺れという観点で説明せよ。

## 第5章 DiT（Diffusion Transformer）の構築（Phase 13〜14）

この章では、第4章のU-Netを第2章のTransformer部品に置き換え、現代の画像生成モデルの標準構造であるDiTを完成させます。新しく書くのは Unpatchify と AdaLN-Zero の2つだけで、残りは既存部品の組み合わせです。

### Phase 13：Unpatchify と DiT の基本構造（目安 3〜4日）

- **ゴール**：系列 (B, N, D) を画像 (B, C, H, W) に正確に戻せる。
- **学ぶこと**：Patchify の逆変換。`einops.rearrange` を使うと、変形の意図をそのまま文字列で書けて間違いにくくなります。
- **成果物**：`src/patch.py` に `unpatchify` を追加、`phase13_unpatchify.ipynb`
- **クリア条件**：(1) ランダム画像を patchify → unpatchify して `torch.equal` が True になる（1画素のズレもない）。(2) Patchify → Transformer Block 数段 → 線形層（D → p·p·C）→ Unpatchify を通して、入力と同じShapeが返る。
- **つまずきポイント**：`view` だけで書くと、行と列の順序を取り違えても Shape は合ってしまい、エラーが出ません。必ず (1) の完全一致テストで確認します。

> **やること**
>
> 1. `einops` は導入済み。`patchify` を `rearrange` で書き直す。
> 2. `unpatchify` を実装し、往復の完全一致テストと「先頭パッチが左上」テストを通す。
> 3. Patchify → TransformerBlock 数段 → 線形層 → Unpatchify をつなぎ、入力と同じ Shape が返ることを確かめる。
> 4. 時系列課題に進む。

```python
from einops import rearrange
# (B, C, H, W) -> (B, N, p*p*C)
patches = rearrange(x, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=p, p2=p)
# (B, N, p*p*C) -> (B, C, H, W)
img = rearrange(patches, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)', h=H//p, p1=p, p2=p)
```

> **時系列課題（rppg\_v1）**：1次元版の `patchify1d(x, patch)`：(B, C, L) → (B, L/p, p·C) と `unpatchify1d` を作り、`test_phase13_14.py` に往復の完全一致テストを追加する。einops では `'b c (n p) -> b n (p c)'` と書ける。記録：なし。

### Phase 14：AdaLN-Zero の実装と DiT の完成（目安 5〜7日）

- **ゴール**：時間 t で LayerNorm を動的に調整する DiT Block を作り、画像を生成する。
- **学ぶこと**：AdaLN-Zero。条件ベクトル c（t の埋め込み）から MLP で6つのベクトル（シフト β₁, β₂、スケール γ₁, γ₂、ゲート α₁, α₂）を生成し、各ブロックの正規化と残差を調整します。
- **データ**：CIFAR-10（32×32×3、パッチサイズ4 → 64トークン）。GPU時間が限られる場合は先に MNIST で動作確認する。
- **成果物**：`src/dit.py`（`modulate`・`DiTBlock`・`DiT`・時系列用の `DiT1d`）、`phase14_dit_cifar.ipynb`
- **クリア条件**：CIFAR-10 で学習を回し、ノイズから「車・動物らしい形と色の塊」が生成される（条件なし生成）。くっきりした画像にならなくても、背景と物体が分かれていれば合格です。
- **つまずきポイント**：
  1. 6つのベクトルを出す `nn.Linear` と、最終出力層の `nn.Linear` は **重みもバイアスもゼロで初期化** する。こうすると学習開始時は各ブロックが恒等写像になり、安定して学習が始まります。誤ると開始直後に値が発散します。
  2. LayerNorm は `elementwise_affine=False`（自前の γ・β を持たない）にする。スケールとシフトは c から作るためです。
  3. CIFAR-10 は MNIST より格段に学習時間がかかります。RTX 3060 クラスで3〜6時間を想定し（共通基盤B）、チェックポイントからの再開を前提にしてください。

> **やること**
>
> 1. `modulate` と、条件 c から6つのベクトルを出す MLP を書き、出力層をゼロで初期化する。
> 2. `DiTBlock` と `DiT` を組み立て、「初期状態で恒等写像」「初期出力がゼロ」のテストを通す。
> 3. MNIST で短く学習し、動作を確かめる。
> 4. CIFAR-10 で本学習する。学習は数時間かかるので、チェックポイントから再開できる状態で始める。
> 5. FID を測り、`experiments.md` に記録する。
> 6. 時系列課題に進む。

```latex
\begin{aligned}
\mathrm{modulate}(h, \beta, \gamma) &= h \odot (1 + \gamma) + \beta \\
x &\leftarrow x + \alpha_1 \odot \mathrm{Attn}\big(\mathrm{modulate}(\mathrm{LN}(x), \beta_1, \gamma_1)\big) \\
x &\leftarrow x + \alpha_2 \odot \mathrm{FFN}\big(\mathrm{modulate}(\mathrm{LN}(x), \beta_2, \gamma_2)\big)
\end{aligned}
```

ゲート α がゼロから始まるため、学習初期は Attention と FFN の出力が加算されません。これが「Zero」の意味です。

- **関連論文**：Scalable Diffusion Models with Transformers / DiT（Peebles & Xie, 2022）

> **時系列課題（rppg\_v1）**：パッチ長16（16トークン）の 1D DiT で脈波の生成モデルを学習する。Phase 12 の 1D U-Net と **パラメータ数と学習時間をほぼ揃えて** 比べるのがポイント。Attention は離れた拍どうしを直接参照できるため、拍の間隔の規則性や呼吸によるゆっくりした変化で差が出るかに注目する。パッチ長を8・32にした場合も試す。記録：PSD距離・識別スコア・山の高さの比・学習時間（パッチ長ごと）。

> **コラム：ゼロで始めても学習が進む理由**
>
> ゲート α をゼロで始めると、Attention と FFN の出力は最初は足されません。それでも学習が止まらないのは、損失を α で微分した値が「Attention の出力そのもの」になり、ゼロではないからです。最初の数ステップで α が小さな値に育ち、各ブロックが少しずつ効き始めます。深いモデルを「何もしない状態」から安全に始められるので、学習開始直後の発散を防げます。Phase 20 の Cross-Attention や Phase 21 の LoRA も、同じ考え方でゼロから始めます。

### 第5章 確認問題

- **導出**：AdaLN-Zero でゲート α₁ = α₂ = 0 のとき、DiT Block が恒等写像になることを式で示せ（共通基盤Aのテスト例3の根拠）。
- **計算**：CIFAR-10（32×32）でパッチ4のときのトークン数と、1ヘッドあたりの Attention Map の要素数を求めよ。パッチを2にすると Attention の計算量はおよそ何倍になるか（答え：64トークン・4,096要素、約16倍）。
- **説明**：`view` だけで Unpatchify を書くと、Shape は合っているのに画素の位置が入れ替わることがある理由を説明せよ。

## 第6章 Latent表現と実用化テクニック（Phase 15〜17）

この章では、画素ではなく圧縮した潜在空間で拡散を行い（Latent Diffusion）、クラス指定（CFG）と高速サンプリング（DDIM）を加えて、Stable Diffusion と同じ骨格を完成させます。

### Phase 15：簡易 VAE と潜在空間（目安 4〜5日）

- **ゴール**：画像を潜在変数に圧縮・復元し、潜在空間の構造を可視化する。
- **学ぶこと**：エンコーダが出力する μ と log σ²、再パラメータ化トリック、損失 = 再構成誤差 + KLダイバージェンス。
- **データ**：MNIST
- **成果物**：`src/vae.py`（`reparameterize`・`kl_divergence`・`VAE`・`ConvVAE`・`ConvVAE1d`）、`phase15_vae.ipynb`
- **クリア条件**：(1) 潜在次元2のVAEで、テスト画像の潜在変数を数字ラベルで色分けした散布図を描き、数字ごとにまとまりが見える。(2) 潜在空間の格子点をデコードした画像グリッドを描ける。
- **つまずきポイント**：Phase 16 で使うVAEは、可視化用の「2次元ベクトル」ではなく、**空間構造を残した潜在**（例：32×32×3 → 8×8×4）が必要です。可視化用の小さなVAEとは別に、畳み込み型VAEをもう1つ作ります。畳み込み型ではKL項の重みを小さく（例：1e-3〜1e-4倍）しないと、復元画像がぼやけます。

> **やること**
>
> 1. 下の「手計算」で KL 項の値を確かめる。
> 2. エンコーダが μ と log σ² を出力する VAE を書き、再パラメータ化と損失を実装して `tests/test_phase15.py` を通す。
> 3. 潜在次元2の VAE で MNIST を学習し、散布図と格子点のデコード画像を描く。
> 4. Phase 16 用に、空間構造を残す畳み込み型 VAE（32×32×3 → 8×8×4）を別に学習し、再構成 FID を記録する。
> 5. 時系列課題に進む。

> **手計算：KL 項の大きさ**
>
> 下の式を使って、1次元の場合の KL 項を求める。
>
> 1. μ = 0、σ = 1
> 2. μ = 1、σ = 1
> 3. μ = 0、σ = 2（ln 4 ≈ 1.386）
>
> 答え：(1) 0（標準正規分布そのもの）　(2) 0.5　(3) ½(4 − 1.386 − 1) ≈ 0.807。平均がずれても、幅が広がっても罰金がかかる。

```latex
L = \left\| x - \hat{x} \right\|^2 + \frac{1}{2} \sum_j \left( \mu_j^2 + \sigma_j^2 - \log \sigma_j^2 - 1 \right)
```

- **関連論文**：Auto-Encoding Variational Bayes（Kingma & Welling, 2013）

> **時系列課題（rppg\_v1）**：`Conv1d` の畳み込み VAE で正解の脈波 (1, 256) を (4, 32) に圧縮する（値の数は 256 → 128 の半分）。再構成の波形相関に加え、Phase 12 と同じ「山の高さの比」で重複切痕が残るかを測る。KL 項の重みを 1e-2・1e-3・1e-4 と変え、圧縮で真っ先に失われるのが小さな拡張期の山のような細かい形であることを確かめる。記録：波形相関・山の高さの比（KL の重みごと）。この値が Phase 16 の品質の上限になる。

### Phase 16：Latent Diffusion の実装（目安 5〜7日）

- **ゴール**：VAEの潜在空間上で Phase 14 の DiT を学習し、デコーダ経由で画像を出力する。
- **学ぶこと**：エンコーダの凍結（`requires_grad_(False)`）、潜在のスケーリング、潜在の事前計算。
- **データ**：CIFAR-10（推奨）または CelebA（64×64に縮小。torchvision の自動ダウンロードは Google Drive の制限で失敗しやすいため、使う場合は手動で取得する）
- **成果物**：`phase16_latent_dit.ipynb`
- **クリア条件**：同じエポック数で Phase 14（画素空間）より1エポックあたりの学習時間が短いことを数値で示し、デコーダ経由で生成画像を出力できる。
- **つまずきポイント**：
  1. 潜在の値の大きさが標準正規分布とずれていると拡散がうまく働きません。学習データの潜在の標準偏差を計算し、その逆数を掛けて分散をおよそ1に揃えます（生成後はデコード前に戻す）。
  2. エンコーダは凍結するので、全データの潜在を **最初に1回だけ計算してファイルに保存** すると、学習が大幅に速くなります。
  3. 自作VAEの品質が上限になります。CelebAで顔の質を上げたい場合は、選択肢として `diffusers` ライブラリの公開済みVAE（Stable Diffusion用 `AutoencoderKL`）を借りる方法もあります。
- **関連論文**：High-Resolution Image Synthesis with Latent Diffusion Models（Rombach et al., 2022）

> **やること**
>
> 1. Phase 15 の畳み込み型 VAE のエンコーダを `requires_grad_(False)` で凍結する。
> 2. 全学習データの潜在を1回だけ計算してファイルに保存し、標準偏差の逆数を掛けて分散を約1にそろえる。
> 3. `torch.save({"latents": z, "scale": scale}, "checkpoints/phase16_latents.pt")` で保存し、`tests/test_phase16.py` で潜在の標準偏差が 0.8〜1.2 に入ることを確かめる。
> 4. 潜在上で DiT（パッチ2）を学習し、デコーダ経由で画像を生成する。
> 5. 1エポックの時間と FID を Phase 14 と並べて記録する。
> 6. 時系列課題に進む。

> **時系列課題（rppg\_v1）**：Phase 15 の VAE の潜在 (4, 32) 上で、パッチ長2（16トークン）の 1D DiT を学習する。Phase 14（信号空間）と比べ、1ステップの時間・総学習時間・各指標を並べる。速くなった分、重複切痕が失われていないかを波形で確認し、「速度と忠実さのトレードオフ」を自分の数値で説明する。記録：PSD距離・識別スコア・山の高さの比・学習時間。

### Phase 17：Classifier-Free Guidance（CFG）と DDIM（目安 5〜7日）

- **ゴール**：指定したクラスの画像を、20〜50ステップで生成する。
- **学ぶこと**：
  - **CFG**：クラスラベル y の埋め込みを t の埋め込みに足して条件 c とする。学習時に約10%の確率でラベルを「空クラス」に置き換え、1つのモデルに条件あり・なし両方を学ばせる。推論時は両方の予測を次の式で組み合わせる。
  - **DDIM**：学習済みモデルはそのままで、サンプリングだけを決定論的（η = 0）に変え、1000ステップから間引いたステップ列（例：50ステップ）で生成する。
- **成果物**：`src/diffusion.py` に `ddim_sample` と `cfg_combine` を追加、`src/dit.py` の `DiT` にクラス条件（`num_classes`）を追加、`phase17_cfg_ddim.ipynb`
- **クリア条件**：(1) w = 0, 1, 3, 7 で同じクラスを生成して並べ、w が大きいほどクラスの特徴がはっきりする（大きすぎると色が飽和する）ことを確認する。(2) DDIM 20〜50ステップで画像生成が完了し、DDPM 1000ステップとの所要時間を比較できる。
- **つまずきポイント**：w の定義は実装により2通りあります。下式（w = 1 で条件付き予測と一致）を採用し、混同しないようにします。DDIM のステップ列は `torch.linspace(T-1, 0, steps).long()` のように降順で作ります。

> **やること**
>
> 1. 下の「手計算」で CFG の合成式と DDIM の計算回数を確かめる。
> 2. Phase 16 のモデルにクラス埋め込みを足し、学習時に約10%の確率で空クラスに置き換える処理を入れて学習する。
> 3. CFG の合成と `ddim_sample` を実装し、`tests/test_phase17.py` を通す。
> 4. w = 0, 1, 1.5, 2, 3, 5, 7 で FID とクラス一致率を測り、折れ線グラフにする。
> 5. DDIM 20・50ステップと DDPM 1,000ステップの所要時間を比べる。
> 6. 時系列課題に進む（ここから実データ PPG-DaLiA も使う）。

> **手計算：CFG と DDIM の数字**
>
> 1. 条件なしの予測が 0.2、条件付きの予測が 0.5 のとき、w = 0・1・3 での合成値は？
> 2. CFG は1ステップでモデルを2回呼ぶ。DDIM 50ステップ＋CFG と、DDPM 1,000ステップ（CFG なし）では、モデルの呼び出し回数は何倍違うか？
>
> 答え：(1) 0.2、0.5、1.1（w > 1 では条件の方向へ「行き過ぎる」）　(2) 100回と 1,000回で、10分の1

CFGの合成式（ε\_θ(x\_t, t, ∅) は空クラスでの予測）：

```latex
\tilde{\epsilon} = \epsilon_\theta(x_t, t, \varnothing) + w \left( \epsilon_\theta(x_t, t, y) - \epsilon_\theta(x_t, t, \varnothing) \right)
```

DDIM の1ステップ（η = 0、s は間引いた次のステップ）：

```latex
\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\, \tilde{\epsilon}}{\sqrt{\bar{\alpha}_t}}, \qquad
x_s = \sqrt{\bar{\alpha}_s}\, \hat{x}_0 + \sqrt{1 - \bar{\alpha}_s}\, \tilde{\epsilon}
```

- **関連論文**：Classifier-Free Diffusion Guidance（Ho & Salimans, 2022）、Denoising Diffusion Implicit Models / DDIM（Song et al., 2020）

> **時系列課題（rppg\_v1 → PPG-DaLiA）**：拡散モデルで脈波を復元する。x\_t（1チャンネル）に観測信号（2チャンネル）を重ねて in\_ch = 3 の 1D U-Net（Phase 11）に入れ、学習時に約10%の確率で観測信号をゼロにして CFG を使えるようにする。(1) 合成のテストデータで、w = 0, 1, 2, 3 の復元の指標を測り、帯域フィルタ・Phase 5 の LSTM・Phase 7 の Transformer と並べる。(2) 同じ入力から 8 通り復元し、ばらつきの帯を描いて、突発的な動きの区間で帯が広がるかを確かめる。(3) 合成で学習したままのモデルを PPG-DaLiA のテスト被験者（S13〜S15）に適用し、復元した脈波の心拍数を心電図の正解と比べる。活動別（特に「運転」）にも集計する。(4) DDIM 10・20・50ステップで指標を比べる。記録：復元の指標（合成・実、w ごと、ステップ数ごと）。

> **コラム：「複数の答え」が出せることの価値**
>
> 運転中の心拍推定では、値そのものと同じくらい「その値を信じてよいか」が重要です。拡散モデルは同じ入力から何通りもの復元を出せるので、復元どうしのばらつきを信頼度の目安にできます。8 通りの復元からそれぞれ心拍数を推定し、そのばらつきが大きい窓ほど実際の誤差も大きいかを、PPG-DaLiA で確かめてみましょう。ばらつきの大きい窓を捨てたときに残りの誤差がどれだけ下がるかが、実用上の強みになります。

### 第6章 確認問題

- **導出**：N(μ, σ²) と N(0, 1) の KL ダイバージェンスが ½(μ² + σ² − log σ² − 1) になることを導け。
- **導出**：CFG の合成式で w = 0 と w = 1 のとき、それぞれ何の予測になるかを式で確かめよ（`test_phase17.py` の根拠）。
- **説明**：Latent Diffusion が速い理由を、トークン数と1ステップあたりの計算量で説明せよ。
- **説明**：DDIM が DDPM で学習したモデルを再学習なしで使える理由を、学習の損失が q(x\_t | x₀) にしか依存しないことから説明せよ。

## 第7章 発展：現代の主流手法（Phase 18〜21）

この章で、近年の画像生成モデルの論文を「自分の実装との差分」として読める水準に到達します。新しく学ぶのは、ノイズの付け方（18）、生成の定式化（19）、テキストによる条件付け（20）、既存モデルの軽量な微調整（21）の4点です。どれも第6章までの部品をほぼそのまま使います。

### Phase 18：cosine スケジュールと v-prediction（目安 4〜5日）

- **ゴール**：ノイズスケジュールと予測対象を変えると、品質と少ステップ生成が改善することを数値で確かめる。
- **学ぶこと**：線形スケジュールは小さな画像で早い段階から情報を壊しすぎる問題があり、cosine スケジュールはそれを緩やかにします。予測対象を ε から v に変えると、t の全域で学習が安定します。
- **成果物**：`src/diffusion.py` に `make_cosine_schedule` と v の変換関数（`v_target`・`x0_from_v`・`eps_from_v`）を追加、`phase18_cosine_v.ipynb`
- **クリア条件**：(1) 線形と cosine の ᾱ\_t を同じグラフに描き、同じ t の画像を並べて違いを示す。(2) Phase 17 と同じモデルを cosine + v-prediction で学習し、DDIM 20ステップ・50ステップの FID を Phase 17 と比較する。(3) `test_phase18.py` が通る。
- **つまずきポイント**：cosine では t = T 付近で β が1に近づきすぎるため、β を 0.999 で頭打ちにします。v で学習したモデルを DDIM で使うときは、下の式で x̂₀ と ε に変換してから更新式に入れます。

> **やること**
>
> 1. `make_cosine_schedule` を実装し、線形と cosine の ᾱ\_t を同じグラフに描く。
> 2. v と x̂₀・ε̂ の変換関数を書き、`tests/test_phase18.py` を通す。
> 3. Phase 17 と同じモデルを cosine＋v-prediction で学習し直す。
> 4. DDIM 20・50ステップの FID を Phase 17 と同じ表に並べる。
> 5. 時系列課題に進む。

```latex
\bar{\alpha}_t = \frac{f(t)}{f(0)}, \quad f(t) = \cos^2\left(\frac{t/T + s}{1 + s} \cdot \frac{\pi}{2}\right), \quad s = 0.008
```

```latex
v = \sqrt{\bar{\alpha}_t}\, \epsilon - \sqrt{1 - \bar{\alpha}_t}\, x_0, \qquad
\hat{x}_0 = \sqrt{\bar{\alpha}_t}\, x_t - \sqrt{1 - \bar{\alpha}_t}\, v, \qquad
\hat{\epsilon} = \sqrt{1 - \bar{\alpha}_t}\, x_t + \sqrt{\bar{\alpha}_t}\, v
```

- **関連論文**：Improved Denoising Diffusion Probabilistic Models（Nichol & Dhariwal, 2021）、Progressive Distillation for Fast Sampling of Diffusion Models（Salimans & Ho, 2022、v-prediction の提案）

> **時系列課題（rppg\_v1 → PPG-DaLiA）**：Phase 9 の「心拍が読めなくなる t」を cosine スケジュールでも測り、線形と比べる。そのうえで Phase 17 の復元モデルを cosine＋v-prediction で学習し直し、DDIM 10・20ステップでの復元の指標が、合成と PPG-DaLiA の両方で改善するかを確かめる。画像で効いた工夫が脈波でも同じように効くとは限らない点に注意して考察する。記録：心拍が読めなくなる t（2つのスケジュール）、ステップ数ごとの復元の指標（合成・実）。

### Phase 19：Flow Matching / Rectified Flow（目安 5〜7日）

- **ゴール**：ノイズとデータを直線で結ぶ定式化で学習し、少ないステップで生成する。
- **学ぶこと**：連続時間 t ∈ \[0, 1\] での直線補間、速度場 v\_θ の回帰、Euler 法による生成。DDPM の複雑な係数が不要になり、コードが大幅に短くなります。
- **成果物**：`src/flow.py`（`interpolate`・`flow_loss`・`euler_sample`）、`phase19_flow.ipynb`
- **クリア条件**：(1) まず Phase 10 の Swiss Roll で学習し、10ステップでも渦巻きが生成できる。(2) Phase 17 と同じモデルで画像を学習し、10・20・50ステップの FID を DDIM と同じ表で比較する。(3) `test_phase19.py` が通る。
- **つまずきポイント**：t は連続値なので、時間埋め込みには `t * 1000` を渡すと Phase 7 の sinusoidal 関数をそのまま使えます。t を一様分布ではなく中央寄り（logit-normal 分布）でサンプリングすると、画像では品質が上がりやすくなります。生成は t = 1（ノイズ）から t = 0（データ）へ向かって進めます。

> **やること**
>
> 1. 下の「手計算」で、直線の経路なら少ないステップで戻れる理由を確かめる。
> 2. `src/flow.py` に `flow_loss` と `euler_sample` を実装し、`tests/test_phase19.py` を通す。
> 3. Swiss Roll で学習し、10ステップでも渦巻きが生成できることを確かめる。
> 4. Phase 17 と同じモデルで画像を学習し、10・20・50ステップの FID を DDIM と同じ表で比べる。
> 5. 時系列課題に進む。

> **手計算：直線なら1ステップで戻れる**
>
> x₀ = 2、ε = −1 の1点だけを考える。補間は x\_t = (1 − t)·x₀ ＋ t·ε。
>
> 1. t = 1 と t = 0.5 のときの x\_t は？
> 2. 真の速度 v = ε − x₀ は？
> 3. x₁ から Δt = 1 の Euler 法を1回だけ実行するとどこに着くか？
>
> 答え：(1) −1 と 0.5　(2) −3　(3) −1 − 1 × (−3) = 2 で、x₀ にちょうど戻る。実際のデータでは多くの x₀ の経路が交差するので、学習された速度は曲がり、数ステップが必要になる。

```latex
x_t = (1 - t)\, x_0 + t\, \epsilon, \qquad
L = \mathbb{E}_{x_0, \epsilon, t}\left[ \left\| v_\theta(x_t, t) - (\epsilon - x_0) \right\|^2 \right]
```

```latex
x_{t - \Delta t} = x_t - \Delta t \cdot v_\theta(x_t, t) \qquad (t = 1 \rightarrow 0)
```

```python
def flow_loss(model, x0):
    t = torch.rand(x0.size(0), device=x0.device)
    eps = torch.randn_like(x0)
    tt = t.view(-1, *[1] * (x0.dim() - 1))
    xt = (1 - tt) * x0 + tt * eps
    return F.mse_loss(model(xt, t * 1000), eps - x0)

@torch.no_grad()
def euler_sample(model, shape, steps=20, device="cuda"):
    x = torch.randn(shape, device=device)
    ts = torch.linspace(1, 0, steps + 1, device=device)
    for t, t_next in zip(ts[:-1], ts[1:]):
        v = model(x, torch.full((shape[0],), t.item() * 1000, device=device))
        x = x - (t - t_next) * v
    return x
```

- **関連論文**：Flow Matching for Generative Modeling（Lipman et al., 2022）、Flow Straight and Fast: Rectified Flow（Liu et al., 2022）、Scaling Rectified Flow Transformers for High-Resolution Image Synthesis（Esser et al., 2024）

> **時系列課題（rppg\_v1 → PPG-DaLiA）**：Phase 17 と同じ復元モデルの構造を Flow Matching で学習し、Euler 法 1・2・5・10・20ステップで復元する。合成と PPG-DaLiA の両方で、Phase 17（DDIM）・Phase 18 と同じ表に並べ、「何ステップで実用的な品質に届くか」を比べる。車載機器のように計算資源が限られる場合、このステップ数がそのまま処理時間になる。記録：ステップ数ごとの復元の指標（合成・実）、1窓あたりの処理時間。

### Phase 20：テキスト条件付け（Cross-Attention）（目安 5〜7日）

- **ゴール**：クラス番号ではなく文章で生成内容を指示できる DiT を作る。
- **学ぶこと**：事前学習済みテキストエンコーダ（CLIP）を凍結して文章を埋め込みの系列に変換し、DiT Block の Self-Attention と FFN の間に Cross-Attention（Query は画像トークン、Key と Value はテキストトークン）を挟みます。
- **データ**：CIFAR-10 のクラス名から「a photo of a cat」「a blurry photo of a cat」「a close-up of a cat」のように複数の文型でキャプションを作る。
- **準備**：`transformers` は導入済み。`openai/clip-vit-base-patch32` のテキストエンコーダを使う（初回に約600MBを自動ダウンロード）。全キャプションの埋め込みは最初に1回だけ計算してファイルに保存する。
- **成果物**：`src/dit.py` に `CrossAttention`・`TextDiTBlock`・`TextDiT` を追加、`phase20_text_dit.ipynb`
- **クリア条件**：(1) 「a photo of a ship」などの文章で該当クラスの画像が生成され、クラス一致率を測定できる。(2) 学習時に使っていない文型（例：「a picture of a horse」）でも狙ったクラスが生成される。(3) `test_phase20.py` が通る。
- **つまずきポイント**：CFG の「条件なし」は空文字列 `""` の埋め込みで表し、学習時に約10%の確率で置き換えます。Cross-Attention の出力層もゼロ初期化すると、学習初期を安定させられます。

> **やること**
>
> 1. CLIP のテキストエンコーダを読み込んで凍結する（`transformers` は導入済み）。
> 2. CIFAR-10 のクラス名から複数の文型でキャプションを作り、全キャプションの埋め込みを1回だけ計算して保存する。
> 3. `CrossAttention` を実装し、DiT Block の Self-Attention と FFN の間に挟む（出力層はゼロ初期化）。
> 4. `tests/test_phase20.py` を通してから学習する。
> 5. 学習に使っていない文型でも狙ったクラスが生成されるかを確かめる。
> 6. 時系列課題に進む。

```latex
\mathrm{CrossAttn}(x, c) = \mathrm{softmax}\left(\frac{(x W_Q)(c W_K)^\top}{\sqrt{d_k}}\right)(c W_V), \qquad
x \leftarrow x + \mathrm{CrossAttn}(\mathrm{LN}(x), c)
```

- **関連論文**：High-Resolution Image Synthesis with Latent Diffusion Models（Rombach et al., 2022、3.3節）、PixArt-α（Chen et al., 2023、DiT への Cross-Attention 導入）、Learning Transferable Visual Models From Natural Language Supervision / CLIP（Radford et al., 2021）

> **時系列課題（PPG-DaLiA）**：実データの心拍数ラベルと活動ラベルから「driving, heart rate 85 bpm」のようなキャプションを作り、CLIP の文章埋め込みで条件付けて、訓練被験者の脈波＋加速度の窓を生成するモデルを学習する。比較として、心拍数の **数値そのもの** を sinusoidal 埋め込みにし、活動をクラス埋め込みにして AdaLN で注入するモデルも作る。生成した脈波に帯域フィルタ＋`estimate_hr` をかけ、指定した心拍数との誤差を測る。CLIP が数値の大小をうまく表せず、数値条件の方が精度が高くなることを確かめ、条件の表し方の重要性を考察する。さらに、訓練データに少ない「運転中で 140 bpm」のような組み合わせを指定し、どこまでもっともらしい脈波が出るかを試す。記録：指定心拍数との平均絶対誤差 \[bpm\]（文章条件・数値条件、よくある組み合わせ・まれな組み合わせ）。

### Phase 21：LoRA による微調整（目安 3〜4日）

- **ゴール**：学習済みモデルの重みを固定したまま、ごく少数の追加パラメータで新しいデータに適応させる。
- **学ぶこと**：重み W に低ランクの差分 BA を足す LoRA。B をゼロ初期化するため、適用直後は元のモデルと完全に同じ出力になります。
- **データ**：Phase 17 のモデル（CIFAR-10 で学習）を、torchvision の SVHN（家の番地の数字画像）1,000枚に適応させる。
- **成果物**：`src/lora.py`（`LoRALinear`、`apply_lora`、`merge_lora`）、`phase21_lora.ipynb`
- **クリア条件**：(1) LoRA（r = 8、Attention の Q・V に適用）で 5,000 ステップ学習し、SVHN 風の数字画像が生成される。(2) 学習可能パラメータが全体の2%未満であることを表示する。(3) LoRA を元の重みに統合（merge）しても出力が変わらないことを確認する。(4) `test_phase21.py` が通る。
- **つまずきポイント**：元の層の `requires_grad_(False)` を忘れると、全パラメータが学習されて LoRA の意味がなくなります。オプティマイザには LoRA のパラメータだけを渡します。

> **やること**
>
> 1. `src/lora.py` に `LoRALinear` と、モデルの中の Q・V の層を置き換える `apply_lora` を実装する。
> 2. 「適用直後は元の層と出力が一致」「学習可能パラメータ数 = r × (入力 ＋ 出力)」のテストを通す。
> 3. Phase 17 のモデルを SVHN 1,000枚で 5,000ステップ微調整し、学習可能パラメータが全体の2%未満であることを表示する。
> 4. `merge_lora` で元の重みに統合し、出力が変わらないことを確かめる。
> 5. 時系列課題に進む。

```latex
h = W x + \frac{\alpha}{r} B A x, \qquad A \in \mathbb{R}^{r \times d_{in}},\ B \in \mathbb{R}^{d_{out} \times r},\ B_{\text{init}} = 0
```

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        dev = base.weight.device   # GPU 上のモデルに後から適用しても動くよう、base と同じデバイスに作る
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=dev) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
```

- **関連論文**：LoRA: Low-Rank Adaptation of Large Language Models（Hu et al., 2021）

> **時系列課題（rppg\_v1 → PPG-DaLiA）**：「合成データで事前学習した生成モデルは、少ない実データへの適応を助けるか」を確かめる。(1) rppg\_v1 の観測信号を、心拍数を数値条件にして生成するモデルを事前学習する。(2) PPG-DaLiA の訓練被験者のうち **2名分だけ** を使い、(a) LoRA（r = 8）、(b) 全パラメータの微調整、(c) 実データだけでゼロから学習、の3通りで適応させる。(3) テスト被験者との PSD距離・識別スコアで生成の質を比べる。(4) 心拍推定器（小さな 1D CNN の回帰）を「実データ2名分だけ」と「実データ2名分＋生成データ」で学習し、テスト被験者の心拍MAEを比べる（生成データによるデータ拡張の効果）。記録：生成の指標（3通り）、心拍推定器の MAE（拡張あり・なし）、学習可能パラメータ数。最終課題の準備を兼ねる。

### 第7章 確認問題

- **導出**：v の定義式から x̂₀ と ε̂ の式を導け（ヒント：ᾱ\_t + (1 − ᾱ\_t) = 1 を使う）。
- **導出**：Flow Matching の補間で、x₀ を1点に固定したときの真の速度が ε − x₀ になり、Euler 法が1ステップでも厳密に x₀ に戻ることを示せ。
- **説明**：Cross-Attention と AdaLN-Zero は、どちらも条件を注入する仕組みである。系列（文章）の条件に Cross-Attention が向く理由を3行で説明せよ。
- **説明**：LoRA の B をゼロ、A をゼロ以外で初期化する理由を、逆に初期化した場合と比べて説明せよ。

## 最終課題：実データ PPG-DaLiA で仮説を検証する

最終課題は時系列トラックの総仕上げです。スコアボードに記録してきた結果から仮説を立て、PPG-DaLiA で次の2つの問いに自分の数値で答えます。目安は2〜3週間です。

1. **合成データで効いた設計判断は、実データでも同じ順に効くか。**
2. **生成モデルで作ったデータで、心拍推定器を強くできるか。**

> **やること**
>
> 1. `rppg_scoreboard.md` の Phase 5〜21 の行から、指標の改善幅が大きかった変更（モデル構造、潜在化、スケジュール、定式化、条件の表し方）を上位3つ選び、実データでの順位を予想して書き留める。
> 2. PPG-DaLiA の訓練被験者（S1〜S10）を使い、主要な復元モデル（Phase 5 の LSTM、Phase 17 の拡散、Phase 19 の Flow Matching）を「合成で事前学習 → 実データで微調整」する。実データにはきれいな正解波形がないので、微調整では「復元した脈波の心拍数が正解に近づくこと」を目的にする工夫を自分で設計する（例：安静時の窓を正解の代わりに使う、心拍数の推定誤差を損失に加える）。
> 3. テスト被験者（S13〜S15）で、下の「評価の表」のすべての指標を測り、予想した順位と比べる。
> 4. 順位が崩れた場合は、合成データに欠けていた性質（脈波の形の個人差、歩行のような周期的な動き、センサの外れなど）を特定する。
> 5. Phase 21 の方法で生成データを作り、心拍推定器を「実データだけ」「実データ＋生成データ」で学習して比べる。使う実データの人数を 2・5・10名と変え、生成データが効くのは実データが少ないときだけかを確かめる。
> 6. 発展（任意）：特定した性質を加えた `rppg_v2` を設計して再実験し、合成データで事前学習する価値が上がるかを確かめる。

### 評価の表

| 評価 | 測るもの | 方法 | 良い結果 |
| --- | --- | --- | --- |
| 心拍MAE | 復元の実用上の精度 | 復元した脈波の `estimate_hr` と、心電図由来の正解心拍数の差。全体と活動別（特に運転）で集計 | 帯域フィルタの基準線より小さい |
| 脈波SNR | 復元した波形のきれいさ | 正解心拍数を使って `pulse_snr` を計算 | 基準線より大きい |
| 信頼度と誤差の対応 | 「あやしい窓」を見分けられるか | 8通りの復元の心拍数のばらつきと、実際の誤差の相関 | 正の相関。ばらつきの大きい窓を除くと MAE が下がる |
| 識別スコア | 生成データの本物らしさ | 本物と生成を見分ける分類器の正解率 − 0.5 の絶対値 | 0 に近い |
| データ拡張の効果 | 生成データの実用上の価値 | 心拍推定器のテスト MAE を、生成データあり・なし・実データの人数ごとに比較 | 生成データありの方が小さい |

> **コラム：被験者単位で分ける理由**
>
> 脈波の形は人ごとに特徴があるため、同じ人の窓が訓練とテストの両方に入ると、モデルは「その人の脈波を覚える」だけで良い成績を出せてしまいます。実際の運用では、初めて会う人の心拍を推定するので、被験者単位で分けた成績だけが本当の実力を表します。時間に余裕があれば、15名を順に1名ずつテストに回す「被験者一人抜き交差検証（leave-one-subject-out）」で、成績のばらつきも確かめます。

### 提出物（自分用のまとめ）

- [ ] `src/` と `tests/` 一式（`test_dalia_data.py` を含む）
- [ ] `rppg_scoreboard.md`：合成と実データの結果を並べた比較表
- [ ] 予想した順位と実際の順位を並べた表
- [ ] 活動別の心拍MAEの表（運転を含む）、信頼度と誤差の散布図
- [ ] データ拡張の効果の図（横軸：実データの人数、縦軸：テスト MAE）
- [ ] 1ページの考察：合成と実データで何が違ったか、実用化に向けて次に何をすべきか

* **関連論文**：Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks（Reiss et al., 2019、PPG-DaLiA の提案）、Robust Pulse Rate From Chrominance-Based rPPG（de Haan & Jeanne, 2013、脈波SNRの考え方）、Diffusion-TS: Interpretable Diffusion for General Time Series Generation（Yuan & Qiao, 2024）

## 付録

### A. トラブル対処表

| 症状 | よくある原因 | 対処 |
| --- | --- | --- |
| `torch.cuda.is_available()` が False、バージョンに `+cpu` が付く | PyPI から CPU 版が入った | pyproject.toml の `[tool.uv.sources]` と `[[tool.uv.index]]` を確認し、`uv sync` をやり直す |
| `uv sync` で torch が見つからない | `nvidia-smi` の CUDA Version より新しい cu 版を指定した、または Python が 3.12 以外 | `cu128` を `cu126` に変更、`requires-python` を確認 |
| `nvidia-smi` が認識されない | NVIDIA ドライバ未導入 | 第0章の手順1 |
| `uv` / `git` が見つからない | インストール後に PowerShell を開き直していない | PowerShell を開き直す。だめならPCを再起動 |
| 「このシステムではスクリプトの実行が無効」 | `Activate.ps1` を実行しようとした | 有効化せず `uv run ...` を使う |
| DataLoader で止まる、処理が何度も走る | Windows の spawn 方式（`__main__` ガードなし） | `if __name__ == "__main__":` を付ける。ノートブックでは `num_workers=0` |
| `CUDA out of memory` | バッチ・解像度が大きい、推論で勾配を保持 | バッチ半分 → 解像度半分、推論を `torch.no_grad()` で囲む、カーネル再起動 |
| `Expected all tensors to be on the same device` | モデルかデータの片方だけGPU | `model.to(device)` と `x.to(device)` を両方確認、t も転送する |
| `mat1 and mat2 shapes cannot be multiplied` | 全結合層の入力次元の計算ミス | ダミー入力で直前の `x.shape` を `print` |
| `view size is not compatible` | `transpose` 後に `view` を使用 | `reshape` か `.contiguous().view` |
| Lossが `nan` になる | 学習率が高い、AdaLN-Zero の初期化ミス、log(0) | 学習率を1/10、ゼロ初期化テストを実行、`clamp` で下限を設ける |
| Lossが下がらない | `zero_grad` 忘れ、ラベルの形ずれ | 1バッチ過学習テストを実施 |
| 生成画像が灰色・ぼやける | \[−1, 1\] 正規化忘れ、学習不足 | 正規化を確認、EMA重みで生成、学習を延長 |
| 生成画像がノイズのまま | サンプリング式の係数ミス、t のインデックスずれ | 理想モデル（oracle）テストを実行（共通基盤A テスト例2） |
| FID の初回計算で失敗 | Inception 重みのダウンロード失敗、torch-fidelity 未導入 | ネット接続を確認、`torchmetrics[image]` が入っているか確認 |
| ファイルの文字化け | 既定の文字コードが UTF-8 でない | `encoding="utf-8"` を指定 |

### B. 進捗チェックリスト

- [ ] 第0章：`test_env.py` がすべて通った
- [ ] 共通基盤：`conftest.py`、`src/utils.py`、`experiments.md` を用意した
- [ ] Phase 1：(N, D) → (B, C, H, W) の変形
- [ ] Phase 2：手計算と `.grad` が一致
- [ ] Phase 3：Loss曲線と決定境界を描画
- [ ] Phase 4：MNIST テスト精度95%以上
- [ ] Phase 5：サイン波の未来予測
- [ ] 第1章 確認問題
- [ ] Phase 6：Attention Map を可視化、標準実装と一致
- [ ] Phase 7：TransformerBlock 完成
- [ ] Phase 8：ミニViTで MNIST 分類
- [ ] 第2章 確認問題
- [ ] Phase 9：Swiss Roll がノイズに崩れる過程を描画
- [ ] Phase 10：ノイズから Swiss Roll を生成する GIF、oracle テスト合格
- [ ] 第3章 確認問題
- [ ] Phase 11：U-Net の入出力Shape一致
- [ ] Phase 12：手書き数字を生成、FID 20以下
- [ ] 第4章 確認問題
- [ ] Phase 13：patchify → unpatchify の完全一致
- [ ] Phase 14：CIFAR-10 で DiT による生成、FID を記録
- [ ] 第5章 確認問題
- [ ] Phase 15：潜在空間の散布図、再構成FIDを記録
- [ ] Phase 16：Latent DiT で生成、学習時間を Phase 14 と比較
- [ ] Phase 17：w と FID・クラス一致率のグラフ、DDIM 高速生成
- [ ] 第6章 確認問題
- [ ] Phase 18：cosine + v-prediction で FID を比較
- [ ] Phase 19：Flow Matching で少ステップ生成
- [ ] Phase 20：文章からの生成、未学習の文型でも生成
- [ ] Phase 21：LoRA で SVHN に適応、merge 後も出力一致
- [ ] 第7章 確認問題
- [ ] 時系列トラック：Phase 1〜21 の時系列課題を解き、スコアボードを更新した
- [ ] 最終課題：実データで仮説を検証し、比較レポートをまとめた

### C. 論文リスト（読む順）

| Phase | 論文 | 著者・年 | 最初に読む箇所 |
| --- | --- | --- | --- |
| 5 | Long Short-Term Memory | Hochreiter & Schmidhuber, 1997 | ゲートの図と式 |
| 7 | Attention Is All You Need | Vaswani et al., 2017 | 3章（モデル構造） |
| 8 | An Image is Worth 16x16 Words | Dosovitskiy et al., 2020 | 3.1節と図1 |
| 10 | Denoising Diffusion Probabilistic Models | Ho et al., 2020 | Algorithm 1・2 |
| 14 | Scalable Diffusion Models with Transformers | Peebles & Xie, 2022 | 3.2節と図3（AdaLN-Zero） |
| 15 | Auto-Encoding Variational Bayes | Kingma & Welling, 2013 | 2.4節（再パラメータ化） |
| 16 | High-Resolution Image Synthesis with Latent Diffusion Models | Rombach et al., 2022 | 3章と図3 |
| 17 | Classifier-Free Diffusion Guidance | Ho & Salimans, 2022 | Algorithm 1・2 |
| 17 | Denoising Diffusion Implicit Models | Song et al., 2020 | 4.1節（サンプリング式） |
| 18 | Improved Denoising Diffusion Probabilistic Models | Nichol & Dhariwal, 2021 | cosine スケジュールの節 |
| 18 | Progressive Distillation for Fast Sampling of Diffusion Models | Salimans & Ho, 2022 | v-prediction の定義 |
| 19 | Flow Matching for Generative Modeling | Lipman et al., 2022 | 条件付き Flow Matching の損失 |
| 19 | Flow Straight and Fast: Rectified Flow | Liu et al., 2022 | 直線補間と Euler 法 |
| 19 | Scaling Rectified Flow Transformers for High-Resolution Image Synthesis | Esser et al., 2024 | t のサンプリング分布の比較 |
| 20 | Learning Transferable Visual Models From Natural Language Supervision（CLIP） | Radford et al., 2021 | 手法の概要図 |
| 20 | PixArt-α | Chen et al., 2023 | DiT への Cross-Attention 導入部分 |
| 21 | LoRA: Low-Rank Adaptation of Large Language Models | Hu et al., 2021 | 4章（手法） |
| 時系列トラック | Robust Pulse Rate From Chrominance-Based rPPG | de Haan & Jeanne, 2013 | 脈波SNRの定義と体動による歪みの説明 |
| 時系列トラック | Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks（PPG-DaLiA） | Reiss et al., 2019 | データセットの節と評価の節 |
| 最終課題 | Diffusion-TS | Yuan & Qiao, 2024 | モデル構造と評価の節 |

論文は全文を読む必要はありません。まず「最初に読む箇所」の式と図を、自分のコードと1対1で対応させることを目標にしてください。
