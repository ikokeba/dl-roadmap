# PyTorch の基礎から 拡散モデル完全ロードマップ

U-Net → DiT → Flow Matching ／ 脈波の復元と生成

全21Phase・7章と最終課題で、ノイズから画像と信号を生み出すモデルをゼロから自作する学習用リポジトリです。
各Phaseの合否は自動テスト（pytest）と数値指標（FID など）で判定します。
裏のテーマとして、体の動きで汚れた脈波（rPPG）を復元・生成し、合成データから公開の実データ（PPG-DaLiA）へ進みます。

- 📘 **ロードマップ本文**：[docs/roadmap.html](docs/roadmap.html)（ブラウザで開く。進捗チェックはブラウザに保存されます）
- 📝 同じ内容の Markdown 版：[docs/roadmap.md](docs/roadmap.md)

## 前提とするPC

| 項目 | 最低 | 推奨 |
| --- | --- | --- |
| OS | Windows 10 64bit | Windows 11 64bit |
| GPU | NVIDIA RTX 3060 など（VRAM 8GB） | VRAM 12GB 以上 |
| メモリ | 16GB | 32GB |
| 空きディスク | 30GB | 100GB（SSD） |

Phase 1〜10 は GPU がなくても進められます（[GPU がない場合](#gpu-がない場合)）。
Mac / Linux でも動きますが、手順は Windows を前提に書いています。

## はじめに（初期設定・1時間ほど）

### 1. ツールを入れる

PowerShell で次を1行ずつ実行し、**PowerShell を開き直して** `git --version` と `uv --version` が表示されれば OK です。

```powershell
winget install --id Git.Git -e
winget install --id Microsoft.VisualStudioCode -e
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Python 本体を別に入れる必要はありません（uv が Python 3.12 を自動で用意します）。

### 2. NVIDIA ドライバを確認する

PowerShell で `nvidia-smi` を実行し、右上の **CUDA Version** を確認します。

- **12.8 以上**（13.x を含む）：そのまま次へ。
- **12.6〜12.7**：ドライバを更新するのがおすすめです。更新できない場合は `pyproject.toml` の `cu128` を3か所とも `cu126` に置き換えます。
- `nvidia-smi` が見つからない：NVIDIA の公式サイト（または NVIDIA App）からドライバを入れます。

CUDA Toolkit と cuDNN の個別インストールは **不要** です（PyTorch に同梱されています）。

### 3. リポジトリを取得して依存関係を入れる

作業フォルダは **日本語・空白を含まず、OneDrive の同期対象外の場所**（例：`C:\dev`）にします。

```powershell
mkdir C:\dev; cd C:\dev
git clone <このリポジトリのURL> dl-roadmap
cd dl-roadmap
uv sync
```

`uv sync` は初回に数GB（PyTorch の CUDA 版など）をダウンロードするので、10分前後かかります。

### 4. 動作確認

```powershell
uv run pytest tests/test_env.py -v
```

3件すべて `PASSED` なら準備完了です（GPU のない PC では3件とも `SKIPPED`）。
続けて全体のテストを流し、エラーが出ないことを確かめます。

```powershell
uv run pytest
```

最初は、完成済みの部品（データ生成・評価関数）のテストが `passed`、まだ実装していない Phase のテストが `skipped` になります。`failed` や `error` が出なければ OK です。

### 5. VS Code の準備

1. VS Code でこのフォルダ（`C:\dev\dl-roadmap`）を開く。
2. 右下に出る「推奨拡張機能をインストール」から **Python** と **Jupyter** を入れる。
3. `notebooks/phase01_numpy.ipynb` を開き、右上の「カーネルの選択」で **`.venv`（Python 3.12）** を選ぶ。

インタープリタは `.vscode/settings.json` で `.venv` を既定にしてあります。
ターミナルでは仮想環境の有効化（`Activate.ps1`）は不要で、**すべて `uv run` を頭に付けて実行** します。

### 6. データを先にダウンロードしておく（推奨）

各ノートブックでも自動でダウンロードされますが、**CIFAR-10 の配布元は回線によって非常に遅く（15〜30分かかることがあります）**、学習の途中で止まったように見えます。初期設定のうちにまとめて済ませておくのがおすすめです。

```powershell
uv run python scripts/download_datasets.py          # MNIST・CIFAR-10・SVHN
uv run python scripts/download_datasets.py --all    # ＋ FID 用の Inception・CLIP
uv run python scripts/prepare_rppg.py               # 合成データ rppg_v1（数秒）
```

実データ PPG-DaLiA（約2.7GB）は Phase 17 の前に準備します（[データ](#データ)）。

## 学習の進め方

ロードマップを上から順に読み、Phaseごとに `notebooks/phaseNN_*.ipynb` を開いて「やること」を進めます。

### 1Phaseの作業の流れ

1. ロードマップでそのPhaseの「クリア条件」を読み、`tests/test_phaseNN.py` を開いて到達点を把握する。
2. ノートブックの先頭のセル（共通セットアップ）を実行する。
3. `src/` の雛形（`raise NotImplementedError` の関数）を実装する。関数名・引数・戻り値の Shape は docstring に書いてあります。
4. ノートブックの「テストを実行する」セル、またはターミナルで次を実行し、すべて `PASSED` にする。

   ```powershell
   uv run pytest tests/test_phase06.py -v
   ```

5. 学習が必要な Phase は、ノートブックで学習してチェックポイントを `checkpoints/` に保存し、`slow` 印のテストで性能を判定する。
6. 最後に過去の Phase を壊していないか確かめる。

   ```powershell
   uv run pytest -m "not slow"
   ```

7. 結果を `experiments.md`（画像の実験）と `rppg_scoreboard.md`（時系列トラック）に1行ずつ記録する。

### テストの表示について

| 実行のしかた | 未実装の関数のテスト |
| --- | --- |
| ファイルを指定（`uv run pytest tests/test_phase06.py -v`） | **FAILED**（テスト自体が動いている証拠。ロードマップどおり） |
| 全体（`uv run pytest`、`uv run pytest -m "not slow"`） | **SKIPPED（未実装）**。まだ着手していない Phase で赤くならない |

`slow` 印のテストは、学習済みのチェックポイントや `outputs/metrics.json`（`src.utils.save_metric` で記録した FID など）がまだ無ければ SKIPPED になります。

### ノートブックのセルの種類

- 普通のセル：そのまま実行できる準備・可視化のコード。
- `# TODO` のあるセル：自分で書くところ。`...` の部分を埋めます。
- 自分の実装を呼ぶ確認セル：実装が終わるまではエラーになって正常です。

`src/` のファイルを編集すると、ノートブックは自動で読み直します（`%autoreload`）。
それでもおかしいときは「カーネルの再起動」をします。

### 長い学習（Phase 12 以降）

数十分を超える学習は、ノートブックではなくスクリプトで実行します（ノートブックを閉じると止まる・Windows では DataLoader の `num_workers>0` が使えないため）。
`scripts/train_template.py` をコピーして TODO を埋め、次のように実行します。

```powershell
uv run python scripts/train_phase14.py
uv run python scripts/train_phase14.py --resume    # チェックポイントから再開
uv run tensorboard --logdir runs                    # 別の PowerShell で。http://localhost:6006 を開く
```

### 答え合わせ

模範解答と、実際に学習・評価まで実行した結果（図・数値）は [`solutions/`](solutions/README.md) にあります。
**自分で解いてから** 開いてください。解答に対してテストを実行することもできます（[solutions/README.md](solutions/README.md)）。

## フォルダ構成

```text
dl-roadmap/
├── README.md
├── pyproject.toml / uv.lock     # 依存関係（uv sync で .venv に入る）
├── docs/
│   ├── roadmap.html             # ロードマップ本文（ブラウザで読む）
│   └── roadmap.md               # 本文の正本（Markdown）
├── notebooks/                   # phase01_numpy.ipynb 〜 phase21_lora.ipynb、final_dalia.ipynb
├── src/                         # 自分で実装する部品（雛形から始める）
│   ├── basics.py                #   Phase 1・2   配列の変形・自動微分
│   ├── mlp.py                   #   Phase 3      MLP と学習ループ
│   ├── cnn.py                   #   Phase 4      CNN・1D CNN（判定器）
│   ├── lstm.py                  #   Phase 5      LSTM
│   ├── attention.py             #   Phase 6      Attention
│   ├── transformer.py           #   Phase 7      Transformer Block・sinusoidal 埋め込み
│   ├── patch.py                 #   Phase 8・13  Patchify / Unpatchify
│   ├── vit.py                   #   Phase 8      ミニ ViT
│   ├── diffusion.py             #   Phase 9・10・17・18  拡散のアルゴリズム
│   ├── unet.py                  #   Phase 11     U-Net
│   ├── dit.py                   #   Phase 14・17・20     DiT
│   ├── vae.py                   #   Phase 15     VAE
│   ├── flow.py                  #   Phase 19     Flow Matching
│   ├── lora.py                  #   Phase 21     LoRA
│   ├── utils.py                 #   （完成済み）シード固定・チェックポイント・計測・EMA・記録
│   ├── fid.py                   #   （完成済み）FID の計算
│   ├── paths.py                 #   （完成済み）フォルダのパス
│   ├── rppg_data.py             #   （完成済み）合成データ rppg_v1
│   ├── rppg_eval.py             #   （完成済み）時系列の評価関数・基準線
│   └── dalia_data.py            #   （完成済み）実データ PPG-DaLiA
├── tests/                       # Phaseごとの自動テスト（conftest.py・test_env.py・test_phaseNN.py など）
├── scripts/                     # データ準備・FID の確認・長い学習の雛形
├── tools/                       # ロードマップ本文の管理用
├── solutions/                   # 答え合わせ用：模範解答（src）と実行済みノートブック
├── experiments.md               # 実験記録（画像）
├── rppg_scoreboard.md           # スコアボード（時系列トラック）
├── data/                        # データセット（自動ダウンロード。Git 管理外）
├── runs/                        # TensorBoard ログ（Git 管理外）
├── checkpoints/                 # 学習済みの重み（Git 管理外）
└── outputs/                     # 図・GIF・評価値（Git 管理外）
```

## データ

| データ | 使う Phase | 準備 | ライセンス |
| --- | --- | --- | --- |
| MNIST | 4・8・12・14・15 | 自動ダウンロード | — |
| CIFAR-10 | 14〜20 | 自動ダウンロード | — |
| SVHN | 21 | 自動ダウンロード | — |
| rppg_v1（合成） | 1〜21 | `uv run python scripts/prepare_rppg.py`（Phase 1 のノートブックでも作れる） | — |
| PPG-DaLiA（実データ） | 17〜21・最終課題 | `uv run python scripts/prepare_dalia.py` | CC BY 4.0 |

PPG-DaLiA（Reiss et al., 2019、UCI Machine Learning Repository #495）は約2.7GB をダウンロードし、
被験者1人分ずつ展開・窓分割して `data/dalia/dalia_v1.pt`（約130MB）を作ります（ダウンロード後15〜20分）。
全部を一度に展開すると約24GBになるため、スクリプトは1人分ずつ展開して消しながら進めます（作業中の空き容量は最大8GBほど）。
完成後に `uv run python scripts/prepare_dalia.py --cleanup` を実行すると、残った `data.zip`（2.7GB）を消せます。成果物や資料に使うときは、データセット名・作成者・ライセンスを明記してください。

## GPU がない場合

`pyproject.toml` の `[tool.uv.sources]` と `[[tool.uv.index]]` の2ブロックを削除してから `uv sync` すると、CPU 版の PyTorch が入ります。
Phase 1〜10 は CPU で進められます。`gpu` 印のテストは自動で SKIPPED になります。

## 困ったとき

まず [ロードマップの付録A「トラブル対処表」](docs/roadmap.html) を確認してください。よくあるものを抜き出します。

| 症状 | 対処 |
| --- | --- |
| `test_torch_is_cuda_build` が失敗（バージョンに `+cpu`） | `pyproject.toml` の `[tool.uv.sources]` を確認し、`uv sync` をやり直す |
| `uv` / `git` が見つからない | インストール後に PowerShell を開き直す。だめなら PC を再起動 |
| 「このシステムではスクリプトの実行が無効」 | `Activate.ps1` を使わず、`uv run ...` で実行する |
| ノートブックで `ModuleNotFoundError: No module named 'src'` | 先頭の共通セットアップのセルを実行したか確認する |
| DataLoader で止まる・処理が何度も走る | ノートブックでは `num_workers=0`。スクリプトは `if __name__ == "__main__":` の下に書く |
| `CUDA out of memory` | バッチを半分 → 解像度を半分。推論は `torch.no_grad()` の中で。カーネルの再起動 |
| グラフの日本語が □ になる | 共通セットアップのセルを実行する（日本語フォントを自動設定） |
| CIFAR-10 のダウンロードが進まない・途中で失敗する | 配布元が混んでいることがある。ブラウザで https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz を保存して `data/` に置き、もう一度実行する（中身の確認と展開は自動で行われる） |

## ロードマップ本文を直すとき

本文の正本は `docs/roadmap.md` です。直したら次のコマンドで HTML 版に反映します。

```powershell
uv run python tools/sync_roadmap_html.py
```
