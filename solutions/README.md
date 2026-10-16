# 解答（答え合わせ用）

> **先に自分で解いてから開いてください。** 写経は1回まで、2回目は何も見ずに書き直すのがロードマップの原則です。

このフォルダには、全 Phase の模範解答と、実際に学習・評価まで実行した結果（図・GIF・数値）を置いています。

| 場所 | 中身 |
| --- | --- |
| [`src/`](src/) | `src/` の雛形をすべて実装したもの（コメント付き）。`sol_utils.py` は解答ノートブックで使う学習ループなどの道具 |
| [`notebooks/`](notebooks/) | 問題版ノートブックと同じ名前の、実行済みの解答ノートブック（全 Phase ＋ 最終課題） |
| [`rppg_scoreboard.md`](rppg_scoreboard.md) | 時系列トラックのスコアボード（解答で得た値） |
| [`experiments.md`](experiments.md) | 画像の実験記録（解答で得た FID・学習時間） |
| [`outputs/metrics.json`](outputs/metrics.json) | すべての評価値（スコアボードはここから自動生成） |
| [`scripts/make_scoreboard.py`](scripts/make_scoreboard.py) | `metrics.json` からスコアボードと実験記録を作るスクリプト |

## 実行した環境

- Windows 11、NVIDIA GeForce RTX 4060 Laptop（VRAM 8GB）、torch 2.11.0+cu128
- 学習量はロードマップの推奨設定（Phase 14 の DiT は 10 万ステップ、FID は 10,000 枚など）
- 乱数や GPU の違いで、数値は少し変わります

## 使い方

### ノートブックを見る

VS Code で `solutions/notebooks/phaseNN_*.ipynb` を開けば、実行結果（図・数値）がそのまま見られます。再実行は不要です。

### 解答に対してテストを実行する

```powershell
$env:DL_ROADMAP_SOLUTIONS = "1"; uv run pytest; Remove-Item Env:DL_ROADMAP_SOLUTIONS
```

`tests/conftest.py` がこの環境変数を見て、`src/` の代わりに `solutions/src/` を読み込みます。

### 解答ノートブックを再実行する

解答ノートブックの先頭のセルは、`solutions/src` を `src` として読み込み、学習済みの重みを `solutions/checkpoints/`、図を `solutions/outputs/` に保存します（どちらも Git 管理外）。
自分の `checkpoints/` や `outputs/` は上書きしません。データセット（`data/`）は共有します。

学習済みの重みはリポジトリに含まれていないので、再実行すると学習からやり直しになります（全部で丸1日ほど）。
一度学習すると `solutions/checkpoints/` に保存され、次からは読み込むだけになります。

## 解答で分かったこと（ロードマップを進めるうえでの注意）

ロードマップ本文・問題版ノートブック・テストにも反映済みです。

- **Phase 10・19（Swiss Roll）**：バッチ512・3万ステップ・学習率の cosine 減衰が必要です。8,000 ステップで学習率を下げないままだと渦巻きになりません。
- **Phase 21（LoRA）**：A・B は元の層と同じデバイスに作ります。CPU に作ると、GPU 上のモデルに適用したときにエラーになります。
- **実データの PSD距離**：PPG-DaLiA は間引きで約 10 Hz 以上がほぼ 0 なので、`psd_distance(..., band=(0.5, 4.0))` のように心拍の帯域で比べます。
- **合成データ rppg_v1 は、教師ありの復元にとって易しい**：Phase 5 の LSTM 以降、どの復元モデルも心拍MAE 0.37〜0.38 bpm の天井（正解の脈波そのものの推定誤差）に届き、合成データでは設計判断の差が測れません。差が出るのは実データです。

## 主な結果

| Phase | 結果 |
| --- | --- |
| 12 U-Net × MNIST | FID 2.72（10,000枚） |
| 14 DiT × CIFAR-10 | FID 35.1（10,000枚） |
| 16 Latent DiT | FID 70.5、1エポックは Phase 14 の約1/4の時間 |
| 17〜19 | DDIM 20 ステップ FID 61.4（線形・ε）→ 58.4（cosine・v）、Flow Euler 10 ステップで 59.8 |
| 20 テキスト条件 | クラス一致率 0.70（未学習の文型でも 0.69） |
| 最終課題（実データ） | 心拍MAE：帯域通過フィルタ 8.6 → 合成で学習したまま 10.9〜12.6 → 実データで微調整 2.9〜3.3 bpm（運転 1.9〜2.8 bpm） |

詳しくは [`rppg_scoreboard.md`](rppg_scoreboard.md) と [`experiments.md`](experiments.md) を参照してください。
