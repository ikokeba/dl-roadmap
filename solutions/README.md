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

- **Phase 10・19（Swiss Roll）**：バッチ512・3万ステップ・学習率の cosine 減衰が必要です。8,000 ステップで学習率を下げないままだと渦巻きになりません（ロードマップ本文も修正済み）。
- **合成データ rppg_v1 は、教師ありの復元にとって易しい**：Phase 5 の双方向 LSTM で心拍MAE 0.38 bpm・波形相関 0.996 に届き、正解の脈波そのものの推定誤差（0.37 bpm）とほぼ同じになります。そのため Phase 7・17〜19 の復元モデルどうしの差は、合成データではほとんど出ません。差は実データ PPG-DaLiA で比べます（最終課題）。
- 各ノートブックの「考察」は、上の実行結果の数値に基づいて書いています。
