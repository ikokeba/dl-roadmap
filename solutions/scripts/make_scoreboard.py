"""解答の評価値（solutions/outputs/metrics.json）から、スコアボードと実験記録の Markdown を作る。

    uv run python solutions/scripts/make_scoreboard.py

出力: solutions/rppg_scoreboard.md、solutions/experiments.md
"""

import json
from pathlib import Path

SOL = Path(__file__).resolve().parents[1]
M = json.loads((SOL / "outputs" / "metrics.json").read_text(encoding="utf-8"))


def g(key, fmt="{:.2f}"):
    return fmt.format(M[key]) if key in M else "—"


def restore_row(phase, model, tag, note=""):
    return (f"| {phase} | 復元 | {model} | {g(f'ts_{tag}_hr_mae')} | {g(f'ts_{tag}_corr', '{:.3f}')} | "
            f"{g(f'ts_{tag}_snr_db')} | {g(f'ts_{tag}_dalia_hr_mae')} | {g(f'ts_{tag}_dalia_hr_mae_drive')} | {note} |")


def gen_row(phase, model, tag, note=""):
    return (f"| {phase} | 生成 | {model} | {g(f'ts_{tag}_psd', '{:.3f}')} | {g(f'ts_{tag}_disc', '{:.3f}')} | "
            f"{g(f'ts_{tag}_ratio', '{:.3f}')} | {g(f'ts_{tag}_train_min', '{:.1f}')} | {note} |")


lines = [
    "# 【解答】時系列トラック スコアボード",
    "",
    "解答ノートブックを実行して得た値です（`solutions/outputs/metrics.json` から `solutions/scripts/make_scoreboard.py` で自動生成）。",
    "",
    "## 分類・推定",
    "",
    "| Phase | 課題 | 内容 | 値 |",
    "| --- | --- | --- | --- |",
    f"| 1 | 可視化 | クラス別の平均心拍数 [bpm] | {g('ts_p01_mean_hr_cls0', '{:.1f}')} / {g('ts_p01_mean_hr_cls1', '{:.1f}')} / {g('ts_p01_mean_hr_cls2', '{:.1f}')} |",
    f"| 2 | 推定 | 心拍数の推定誤差 [bpm]（初期値 0.5 Hz / FFT） | {g('ts_p02_hr_err_far_init')} / {g('ts_p02_hr_err_fft_init')} |",
    f"| 3 | 分類 | MLP の正解率（生波形 / FFT 振幅） | {g('ts_p03_mlp_acc_raw', '{:.3f}')} / {g('ts_p03_mlp_acc_fft', '{:.3f}')} |",
    f"| 4 | 分類 | 1D CNN の正解率（動きあり / なし） | {g('ts_p04_cnn_acc', '{:.3f}')} / {g('ts_p04_cnn_acc_no_motion', '{:.3f}')} |",
    f"| 8 | 分類 | 1D ViT の正解率（パッチ 8 / 16 / 32） | {g('ts_p08_vit1d_acc_p8', '{:.3f}')} / {g('ts_p08_vit1d_acc_p16', '{:.3f}')} / {g('ts_p08_vit1d_acc_p32', '{:.3f}')} |",
    f"| 9・18 | 拡散 | 心拍が読めなくなる t（線形 / cosine） | {g('ts_p09_unreadable_t_linear', '{:.0f}')} / {g('ts_p18_unreadable_t_cosine', '{:.0f}')} |",
    "",
    "## 復元（観測 → きれいな脈波）",
    "",
    "| Phase | 課題 | モデル | 心拍MAE [bpm] | 波形相関 | SNR [dB] | 実データ 心拍MAE | 実データ 運転 | メモ |",
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    restore_row("基準線", "帯域通過フィルタ", "baseline"),
    restore_row("5", "双方向 LSTM", "p05_lstm", f"動きチャンネルなし {g('ts_p05_lstm_nomotion_hr_mae')}"),
    restore_row("7", "Transformer", "p07_transformer", f"位置エンコーディングなし {g('ts_p07_transformer_nopos_hr_mae')}"),
    restore_row("17", "拡散 w=1（DDIM 50）", "p17_diff_w1"),
    restore_row("17", "拡散 w=2（DDIM 50）", "p17_diff_w2"),
    restore_row("17", "拡散 w=1（DDIM 10）", "p17_diff_ddim10"),
    restore_row("18", "cosine＋v（DDIM 10）", "p18_cosv_ddim10"),
    restore_row("18", "cosine＋v（DDIM 20）", "p18_cosv_ddim20"),
    restore_row("19", "Flow（Euler 1）", "p19_flow_euler1"),
    restore_row("19", "Flow（Euler 5）", "p19_flow_euler5"),
    restore_row("19", "Flow（Euler 20）", "p19_flow_euler20"),
    "",
    "## 生成（ノイズ → 脈波、合成データ）",
    "",
    "| Phase | 課題 | モデル | PSD距離 | 識別スコア | 山の高さの比 | 学習 [分] | メモ |",
    "| --- | --- | --- | --- | --- | --- | --- | --- |",
    gen_row("10", "MLP 拡散", "p10_mlp"),
    gen_row("12", "1D U-Net", "p12_unet1d"),
    gen_row("14", "1D DiT（パッチ 8）", "p14_dit1d_p8"),
    gen_row("14", "1D DiT（パッチ 16）", "p14_dit1d_p16"),
    gen_row("14", "1D DiT（パッチ 32）", "p14_dit1d_p32"),
    gen_row("16", "潜在 1D DiT", "p16_latent_dit1d"),
    "",
    "## 実データでの条件付き生成と適応",
    "",
    "| Phase | 内容 | 値 |",
    "| --- | --- | --- |",
    f"| 20 | 指定心拍数との MAE：数値条件（よくある / まれ） | {g('ts_p20_num_mae_common')} / {g('ts_p20_num_mae_rare')} |",
    f"| 20 | 指定心拍数との MAE：文章条件（よくある / まれ） | {g('ts_p20_text_mae_common')} / {g('ts_p20_text_mae_rare')} |",
    f"| 21 | 生成の識別スコア：LoRA / 全パラメータ / ゼロから | {g('ts_p21_lora_disc', '{:.3f}')} / {g('ts_p21_full_disc', '{:.3f}')} / {g('ts_p21_scratch_disc', '{:.3f}')} |",
    f"| 21 | 心拍推定器の MAE：実データ2名 / ＋生成 | {g('ts_p21_hrnet_real2')} / {g('ts_p21_hrnet_real2_aug')} |",
]
finals = ["帯域通過フィルタ", "LSTM（合成のみ）", "LSTM（微調整）", "拡散（合成のみ）", "拡散（微調整）", "Flow（合成のみ）", "Flow（微調整）"]
lines += ["", "## 最終課題：実データ PPG-DaLiA（テスト被験者 S13〜S15、活動の切り替え中を除く）", "",
          "| 手法 | 心拍MAE 全体 [bpm] | 運転 [bpm] |", "| --- | --- | --- |"]
lines += [f"| {n} | {g('final_mae_' + n)} | {g('final_mae_drive_' + n)} |" for n in finals]
lines += ["", f"- 8通りの復元のばらつきと誤差の相関：r = {g('final_uncertainty_corr', '{:.3f}')}",
          "- 心拍推定器の MAE（実データだけ → ＋生成データ）：" + " / ".join(
              f"{n}名 {g(f'final_hrnet_real{n}')} → {g(f'final_hrnet_real{n}_aug')}" for n in (2, 5, 10))]
(SOL / "rppg_scoreboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

exp = [
    "# 【解答】実験記録（画像）",
    "",
    "解答ノートブックを RTX 4060 Laptop（VRAM 8GB）で実行した結果です（`solutions/scripts/make_scoreboard.py` で自動生成）。",
    "",
    "| Phase | 設定の要点 | ステップ数 | 学習時間 | FID | メモ |",
    "| --- | --- | --- | --- | --- | --- |",
    f"| 12 | U-Net base64 (1,2,2,2)・MNIST・bs128・lr2e-4・EMA0.999 | 30エポック | — | {g('phase12_fid')} | DDPM 1000 ステップ、10,000枚 |",
    f"| 14 | DiT D384 L12 H6 p4・CIFAR-10・bs128・lr1e-4・EMA0.9999 | 100k | {g('phase14_train_hours')} 時間 | {g('phase14_fid')} | DDPM 1000 ステップ、10,000枚 |",
    f"| 15 | 畳み込み VAE 32×32×3 → 8×8×4、KL 1e-3 | 40エポック | — | {g('phase15_recon_fid')} | 再構成 FID（MSE {g('phase15_recon_mse', '{:.4f}')}） |",
    f"| 16 | Latent DiT D384 L12 p2・bs256 | 100k | {g('phase16_train_hours')} 時間 | {g('phase16_fid')} | DDPM 1000 ステップ |",
    f"| 17 | ＋クラス条件・CFG w=1.5 | 100k | {g('phase17_train_hours')} 時間 | {g('phase17_fid10k_ddim20')} / {g('phase17_fid10k_ddim50')} / {g('phase17_fid10k_ddpm1000')} | DDIM 20 / DDIM 50 / DDPM 1000 |",
    f"| 18 | cosine ＋ v-prediction・CFG w=1.5 | 100k | {g('phase18_train_hours')} 時間 | {g('phase18_fid10k_ddim20')} / {g('phase18_fid10k_ddim50')} | DDIM 20 / 50 |",
    f"| 19 | Flow Matching（logit-normal）・CFG w=1.5 | 100k | {g('phase19_train_hours')} 時間 | {g('phase19_fid10k_euler10')} / {g('phase19_fid10k_euler20')} / {g('phase19_fid10k_euler50')} | Euler 10 / 20 / 50 |",
    f"| 20 | テキスト条件（CLIP・Cross-Attention） | 100k | {g('phase20_train_hours')} 時間 | — | クラス一致率 学習した文型 {g('phase20_match_train', '{:.3f}')} / 未学習の文型 {g('phase20_match_heldout', '{:.3f}')} |",
    f"| 21 | LoRA r=8（Q・V）・SVHN 1,000枚 | 5k | — | — | 学習可能パラメータ {g('phase21_trainable_ratio', '{:.2%}')} |",
    "",
    "### Phase 17：ガイダンスの強さ w（DDIM 50、2,000枚）",
    "",
    "| w | " + " | ".join(str(w) for w in (0, 1, 1.5, 2, 3, 5, 7)) + " |",
    "| --- |" + " --- |" * 7,
    "| FID | " + " | ".join(g(f"phase17_fid2k_w{w}") for w in (0, 1, 1.5, 2, 3, 5, 7)) + " |",
    "| クラス一致率 | " + " | ".join(g(f"phase17_match_w{w}", "{:.3f}") for w in (0, 1, 1.5, 2, 3, 5, 7)) + " |",
]
(SOL / "experiments.md").write_text("\n".join(exp) + "\n", encoding="utf-8")
print("作成しました: solutions/rppg_scoreboard.md, solutions/experiments.md")
