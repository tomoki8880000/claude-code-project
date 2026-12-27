# JRA取得データ（2026年 有馬記念）

`1226有馬記念情報.md` を作るために、2026年12月26日（日本時間13時台）に JRA 公式サイト（jra.go.jp）から取得したデータです。

- `*.raw`／`*.html`：取得したページそのまま（多くは Shift_JIS）
- `*.u.html`：UTF-8 に変換したもの
- `*.txt`・`arima_compact.txt`・`horses_summary.md`：テキスト化・整理したもの

| 場所 | 中身 |
|---|---|
| `jra/arima_denma.*`, `jra/arima.u.html`, `jra/arima_compact.txt` | 有馬記念（5回中山8日11R）の出馬表。`arima_compact.txt` はオッズ・人気を除いた版 |
| `jra/h/1〜16.*` | 出走馬16頭の競走馬情報（全成績・条件別成績）。番号は馬番 |
| `jra/hl.txt`, `jra/horses.txt` | 馬番・馬名・ページIDの対応表 |
| `jra/horses_summary.md` | 16頭の全成績と、中山芝・芝2500mの成績の集計 |
| `jra/p/` | 有馬記念の特設ページ（出走馬情報・データ分析・調教動画・スペシャル出馬表）、調教後の馬体重、外国馬情報、中山の馬場概要 |
| `jra/baba.raw*` | 中山の馬場情報 |
| `jra/r/`, `jra/rl_*`, `jra/res_list.raw` | 中山芝の直近のレース結果（12/19・12/20・12/26）と結果一覧 |
| `jra/a/2016〜2025.raw` | 過去10年の有馬記念の結果（払戻金を含む） |
| `jra/g1.*`, `jra/top.html` | 有馬記念のトップページとJRAトップページ |

## スクリプト（`../scripts/`）

いずれも、引数にデータのフォルダを渡して実行します（例：`python3 scripts/parse_h.py data/jra`）。

- `parse_h.py`：`h/` の競走馬情報から `horses_summary.md` を作る（引数は `jra` フォルダ）
- `tx.py`：フォルダ内の `*.raw` をテキスト化する（例：`data/jra/p`）
- `res.py`, `res2.py`：レース結果ページを読みやすく表示する（例：`data/jra/r`）

取得したページのうち、アクセス拒否（403）のページと、確認用に重複して取得したファイルは除いています。

## 過去10年の有馬記念の全騎乗

- `arima_rides_2016_2025.csv`：2016〜2025年の有馬記念の全160騎乗です。列は、年・着順・馬番・馬名・性齢・斤量・騎手・通過順・上り・単勝人気です。通過順は2018年以降のみ入っています。
- 作り方：`python3 scripts/arima_jockeys.py data/jra/a > data/arima_rides_2016_2025.csv`

## 中山芝の全騎乗（2024〜2026年）

- `nakayama_turf_rides_2024_2026.csv`：2024年1月〜2026年12月20日の中山の芝レース（障害を除く）610レース、8,523騎乗です。列は、日付・レース番号・レース名・距離・馬場・頭数・着順・枠・馬番・馬名・騎手・単勝人気です。
- 作り方：`python3 scripts/nakayama_crawl.py 保存先フォルダ data/nakayama_turf_rides_2024_2026.csv 202401 202612`
  - 取得したページそのもの（約800ページ）は、容量が大きいためリポジトリには入れていません。
- 騎手の枠別集計：`python3 scripts/jockey_gate_stats.py data/nakayama_turf_rides_2024_2026.csv [最低距離]`

## 12月26日の馬場とレース結果

- `jra/day/1226/`：中山の馬場情報（`cushion.raw`＝クッション値、`moist.raw`＝含水率。他場の値も含む）と、12/26の中山の芝レースの結果ページ（`r*.raw`）です。

## クッション値と展開の検証

- `jra/cushion/`：JRA「馬場情報アーカイブ」中山のPDFを文字にしたもの（年_開催回）です。
- `nakayama_cushion_2024_2026.csv`：中山の開催日ごとの朝のクッション値です。
- `nakayama_turf_corners_2024_2026.csv`：中山芝622レースの全馬の通過順・時計・上がりです（人気は含みません）。
- 作り方は `scripts/cushion_build.py`、検証は `scripts/cushion_analysis.py [最低距離]` です。
- 「前で回る力」の重みの推定は `scripts/style_weight.py`、点への換算と順位は `scripts/style_points.py` です（numpyが必要）。
- 全項目の重みの推定は `scripts/all_weights.py [最低距離] [反復回数]`、騎手の切り分けと順位は `scripts/final_rank.py` です。通過順のCSVには、騎手と性齢の列を加えました。
- `pattern_probs.csv` と `pattern_combos_measured.csv`：測った重みによる、パターン別の各馬の割合と、全組み合わせの割合です（`scripts/pattern_rank.py`）。

## スタミナの検証（JRA全場）

- `jra_turf_1800plus_2024_2026.csv`：JRA全場の芝1800m以上（障害を除く）2,565レースの全馬の成績です（2024年1月〜2026年12月26日、人気は含みません）。元のページは容量が大きいため入れていません。
- 作り方：`scripts/all_crawl.py`（収集）→ `scripts/all_build.py`（CSV作成）。検証は `scripts/stamina.py`、今年の16頭は `scripts/stamina_now.py` です。
- `pattern_probs_late.csv` と `pattern_combos_late.csv`：③最後の伸びを入れた、パターン別の割合と全組み合わせです（`scripts/pattern_rank_late.py`）。
- `pattern_trios_late.csv`：上の割合を、着順を問わない3頭の組み合わせにまとめたものです（`scripts/combo_tables.py`）。
- `arima_pace_2016_2025.csv`：過去10年の有馬記念の200mごとのタイムと、上位3頭のコーナー通過順位です（`scripts/arima_pace.py`）。
- `jra_turf_laps_2024_2026.csv`：JRA全場の芝1800m以上2,565レースの200mごとのタイムです（`scripts/laps_build.py`）。ペース予想は `scripts/pace_model.py` と `scripts/pace_patterns.py` です。
- `jra_cushion_all.csv`：JRA全10場のクッション値と、芝の4コーナーの含水率です（2024〜2026年と、2020〜2023年の5回中山）。元はJRA「馬場情報アーカイブ」のPDFで、文字にしたものが `jra/cushion_all/` にあります。作り方は `scripts/cushion_all_build.py`、分析は `scripts/cushion_shape.py` です。
- `integrated_probs.csv` と `integrated_trios.csv`：ペース予想とクッション値を組み込んだ割合と3頭の組み合わせです（`scripts/integrated_rank.py`）。検証では29章の順位より当たらなかったため、参考用です。
- `today_probs.csv`：12/27朝の馬場（稍重・クッション値8.9）での割合です（`scripts/rank_today.py`）。
- `jra/day/1227/`：12/27のJRAの馬場情報（クッション値・含水率・馬場概要）と、9時30分時点の開催ページです。
- `jra/day/1227/arima_denma_1430.raw` ほか：12/27 14時30分ごろの有馬記念の出馬表（馬体重）、開催ページ、当日の芝レース（3R・6R・9R）の結果です。
- `jra_turf_race_names_2024_2026.csv`：芝1800m以上のレース名（2024〜2026年）。同じ重賞を年ごとに比べるために使います。
- `../scripts/postmortem.py`（37章）、`fix_test.py`・`pace_both.py`（38章）：外れた原因と、直し方の検証です。
- `reverse_search.csv`：項目と学習レースを変えた4,352通りの見方で、2026年の成績と1-15-2の順位を測った結果です（39章、`../scripts/reverse_search.py`・`reverse_check.py`）。
- `../scripts/hint_test.py`・`wet_first.py`（40章）：的中した側の根拠を過去のレースで確かめる計算です。
- `arima_card_2026.csv`：`../scripts/predict.py` の動作確認に使う出馬表の例です。`../templates/` に空のひな形があります。必要なレース数は `../scripts/need_test.py` で測りました。
