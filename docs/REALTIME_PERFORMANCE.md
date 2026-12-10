# リアルタイム生成性能 (D28)

Directorは6小節13.33秒にCPU34.25秒（RTF 2.57）。候補探索、主旋律、低音、伴奏の推論を直列に行う。オフライン品質モードとして保持。

Anticipatory 128M GPT-2、55,028語彙、3 token/event。従来は全語彙を投影し、大半を文法・楽器maskで破棄。KV cacheは既に導入済み。最後のhidden stateのみ、文法上の有効rowを投影する。5楽器なら音高slotは641候補、時刻10,000、音価1,000。既存guideは維持。浮動小数誤差と乱数消費の違いで同一seedの音列一致は保証しない。終端時刻token後は不要な2推論を省く。新依存なし。

- Stanfordの対話例は2–5秒単位の継続提案: https://crfm.stanford.edu/2023/06/16/anticipatory-music-transformer.html
- 固定checkpoint config: https://huggingface.co/stanford-crfm/music-small-800k/blob/290d400b909bdea061c4f364826c5dadb5ad95ba/config.json
- GPT-2最後のtokenのみのlogit計算: https://huggingface.co/docs/transformers/model_doc/gpt2

MPS/MLXは候補。CPUより速いと仮定せず同一checkpointの計測を先に行う。量子化、モデル置換は音楽品質とライセンス確認後。

計測: python benchmark_inference.py --device cpu --threads 2。Macでは --device mps も比較。warmup後にRTF、forward回数、入力token、出力head row、cache hit、生成終了理由、音数を記録。RTF<1は必要条件であり、音響遅延/身体応答/先読みの実測を代替しない。

## ライブの計算構造
--neural-live はオフラインDirectorの主旋律→低音→他パートの直列候補探索を使わず、1回の条件付き多楽器推論を行う（初期は2小節）。すでに予約されたフレーズを条件付きの未来予測に使用し、コミット済み記憶とは区別。次のフレーズ境界の先読み締切までに完了した結果のみ採用。締切/epoch取消/イベントbudgetの途中結果は捨てる。間に合わない場合は直前の生成素材のみを再利用（bridge）、直接音とドラムは再演しない。最初の準備素材がない場合だけ既存作曲器。標準ライブは変更しない。生成はworker、直接音は既存Audio callback経路。Macカメラ・音声同時負荷の実測は未実施。
## 実測（Linux x86_64 CPU 2 threads, CI 48439793658）
2小節4.444秒、5楽器、seed42/43。従来4.194/4.142秒、restricted 3.280/1.453秒。イベント生成速度中央値9.236→13.742 events/s（1.49倍）、RTF中央値.938→.533。乱数抽選の違いによりイベント数は従来39/38、改善45/20。両方式とも全窓horizon完了。Director 6小節は23.17秒、以前34.25秒だが別実行・音符数が異なるので厳密な速度比較ではない。実SF2ステムテストも成功。Mac実機の数値ではない。

継続性能: python benchmark_live_neural.py --windows 6 --bpm 108 --device cpu --threads 2。実演算時間でdeadlineを適用し、2小節先読み・履歴ありのAI採用/bridge率を記録。warmupは除外。カメラ・音声負荷や最初のカウントインの速度は計測しない。144 BPMもCI比較。