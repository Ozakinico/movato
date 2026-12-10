# リアルタイム生成性能 (D28)

Directorは6小節13.33秒にCPU34.25秒（RTF 2.57）。候補探索、主旋律、低音、伴奏の推論を直列に行う。オフライン品質モードとして保持。

Anticipatory 128M GPT-2、55,028語彙、3 token/event。従来は全語彙を投影し、大半を文法・楽器maskで破棄。KV cacheは既に導入済み。最後のhidden stateのみ、文法上の有効rowを投影する。5楽器なら音高slotは641候補、時刻10,000、音価1,000。既存guideは維持。浮動小数誤差と乱数消費の違いで同一seedの音列一致は保証しない。終端時刻token後は不要な2推論を省く。新依存なし。

- Stanfordの対話例は2–5秒単位の継続提案: https://crfm.stanford.edu/2023/06/16/anticipatory-music-transformer.html
- 固定checkpoint config: https://huggingface.co/stanford-crfm/music-small-800k/blob/290d400b909bdea061c4f364826c5dadb5ad95ba/config.json
- GPT-2最後のtokenのみのlogit計算: https://huggingface.co/docs/transformers/model_doc/gpt2

MPS/MLXは候補。CPUより速いと仮定せず同一checkpointの計測を先に行う。量子化、モデル置換は音楽品質とライセンス確認後。

計測: python benchmark_inference.py --device cpu --threads 2。Macでは --device mps も比較。warmup後にRTF、forward回数、入力token、出力head row、cache hit、生成終了理由、音数を記録。RTF<1は必要条件であり、音響遅延/身体応答/先読みの実測を代替しない。
