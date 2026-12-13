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

## 開発002: Mac実測を受けた最適化

M2実測 (fb53095): original 6.17 events/s、restricted 9.21 events/s、中央値RTF 1.044→0.708。連続6窓のAI採用4/6、中央値RTF .807。MPSはindex_copy.out未対応で停止。カメラと音声の負荷は未計測。

目標は維持: 108 BPM・2小節で中央値RTF <= .30（約1.33秒）、AI採用率 >= .99、カメラ・音声の同時安定稼働、音楽生成能力維持。100窓以上の連続試験を採用判定の最低条件とする。短時間の成功だけでは合格としない。

- MPS: index_copyをscatterに置換し、標準高速経路は合法候補のみ保持。GPU出力をCPUへ1回転送し、細かなサンプリング処理をCPUで実行。
- 既存の音楽制約をcompact logitsに適用。静的な投影行を再利用、グリッド・音価のguideをキャッシュ。KV cacheは同一prefixでのみ再利用、時刻再基準化や履歴変更時はリセット。
- MLX: 固定GPT-2 checkpointの重みを使用するオプション実装。FP32を初期値とし、FP16/8bit/4bitを比較可能。量子化で出力分布が変わる可能性があるため標準値にはしない。
- 生成取消をtoken境界まで細分化。note cleanupまで締切判定、実測ループjitterから音声スケジュール余裕を調整。生成密度や曲のテンポを性能のために自動低下させない。
- ログにカメラ側フレーム間隔、FPS、audio callback、遅延イベント、AI採用/bridge、推論区間を記録。
- 専用軽量モデルは既存checkpointの最適化・量子化・品質試験後も不足する場合の選択肢。学習・評価データなしで置き換えない。

### Macでの再現手順

    cd ~/movato
    git pull --ff-only
    cd prototype/engine2
    source .venv/bin/activate
    python -m pip install mlx==0.32.5
    python -m unittest -v test_sampling test_live_neural test_live_budget
    python benchmark_inference.py --device mps --output auditions/benchmark-mps.json
    python benchmark_backend.py --device mlx --events 32 --require-parity --output auditions/mlx-fp32.json
    python benchmark_backend.py --device mlx --precision float16 --output auditions/mlx-fp16.json
    python benchmark_backend.py --device mlx --bits 8 --output auditions/mlx-int8.json
    python benchmark_backend.py --device mlx --bits 4 --output auditions/mlx-int4.json
    python benchmark_live_neural.py --device mlx --windows 100 --require-target --output auditions/mlx-live-100.json
    python live.py --neural-live --device mlx --bars 2 --ensemble chamber --soundfont "$HOME/movato-sounds/generaluser.sf2" --log auditions/live-mlx.json
    python summarize_live_perf.py auditions/live-mlx.json --require-target

実演奏のログはQで終了して保存。比較時は同じ楽器、BPM、seed、音声設定、カメラ条件で行う。固定token試験はlogit分布と速度の比較であり聴感の代替ではない。host timingはGPU転送まで含むホスト側区間であり、GPU kernel profilerではない。M2実測、長時間の発熱、音質の聴感評価は未確認。

MLX API: https://ml-explore.github.io/mlx/build/html/install.html


### M2再計測とAttention精度の問題

開発002のMac実測、108 BPM、2小節、各6窓（カメラ・音声なし）:
CPU FP32 RTF .932 / AI 2/6、MPS FP32 .824 / 4/6、MLX FP32 .654 / 4/6、MLX FP16 .567 / 5/6、MLX INT8 .849 / 3/6。INT4はtorch._dynamo初期化時のimport errorで未計測。MPSのindex_copy問題は再現せず、ただし初回のforwardで6秒超の遅延あり。

固定96 token比較では CPU 16.77 token/s、MLX FP32 83.01 token/s（4.95倍）。ただしKL中央値1.852、最大5.653、Top10一致率中央値40%でparity不合格。速度のみを採用根拠にしない。

原因候補: checkpointのscale_attn_by_inverse_layer_idx=trueをMLXは適用するが、transformers 4.49.0のGPT-2 SDPA dispatchは層別スケーリングをサポートしない。PyTorchの標準を明示的eagerへ変更し、MLXと学習済みcheckpoint本来の定義を比較する。以前のSDPA比較は --reference-attention sdpa で再現可能だが合格判定には使わない。実checkpointの再計測前に修正完了とみなさない。

    python benchmark_backend.py --device mlx --events 32 --require-parity --output auditions/mlx-eager-parity.json
    python benchmark_backend.py --device mlx --events 32 --reference-attention sdpa --output auditions/mlx-legacy-sdpa.json

参考: https://huggingface.co/stanford-crfm/music-small-800k/blob/290d400b909bdea061c4f364826c5dadb5ad95ba/config.json
https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/gpt2/modeling_gpt2.py


### Eager基準での実機parity再計測（M2、2026-12-10）

FP32固定96 token: eager 30.93 token/s、MLX 120.65 token/s（3.90倍）、KL中央値0、最大3.049e-7、Top10一致率中央値100%。このtraceではparity合格。FP16/量子化のparityおよび聴感は別途評価。

MLX FP16連続6窓: RTF中央値.6632、中央値2.948秒、AI採用5/6。前回と同じ43イベントの窓は1.625→1.126秒、80イベントの窓は3.932→2.084秒。後半は100–146イベントに増加。第4窓は3.70秒分の生成でdeadline超過。生成密度差があるためRTFだけで推論速度を評価しない。

追加実験: MLX KV cacheを128 token単位で確保し、既存bufferにslice書き込みするblock方式を追加。実際の有効prefixのみAttentionに渡す。従来concatは既定のまま保持し、--mlx-cache blockで比較する。まだ実機でparity/高速化未確認。MLX公式KV cache guide: https://ml-explore.github.io/mlx/build/html/usage/kv_cache.html

長い履歴で固定token比較（128イベントprefill後、96イベント=288 token生成）:
    python benchmark_backend.py --device mlx --precision float16 --prefix-events 128 --events 96 --output auditions/mlx-concat-fp16-long.json
    python benchmark_backend.py --device mlx --mlx-cache block --prefix-events 128 --events 96 --require-parity --output auditions/mlx-block-fp32-long.json
    python benchmark_backend.py --device mlx --mlx-cache block --precision float16 --prefix-events 128 --events 96 --output auditions/mlx-block-fp16-long.json

FP16は同じ数値基準で診断し、parityを満たすか確認後に実演奏・聴感を比較する。prefix prefill時間は固定tokenの速度集計から除く。連続生成の実時間はprefillを含む。
    python benchmark_live_neural.py --device mlx --precision float16 --mlx-cache block --windows 6 --output auditions/mlx-block-fp16-live.json

目標RTF .3、採用率99%以上は維持。100イベントを2小節で生成する場合、約301 forward / 1.333秒 = 226 forward/sが必要（prefill等を含む）。履歴圧縮や音数制限は今回導入しない。


### Block KV cacheのM2実測（2026-12-10）

固定128イベント履歴＋96イベント/288 token: FP32 block 98.26 token/s、最大KL 2.246e-7、Top10中央値100%。FP16 concat 133.27 token/s、block 139.24 token/s (+4.47%)、P95 11.07→8.17 ms。両FP16の最大KL 2.448e-4、Top10中央値100%で既定parity閾値内。CPUの速度が試行間で大きく異なるためCPU比13.5倍を安定した倍率とは扱わない。

FP16 block連続6窓: AI採用6/6、bridge 0、中央値2.752秒、RTF .61917、675イベント、2031 forward、40.75 events/s、122.60 forward/s、forward平均7.21ms。43/80/116イベントの同一件数区間は前回concatより約7.8/8.4/9.4%短い。第4・5窓は164イベントずつ、締切余裕32/99ms。短時間の成功で99%を達成と判定しない。カメラ/音声同時負荷と聴感は未検証。

次の検証: 同じseedとintent系列でrolling（通常履歴）、frozen（初回履歴固定）、empty（履歴なし）の条件を比較し、履歴によるイベント密度の増幅を調査する。生成音の数、音価中央値、50ms未満の音、発音時刻の種類・最大同時発音開始数、楽器別件数を記録。frozen/emptyは診断用のみでライブの代替ではなく、目標達成判定から除外する。音楽的制約・音符数・推論方式の既定値は変更しない。

    for mode in rolling frozen empty; do
      python benchmark_live_neural.py --device mlx --precision float16 --mlx-cache block --history-mode "$mode" --windows 12 --output "auditions/mlx-history-$mode.json"
    done

長時間試験:
    python benchmark_live_neural.py --device mlx --precision float16 --mlx-cache block --windows 100 --require-target --output auditions/mlx-block-fp16-live-100.json

目標は変更しない。さらなる最適化は履歴密度の原因調査と固定トークン測定に基づき、演算融合、サンプリングの効率化、投機的デコーディング等を評価する。


### 履歴アブレーション（M2、MLX FP16 block、108 BPM、各12窓）

| 条件 | RTF中央値 | 中央値秒 | AI採用 | 総生成event（未完成含む） | forward/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| rolling | .7810 | 3.471 | 7/12 | 1046 | 79.29 |
| frozen | .2613 | 1.161 | 12/12 | 526 | 111.99 |
| empty | .4400 | 1.955 | 12/12 | 899 | 116.92 |

rollingの演奏音数（bridge再利用含む）1194は全てGM program 48、採用された新規AI音662も全て48。frozenは512音（48:304、60:104、73:104）、emptyは838音（48:529、73:155、60:109、42:23、40:22）。rollingでは初期履歴50音/3楽器から最初の新規窓42音/1楽器、続いて80、116音となり、後半は音価中央値50ms。5窓でdeadline超過し、bridgeも48のみ。rollingの平均forward 11.02ms、frozen 7.90ms、empty 7.51ms。試行順固定、発熱・負荷差の交絡あり。音価50ms閾値には浮動小数点誤差もあるため短音件数の解釈に注意。

この結果は履歴条件による生成密度・楽器偏りへの影響を強く示唆するが、単一seedであり因果関係一般化は未確認。frozenは診断上RTF目標内でも実際の連続性を保持しない。emptyも単一楽器化や145イベントの窓があり、履歴削除だけでは解決しない。rollingの生成済み素材をそのまま予測入力するPlanner.requestと、models.pyの末尾128音履歴、弱い静的program priorが原因候補。bridgeの重複を新規AI生成として数えない。

次の優先検証: 現在の演奏から拍位置、モチーフ、和声、声部を保存する履歴表現（全履歴との比較）、楽器ごとの文脈・役割を条件にした生成と柔らかい楽器偏り抑制の比較。出力音符数の固定上限引き下げ・一律削除は性能対策として採用しない。複数seed、順序入替、同時I/Oおよび試聴で評価。短音の閾値診断をtick基準に揃える。今回は実装・既定値を変更せず、観測結果と仮説を記録。


### 開発002: 構造化履歴・楽器バランス・MLX追加実験

P0: `live_context.py` の sketch は過去の実音から拍/半拍ごとの代表音、外声、各楽器の最初と最後、実際の直接入力（locked）を選択し、音高・発音時刻・音価を保つ。新たな音は生成せず、演奏済み音も変更しない。モデルの従来の128音コンテキスト上限は維持されるため、選択された全音がモデルに必ず入るとは限らない。コードや調性を明示的に再推定する機構、長期モチーフ記憶は今後の課題。

P0/P1: `--role-balance 2` は現在の窓内の生成音だけを数え、楽器ごとのソフトな役割目標比率に対して対数比の補正（±4 logits以内）を行う。lead/bass/supportと追加色彩声部の比率は実験用の仮説で、全楽器の出現・固定音数・固定コードを強制しない。オフライン生成とrolling既定値は変更しない。音質改善は未確認。

P1: `--mlx-fused` は非量子化線形層に `mx.addmm` を使う実験オプション。MLX時の未使用PyTorch tensor確保も削除。重みとトークン定義は変更しないが丸め差と速度は実測する。参考 https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.addmm.html

P1: `verify_tokens` は固定された複数トークンを同じtargetモデルで因果マスク付き一括検証する前段。 `benchmark_verification.py` で1/3/6/12トークン単位の速度、逐次計算とのKL/Top10を比較。draft生成、採否・残差分布サンプリング、reject時のKV rollback、動的guideは未実装。投機的デコーディング自体の高速化はまだ主張できない。

P2/P3: `benchmark_research_suite.py` は固定traceのFP16、融合FP16、INT8、INT4 parityを確認後、baseline/sketch/balance/combined/combined-fusedを複数seedで順序を変えながら別プロセス実行し、JSON/ログ/MIDI/summary.jsonを出力。量子化は同じFP16 dtypeで比較し、精度閾値不合格や実行失敗を明記。MIDIは実際に採用・スケジュールされた音を保存するためbridgeも含む。統計の楽器分布は新規AI採用音だけで算出する。長時間候補選定はAI採用率、最大楽器占有率、RTFを使う仮の順位で、聴感による選定の代替ではない。

    python benchmark_research_suite.py --long
    python benchmark_verification.py

統合演奏の候補例（短時間比較結果と試聴が良ければ）:
    python live.py --neural-live --device mlx --precision float16 --mlx-cache block --context-mode sketch --role-balance 2 --bars 2 --ensemble chamber --soundfont "$HOME/movato-sounds/generaluser.sf2" --log auditions/live-structured.json
    python summarize_live_perf.py auditions/live-structured.json --require-target

融合はparityと実測の両方が改善した場合に追加する。現時点ではrolling、balance=0、concat、非融合を既定とし、実機比較後に採用判断。目標RTF中央値<=.3、100窓以上のAI採用率>=.99、実演奏時のカメラ/音声安定性・聴感品質は維持する。


### 2026-12-10 実機レビュー: structured context + balance

3 seeds × 12窓、MLX FP16 block、108 BPM:
| config | median RTF | AI adoption | pooled max program share |
| --- | ---: | ---: | ---: |
| baseline | .46945 | 34/36 | .7683 |
| sketch | .18050 | 36/36 | .6193 |
| balance | .22165 | 28/36 | .4481 |
| combined | .19214 | 35/36 | .3282 |
| combined-fused | .19005 | 36/36 | .3316 |

combined-fused holdout seed 1042、100窓: median RTF .20861 (0.927秒)、P95 .50596、AI採用98/100、最大楽器占有率 .3255、採用区間の単一楽器率0、短音率 .01414。計算速度の目標は満たすが採用率99%以上は未達。raw per-window rowsが未提出のため2失敗の停止理由は断定しない。第53窓 RTF .97795、第54窓 .92766（ガード境界近傍）。camera/audioなし。seed43のcombined/combined-fusedは全271音program73のみ、seed44のcombined-fusedは50ms未満58.48%。pooled distributionだけでは個々の崩壊を見逃す。聴感未評価。

固定288トークン: FP16 197.19 t/s、fused 173.51 t/s（双方parity合格）。INT8 308.26 t/sだがmax KL .01208で不合格、INT4 268.14 t/s/max KL 1.188で不合格。fusedは固定入力で遅いので既定変更しない。teacher-forced 1/3/6/12 token検証157.01/308.96/632.68/1033.74 t/s。12 tokenのmax KL .0001205、Top10中央値1.0。実際の生成速度ではない。

### V2: 安定性・アンサンブル・精度保持高速化の追加実験

- `--role-mix .4`: 直近32音の楽器占有率が55%超の場合のみ、優勢度に応じて最大40%の確率質量を不足声部へ再配分。選択可能な楽器群の合計logsumexp、各楽器内の条件付きpitch分布、hard mask、REST/drum logitsをtop-p前に保持。6音未満や選択可能楽器が1種類以下の場合は補正なし。楽器比率や全楽器出現を保証しない。静的logit補正を超えた実験であり音楽品質未検証。
- `--phrase-shape 2`: 拍長、articulation、flow、直近短音率に応じて極端な短音をソフトに抑制。密な発音開始が続く場合に短い次のonset間隔へ緩やかな負バイアス。同時発音は既存polyphony制約に従う。音符を後処理で削らず、音数上限や最短音価も追加しない。値は仮説として比較。
- `--bits 8 --mlx-quant-scope mlp|attention|head`: それぞれの演算群だけINT8、他はFP16。全体量子化と同じ精度基準を適用し、合格した方式だけ連続生成候補にする。精度改善・速度は未計測。
- `--speculative-duration`: 直近32音価の分布から音価候補を1つ予測し、MLX block KV cache上で音価/音高の2位置をtargetで一括計算。通常と同じguidance+top-p後の音価確率pに対し、qからの候補をmin(1,p/q)で受理、棄却時はmax(p-q,0)から再抽選してcacheの有効長を戻す。受理時のみ音高logitsを再利用。採否分布の単体テストとcache rollbackテストあり。数値誤差・乱数消費順は従来と異なる。16試行以降の累積受理率25%未満なら以降の当該フレーズで投機停止。速度や聴感は未検証、フル12token投機ではない。固定2token verification parityを実験参加条件にする。
- benchmark V2はworker全体のRTFを追加し、従来RTFとworker RTF両方の中央値<=.3およびAI>=.99、100窓以上を要求。失敗窓のstop、margin、eventsをsummaryに保存。候補選定はseed単位の単一楽器率<=25%、50ms未満音率<=20%を仮の品質診断閾値にし、採用率・最悪seedの偏り・短音率・P95・medianを比較。該当候補がない場合も診断候補として長時間試験するが品質合格とはしない。108/144 BPMで異なるholdout seedの100窓ずつを検証。BPM指定時はそのBPMと144（指定が144なら108）。聴感評価の代替ではない。
- 既定のrolling/role balance=0/role mix=0/phrase shape=0/non-speculativeは維持。既存のcombined-fusedを比較基準として残す。

一括実機検証（以前の出力を上書きしない）:
    python -m unittest -v test_sampling test_live_neural test_live_budget
    python benchmark_research_suite.py --v2 --long --output auditions/research-suite-v2

結果は auditions/research-suite-v2/summary.json（MIDIは個別比較）。旧verificationを再計測する場合:
    python benchmark_verification.py --blocks 1 2 3 6 12 --require-parity --output auditions/verification-v2.json

Apple runnerが利用できない場合、M2で実機検証する。目標は維持し、最終判定はcamera/audio同時稼働と聴感試験後。


### V2 M2実機レビューと統合演奏フェーズへの移行

2026-12-10のM2実機: test_sampling/test_live_neural/test_live_budget 28/28 pass（MLX/MPS含む）。3 seed × 12窓で adaptive-shape はAI 36/36、median RTF .194986、P95 .345879、最悪seed単一楽器率0、短音率.031384。Adaptive Mixも36/36だがmedian .231661、最悪短音率.084275。Adaptive Fused 36/36、median .205909、最悪短音率.035439。Adaptiveは35/36（seed44、217 eventでdeadline）、Adaptive Specは34/36（seed42、horizonだが0 eventで2回不採用）。Combined Fusedのseed43単一楽器率1、seed44短音率.584843は残る。

採用方式 adaptive-shape = MLX FP16 block、sketch、role_balance=2、role_mix=0、phrase_shape=2、non-fused、非量子化、非投機。holdout結果:

| BPM / seed | AI | median RTF | worker median RTF | P95 RTF | min margin | single program | short notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 108 / 1042 | 100/100 | .235646 | .235910 | .377307 | 2.060s | 0 | .015008 |
| 144 / 1043 | 100/100 | .225153 | .225436 | .376139 | .898s | 0 | .041518 |

両方とも論理transportで性能目標合格。200/200は観測値であり任意の曲や実演奏での保証ではない。FP16/fused固定trace 183.58/190.65 t/sでparity合格。全体/部分INT8（MLP max KL .002283、attention .002639、head .001350）、INT4は既存基準不合格。投機音価の受理907/1549=58.55%、短時間採用率94.4%、median RTF .22937。固定2-token検証338.64 t/sとparityは合格したが実生成で改善なし。これらは実験オプションに残す。量子化・投機に追加投資する前に統合演奏を検証。

#### 実演奏の標準候補と新機能

明示的な `--preset adaptive-shape-m2` を追加。上記モデル設定、chamber、2小節、固定テンポ（従来既定）を使用。最初の比較は自動ドラムをoff、生成音の強制グリッド整列をoffにしてベンチマークの生成タイミングに近づける。実機ではDirector調性、身体入力、音源再生、playable range処理等が加わる。既存のCLI既定値は変更していない。プリセットを指定しない従来の実行方法も維持。継続的な小さなenergy変化でprofile境界をまたぐ場合（差<=.15）はstrict neural requestを破棄しない。その他の大きな意図差、epoch、target shift等は従来どおり不採用。実際の音質や意図反映は未検証。

`--trial-windows N` は最初の起動フレーズ1つを除いてN区間をスケジュールし、最終区間の終了後に停止。 `--guided-trial` は自然な動き、小さく滑らか、広く滑らか、低い手、高い手、鋭い動き、連続的な滑らかさ、自由演奏の8タスクを表示する。自動でIntentを変更する機能ではない。比較上の補助で、タスク順序は固定、個々の動作の因果効果や聴感品質を証明しない。実験時はモデルready表示を待ち、Enterで開始。途中のhold/reset/endは統合性能合格判定から除外。

    python live.py --preset adaptive-shape-m2 --bpm 108 --trial-windows 12 --soundfont "$HOME/movato-sounds/generaluser.sf2" --log auditions/live-smoke-perf.json --record auditions/live-smoke
    python summarize_live_perf.py auditions/live-smoke-perf.json
    python live.py --preset adaptive-shape-m2 --bpm 108 --trial-windows 100 --guided-trial --seed 1042 --soundfont "$HOME/movato-sounds/generaluser.sf2" --log auditions/live-guided-108-perf.json --record auditions/live-guided-108
    python summarize_live_perf.py auditions/live-guided-108-perf.json --require-target --output auditions/live-guided-108-summary.json

schema2 log: request/complete/consumed phraseをepochとsequenceで照合。startup、bridge、fallback、stale/empty/intent rejectionを区別。worker RTF、採用区間と全完了試行のRTF、camera frame timing、追跡率、intent差、CC11指令、scheduled music分布、guided task別指標を記録。統合目標は100区間以上、AI>=.99、従来/worker median RTF<=.3、camera/feature samplesあり、audio flags/late=0、callback peak<1、完了済み単一の中断なしtrial、全AI区間のrequest対応、errorなし。旧schemaは診断のみ。追跡率やgesture task結果は追加診断であり別途聴感/操作評価が必要。MIDI/dispatch JSONは実音声録音ではない。camera画像は保存しない。

`--responsive-requests` は別実験として追加。8回成功後、過去24回のworker RTF P95×1.5、実時間最大×1.1、対象区間長×.65、1秒の最大値を計算余裕として確保し、lookahead+.12を加えた時点までrequestを遅らせる。失敗・未準備fallbackで推定をクリアし即時submissionへ戻す。締切や音符数を変えず、身体入力が新しい段階で生成することを目的とする。既定では無効。統合試験に合格後、同じ条件にこのフラグを足してrequest-to-phrase時間と意図差を比較する。性能向上・音質改善は未確認。

現在の研究重点: 統合性能の達成→身体操作への追従性→メロディ/和声/リズム/楽器役割の聴感評価→長期モチーフ・楽曲構成。論理transportの性能達成と実演奏完成を混同しない。


#### 2026-12-11 統合試験の修正

M2で34/34テスト合格（5.722s、skipなし）。初回実演奏では旧手順の --log と --record が同じJSONに書き込んだため、性能ログをdispatch記録で上書き。残存したdispatch/MIDIからはAI採用率、RTF、audio flags等を復元できない。記録771音、155.30秒、3楽器（40:350、42:165、48:256）、control 741サンプル。67/91/150 BPMの3回の開始、複数のENDING/RELEASINGを確認。108 BPM連続試験としては評価不可。原因を速度不足と断定しない。ファイル衝突を起動前に拒否し、集計ツールはdispatch形式に明示エラーを返す。

ガイド付き試験のみEnter開始・固定テンポ・身体による開始/終了/hold/direct strikeを無効にした。通常の演奏は従来どおり。Qで中断可。まず12窓で確認後、同じ条件で100窓を実施。新しいファイル名を用いて旧記録を保全する。

    python live.py --preset adaptive-shape-m2 --bpm 108 --seed 1042 --trial-windows 12 --guided-trial --soundfont "$HOME/movato-sounds/generaluser.sf2" --log auditions/live-guided-smoke-v3-perf.json --record auditions/live-guided-smoke-v3
    python summarize_live_perf.py auditions/live-guided-smoke-v3-perf.json --output auditions/live-guided-smoke-v3-summary.json

短時間試験のtarget_met=falseは正常（100窓未満）。100窓では --require-target を使う。実機未検証、合格目標は変更なし。


### 統合 smoke v3 の結果と expressive-m2 実験（2026-12-11）

M2実機36/36 test pass (11.922s)。108 BPM、guided 12窓、seed1042、camera+audioあり。AI採用12/12、startup fallback 1、RTF median .09110 / worker .09125 / P95 .16306、最小締切余裕3.710s。audio flags=0, late=0 だが callback peak 14.123 (256 frames/48kHzなら75.3ms相当)。発生時点は共有されたsummaryだけでは不明。カメラFPS median 14.39、tracking 54/250=.216、features 46/250、energy .45固定、CC11 88–93（6指令）。request-to-phrase median 4.659s。AI予定音314、program40:101/42:92/48:121、velocity72固定、短音率0。leadの同時同音のsupport重複が目立つ。100窓・callbackの既存目標は未達。聴感、操作性は別途評価。

新プリセット `--preset expressive-m2` は従来のadaptive-shape-m2を基礎に以下を実験的に有効化する（従来プリセットやCLI既定は維持）。
- P0: expression用に肩visibility .60、手首 .50、strict gestureの.65は維持。片腕別のフィルタ、短い欠落時の履歴保持（.22s、欠落データの捏造なし）、復帰判定.12s。片腕でも速度・活動量によるenergy更新。両腕の広がりが取得できるときは従来のspread mapping。strict tracking、expression tracking、usable features、腕数、pose/hand msを別々に記録。閾値を緩めたことによる追跡率上昇と実際の制御可能性を区別する。
- P0: SF2 dynamic sample loadingを無効化し、サンプル読み込みをストリーム開始前に移す。1024 frame/48kHz（21.33ms）を初期実験値にする。音の質を下げる設定ではないがメモリ増加と直接演奏の待ち時間増加の可能性。callback総数、overrun数、最悪秒・frame数・時刻、クリップを記録。起動時のoverrunを隠さず、peak<1を維持。
- P1: responsive requestsを有効化、8回成功後にreserve floor=.35とする（元の.65は維持）。P95×1.5、最大×1.1、最低1s、lookahead+.12を保持。失敗時は推定をリセット。物理的な動作から音までの実測ではなく、requestから再生までを計測。
- P1: expressive renderingで同時同音の過剰な支援声部を、局所和声・声部移動コスト・楽器音域・衝突回避に基づいて再配置。主旋律、発音時刻・長さ、音数とlocked人間入力を保持する処理（後続の既存playable range処理は別）。クライマックスの拍頭の意図的ユニゾンやモチーフは維持。ベロシティは楽器役割、拍、フレーズの弧、energyを用いたレンダリングで付与する。AIモデルがvelocityを予測したものではない。
- P2: 既存Directorが実演奏から抽出したモチーフをfuture controlとしてAnticipatoryに与え、次のフレーズの生成を条件付け。内部モチーフは人間入力扱いにせず、新規生成が空ならAI成功に数えない。調性が確かな場合にharmony planをbass/supportのsoft biasに使用。長期モチーフの回帰・変奏・色彩楽器への移管はDirectorの既存ロジック。GMの役割別panを追加（SFZ manifestのpanは維持）。新しい音源は同梱しない。音楽的効果と実機負荷は未確認。

オプションは `--no-independent-expression`、`--no-preload-sf2`、`--no-role-seating`、`--no-expressive-render`、`--no-thematic-live`、`--no-responsive-requests` で個別に戻せる。`--block 256|512|1024`、`--motion lite`、`--quality balanced` は比較用。最初は従来と同じlight品質、full camera modelを維持し、複数変更を採用した統合試験のあとに必要な切り分けを行う。

    python -m unittest -v test_sampling test_live_neural test_live_budget test_motion_expression test_live_music test_playing test_audio_bank
    python live.py --preset expressive-m2 --bpm 108 --seed 1042 --trial-windows 24 --guided-trial --soundfont "$HOME/movato-sounds/generaluser.sf2" --log auditions/live-expressive-v4-perf.json --record auditions/live-expressive-v4
    python summarize_live_perf.py auditions/live-expressive-v4-perf.json --output auditions/live-expressive-v4-summary.json

24窓は診断用（target_met=falseは正常）、カメラに両肩と手が入る位置でガイドに従う。24窓とする理由は8成功以後のresponsive timingと8動作の各3窓を観測するため。確認項目はRTF/AI採用の維持、callback peak<1、overrun=0、strict/expressive/usable tracking、energyとCC11変化、request lead、raw/scheduled lead unison、velocity、motif conditioned/new generated note数。tracking/usable fractionは80%以上を当面の診断上の目安とし、正式な採否基準とはしない。問題が解消した後に100窓の統合試験（--require-target）を行う。raw perf JSONとsummary JSON、dispatch/MIDIは別名で保存。すべての実音源・カメラ評価はM2で行う必要がある。


### P3: 演奏者向けUIとユーザー評価の基盤（2026-12-11）

P0–P2 expressive-m2のM2実機結果は未取得。Linux unit-testsとCPU sustained jobは成功、Apple jobはキャンセル。統合性能合格とはみなさない。

- `--performance-ui`: カメラ画像、演奏状態/BPM、実際の再生中phrase source、AI採用数（予定済み）、認識腕数とexpression active/warming up/lost、4つのIntent軸のバー、試験の指示と進捗を表示。カメラ映像保存なし。従来UIを既定のまま維持。Zで詳細表示。認識バーは音楽出力を直接測った値ではなくIntent。
- `--manual-transport`: 身体によるstart/end/fermataを抑え、Enter/V/E/X/Q等で操作。演奏中の直接音や連続表現は残す。guided-trialでは従来通り固定テンポ・直接打音なし・終了は自動、Qで中断可。試験中のdebug intent keyとR resetを無効化。通常の演奏モードの既定は変えない。
- guided試験では指示が切り替わるとき、次のphraseを先行生成したrequest時の指示が異なることがある。requestのobserved_trial_taskとplayback側trial_taskを別記録し、同一指示に属するAI phraseを別集計。固定された指示順・先行生成・観測遅延があるため、動作の因果効果を主張しない。古いログは同一task指標なし。
- `--protect-output`: 既存log/dispatch/MIDIがあれば起動前に拒否。studyコマンドでは常に使用する。

#### まず開発者による24窓の統合試験
    python -m unittest -v test_sampling test_live_neural test_live_budget test_motion_expression test_live_music test_study test_playing test_audio_bank
    python live.py --preset expressive-m2 --performance-ui --bpm 108 --seed 1042 --trial-windows 24 --guided-trial --protect-output --soundfont "$HOME/movato-sounds/generaluser.sf2" --log auditions/live-expressive-v5-perf.json --record auditions/live-expressive-v5
    python summarize_live_perf.py auditions/live-expressive-v5-perf.json --output auditions/live-expressive-v5-summary.json

この段階では24窓のためtarget_met=falseが正常。旧性能目標を維持。M2統合試験後、100窓で正式判定。

#### ユーザー評価の計画（試験実施前のドラフト）
開発者による試験・100窓統合合格・校内の研究倫理/同意手続確認を先に実施する。参加は任意、中断自由。参加者の顔・音声・氏名を保存しない。研究者が付与したP01等のIDのみ使用。ローカルに保存し、Gitへ参加者データをコミットしない。自由記述にも個人情報を書かない。保存期間・削除手順は研究室と決め、説明同意に含める。

比較はA=adaptive-shape-m2、B=expressive-m2（複合介入）。同じUI、BPM、seed、曲長、カメラ、音源、練習・休憩時間、指示で比較。参加者をP01/P02...の順で割り振りAB/BAを交互にする（無作為化ではない）。実験前に短い自由練習を両条件共通で設ける。参加者へ改善の仮説や優劣を伝えない。完全な盲検ではない。試験終了直後に7段階で、主体感、応答感、予測可能性、音楽性、連続性、楽しさ、操作しやすさを回答。質問は独自の診断項目であり、検証済み心理尺度ではない。研究目的、必要人数、分析計画は研究室で確定する。

    python study.py init P01 --soundfont "$HOME/movato-sounds/generaluser.sf2"

表示されたA/Bの演奏・集計コマンドを順に実行し、auditions/study/P01/ratings.jsonの各conditionのratingsとcompletedを入力する。1=strongly disagree、7=strongly agree。評価対象の演奏が完了したときだけcompleted=true。中断者を削除せず未完了理由を記録する。

    python study.py analyze --output auditions/study/paired-summary.json

実際のseed/preset/BPM/窓数/終了状態等が一致する完全ペアのみ、項目ごとのB−A中央値・B高/A高/同点数を記述集計。未完了や条件不一致を別表示する。対象人数の少ない試験から有意差・因果・一般化を主張しない。評価データ収集は未実施。M2上のUI表示・操作感も未確認。


### Expressive v5 実機診断と日本語ガイド

71/71 unit tests pass（M2）。24窓予定、ユーザーがQで中断し20窓を予定、15 AI/5 bridge。既存ファイル保護で再起動は拒否されたため、旧ログの集計を新規試験と混同しない。421音のdispatch/MIDI一致（40:143, 42:104, 48:174、89.37秒）。実音声録音ではない。
- callback 5123、peak .785187、overrun 0、flags 0、late 0、clipping 0。最悪callbackは演奏前、16.75ms/21.33ms。現設定のまま維持。
- 5 bridgeは全て完成済みモデルをintent_registerで破棄。seq 3/5/8/22/24。起動時1件のdeadline missは別。
- late bindingはseq10–13で作動、約1.90–1.99秒のrequest lead。seq13/15/16でモチーフ4音のみ、新規0音のため不採用、同じtargetへの再試行で回復。連続成功履歴のresetでeagerへ戻った。推論時間不足による本番窓の破棄ではない。
- 全体tracking 155/374、28.61–72.89秒に189連続サンプルで腕未認識。ユーザーより動作指示を理解できていない部分があったとの報告。実際の画角・姿勢推定の原因は画像・個別landmark confidenceがないため断定しない。
- 日本語ガイドをguided trialの既定にする。stable task IDは維持、promptを日本語に変更。動作・認識状態・進捗・操作キーを表示。Pillowによる文字マスクをキャッシュし、カメラ画像全体の変換は不要。Macの既存日本語フォントを使用。フォントが無い場合は --ui-font PATH、英語に戻すなら --ui-language en。実機の日本語表示・負荷は未確認。
- 比較実験は必須としない。製品の安定性・演奏感・音楽性を優先し、評価データは改善のために使う。生成ロジックはこの変更では変更しない。

    python -m pip install 'Pillow>=10,<13'
    python live.py --preset expressive-m2 --performance-ui --ui-language ja --bpm 108 --seed 1042 --trial-windows 24 --guided-trial --protect-output --soundfont "$HOME/movato-sounds/generaluser.sf2" --log auditions/live-expressive-v6-perf.json --record auditions/live-expressive-v6
    python summarize_live_perf.py auditions/live-expressive-v6-perf.json --output auditions/live-expressive-v6-summary.json

次の試験は両肩と両手が動作範囲全体で画面に収まる位置で開始する。24窓完了後に自動終了（startup 1窓を含む約111秒の演奏）。Qで任意中断可。追跡率だけでなく、動作が音楽として気持ちよく反映されるか確認。旧ログは保全する。


### Expressive v6 → embodied-m2：操作主体感を最優先する改修

**実機結果（108 BPM、2 bars、seed 1042、24 sustained windows）:** 23/24 AI、1 bridge (intent_articulation)、完走、deadline miss 0、callback 6053/overrun 0/flags 0/late 0、peak callback .504。MIDI/dispatch 483音、約111秒。tracking 476/476、usable expression 475/476。worker median .283秒、p95 .448秒、RTF .06362/.10080。request→phrase median 1.924秒、p95 4.693秒。same-task 16/23。target_met=false は100窓・99%等の厳密ゲート未達。ユーザーの聴感: 腕を振ることは楽しいが、動作と音楽が分離しており、自分で変化を生む感覚は弱い。音楽の変化自体は分かりやすい。

**診断:** 追跡・推論より、運動から発音への結合が優先課題。低→高動作でregister中央値 .230→.502 に対し予定平均音高中央値 56.84→57.00。小→大でdensity .485→.604 に対し notes/s 6.30→3.825。滑らか→鋭いでarticulation .274→.490 に対し予定音長中央値 .27→.6625秒。少数の窓、音楽文脈・時系列の交絡あり。因果評価ではない。

**新プリセット embodied-m2（既存 expressive-m2 を変更しない）:**
- AIは1小節単位で生成、前の確定小節＋現在の予定小節の文脈を維持。完全な主題を短い窓の65%以内へ収め、余白を新規生成に残す。過剰圧縮が必要なら主題なし。生成の先読みは3回の成功後、観測された最悪値とp95に基づく予約（最小 .55秒、floor .25）。起動直前の無益なAIリクエストは避ける。
- 演奏者層: カメラ観測→Touch→audio callback、平滑化時定数75ms。両腕の広さ・速度から強弱、動きの鋭さから音価を制御。CC11は現在鳴っている音にも適用。打点は200msの減衰アクセント、追加音符なし。発音時にAI音符のvelocity、予定note-offを短縮（音高・発音位置は保持）。直接入力・ドラムはnote-on変換対象外。役割別CC11で高低・伴奏の比重を変える。認識が古い場合は中立に戻す。
- 主旋律の音域は小節全体のオクターブ移動で制御（範囲・SFZ keyswitch・locked・主題保護、音程関係は維持）。大きな動作によって既に完成した生成を捨てないよう、演奏層で扱う軸の破棄条件を緩和。調性・新規音符・deadline・epoch・target条件は維持。AIの文脈は予定された楽譜であり、発音時の強弱・短縮後の音価ではない。
- HUDは日本語の動作と予期する音楽的効果、現在の演奏入力値を表示。CC11実ディスパッチをMIDI/JSONに追加。ログでcapture read完了→DAC予定コールバック遅延、アクセント、変換音符数、CC11範囲を集計。マイク計測ではない。
- v6の475サンプルに新しい静的マッピング式を適用した試算（平滑化、実際の発音、打点を除く）: 小→大のlead CC11中央値71→89、低→高47→64.5、鋭い→滑らかの予定ゲート係数.587→.928。実機での音量・音価・主体感の達成とは区別。
- 新たな回帰テスト: 入力方向性、note-on直前の反映、直接入力/ドラム保持、古い追跡の失効、reset、CC11 MIDI出力、厳密なtarget、音域、予約時間、文脈・主題。CI実行待ち。カメラ・実音源・MLXでの確認は未実施。

実機 v7（48窓＋startup、約109秒）:

    python -m unittest -v test_performer_touch test_live test_live_budget test_live_neural test_recording test_study
    python live.py --preset embodied-m2 --performance-ui --ui-language ja --bpm 108 --seed 1042 --trial-windows 48 --guided-trial --protect-output --soundfont "$HOME/movato-sounds/generaluser.sf2" --log auditions/live-embodied-v7-perf.json --record auditions/live-embodied-v7
    python summarize_live_perf.py auditions/live-embodied-v7-perf.json --output auditions/live-embodied-v7-summary.json

成功判断は「動いた瞬間の音の強弱・打点」「止めた時との違い」「自分で表現を生み出せる感覚」と、実機の音声途切れ・生成率・遅延。48窓なので100窓gateの target_met がfalseでも当然。短い窓が音楽の断片化を招く場合は --bars 2 で演奏層を保ったまま検証可能。製品の受入を優先し、従来AIとの比較は必須にしない。


### v7実機結果と拍の同期（2026-12-11）

embodied-m2 / 108 BPM / 1 bar / 48窓 / seed1042。完走、47/48 AI、1 bridge (seq38 deadlineを2.57ms超過、worker .776秒)、median RTF .09489、worker .09513、request→phrase 1.246秒。追跡437/440、3軸校正成功、演奏中のfps中央値9.80、pose 26.3ms、hand 36.9ms。callback 7378回、overrun1回（最初のphraseの約29.5秒前）、flags/late/clipping 0。MIDIとdispatchの717音・11799 CC11一致。最大演奏終了時刻108.889秒。入力1051件、59打点、712発音のvelocity/duration適応、412短縮、CC11 34–127。capture read完了→予定DAC callback中央値101.04ms、p95 121.33ms。実際のカメラ露光・物理動作・音源の立ち上がり・音響出力の遅延は未計測。

ユーザー感想: 動作と音楽のつながりは感じるが、難しく拍が合わない。59件の打点観測時刻を最寄り4分音符グリッドと比較した絶対距離中央値141ms、p90 248ms、符号付き中央値+5.6ms。拍に合わせる指示をしていない自由動作を含むため、一定の遅延値や演奏技能の評価ではない。AIのオンセットはfree_generated_timing=trueで拍とは独立した自由な位置も持つ。打点は音の強弱を操作するが音符の開始を決めない。独立した問題として扱う。

- LでメトロノームのON/OFF。既定OFF、--metronomeでON。実際のphrase.beatsから同一DACスケジューラに予約し、4拍目まで鳴らす。小節頭を高いクリックで区別。モニター専用PCM合成音、AI文脈・MIDI・演奏JSONには混ぜない。遅れたクリックは鳴らさない。停止・reset・hold・retimeの既存予約管理を利用。実際の聴感と負荷は未検証。
- perform.py --no-hands: 既存の手指推定省略を簡単に指定。肩・手首の身体操作を維持、指の開き・pinch等は利用不可。改善幅は実機で確認する。
- perform.py --beat-grid: 既存align_generatedを選択し16分音符位置に生成オンセットを整える。既定の自由タイミングを維持。身体の打点によって発音時刻を変える機能ではない。
- 今回はテンポ追従を導入せず、入力レイテンシと拍の視認/聴認を先に検証。現状の1小節生成は単一programに偏った窓6/47を含むため、音楽品質も今後の課題。

    python perform.py --guided --seed 1042 --metronome --no-hands
    python perform.py --record --metronome --no-hands --beat-grid

最初の試験は自由な音符タイミングを維持し、2番目は任意のグリッド整列を追加した自由演奏。Lでクリックを切替、腕の動きを4分音符に合わせる。比較実験を必須にしない。最新の回帰テストおよび実機確認は別途必要。v7添付ファイル自体は公開リポジトリに保存しない。


### v9応答優先モードのフィードバック（2026-12-14）

48/48 AI、追跡502/502、23.12fps、観測→予定DAC中央値47.58ms、p95 57.08ms。1024サンプル、640×480、Lite、手指なし。期限超過・late・演奏中callback超過0。開始前callback超過1。利用者はバイオリンとクリックの拍の関係が分かりにくく、カメラ表示が小さいと報告。

- `--beat-grid` は16分音符のオンセット整列を選択する既存オプション。打点同期と併用したときも、整列済み音符の前倒しは無効にし、強弱・音価・予測アクセントは維持する。音楽的な拍感や主旋律のリズム設計を保証するものではない。
- `perform.py` のプレビュー幅を既定960pxにする。`--preview-width 640/960/1280` で選択可能。640×480の入力は960×720へ表示のみ拡大、縦横比維持。認識解像度は変えない。視野角や画像の情報量は増えない。表示負荷と実機の見え方は別途確認する。
- 次の確認: `python perform.py --guided --seed 1042 --metronome --responsive --beat-grid`。固定テンポで拍感を確認後、指揮モードを検証する。


### v9指揮モード実機（2026-12-14）

旧31c4a00版、preview/grid修正前。seed352320961、演奏記録77.55秒、740音、11933 CC11、MIDIと件数一致。予約39小節（導入1、AI36、bridge2）、右手pulse_observation98件のうちlocked23件、tempo変更4回（31.11秒108→114、35.32秒114→121、37.31秒121→124、45.05秒124→125）。以降125。最後のPERFORMINGサンプルは23.12fps（演奏中中央値）、追跡355/355、制御反映47.87ms（p95 57.38ms）、打点157件、同期40音、予測accent7音。終了後のresetでsession_endのtouch/pulseが0になるため演奏中の最後のサンプルを参照。音声超過は開始前1、late/flags/clipping 0。50ms未満288/740音。利用者はテンポ追従を実感できず。

指揮モードのみ2間隔・15%許容に変更、直前の安定テンポを短時間保持（最終打点から1.75周期、最終確定から2秒または3周期の長い方以内という有効条件を両方満たす場合）。大きな間隔逸脱・追跡喪失・停止はリセットまたは失効。小節境界で最大12%・差分80%・1BPM未満不感帯。通常の打点同期モードの推定は変更しない。HUDに演奏BPMと目標BPMを併記。これはテンポ追従の改善であり拍位相追従ではない。新しい閾値は暫定、実機検証が必要。推定を速くすることで誤追従する可能性もある。
