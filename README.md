# 臺灣法規問答研究原型

這個專案用同一組 LawFactsQA-TW 問題比較 Qwen3 的閉卷答案與有法規證據的答案，並各自衡量初篩、精排和生成微調的影響。Stage 2 的檢索結果保留來源片段 ID、法規名稱與原文，後續可將既有檢索流程包成 `search_tw_statutes` MCP 工具，作為 ToolFuse 工具選擇實驗的下游。法規檢索與工具檢索使用各自的評測資料和指標。

## 基本 RAG 與論文評測

基本 RAG 以 **BGE-M3 向量檢索、取前五個片段、Qwen3 生成**為主。以下命令從專案根目錄執行。以 `--paper` 評測時，程式只使用向量初篩並保留前 50 名供檢索評分。實際傳給生成模型的預設上限仍是五個片段。

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m patent_agent ask --offline --stage 2 --dense-only '什麼是勞動契約？'
& $py -m patent_agent eval --offline --paper --stage 2 --split human --language both --retrieval-only --batch-size 32 --out runs/paper-repro-retrieval.json
& $py -m patent_agent eval --offline --paper --stage both --split human --language zh --generation-batch-size 6 --new-tokens 192 --out runs/paper-repro-qa.json
```

報告包含兩組指標。檢索使用論文第 5.1 節的 Recall 和 AP，分別取前 10、20、50 名，AP 的分母為每題全部標註相關片段數，再對題目取平均。公開評測腳本把 Top K 切成前 K−1 筆，本專案依論文公式取前 K 筆。QA 表呈現 BLEU-1/2/3，以及每題 1、0.5、0 分的題數與平均分。公開評測程式提供檢索實作。BLEU 的分詞和平滑設定未見於論文或公開 QA 程式，本專案以繁中字元計算 corpus BLEU，使用 NFKC 正規化、移除空白和系統片段引用，未做平滑。英文問答可做三等級評審，BLEU 僅用有同語言答案的繁中題。[論文評測與結果](https://arxiv.org/html/2410.11450v1#S5) · [上游檢索評測程式](https://github.com/NCHU-NLP-Lab/LawFactsQA-TW/blob/54f5012b462072ca9873323cf6f8f12e23375358/eval/retrieval_eval.py)

三等級評審可離線對既有輸出打分，避免重新生成。請用 `--judge-model` 明確指定評審模型。以下使用已下載的 Qwen3-1.7B，輸出會記錄評審模型及可辨識的 revision。沒有評審分數時，JSON 以 `llm_eval: null` 標示。若要加入論文的標註法規對照，可在 `eval --paper --stage both` 加 `--oracle`，並設定能容納所有標註片段的 `--prompt-tokens`。[Qwen3-1.7B 模型卡](https://huggingface.co/Qwen/Qwen3-1.7B)

評審給符合參考答案或正確援引適用法規的答案 1 分，給部分正確或難以判定的答案 0.5 分，給空泛、無關或相反的答案 0 分。整體平均分為 `(1 分題數 + 0.5 × 0.5 分題數) / 評分總題數`。[論文附錄評審規則](https://arxiv.org/html/2410.11450v1#A1.SS1)

```powershell
& $py -m patent_agent paper-judge runs/paper-repro-qa.json --offline --judge-model .cache/models/paper-judge-Qwen3-1.7B --batch-size 4 --out runs/paper-repro-qa-scored.json
```

此模式對齊論文的評測欄位與公式。語料、生成模型、評審模型與 BLEU 前處理的差異需一併列出，數字用於報告本地實驗。

### 92 題人工標註集的本機結果

使用公開快照的 22,728 個法規片段。檢索測試為繁中與英文各 92 題，生成測試為繁中 92 題，閉卷與基本 RAG 都使用 Qwen3-0.6B 和 192 tokens 輸出上限。

| 向量檢索 | Recall@10 | @20 | @50 | AP@10 | @20 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 繁中 | 0.488 | 0.560 | 0.704 | 0.344 | 0.356 | 0.366 |
| 英文 | 0.349 | 0.443 | 0.631 | 0.213 | 0.224 | 0.237 |

[逐題檢索結果](runs/paper-human-retrieval.json)

| 繁中問答 | BLEU-1 | BLEU-2 | BLEU-3 | 1 分 | 0.5 分 | 0 分 | 評審平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 閉卷 | 0.312 | 0.187 | 0.123 | 53 | 37 | 2 | 0.777 |
| 基本 RAG | 0.365 | 0.252 | 0.190 | 38 | 51 | 3 | 0.690 |

Qwen3-1.7B 擔任本機評審。基本 RAG 的參考答案文字重疊增加，評審給滿分的題數下降。三個矛盾測試答覆中有一個仍被判為部分正確，評審分數應視為本機模型評估。[逐題問答與評分](runs/paper-human-qa-judged.json)

0.6B 自評把 184 則回答中的 183 則判為滿分，並將故意矛盾的試答判為滿分。這組自評紀錄僅用於驗證評分流程。

要檢查精排對問答的影響，可在相同資料、模型、Top 5 證據額度與生成參數下加入 `--paper-rerank`。它用 BGE-Reranker-v2-m3 對同一批 50 筆候選重新排序。再用同一個 1.7B 評審逐題比較，並以配對 bootstrap 檢查平均分差的不確定性。

```powershell
& $py -m patent_agent eval --offline --device cuda --paper --paper-rerank --stage 2 --split human --language zh --batch-size 16 --generation-batch-size 6 --new-tokens 192 --out runs/paper-human-reranked-qa.json
& $py -m patent_agent paper-judge runs/paper-human-reranked-qa.json --offline --device cuda --judge-model .cache/models/paper-judge-Qwen3-1.7B --batch-size 4 --out runs/paper-human-reranked-qa-judged.json
```

92 題的配對結果顯示，精排讓 nDCG@5 從 0.404 升到 0.441，送入上下文的標註證據召回率從 0.411 升到 0.468。問答評審平均分為 0.690 → 0.712，分差 +0.022 的 95% 配對 bootstrap 區間為 −0.038 至 +0.082。這組題目顯示問答分數小幅上升，仍有改善不穩定的可能。[精排消融](runs/paper-rerank-ablation.json)

基於這個結果，固定 Embedding 與 Reranker，對 Qwen3-0.6B 執行一個完整 LoRA epoch。使用 155 個合成訓練案例，140 筆完成更新，15 筆因序列預算跳過，學習率為 `1e-4`。[訓練紀錄](runs/adapters/paper-rerank-llm-e1/training.json)

```powershell
& $py -m patent_agent train llm --offline --device cuda --epochs 1 --lr 1e-4 --seed 42 --out runs/adapters/paper-rerank-llm-e1
& $py -m patent_agent eval --offline --device cuda --paper --paper-rerank --stage 2 --split human --language zh --batch-size 16 --generation-batch-size 6 --new-tokens 192 --llm-adapter runs/adapters/paper-rerank-llm-e1 --out runs/paper-human-reranked-tuned.json
& $py -m patent_agent paper-judge runs/paper-human-reranked-tuned.json --offline --device cuda --judge-model .cache/models/paper-judge-Qwen3-1.7B --batch-size 4 --out runs/paper-human-reranked-tuned-judged.json
```

逐題核對後，LoRA 前後的排名與輸入證據完全一致。問答評審平均分為 0.712 → 0.489，配對分差 −0.223，95% bootstrap 區間為 −0.315 至 −0.130。BLEU-3 為 0.194 → 0.083。至少引用一項標註證據的回答從 13 題增為 49 題，但含有上下文之外引用的回答也由 1 題增為 25 題。這是同一人工題集上的探索性比較，使用本機 Qwen3-1.7B 評審。[微調前後配對結果](runs/paper-rerank-tuning-comparison.json)

## 工作坊實作

### 在同一台 CPU 比較量化

先下載 Qwen3-0.6B，再跑同一提示各 3 次。指令固定每次生成 32 個 tokens，並各自暖機。

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m patent_agent download-models llm
& $py -m patent_agent.quant_bench --threads 4 --tokens 32 --repeats 3 --out runs/workshop-quantization.json
```

| CPU 推論配置 | 權重 tensor 儲存量（MiB） | 解碼速度（token/s，中位數換算） |
| --- | ---: | ---: |
| FP32 | 2,273.8 | 6.84 |
| Linear 動態 INT8 | 1,162.1 | 15.61 |

本次重測的權重儲存量減少約 49%，生成吞吐為 FP32 的 2.28 倍。中位耗時由 4.68 秒降至 2.05 秒。兩組都使用同一台 x86 CPU、PyTorch 2.5.1、4 個執行緒，固定生成 32 個 tokens 並各測 3 次。 [原始量化紀錄](workshop/quantization.json)

### 三個 LoRA 的開發集對照

三個模型各跑一個 epoch，Embedding 與 Reranker 各更新 1,114 步，Qwen3 更新 140 步。相同的繁中開發集 17 題固定候選 50、上下文 5、輸出 192 tokens，再逐一切換 adapter。評審使用同一個 Qwen3-1.7B 權重。

| 開發集繁中配置 | Recall@5 | nDCG@5 | LLM judge | BLEU-1 / 2 / 3 |
| --- | ---: | ---: | ---: | ---: |
| 三個元件皆未微調 | 0.582 | 0.524 | 0.618 | 0.247 / 0.200 / 0.169 |
| 只微調 Embedding | 0.439 | 0.428 | 0.559 | 0.235 / 0.185 / 0.153 |
| 只微調 Reranker | 0.506 | 0.452 | 0.559 | 0.244 / 0.193 / 0.162 |
| 只微調 LLM | 0.582 | 0.524 | 0.441 | 0.516 / 0.431 / 0.378 |
| 三個 LoRA 均載入 | 0.403 | 0.369 | 0.500 | 0.519 / 0.440 / 0.388 |

開發集成績可比較這次 LoRA 配置。工作坊的精排預設使用人工繁中 92 題已驗證的原始權重。

### 精排展示

```powershell
$q = '臺灣法規問題的回答為什麼要附上來源？'
& $py -m patent_agent ask --offline --stage 2 --candidate-k 50 --context-k 5 --new-tokens 192 --format json $q
```

加入 `--dense-only` 就能改跑單純向量檢索。比較 `dense_ids`、`ranked_ids`、`stage_2.evidence` 與 `stage_2.cited_ids`，可確認候選排序如何改變模型看到及引用的條文。

## 實驗配置

| 比較設定 | 流程 |
| --- | --- |
| Stage 1 | 原始 Qwen3 直接回答 |
| Stage 2，初篩 | BGE-M3 dense embedding → Qwen3 |
| Stage 2，完整 RAG | BGE-M3 dense embedding → BGE-Reranker-v2-m3 → Qwen3 |
| Stage 2，微調消融 | 完整 RAG 中，每次只載入一個 LoRA adapter，再與三個都載入的設定比較 |

## 資料與公平比較

- 固定 [NCHU-NLP-Lab 資料 commit](https://github.com/NCHU-NLP-Lab/LawFactsQA-TW/tree/54f5012b462072ca9873323cf6f8f12e23375358/data)。此 commit 實際含 **22,728 個片段、172 筆合成題、92 筆人工題**。[論文](https://arxiv.org/abs/2410.11450)報告 5,000 個片段、173 筆合成題，引用跑分時請註明使用的語料版本。
- 預設 seed 42，移除正規化後的重複合成題及與人工題的字面重複，再以題目為單位切成 **155 train / 17 dev**。繁中和英文版本一起切分。人工 **92 題**只用於最後評測。若要分析跨法規泛化，可另設依相關法規分組的切分。
- 使用同一份問題順序、同一基礎 Qwen checkpoint、貪婪解碼及固定 token 預算。比較微調時固定其他模型，並由模型、adapter 與語料指紋決定向量索引版本。片段 ID 是資料集的段落識別碼，包含 `#` 的數字部分是片段索引。
- 檢索報告中、英文分組的 Recall@5/10、AP@5/10、nDCG@5/10 與候選深度的對應指標。AP@k 的分母是 `min(k, 標註為相關的片段數)`。排名摘要及逐題候選 ID 都會寫入 JSON。
- QA 記錄原始答案、實際送進 prompt 的證據、整批生成時間及引用命中。繁中答案的字元 F1 是文字重疊指標。英文答案需人工評閱，並可用同一份規準檢視答案結論、條件或例外，以及引文是否支持主張。資料集固定版本適用於研究評測，實際法律諮詢需另查現行法規。

## 本機執行

使用 Python 3.11 或 3.12。先安裝與顯示卡驅動相容的 [CUDA PyTorch](https://pytorch.org/get-started/locally/)，再安裝其餘套件。CPU 也可執行，第一次建立全語料索引需要較多時間。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
$py = '.venv/Scripts/python.exe'
& $py -m patent_agent download-data
& $py -m patent_agent data-stats
& $py -m patent_agent download-models
& $py -m patent_agent eval --offline --stage both --split dev --out runs/dev-base.json
```

預設 Qwen3-0.6B 作為 8 GB GPU 的工程基線。在 6000 Ada 上可用同一套評測比較更大的 Qwen3 checkpoint，在兩個 Stage 一起設定 `--llm`。可指定已下載的 Safetensors 模型目錄，搭配 `--offline` 固定本地執行。三個預設 checkpoint 有固定 revision，BGE-M3 使用 [Hugging Face 轉換的 Safetensors 權重](https://huggingface.co/BAAI/bge-m3/commit/9a0624b896d81da7492a910ffa53731274b6cf3d)。CUDA 記憶體不足時先降 `--batch-size`，長文可調整 `--retrieval-tokens` 並重建向量索引。首次建索引後，相同設定會重用 `.cache/index/`。

## 三個模型的訓練

| 元件 | 訓練資料 | 目標 |
| --- | --- | --- |
| Embedding | 中英文問題、標註正例、由同法規和語料抽樣的未標註候選 | 對比式交叉熵，提高正例餘弦相似度 |
| Reranker | 中英文問題、標註正例、詞面相似的未標註候選 | Pairwise ranking，讓正例分數高於候選負例 |
| LLM | 繁中問題、標註證據、干擾片段、參考答案與片段 ID | Chat SFT，只對答案及引用 tokens 計算 loss |

訓練會逐一載入模型，並各自保存 adapter、資料雜湊、參數數量及每一步 loss。未標註候選作為弱負例，會避開標註正例與相鄰片段。SFT 使用標註證據供訓練，驗證和評測使用實際檢索的證據。超過 prompt 或答案 token 預算而無法保留完整標註證據的訓練列會跳過並記錄。初次驗證可在三條命令各加 `--max-steps 1` 跑一次更新，正式訓練另用不同輸出目錄。

```powershell
& $py -m patent_agent train embedding --offline --out runs/adapters/embedding
& $py -m patent_agent train reranker --offline --out runs/adapters/reranker
& $py -m patent_agent train llm --offline --out runs/adapters/llm

& $py -m patent_agent eval --offline --stage 2 --split dev --dense-only --out runs/dev-dense.json
& $py -m patent_agent eval --offline --stage 2 --split dev --embedding-adapter runs/adapters/embedding --out runs/dev-embedding.json
& $py -m patent_agent eval --offline --stage 2 --split dev --reranker-adapter runs/adapters/reranker --out runs/dev-reranker.json
& $py -m patent_agent eval --offline --stage 2 --split dev --llm-adapter runs/adapters/llm --out runs/dev-llm.json
& $py -m patent_agent eval --offline --stage 2 --split dev --embedding-adapter runs/adapters/embedding --reranker-adapter runs/adapters/reranker --llm-adapter runs/adapters/llm --out runs/dev-all.json
```

確認設定後，以 `--split human` 評估固定的基線與微調配置。若只看檢索，使用 `--stage 2 --retrieval-only`。個別題目的投影展示可用下列指令直接比較前後答案與入選片段。若要把結果交給其他程式處理，可加上 `--format json`。

```powershell
& $py -m patent_agent ask --offline --stage both '取得度假打工簽證來臺的外國人，雇主仍需要申請聘僱許可嗎？'
```

## 與范耀中老師的研究銜接

教授面談可先用同一題展示閉卷回答、檢索前後的片段排名，以及加入法規原文後的回答變化。再用 dev 消融回答「三個元件中，哪一個改善了跨語言法規檢索或引用？」後續將法規檢索封裝為工具，即可用同一組下游任務測試工具文件和使用者意圖的落差，接到 [ToolFuse](https://aclanthology.org/2026.realm-1.99/) 的文件／合成意圖分視圖融合與 Query Decomposition。

## 本機基線結果

RTX 4060 Laptop GPU 上，以 22,728 個法規片段完成 17 個開發集案例的評測。繁中與英文各 17 個問題。下表比較 Stage 2 的初篩與精排。

| 開發集 | Recall@5 初篩 → 精排 | nDCG@5 初篩 → 精排 |
| --- | ---: | ---: |
| 繁中 | 0.486 → 0.544 | 0.453 → 0.502 |
| 英文 | 0.359 → 0.341 | 0.276 → 0.338 |

繁中回答的字元 F1 為 Stage 1 的 0.332 與 Stage 2 的 0.307。逐題記錄位於 [dev-base.json](runs/dev-base.json)。其中有一題詢問竊盜，檢索已提供對應片段，Qwen3-0.6B 仍採用了強盜條文。這題可在面談示範如何根據逐題證據追溯生成錯誤。正式微調的成效需透過開發集消融與保留的 92 題人工測試集衡量。

三個元件各驗證一次 LoRA 更新。將三個 adapter 同時啟用後，重新建立全語料向量索引，並完成兩道繁中題的檢索、精排及回答。整合紀錄位於 [all-adapters.json](runs/smoke/all-adapters.json)。
