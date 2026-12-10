# 臺灣法規問答專案指南

本專案用同一個本地生成模型比較兩種回答方式。**Stage 1** 讓模型直接作答，**Stage 2** 先搜尋法規語料，再把相關片段交給模型作答。兩者都能從命令列執行。Stage 2 的初篩、精排和生成模型各有獨立的 LoRA 訓練入口。

若只需要基本 RAG，使用 `ask --stage 2 --dense-only`。若要依 LawFactsQA-TW 論文表 2、表 3 的欄位評測，使用 `eval --paper`。這個模式採用基本向量檢索，並輸出 Recall/AP@10、20、50 與繁中 BLEU-1/2/3。可再使用 `paper-judge` 加上三等級評分。[基本 RAG 重跑指令與評測差異](README.md#基本-rag-與論文評測)

## 1. Base Model、Base LLM 與 RAG

| 名詞 | 在這個專案的意思 |
| --- | --- |
| **Base Model（基礎模型）** | 載入專案 LoRA adapter 前的原始模型 checkpoint。生成端預設是官方 `Qwen/Qwen3-0.6B` 對話模型。千問另有 `Qwen3-0.6B-Base` 預訓練版本，屬於不同 checkpoint。 |
| **Base LLM（Stage 1）** | 實驗中的閉卷基線。Qwen3 收到系統指示與使用者問題後直接產生回答。這個階段的 `Base` 指實驗基線。 |
| **RAG（Retrieval-Augmented Generation，檢索增強生成）** | 回答前先找文件，把法規片段與來源 ID 放進 prompt，再請 LLM 根據看到的證據回答。 |
| **LoRA** | 在模型選定的線性層加入少量可訓練參數，訓練後把更新存成 adapter。推論時可獨立載入各元件的 adapter。 |

```text
Stage 1   問題 → Qwen 對話模板 → Qwen3 → 閉卷回答

Stage 2   法規語料 → BGE-M3 文件向量 → 本機向量矩陣
          問題 → BGE-M3 問題向量 → 餘弦相似度初篩 Top 20
               → BGE-Reranker 精排 → 取前 5 名並檢查 prompt 預算
               → 問題＋證據片段 → Qwen3 → 回答與引用 ID
```

更新文件會改變 Stage 2 能查到的證據。微調則改變個別模型如何做相似度比對、排序或使用證據。即使使用原始權重，也能直接跑 RAG。程式會檢查引用 ID 是否出現在上下文中，法律論述是否真的受到原文支持仍需核對。[RAG 原始論文](https://arxiv.org/abs/2005.11401) · [Qwen3 對話模型](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3 預訓練版本](https://huggingface.co/Qwen/Qwen3-0.6B-Base)

## 2. 資料夾結構

```text
patent_agent/
├── PROJECT_GUIDE.md             本操作指南
├── README.md                    實驗摘要及重跑方式
├── requirements.txt             Python 套件需求
├── patent_agent/                Python 套件與 CLI
├── data/
│   └── LawFactsQA-TW/           原始語料與雙語 QA 標註
├── runs/
│   ├── dev-base.json            開發集 Stage 1 與 Stage 2 逐題結果
│   ├── dev-retrieval.json       開發集的初篩與精排結果
│   └── smoke/
│       ├── adapters/            三個模型各跑一步後的 adapter
│       └── all-adapters.json    三個 adapter 同時啟用的兩題驗證
├── output/                      實驗簡報
├── .cache/
│   ├── models/                  預設模型權重與 tokenizer
│   ├── huggingface/             Hugging Face 快取
│   └── index/                   可重用的法規向量矩陣
└── .venv/                       本機 Python 虛擬環境
```

## 3. 程式碼從哪裡讀

| 檔案 | 功能 |
| --- | --- |
| [__main__.py](patent_agent/__main__.py) | 定義 `ask`、`eval`、`train` 與下載指令。`stage_results()` 串接檢索、生成與逐題輸出。 |
| [config.py](patent_agent/config.py) | 設定三個預設模型、固定 revision 與快取目錄。 |
| [data.py](patent_agent/data.py) | `Benchmark` 讀取法規和題目，計算檔案 SHA-256，依案例切分 train、dev、human。 |
| [models.py](patent_agent/models.py) | `LocalModel` 統一載入 tokenizer、基礎權重及 LoRA。`embed()` 產生向量，`rank()` 替候選打分，`answer_batch()` 產生回答。 |
| [retrieval.py](patent_agent/retrieval.py) | `retrieve()` 建立或讀取 NumPy 向量索引，初篩後以交叉編碼器逐一評分。 |
| [training.py](patent_agent/training.py) | `examples()` 建構訓練樣本，`loss_for()` 定義三種訓練目標，`train()` 執行更新並保存 adapter。 |
| [evaluation.py](patent_agent/evaluation.py) | 計算 Recall、AP、nDCG、繁中字元 F1 和引用指標。 |

## 4. LawFactsQA-TW 資料集

| 檔案 | 內容 |
| --- | --- |
| `Law_TW_corpus.json` | 22,728 個法規片段。欄位為 `id`、`title`、`article`。ID 用來定位資料集片段。 |
| `LawFact_QA_Sythetic.json` | 172 個合成案例。檔名沿用上游的 `Sythetic` 拼法。 |
| `LawFact_QA_HumanLabeled.json` | 92 個人工標註案例，保留作最終測試。 |

QA 檔的主要欄位包括 `query_tw`、`query_en`、`case_id`、`ground_truth_answer`、`reference_law_id` 與 `reference_law_list`。同一案例的繁中與英文提問一起切分。預設 seed 42，排除正規化後的重複合成題及與人工題文字相同的合成題，再分成 **155 個訓練案例、17 個開發案例**。開發集雙語各 17 題，共 34 題。表中的數量取自專案實際使用的固定 commit `54f5012`，研究論文描述的資料規模有差異。語料是固定快照，評測結果以該版本為準。[資料版本](https://github.com/NCHU-NLP-Lab/LawFactsQA-TW/tree/54f5012b462072ca9873323cf6f8f12e23375358/data) · [資料集論文](https://arxiv.org/abs/2410.11450)

## 5. 為什麼選擇千問 Qwen3

- **符合雙語任務。** Qwen3 是支援中文及英文的多語模型，能用同一套對話介面處理 LawFactsQA-TW 的兩種提問。[Qwen3 技術報告](https://arxiv.org/abs/2505.09388)
- **適合先驗證本地流程。** `Qwen3-0.6B` 提供可本地載入的 Safetensors 權重與對話模板。這個專案已在 RTX 4060 Laptop（8 GB）跑完雙語開發集和三個 adapter 的整合驗證。推論使用 Transformers，在支援 BF16 的 CUDA 裝置使用 BF16。
- **便於控制實驗變因。** Stage 1 和 Stage 2 共用同一個 Qwen3 checkpoint。之後可用同一評測比較家族內更大尺寸，例如 `Qwen3-1.7B`，再依 6000 Ada 的顯示記憶體與延遲決定測試規模。
- **目前的選擇是工程基線。** 專案沒有跨模型比較可用來判定千問在本資料集的相對排名。這次繁中字元 F1 為 Stage 1 的 0.332 與 Stage 2 的 0.307，實驗也觀察到模型用錯已檢索的證據。[Qwen3-0.6B 模型卡](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3-1.7B 模型卡](https://huggingface.co/Qwen/Qwen3-1.7B) · [本機開發集結果](runs/dev-base.json)

## 6. 安裝與執行

在專案根目錄開 PowerShell。已有可用的 `.venv`、資料和權重時，可從設定 `$py` 開始，並直接使用 `--offline`。新機先建立虛擬環境，並在該環境安裝與驅動相容的 CUDA 版 PyTorch。[PyTorch 安裝說明](https://pytorch.org/get-started/locally/)

```powershell
python -m venv .venv
$py = '.venv/Scripts/python.exe'

# 需要 GPU 時，先依 PyTorch 官方指示把 CUDA 版安裝到此虛擬環境。
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# 第一次使用需要網路下載資料及預設模型。
& $py -m patent_agent download-data
& $py -m patent_agent download-models
& $py -m patent_agent data-stats
```

```powershell
# 同題比較 Stage 1 與 Stage 2。
& $py -m patent_agent ask '竊盜罪的最高處罰是什麼？' --offline --stage both

# 重跑雙語開發集基線。使用新的輸出檔名。
& $py -m patent_agent eval --offline --device cuda --stage both --split dev --language both --batch-size 32 --generation-batch-size 8 --out runs/repro-dev.json

# 只評測初篩和精排，略過 Qwen 生成。
& $py -m patent_agent eval --offline --stage 2 --split dev --retrieval-only --out runs/repro-retrieval.json

# 實驗設定定案後，才執行保留的人工測試集。
& $py -m patent_agent eval --offline --stage both --split human --out runs/repro-human.json
```

`ask` 預設 Stage 2 與繁中，`--language en` 會以英文回答，`--format json` 可供程式讀取。`eval` 預設雙語開發集，`--limit 2` 取兩個案例後再依語言展開。CLI 常用參數可用 `ask --help`、`eval --help` 或 `train --help` 檢查。沒有 CUDA 時可選 `--device cpu`。若 CUDA 記憶體不足，先降低檢索的 `--batch-size` 及生成的 `--generation-batch-size`。

## 7. 訓練指令與參數

| 元件 | 訓練資料與目標 | LoRA 注入層 |
| --- | --- | --- |
| Embedding（`BAAI/bge-m3`） | 中英問題、標註正例、最多三個弱負例。用對比交叉熵提高正例的相似度，溫度為 0.05。 | `query`、`value` |
| Reranker（`BAAI/bge-reranker-v2-m3`） | 中英問題及正、負片段配對。使用 pairwise softplus loss。 | `query`、`value` |
| LLM（`Qwen/Qwen3-0.6B`） | 繁中問題、標註證據、最多一個干擾片段、參考答案及來源 ID。SFT 只對輸出 tokens 計算 loss。 | `q_proj`、`v_proj` |

共同預設為 LoRA rank 8、alpha 16、dropout 0.05、AdamW、學習率 `1e-4`、梯度裁剪 1.0、seed 42，逐筆訓練樣本更新。檢索模型的序列上限為 256 tokens，LLM prompt 上限為 2,048、答案上限為 384 tokens。LoRA 注入層及 rank 等設定在 [models.py](patent_agent/models.py)。

```powershell
$training = @('--offline','--device','cuda','--epochs','1','--lr','1e-4','--seed','42')

# 單步確認三個元件都能更新及存檔。
& $py -m patent_agent train embedding @training --max-steps 1 --out runs/repro-smoke/embedding
& $py -m patent_agent train reranker @training --max-steps 1 --out runs/repro-smoke/reranker
& $py -m patent_agent train llm @training --max-steps 1 --out runs/repro-smoke/llm

# 完整跑一個 epoch。
& $py -m patent_agent train embedding @training --out runs/repro-adapters/embedding
& $py -m patent_agent train reranker @training --out runs/repro-adapters/reranker
& $py -m patent_agent train llm @training --out runs/repro-adapters/llm
```

每次訓練使用新的輸出目錄。產物包括 `adapter_model.safetensors`、`adapter_config.json` 和 `training.json`。現有 `runs/smoke/adapters/` 的模型各只跑過一步。三個一起載入的兩題結果驗證整合流程。評估微調效果時，可在同一個開發集一次只開一個 adapter，與無 adapter 的 Stage 2 對照。[整合驗證結果](runs/smoke/all-adapters.json)

## 8. 模型切換方法

### 切換基礎 checkpoint

`ask`、`eval` 和 `train` 接受 `--llm`、`--embedding`、`--reranker`。預設模型的 revision 在 [config.py](patent_agent/config.py) 固定。`download-models` 下載這三種預設權重，也可用 `download-models llm` 只下載預設生成模型。

```powershell
# 以模型 ID 試用 Qwen3-1.7B。首次下載需要網路。
& $py -m patent_agent ask '什麼是勞動契約？' --stage 1 --llm Qwen/Qwen3-1.7B

# 使用已下載的完整 checkpoint 目錄進行離線比較。
& $py -m patent_agent eval --offline --stage both --llm 'D:/models/Qwen3-1.7B' --split dev --out runs/qwen17b-dev.json

# 指定新 checkpoint 訓練它自己的 adapter。
& $py -m patent_agent train llm --offline --llm 'D:/models/Qwen3-1.7B' --max-steps 1 --out runs/qwen17b-smoke/llm
```

把範例中的 `D:/models/Qwen3-1.7B` 換成實際目錄。1.7B 指令示範切換方式，本專案已保存的基線使用 0.6B。模型目錄應有設定、tokenizer 與完整 Safetensors 權重。生成模型需要可用的 chat template。Embedding 需要能輸出可用的序列隱藏狀態，Reranker 則需為每個問題與片段配對輸出單一分數。訓練也要求模型的層名符合 LoRA 目標。不同架構請先用兩題驗證相容性。程式目前使用 Transformers 載入 Safetensors，GGUF 檔不能直接當成 `--llm` 的輸入。

變更 Embedding checkpoint 或 adapter 會使用新向量，首次執行需要重新向量化語料。自訂本機 Embedding 若缺少可識別的 commit，程式會直接重建向量。只換生成模型或 Reranker 時，原 Embedding 索引可以重用。

### 載入已訓練的 adapter

```powershell
# 一次只載入一個元件，以下用 LLM 單步產物示範。
& $py -m patent_agent eval --offline --stage 2 --split dev --llm-adapter runs/smoke/adapters/llm --out runs/repro-llm-only.json

# 用已驗證的三個單步 adapter 重跑兩題繁中。
$adapters = @(
    '--embedding-adapter','runs/smoke/adapters/embedding',
    '--reranker-adapter','runs/smoke/adapters/reranker',
    '--llm-adapter','runs/smoke/adapters/llm'
)
& $py -m patent_agent eval --offline --stage 2 --split dev --limit 2 --language zh @adapters --out runs/repro-all-adapters.json
```

Adapter 必須與訓練時的基礎 checkpoint 搭配。用 `--stage both` 時，`--llm` 會同時切換兩個 Stage 的基礎生成模型，`--llm-adapter` 只在 Stage 2 啟用。比較模型時保留相同資料切分、token 預算和候選設定，並分別保存輸出 JSON。

