# milvus-autonomous-driving-multimodal

面向智能驾驶研发的 **Milvus 多模态场景检索** 工业实践项目：把测试车队每日产生的海量视频关键帧编码为向量，结合结构化元数据过滤，按自然语言语义检索特定场景（例如“雨夜隧道口的施工区”），用于 **Corner Case 挖掘、自动标注（伪标签）与数据回灌**。

> 本地与 CI 均 **不需要启动 Milvus 服务**：单元测试与命令行 Demo 使用内存后端验证完整检索链路；Milvus 后端通过可注入的 `MilvusClient` 完成协议级单元测试。

## 工业界应用背景

智能驾驶测试车辆每天产生数 TB 视频数据，人工逐帧回看成本极高。工业界典型做法：

1. **多模态向量化**：视觉编码器（CLIP / 中文 CLIP / InternVL 等）对关键帧编码得到图像向量，文本编码器对场景描述 / 查询编码得到文本向量，二者位于同一语义空间。
2. **Milvus 存储与索引**：图像向量、文本向量 + 天气、道路类型、时段、城市、车速、风险分、事件标签等标量字段存入同一 Collection；向量字段建立 HNSW 索引。
3. **结构化过滤 + 向量召回融合**：查询“雨夜隧道口的施工区”先解析出 `weather=rainy`、`time_of_day=night`、`road_type=tunnel`、`tag=construction` 等约束下推为 Milvus 布尔表达式，再做双向量混合检索（RRF 重排）。
4. **Corner Case 挖掘**：统计场景组合与标签的稀有度，结合风险分排序，输出高优先级片段进入标注与模型回归。
5. **自动标注与数据回灌**：用相似已标注帧的多数投票生成伪标签，导出带复核标记的 reflow JSONL 清单。

## 架构

```
JSONL 清单
   │
   ▼
ScenarioRecord ──► Embedder（离线 HashingEmbedder / 生产可替换 CLIP）
   │                     │ image_vector / text_vector
   ▼                     ▼
ScenarioIndexer ──► ScenarioStore ◄─── ScenarioRetriever ◄── parse_query("雨夜隧道口的施工区")
                      │  ├─ MilvusScenarioStore（生产：MilvusClient + HNSW + 混合检索）
                      │  └─ InMemoryScenarioStore（本地/CI：余弦检索，不依赖 Milvus）
                      ▼
         CornerCaseMiner ──► reflow.jsonl（Corner Case / 数据回灌）
         AutoLabeler     ──► 伪标签（标签 + 天气/道路/时段）
```

### 模块说明

| 模块 | 职责 |
| --- | --- |
| `models.py` | `ScenarioRecord` 领域模型、标签规范化与序列化（`\|construction\|puddle\|`）、JSONL 读取 |
| `embedder.py` | `Embedder` 协议与确定性 `HashingEmbedder`（字符 n-gram 特征哈希、L2 归一化），离线替代真实视觉-语言模型 |
| `filters.py` | `ScenarioFilter`：结构化约束 → Milvus 表达式、进程内匹配、AND 合并 |
| `query.py` | 中文查询词表解析：天气 / 时段 / 道路类型 / 事件标签 |
| `store.py` | `ScenarioStore` 协议、`EmbeddedScenario`、`SearchHit` |
| `memory_store.py` | 内存存储，本地 Demo 与单测使用，不依赖 Milvus |
| `milvus_store.py` | Milvus Collection Schema、HNSW 索引、upsert/search/hybrid_search/delete/query |
| `pipeline.py` | `ScenarioIndexer` 写入编排、`ScenarioRetriever` 检索编排 |
| `mining.py` | Corner Case 稀有度评分与 reflow JSONL 导出 |
| `auto_label.py` | 近邻加权投票伪标签 |
| `cli.py` | `ad-milvus` 命令行（`version` / `search` / `mine` / `ingest`） |

### Milvus Collection Schema

Collection 默认名 `ad_scenarios`，向量维度默认 64（可通过 `AD_MILVUS_DIM` 或配置调整）：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | VARCHAR(160) PK | `{clip_id}#{frame_ts}` |
| `clip_id` | VARCHAR(128) | 片段 ID |
| `frame_ts` | INT64 | 关键帧时间戳（毫秒） |
| `image_uri` | VARCHAR(512) | 关键帧对象存储地址 |
| `caption` | VARCHAR(2048) | 场景描述 |
| `weather` / `road_type` / `time_of_day` | VARCHAR(32) | 结构化场景属性 |
| `city` | VARCHAR(64) | 采集城市 |
| `speed_kmh` | DOUBLE | 车速 |
| `risk_score` | DOUBLE | 风险分，范围 [0,1] |
| `tags` | VARCHAR(512) | 事件标签，存为 `\|a\|b\|` 便于 `LIKE "%\|tag\|%"` 精确匹配 |
| `image_vector` | FLOAT_VECTOR(dim) | 关键帧视觉向量 |
| `text_vector` | FLOAT_VECTOR(dim) | 场景描述文本向量 |

向量字段均建立 `HNSW` 索引（`M=16`、`efConstruction=200`，`metric_type=COSINE`）。混合检索通过 `AnnSearchRequest(text_vector)` + `AnnSearchRequest(image_vector)` 与 `RRFRanker(60)` 融合。

## 快速开始（无需启动 Milvus）

环境要求：Python >= 3.13，Poetry。

```bash
poetry install

# 语义 + 结构化过滤检索（内存后端）
poetry run ad-milvus search --query "雨夜隧道口的施工区" --data data/sample_scenarios.jsonl --top-k 3

# Corner Case 挖掘并导出数据回灌清单
poetry run ad-milvus mine --data data/sample_scenarios.jsonl --top-n 3 --output reflow.jsonl
```

`search` 输出示例（截取）：

```json
{
  "query": "雨夜隧道口的施工区",
  "matched_keywords": ["雨夜", "雨", "夜", "隧道", "施工区", "施工"],
  "milvus_filter": "weather == \"rainy\" and road_type == \"tunnel\" and time_of_day == \"night\" and tags like \"%|construction|%\"",
  "hits": [
    {
      "rank": 1,
      "record_id": "clip-0001#1700000001000",
      "clip_id": "clip-0001",
      "score": 0.94,
      "tags": ["construction", "puddle"]
    }
  ]
}
```

## 接入真实 Milvus 集群

设置环境变量后使用 `ingest` / `search` / `mine`（不带 `--data` 即走 Milvus 后端）：

```bash
export AD_MILVUS_URI="http://<milvus-host>:19530"
export AD_MILVUS_TOKEN="<optional-token>"
export AD_MILVUS_COLLECTION="ad_scenarios"

poetry run ad-milvus ingest --data data/sample_scenarios.jsonl
poetry run ad-milvus search --query "雨夜隧道口的施工区" --top-k 5
poetry run ad-milvus mine --top-n 20 --output reflow.jsonl
```

环境变量：`AD_MILVUS_URI`、`AD_MILVUS_TOKEN`、`AD_MILVUS_COLLECTION`、`AD_MILVUS_DIM`、`AD_MILVUS_TOP_K`。

### 替换为生产级多模态编码器

`Embedder` 协议只要求：

```python
class Embedder(Protocol):
    @property
    def dim(self) -> int: ...
    def encode_text(self, text: str) -> list[float]: ...
    def encode_scene(self, record: ScenarioRecord) -> list[float]: ...
```

将 `HashingEmbedder` 替换为 CLIP / 中文 CLIP 等对齐编码器的适配器即可，Milvus 侧只需保持 `AD_MILVUS_DIM` 与模型输出维度一致（更换维度时需新建 Collection 或重建索引）。

## 构建与 CI

- 打包遵循 Python 官方 `pyproject.toml`（PEP 621 `[project]` 元数据）与 Poetry 官方构建后端 `poetry-core`，`poetry build` 产出 `dist/*.tar.gz` 与 `dist/*.whl`。
- GitHub Actions（`.github/workflows/ci.yml`）：安装 Poetry → `poetry install` → `poetry build` → `pytest`（不连接 Milvus 服务）→ 安装构建出的 wheel 并执行 `ad-milvus` 冒烟命令 → 上传 `dist` 构建产物。

## 测试说明

| 测试文件 | 覆盖内容 |
| --- | --- |
| `test_models.py` | 领域模型校验、标签序列化、JSONL 解析 |
| `test_embedder.py` | 向量确定性/归一化、相似文本余弦更高 |
| `test_filters.py` | Milvus 表达式生成、字符串转义、AND 合并、进程内匹配 |
| `test_query.py` | 中文场景查询解析与基础过滤合并 |
| `test_memory_store.py` | 内存后端 upsert/search/delete/排序 |
| `test_auto_label.py` | 近邻投票伪标签 |
| `test_mining.py` | 稀有度评分、按 clip 去重、min-risk、reflow 导出 |
| `test_milvus_store.py` | 使用 Fake `MilvusClient` 验证 Schema、HNSW 索引、过滤表达式、双路混合检索、扫描/计数 |
| `test_cli.py` | `ad-milvus` 命令与配置加载 |

## 目录结构

```
.
├── .github/workflows/ci.yml
├── data/sample_scenarios.jsonl
├── pyproject.toml
├── README.md
├── src/ad_milvus/
│   ├── __init__.py
│   ├── __main__.py
│   ├── auto_label.py
│   ├── cli.py
│   ├── config.py
│   ├── embedder.py
│   ├── filters.py
│   ├── memory_store.py
│   ├── milvus_store.py
│   ├── mining.py
│   ├── models.py
│   ├── pipeline.py
│   ├── query.py
│   └── store.py
└── tests/
```
