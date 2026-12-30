# milvus-autonomous-driving-multimodal

面向智能驾驶研发的 **Milvus 多模态场景检索** 工业实践项目：把测试车队每日产生的海量视频关键帧编码为向量，结合结构化元数据过滤，按自然语言语义检索特定场景（例如“雨夜隧道口的施工区”），用于 **Corner Case 挖掘、自动标注（伪标签）与数据回灌**。

> 本地与 CI 均 **不需要启动 Milvus 服务**：单元测试与命令行 Demo 使用内存后端验证完整检索链路；Milvus 后端通过可注入的 `MilvusClient` 完成协议级单元测试。

## 工业界应用背景

智能驾驶测试车辆每天产生数 TB 视频数据，人工逐帧回看成本极高。工业界典型做法：

1. **多模态向量化**：首选 SigLIP / SigLIP 2 对关键帧与中文场景描述编码到同一语义空间（DINOv2 可作为额外的视觉向量用于空间结构、近重复帧检索；CLIP 仅作为经典 baseline）。
2. **Milvus 存储与索引**：图像向量、文本向量 + 天气、道路类型、时段、城市、车速、风险分、事件标签等标量字段存入同一 Collection；向量字段建立 HNSW 索引。
3. **结构化过滤 + 向量召回融合**：查询“雨夜隧道口的施工区”先解析出 `weather=rainy`、`time_of_day=night`、`road_type=tunnel`、`tag=construction` 等约束下推为 Milvus 布尔表达式，再做双向量混合检索（RRF 重排）。
4. **Corner Case 挖掘**：统计场景组合与标签的稀有度，结合风险分排序，输出高优先级片段进入标注与模型回归。
5. **自动标注与数据回灌**：用相似已标注帧的多数投票生成伪标签，导出带复核标记的 reflow JSONL 清单。

## 架构

```
JSONL 清单
   │
   ▼
ScenarioRecord ──► Embedder（离线 HashingEmbedder / 生产 SigLIP 2）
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
| `models.py` | `ScenarioRecord` 领域模型、字段长度/取值校验、标签规范化与序列化（`\|construction\|puddle\|`）、流式 `iter_jsonl`、`to_manifest_dict` |
| `bdd100k.py` | BDD100K 官方/HF label JSON/JSONL → `ScenarioRecord` 流式适配：天气/场景/时段映射、目标类别标签、中文 caption 合成、启发式 risk_score、流式 JSONL 输出 |
| `config.py` | 环境变量校验（embedder / 批次 / 重试 / 日志 / 检索模式）、`Settings`、stderr 日志初始化 |
| `errors.py` | 统一错误层级：`ConfigurationError`、`DataValidationError`、`EmbeddingError`、`StoreError` |
| `registry.py` | `Registry` 插件注册表，支持别名与受保护覆盖 |
| `embedder.py` | `Embedder` 协议、可插拔 embedder 注册/工厂、离线 `HashingEmbedder`（批量编码 + L2 归一化）与生产可选 `SiglipEmbedder`（SigLIP 2 懒加载、线程安全、批量图像/文本编码） |
| `filters.py` | `ScenarioFilter`：结构化约束 → Milvus 表达式、进程内匹配、AND 合并 |
| `query.py` | 中文查询词表解析：天气 / 时段 / 道路类型 / 事件标签 |
| `store.py` | `ScenarioStore` 协议、`EmbeddedScenario`、`SearchHit`、向量有限性/维度校验 |
| `memory_store.py` | 线程安全内存存储，批量原子写入与维度一致性约束，本地 Demo 与单测使用 |
| `milvus_store.py` | Milvus Collection Schema、HNSW 索引、upsert/search/hybrid_search/delete/query、指数退避重试与统一 `StoreError` |
| `pipeline.py` | `ScenarioIndexer` 流式分批写入编排、`ScenarioRetriever` 检索编排与耗时日志 |
| `mining.py` | Corner Case 稀有度评分与 reflow JSONL 导出 |
| `auto_label.py` | 近邻加权投票伪标签 |
| `cli.py` | `ad-milvus` 命令行（`version` / `search` / `mine` / `ingest` / `convert-bdd100k`） |

### Milvus Collection Schema

Collection 默认名 `ad_scenarios`，`HashingEmbedder` 默认 64 维，`AD_EMBEDDER=siglip` 默认 768 维（均可用 `AD_MILVUS_DIM` 显式覆盖）：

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

## 接入 BDD100K

BDD100K 适配器兼容官方与 Hugging Face 镜像格式：Detection 2020 `det_val.json`、旧版 `bdd100k_labels_images_val.json`、逐图像 label JSON（`frames[0].objects`）以及 Hugging Face `dronefreak/BDD100K` 的 shard `metadata.jsonl`（字段 `file_name` + `weather`/`scene`/`timeofday` + `objects`）。由于官方 ETH 域名 `dl.cv.ethz.ch` 不可解析、旧 S3 桶已下线，工作流统一从 Hugging Face 的 BDD100K 镜像（非官方再分发，遵循 BDD100K 数据许可）读取真实 val 标签/图像；**本地和 WSL 无需处理数据集，下载、转换与验证全部在 GitHub Actions 的 `BDD100K Pipeline` / `SigLIP BDD100K Smoke` 工作流中完成**。

字段映射：

| BDD100K | ScenarioRecord |
| --- | --- |
| `name` / `file_name` | `clip_id = Path(name).stem`，`image_uri = <image_dir>/<name>` |
| `attributes.weather` 或顶层 `weather`（clear/rainy/snowy/foggy/overcast/partly cloudy） | `weather`（sunny/rainy/snowy/foggy/overcast/partly_cloudy） |
| `attributes.scene` 或顶层 `scene`（city street/highway/residential/parking lot/gas stations/tunnel） | `road_type`（urban/highway/residential/parking/gas_station/tunnel） |
| `attributes.timeofday` 或顶层 `timeofday`（daytime/night/dawn/dusk） | `time_of_day`（day/dusk/night；`dawn/dusk` 映射为 `dusk`） |
| `labels[].category` / `objects[].category`（10 类：person/rider/car/truck/bus/train/motor/bike/traffic light/traffic sign；兼容 Det 2020 的 pedestrian/motorcycle/bicycle；`lane/*`、`area/*` 等非检测类别忽略） | `tags`（pedestrian/car/truck/bus/train/motorcycle/bicycle/cyclist/traffic_light/traffic_sign；红灯/黄灯追加 `red_light`/`yellow_light`） |
| `timestamp`（缺失时为 0） | `frame_ts` |
| — | `risk_score`：启发式优先级（弱势道路使用者 +0.25、雨雪雾 +0.15、夜间 +0.15、大车 +0.10、红/黄灯 +0.10、隧道/高速 +0.05、基础 0.15，上限 1.0），仅用于 Corner Case 排序，不是真实风险标注 |

命令行转换（在 Actions 中执行；也可手工对下载后的 label 文件运行）：

```bash
poetry run ad-milvus convert-bdd100k \
  --labels bdd_data/labels/val/metadata.jsonl \
  --split val \
  --image-dir bdd100k/images/10k/val \
  --output bdd_data/bdd100k_val_scenarios.jsonl
```

`BDD100K Pipeline` 仅下载 Hugging Face 镜像的 val shard 0 `metadata.jsonl` 标签（约数千帧，不下载图片），用 `HashingEmbedder` 全量转换并在内存后端检索/挖掘；`SigLIP BDD100K Smoke` 下载同一 metadata 的 48 帧及对应 JPG 原图到 `bdd_data/images_val/`，转换后用真实 SigLIP 2 图像向量 + 中文查询跑检索。`image_uri` 按实际图片目录写入清单。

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

环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `AD_MILVUS_URI` / `AD_MILVUS_TOKEN` / `AD_MILVUS_COLLECTION` | `http://localhost:19530` / 空 / `ad_scenarios` | Milvus 连接与集合 |
| `AD_MILVUS_DIM` | hashing=64，siglip=768 | 向量维度，必须与 embedder 输出一致 |
| `AD_MILVUS_TOP_K` | `5` | 默认返回条数 |
| `AD_EMBEDDER` | `hashing` | 注册表中的 embedder 名称（内置 `hashing`、`siglip`；支持插件注册） |
| `AD_EMBEDDER_MODEL` / `AD_SIGLIP_MODEL` | 空 / `google/siglip2-base-patch16-224` | 模型覆盖：`AD_EMBEDDER_MODEL` 优先，兼容旧 `AD_SIGLIP_MODEL` |
| `AD_IMAGE_ROOT` | 空 | 本地图片根目录，供 `SiglipEmbedder` 解析相对路径 |
| `AD_SEARCH_MODE` | `hybrid` | `hybrid` / `text` / `image` |
| `AD_INGEST_BATCH_SIZE` | `16` | 流式入库每批记录数（压测/低内存可调小） |
| `AD_MILVUS_MAX_RETRIES` / `AD_MILVUS_RETRY_BACKOFF_SECONDS` | `2` / `0.5` | Milvus 瞬时失败指数退避重试 |
| `AD_LOG_LEVEL` | `INFO` | stderr 日志级别，不污染 CLI JSON 输出 |

### 扩展 embedder / 工业级改造说明

- **插件化编码器**：`register_embedder(name, factory, default_dim=..., aliases=...)` 注册工厂后，`AD_EMBEDDER=<name>` 即可通过 `create_embedder` 注入 CLI 与流水线，无需修改 `cli.py`；工厂接收 `dim`、`model_name`、`image_root` 关键字参数。`SiglipEmbedder` 默认按 16 张/批做批量图像与文本编码，避免逐帧调用模型。
- **流式入库**：`ScenarioRecord.iter_jsonl` 与 `ScenarioIndexer.index` 按 `batch_size` 懒加载并编码一批、写一批，不会把全量清单和全量向量同时留在内存；`convert-bdd100k` 对 JSONL/目录同样流式转换。
- **失败隔离**：模型/存储/配置错误分别映射为 `EmbeddingError` / `StoreError` / `ConfigurationError`，CLI 统一输出 `error: ...` 并返回退出码 2；Milvus 客户端瞬时异常自动指数退避重试。
- **可观测性**：入库批次与检索耗时写入 stderr 结构化日志，stdout 保持纯 JSON，便于管道与业务验收读取。

### 使用 SigLIP 2 编码器

```bash
poetry install --with siglip
export AD_EMBEDDER=siglip AD_MILVUS_DIM=768
export AD_SIGLIP_MODEL=google/siglip2-base-patch16-224
poetry run ad-milvus ingest --data bdd_data/bdd100k_val_siglip_48.jsonl
poetry run ad-milvus search --query "雨夜城市道路行人" --top-k 5
```

`AD_EMBEDDER=siglip` 时 `AD_MILVUS_DIM` 未设置则自动取 768（SigLIP 2 base 的 `projection_dim`）；更换模型/维度时需新建 Collection 或重建索引。`SiglipEmbedder` 读取本地图片路径（`image_uri`，支持相对 `AD_IMAGE_ROOT` 或当前目录解析），输出 L2 归一化的 768 维向量。CLIP 不再作为默认方案；DINOv2 适合将来作为独立 `dino_vector` 字段补充空间结构/近重复检索。

`Embedder` 协议只要求：

```python
class Embedder(Protocol):
    @property
    def dim(self) -> int: ...
    def encode_text(self, text: str) -> list[float]: ...
    def encode_scene(self, record: ScenarioRecord) -> list[float]: ...
```

`SiglipEmbedder` 已实现上述协议；如需补充 DINOv2 视觉向量，可新增适配器并扩展 schema，Milvus 侧保持 `AD_MILVUS_DIM` 与模型输出维度一致（更换维度时需新建 Collection 或重建索引）。

## 构建与 CI

- 打包遵循 Python 官方 `pyproject.toml`（PEP 621 `[project]` 元数据）与 Poetry 官方构建后端 `poetry-core`，`poetry build` 产出 `dist/*.tar.gz` 与 `dist/*.whl`。
- GitHub Actions（`.github/workflows/ci.yml`）：安装 Poetry → `poetry install` → `poetry build` → `pytest`（不连接 Milvus 服务）→ 安装构建出的 wheel 并执行 `ad-milvus` 冒烟命令 → 上传 `dist` 构建产物。
- BDD100K Actions（`.github/workflows/bdd100k.yml`）：从 Hugging Face BDD100K 镜像下载 val shard 0 的 `metadata.jsonl` → `convert-bdd100k` 转换 → 内存后端检索与 Corner Case 挖掘 → 上传 JSONL、检索结果与 reflow 清单 artifact。
- SigLIP Actions（`.github/workflows/siglip.yml`）：安装 CPU PyTorch/transformers → 跑单测 → 验证 SigLIP 2 模型加载与文本向量 → 下载 48 帧 BDD100K val 图像与 metadata → 转换并用 `AD_EMBEDDER=siglip` 跑中文查询检索 → 上传结果 artifact。
- 业务验收 Actions（`.github/workflows/business.yml`）：下载真实 BDD100K val shard 元数据与 48 张 JPG，执行 `scripts/business_acceptance.py` 黑盒业务验收：全量转换 5000 帧 → “雨夜城市道路行人”检索结果与过滤条件校验 → Corner Case 挖掘 10 条与 `reflow.v1` 回灌清单校验 → 伪标签自动标注 → SigLIP 2 真实图像双路检索与图文自动标注；输出并上传 `business_report.json` 与过程产物。

## 测试说明

| 测试文件 | 覆盖内容 |
| --- | --- |
| `test_models.py` | 领域模型校验、标签序列化、JSONL 解析 |
| `test_embedder.py` | HashingEmbedder 向量确定性/归一化、相似文本余弦更高；SiglipEmbedder 参数校验与图片路径解析 |
| `test_filters.py` | Milvus 表达式生成、字符串转义、AND 合并、进程内匹配 |
| `test_query.py` | 中文场景查询解析与基础过滤合并 |
| `test_memory_store.py` | 内存后端 upsert/search/delete/排序 |
| `test_auto_label.py` | 近邻投票伪标签 |
| `test_mining.py` | 稀有度评分、按 clip 去重、min-risk、reflow 导出 |
| `test_milvus_store.py` | 使用 Fake `MilvusClient` 验证 Schema、HNSW 索引、过滤表达式、双路混合检索、扫描/计数 |
| `test_cli.py` | `ad-milvus` 命令与配置加载 |
| `test_bdd100k.py` | BDD100K label 字段映射、中文 caption、risk 启发式、JSONL 转换与内存检索 |
| `test_industrial.py` | embedder 注册/别名/覆盖保护、流式分批入库、无批量能力 embedder 回退、新增配置校验、Milvus 重试与失败收敛 |

## 目录结构

```
.
├── .github/workflows/
│   ├── ci.yml
│   ├── bdd100k.yml
│   ├── business.yml
│   └── siglip.yml
├── scripts/business_acceptance.py
├── data/sample_scenarios.jsonl
├── pyproject.toml
├── README.md
├── src/ad_milvus/
│   ├── __init__.py
│   ├── __main__.py
│   ├── auto_label.py
│   ├── bdd100k.py
│   ├── cli.py
│   ├── config.py
│   ├── embedder.py
│   ├── errors.py
│   ├── filters.py
│   ├── memory_store.py
│   ├── milvus_store.py
│   ├── mining.py
│   ├── models.py
│   ├── pipeline.py
│   ├── query.py
│   ├── registry.py
│   └── store.py
└── tests/
    ├── test_bdd100k.py
    ├── test_industrial.py
```
