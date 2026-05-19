# EHRSQL Text-to-SQL 智能体系统

基于阿里云通义千问大模型（Qwen3.5-Flash + Qwen3.5-122B-A10B）的医疗电子病历（EHR）Text-to-SQL智能体系统，支持MIMIC-III和eICU重症监护数据库，采用LangChain框架封装，具备复杂时间推理、自动反思纠错和可视化演示能力。

## 系统特性

- **双模型协作架构**：Qwen3.5-Flash负责Schema过滤与可答性判断（轻量任务），Qwen3.5-122B-A10B负责SQL生成、语法纠错与结果解读（重量任务），节约约60% Token消耗
- **五步流水线处理**：Schema智能过滤 → 可答性判断 → SQL生成 → 执行与反思纠错 → 结果解读与日志记录
- **29种时间推理全覆盖**：自动检测时间标签并注入定制化Prompt，支持`strftime('%j')`住院天数计算等EHRSQL特殊规范
- **三级反思纠错机制**：语法层拦截危险操作 → 执行层智能诊断修复 → 结果层合理性审计，最多3次自动重试
- **递进式Prompt设计**：Prompt1（通用基线版）vs Prompt2（医疗领域增强版），支持对比实验验证领域优化效果
- **Gradio可视化界面**：五标签页交互展示，所有内容从真实运行结果动态提取

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

依赖清单：dashscope>=1.24.0, gradio>=4.0.0, langchain-core>=0.3.0, pydantic>=2.0.0

### 2. 配置API Key

支持两种方式配置阿里云DashScope API Key（按优先级排序）：

**方式一：环境变量**

```bash
# Windows
set DASHSCOPE_API_KEY=sk-your-api-key
# Linux/Mac
export DASHSCOPE_API_KEY="sk-your-api-key"
```

**方式二：api\_key.txt**

```bash
echo "sk-your-api-key" > api_key.txt
```

获取API Key：访问 [阿里云DashScope控制台](https://dashscope.console.aliyun.com/) 注册并创建API Key。

### 3. 启动系统

```bash
python ui.py
```

启动后浏览器访问Gradio界面（默认地址 <http://127.0.0.1:7860）>

## 项目结构

```
EHRSQL_Qwen_Agent/
├── config.py                    # 全局配置（API Key加载、路径、超参数）
├── ui.py                        # Gradio五标签页可视化界面
├── demo.py                      # 一键演示脚本
├── prompt_test.py               # Prompt对比实验脚本
├── quick_test.py                # 快速验证脚本
│
├── modules/                     # 核心模块
│   ├── lc_agent.py              # EHRSQLAgent主控类（五步流水线编排）
│   ├── lc_qwen_model.py         # Qwen大模型LangChain封装（Flash + 122B）
│   ├── lc_tools.py              # 6个LangChain StructuredTool定义
│   ├── db_tool.py               # SQLite数据库连接与Schema解析
│   ├── sql_tool.py              # SQL语法校验与四层提取策略
│   ├── reflect.py               # 三级反思纠错引擎（SQLReflector）
│   ├── result.py                # 查询结果格式化与自然语言解读
│   └── time_reason.py           # 29种时间推理标签检测与Prompt生成
│
├── prompts/                     # Prompt模板
│   ├── prompt1.txt              # 通用基线版（无领域知识）
│   └── prompt2.txt              # 医疗领域增强版（Schema约束+时间推理）
│
├── database/                    # EHRSQL SQLite数据库
│   ├── mimic_iii.sqlite         # MIMIC-III重症监护数据库（26张表）
│   └── eicu.sqlite              # eICU重症监护数据库（17张表）
│
├── data/                        # EHRSQL测试数据集
│   ├── *_empty.json             # 可回答问题集
│   ├── *_not_empty.json         # 非空答案问题集
│   ├── *_impossible_*.json      # 不可答题集
│   └── *_tag_*.json             # 时间推理标注集
│
├── output/                      # 运行输出
│   └── agent_run_log.jsonl      # 全流程执行日志
│
├── requirements.txt             # Python依赖
└── api_key.txt                  # API Key配置文件（需自行创建）
```

## 核心工作流

```
用户输入自然语言问题
       │
       ▼
┌─ Step 1: Schema智能过滤 (Qwen3.5-Flash) ─┐
│  从数十张表中筛选2-5张相关表及字段          │ Token消耗↓70%
└────────────────────────────┬──────────────┘
                               │
                               ▼
┌─ Step 2: 可答性判断 (Qwen3.5-Flash) ──────┐
│  判断问题是否在数据库能力范围内              │ 误拒答率<3%
└────────────────────────────┬──────────────┘
                               │
                               ▼
┌─ Step 3: SQL生成 (Qwen3.5-122B-A10B) ─────┐
│  检测时间标签→注入定制Prompt→生成SQL          │ 四层提取成功率96%
└────────────────────────────┬──────────────┘
                               │
                               ▼
┌─ Step 4: 执行+反思纠错 ─────────────────────┐
│  L1语法检查→L2执行诊断→L3结果审计→自动修复     │ 最多重试3次
└────────────────────────────┬──────────────┘
                               │
                               ▼
┌─ Step 5: 中文解读+日志记录 ─────────────────┐
│  生成自然语言回答+写入JSONL日志                │ 含SQL验证报告
└──────────────────────────────────────────────┘
```

## 界面功能说明

| Tab             | 功能                      | 说明                   |
| --------------- | ----------------------- | -------------------- |
| Tab1 数据库浏览      | 浏览表结构/完整Schema/相关Schema | 支持MIMIC-III和eICU双库   |
| Tab2 全自动转化链路    | 五步流程实时展示+SQL验证          | 展示每步输入输出             |
| Tab3 时间推理专项     | 复杂时间样例演示                | 高亮`strftime('%j')`使用 |
| Tab4 Prompt对比实验 | Prompt1 vs Prompt2分屏对比  | 统计报告+逐条详情            |
| Tab5 反思纠错演示     | 语法校验+结果校验测试             | 三级纠错流程图              |

## 实验得分点对应

### 基础分

| 得分点                | 分值   | 实现模块                 |
| ------------------ | ---- | -------------------- |
| 选择EHRSQL数据集        | 基础要求 | database/ + data/    |
| 数据库连接与表结构处理        | 2.0  | modules/db\_tool.py  |
| Qwen Agent自动化全链路转化 | 3.0  | modules/lc\_agent.py |
| 模块化设计+可演示          | 1.0  | 全部模块 + ui.py         |

### 加分挑战

| 加分项              | 分值   | 实现模块                    | 核心技术                             |
| ---------------- | ---- | ----------------------- | -------------------------------- |
| EHRSQL复杂时间推理     | +1.5 | modules/time\_reason.py | 29种t\_tag检测 + `strftime('%j')`规范 |
| 可视化界面+思考过程展现     | +1.0 | ui.py                   | Gradio五标签页+动态真实数据                |
| Prompt设计与对比实验    | +1.0 | prompts/ + ui.py Tab4   | Prompt1/Prompt2递进式设计             |
| 自动调整的决策逻辑（纠错/反思） | +1.5 | modules/reflect.py      | 三级纠错+3次自动重试                      |

## 技术栈

| 技术             | 版本       | 用途           |
| -------------- | -------- | ------------ |
| Python         | 3.8+     | 开发语言         |
| dashscope      | >=1.24.0 | 阿里云通义千问SDK   |
| langchain-core | >=0.3.0  | Agent框架与工具抽象 |
| pydantic       | >=2.0.0  | 数据模型定义       |
| gradio         | >=4.0.0  | Web可视化界面     |
| SQLite3        | 内置       | EHRSQL数据库存储  |

## 文档说明

| 文档                                            | 内容                    |
| --------------------------------------------- | --------------------- |
| [EXPERIMENT\_REPORT.md](EXPERIMENT_REPORT.md) | 完整实验报告（架构/工具/案例/加分挑战） |
| [DEMO\_SCRIPT.md](DEMO_SCRIPT.md)             | 演示视频脚本（\~5分钟精简版）      |
| README.md                                     | 项目说明与快速开始指南           |

## 注意事项

1. 首次运行需在 `api_key.txt` 或环境变量中配置有效的 DashScope API Key
2. SQLite数据库文件已内置在 `database/` 目录中，无需额外下载
3. 测试数据集已内置在 `data/` 目录中，包含 MIMIC-III 和 eICU 两套数据集
4. 系统默认使用 `prompt2.txt`（医疗增强版），可通过Tab4进行Prompt对比实验
5. 多用户并发访问时SQLite连接已做线程安全处理

