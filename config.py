"""
全局配置文件
- API-KEY自动配置（环境变量 / 配置文件 / .env）
- 模型参数配置
- 路径配置
"""

import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_DIR = os.path.join(PROJECT_DIR, "database")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
PROMPTS_DIR = os.path.join(PROJECT_DIR, "prompts")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")

MODEL_NAME = "qwen3.5-flash"
MODEL_TEMPERATURE = 0.1
MODEL_TOP_P = 0.8
MODEL_MAX_TOKENS = 2048

MAX_REFLECT_RETRY = 2
MAX_BATCH_LIMIT = 50

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_api_key() -> str:
    """自动加载API-KEY，优先级：环境变量 > .env文件 > api_key.txt"""
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if key:
        return key.strip()

    env_file = os.path.join(PROJECT_DIR, ".env")
    if os.path.exists(env_file):
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if k.strip() == "DASHSCOPE_API_KEY":
                        return v.strip().strip("'\"")

    key_file = os.path.join(PROJECT_DIR, "api_key.txt")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            key = f.read().strip()
            if key:
                return key

    return ""


API_KEY = load_api_key()
