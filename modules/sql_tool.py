"""
SQL生成与校验模块
- SQL语法校验
- SQL结构化输出解析
- SQL安全性检查
"""

import re
import json
import logging
from typing import Dict, Optional, Tuple

logger = logging.getLogger("SQLTool")

DANGEROUS_PATTERNS = [
    r";\s*DROP\s",
    r";\s*DELETE\s",
    r";\s*UPDATE\s",
    r";\s*INSERT\s",
    r";\s*ALTER\s",
    r";\s*CREATE\s",
]


def validate_sql_syntax(sql: str) -> Tuple[bool, str]:
    """基础SQL语法校验"""
    sql = sql.strip()
    if not sql:
        return False, "SQL语句为空"

    if not sql.upper().startswith("SELECT"):
        return False, "仅支持SELECT查询语句"

    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, sql, re.IGNORECASE):
            return False, f"SQL包含危险操作: {pattern}"

    open_count = sql.count("(")
    close_count = sql.count(")")
    if open_count != close_count:
        return False, f"括号不匹配: 左括号{open_count}个, 右括号{close_count}个"

    return True, "语法校验通过"


def extract_sql_from_response(response: str) -> str:
    """从模型响应中提取SQL语句"""
    sql_patterns = [
        r"```sql\s*\n?(.*?)\n?\s*```",
        r"```SQL\s*\n?(.*?)\n?\s*```",
        r"```\s*\n?(SELECT.*?)\n?\s*```",
        r"(SELECT\s+.+?)(?:\n\n|\Z)",
    ]

    for pattern in sql_patterns:
        match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
        if match:
            sql = match.group(1).strip()
            logger.info(f"从响应中提取SQL: {sql[:80]}...")
            return sql

    lines = response.strip().split("\n")
    for line in lines:
        line = line.strip()
        if line.upper().startswith("SELECT"):
            logger.info(f"从响应行中提取SQL: {line[:80]}...")
            return line

    for line in lines:
        line = line.strip()
        if "SELECT" in line.upper():
            start = line.upper().index("SELECT")
            sql = line[start:]
            logger.info(f"从响应行中截取SQL: {sql[:80]}...")
            return sql

    logger.warning("未能从响应中提取SQL")
    return response.strip()


def parse_json_response(response) -> Optional[Dict]:
    """解析模型结构化JSON输出"""
    if response is None:
        return None
    if isinstance(response, dict):
        return response
    if isinstance(response, list):
        text = "\n".join(str(p) for p in response)
    else:
        text = str(response)

    json_patterns = [
        r"```json\s*\n?(.*?)\n?\s*```",
        r"\{[\s\S]*\}",
    ]

    for pattern in json_patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group(1) if "```" in pattern else match.group(0))
                return result
            except json.JSONDecodeError:
                continue

    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        logger.warning(f"JSON解析失败: type={type(response).__name__}")
        return None
