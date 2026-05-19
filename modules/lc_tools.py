"""
LangChain Tools - EHRSQL智能体工具集
将数据库操作、时间推理、反思纠错封装为LangChain Tool
供Agent调用
"""

import json
import logging
from typing import Dict, List, Optional, Type

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .db_tool import SQLiteDBTool
from .time_reason import detect_time_tags, get_time_reasoning_prompt, T_TAG_PATTERNS
from .reflect import SQLReflector
from .result import format_results_as_table

logger = logging.getLogger("LCTools")

db_tool_instance: Optional[SQLiteDBTool] = None


def get_db_tool() -> SQLiteDBTool:
    global db_tool_instance
    if db_tool_instance is None:
        from config import PROJECT_DIR
        db_tool_instance = SQLiteDBTool()
    return db_tool_instance


class SchemaInput(BaseModel):
    db_id: str = Field(description="数据库ID, eicu或mimic_iii")


class GetFullSchemaTool(StructuredTool):
    name: str = "get_full_schema"
    description: str = "获取指定数据库的完整Schema信息, 包含所有表、字段、类型和中文注释"
    args_schema: Type[BaseModel] = SchemaInput

    def _run(self, db_id: str) -> str:
        db = get_db_tool()
        schema_text = db.get_schema_text(db_id)
        tables = db.get_table_names(db_id)
        return f"完整Schema({len(tables)}张表):\n{schema_text}"


class RelevantSchemaInput(BaseModel):
    db_id: str = Field(description="数据库ID, eicu或mimic_iii")
    question: str = Field(description="用户的问题文本")


class GetRelevantSchemaTool(StructuredTool):
    name: str = "get_relevant_schema"
    description: str = "根据用户问题智能筛选相关表和字段, 返回精简的Schema(降低Token消耗)"
    args_schema: Type[BaseModel] = RelevantSchemaInput

    def _run(self, db_id: str, question: str) -> str:
        db = get_db_tool()
        relevant = db.get_relevant_schema(db_id, question)
        return f"相关Schema:\n{relevant}"


class SQLInput(BaseModel):
    db_id: str = Field(description="数据库ID")
    sql: str = Field(description="要执行的SQL语句")


class ExecuteSQLTool(StructuredTool):
    name: str = "execute_sql"
    description: str = "在指定的EHRSQL数据库中执行SQL查询并返回结果"
    args_schema: Type[BaseModel] = SQLInput

    def _run(self, db_id: str, sql: str) -> str:
        db = get_db_tool()
        results, error = db.execute_sql(db_id, sql)
        if error:
            return f"SQL执行失败: {error}"
        table = format_results_as_table(results[:20])
        return f"查询成功({len(results)}行):\n{table}"


class TimeReasonInput(BaseModel):
    question: str = Field(description="用户问题文本")
    db_id: str = Field(description="数据库ID")


class DetectTimeTagsTool(StructuredTool):
    name: str = "detect_time_tags"
    description: str = "检测问题中是否包含EHRSQL时间推理标签(t_tag), 支持29种时间类型"
    args_schema: Type[BaseModel] = TimeReasonInput

    def _run(self, question: str, db_id: str) -> str:
        tags = detect_time_tags(question)
        tag_details = []
        for t in tags:
            info = T_TAG_PATTERNS.get(t, {})
            tag_details.append(f"- {t}: {info.get('desc', '?')}")
            tag_details.append(f"  关键词示例: {info.get('examples', [])}")
            tag_details.append(f"  SQL模板: {info.get('sql_template', '?')}")

        prompt = get_time_reasoning_prompt(question, db_id)

        result = f"检测到{len(tags)}个时间标签:\n"
        if tag_details:
            result += "\n".join(tag_details) + "\n"
        else:
            result += "(无时间标签)\n"

        result += f"\n时间推理辅助Prompt:\n{prompt[:500]}"
        return result


class ReflectInput(BaseModel):
    sql: str = Field(description="需要检查的SQL语句")
    db_id: str = Field(description="数据库ID")


class SyntaxCheckTool(StructuredTool):
    name: str = "syntax_check"
    description: str = "检查SQL语法是否合法: 是否为SELECT语句、是否含危险操作、括号是否匹配"
    args_schema: Type[BaseModel] = ReflectInput

    def _run(self, sql: str, db_id: str) -> str:
        r = SQLReflector()
        is_valid, msg = r.syntax_check(sql)
        status = "通过" if is_valid else "不通过"
        return f"语法校验{status}: {msg}"


class ResultSanityCheckInput(BaseModel):
    results_json: str = Field(description="查询结果的JSON字符串")
    sql: str = Field(description="执行的SQL语句")


class ResultSanityCheckTool(StructuredTool):
    name: str = "result_sanity_check"
    description: str = "检查查询结果是否合理: 是否有异常负值、超大值等"
    args_schema: Type[BaseModel] = ResultSanityCheckInput

    def _run(self, results_json: str, sql: str) -> str:
        r = SQLReflector()
        try:
            results = json.loads(results_json)
        except Exception:
            return "无法解析结果JSON"
        is_sane, msg = r.result_sanity_check(results, sql)
        status = "合理" if is_sane else "可疑"
        return f"结果合理性{status}: {msg}"


def create_all_tools() -> List[StructuredTool]:
    """创建所有EHRSQL LangChain工具"""
    return [
        GetFullSchemaTool(),
        GetRelevantSchemaTool(),
        ExecuteSQLTool(),
        DetectTimeTagsTool(),
        SyntaxCheckTool(),
        ResultSanityCheckTool(),
    ]
