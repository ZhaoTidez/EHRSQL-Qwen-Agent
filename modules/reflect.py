"""
反思纠错模块
- 语法纠错: SQL执行前的规则检查
- 执行纠错: 数据库报错后调122B自动修复
- 结果反思: 医疗数据合理性校验, 异常结果自动二次查询
"""

import json
import logging
from typing import Dict, List, Optional, Tuple
from .sql_tool import validate_sql_syntax, extract_sql_from_response, parse_json_response

logger = logging.getLogger("Reflect")


class SQLReflector:
    """SQL反思纠错器"""

    MAX_RETRY = 3

    def __init__(self, qwen_caller=None):
        self.qwen_caller = qwen_caller

    def syntax_check(self, sql: str) -> Tuple[bool, str]:
        """语法校验阶段"""
        is_valid, msg = validate_sql_syntax(sql)
        return is_valid, msg

    def execution_error_check(self, sql: str, error_msg: str) -> Optional[str]:
        """执行错误分析"""
        common_errors = {
            "no such column": "列名不存在, 请检查表名前缀或列名拼写",
            "no such table": "表名不存在, 请检查表名拼写",
            "near": "SQL语法错误, 请检查SQL语句结构",
            "ambiguous column name": "列名歧义, 请添加表名前缀",
            "misuse of aggregate": "聚合函数使用错误, 请检查GROUP BY子句",
            "sub-select returns more than one row": "子查询返回多行, 请使用LIMIT 1或添加更精确的WHERE条件",
        }

        for key, desc in common_errors.items():
            if key.lower() in error_msg.lower():
                return desc

        return f"数据库执行错误: {error_msg}"

    def result_sanity_check(self, results: List[Dict], sql: str) -> Tuple[bool, str]:
        """结果合理性校验"""
        if not results:
            return True, "查询结果为空, 可能是正常的(无匹配数据)"

        for row in results:
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    if value < 0 and "cost" not in key.lower() and "age" not in key.lower():
                        return False, f"数值字段{key}出现负值: {value}, 可能存在逻辑错误"
                    if abs(value) > 1e10:
                        return False, f"数值字段{key}出现异常大值: {value}, 请检查SQL逻辑"

        return True, "结果合理性校验通过"

    def build_correction_prompt(self, sql: str, error_type: str, error_msg: str, schema_text: str) -> str:
        """构建纠错Prompt"""
        prompt = f"""你是一个SQL纠错专家. 以下SQL语句执行出错, 请根据错误信息修复SQL.

【数据库Schema】
{schema_text}

【原始SQL】
{sql}

【错误类型】{error_type}
【错误信息】{error_msg}

请分析错误原因并输出修复后的SQL. 你必须以JSON格式输出:
{{
    "thinking": "分析错误原因的思考过程",
    "corrected_sql": "修复后的SQL语句",
    "correction_reason": "修复原因说明"
}}

注意:
1. 仅输出SELECT查询语句
2. 表名和列名必须与Schema完全一致
3. 修复后的SQL必须能正确执行
"""
        return prompt

    def build_result_reflection_prompt(self, sql: str, results: List[Dict], question: str) -> str:
        """构建结果反思Prompt"""
        results_str = json.dumps(results[:5], ensure_ascii=False, default=str)

        prompt = f"""你是一个医疗数据校验专家. 请检查以下SQL查询结果是否合理.

【原始问题】{question}
【SQL语句】{sql}
【查询结果(前5条)】{results_str}

请判断结果是否合理, 如果不合理请说明原因并建议修改方向. 以JSON格式输出:
{{
    "is_reasonable": true/false,
    "reason": "判断理由",
    "suggestion": "修改建议(如果需要)"
}}
"""
        return prompt

    def reflect_and_correct(self, sql: str, error_msg: str, schema_text: str, question: str = "") -> Dict:
        """执行反思纠错流程"""
        result = {
            "original_sql": sql,
            "corrected_sql": sql,
            "is_corrected": False,
            "correction_type": "",
            "correction_reason": "",
            "reflection_log": [],
            "retry_count": 0,
        }

        result["reflection_log"].append(f"开始反思纠错, 原始SQL: {sql[:100]}...")
        result["reflection_log"].append(f"错误信息: {error_msg}")

        is_valid, syntax_msg = self.syntax_check(sql)
        if not is_valid:
            result["reflection_log"].append(f"语法校验失败: {syntax_msg}")
            result["correction_type"] = "syntax"
            result["correction_reason"] = syntax_msg
        else:
            error_analysis = self.execution_error_check(sql, error_msg)
            result["reflection_log"].append(f"执行错误分析: {error_analysis}")
            result["correction_type"] = "execution"
            result["correction_reason"] = error_analysis

        if self.qwen_caller:
            correction_prompt = self.build_correction_prompt(sql, result["correction_type"], error_msg, schema_text)
            result["reflection_log"].append("调用Qwen3.5-Flash进行SQL纠错...")

            try:
                response = self.qwen_caller(correction_prompt)
                parsed = parse_json_response(response)

                if parsed and "corrected_sql" in parsed:
                    corrected_sql = parsed["corrected_sql"]
                    if corrected_sql and corrected_sql.upper().startswith("SELECT"):
                        result["corrected_sql"] = corrected_sql
                        result["is_corrected"] = True
                        result["reflection_log"].append(f"纠错成功, 修正后SQL: {corrected_sql[:100]}...")
                        if "thinking" in parsed:
                            result["reflection_log"].append(f"Qwen思考: {parsed['thinking']}")
                        if "correction_reason" in parsed:
                            result["correction_reason"] = parsed["correction_reason"]
                    else:
                        result["reflection_log"].append("纠错返回的SQL无效, 保持原始SQL")
                else:
                    result["reflection_log"].append("无法解析纠错响应, 尝试直接提取SQL")
                    corrected_sql = extract_sql_from_response(response)
                    if corrected_sql and corrected_sql.upper().startswith("SELECT"):
                        result["corrected_sql"] = corrected_sql
                        result["is_corrected"] = True
                        result["reflection_log"].append(f"从响应中提取到修正SQL: {corrected_sql[:100]}...")
                    else:
                        result["reflection_log"].append("纠错失败, 保持原始SQL")
            except Exception as e:
                result["reflection_log"].append(f"纠错过程异常: {str(e)}")
        else:
            result["reflection_log"].append("未配置Qwen调用器, 跳过自动纠错")

        return result

    def reflect_on_results(self, sql: str, results: List[Dict], question: str) -> Tuple[bool, str]:
        """对查询结果进行反思校验"""
        is_sane, sanity_msg = self.result_sanity_check(results, sql)
        if not is_sane:
            logger.warning(f"结果合理性校验未通过: {sanity_msg}")
            return False, sanity_msg

        if self.qwen_caller and results:
            reflection_prompt = self.build_result_reflection_prompt(sql, results, question)
            try:
                response = self.qwen_caller(reflection_prompt)
                parsed = parse_json_response(response)
                if parsed:
                    is_reasonable = parsed.get("is_reasonable", True)
                    reason = parsed.get("reason", "")
                    if not is_reasonable:
                        logger.warning(f"Qwen结果反思: {reason}")
                        return False, reason
            except Exception as e:
                logger.warning(f"结果反思异常: {str(e)}")

        return True, "结果合理性校验通过"
