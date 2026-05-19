"""
EHRSQL LangChain Agent - 双模型5步协作架构
Step 1: Qwen3.5-Flash → Schema过滤（给定问题+全部表格 → 必要表格和列）
Step 2: Qwen3.5-Flash → 可答性判断（判断问题是否在数据库范围内）
Step 3: Qwen3.5-122B-A10B → 纯SQL生成 + 语法检查（仅输出SQL，省Token）
Step 4: 执行SQL + 反思纠错循环（执行→报错就修→再执行→直到正确，不解读）
Step 5: Qwen3.5-122B-A10B → 结果解读（用最终SQL的结果回答用户问题）
"""

import json
import re
import logging
from typing import Dict, List, Optional

from langchain_core.messages import SystemMessage, HumanMessage

from .lc_qwen_model import QwenChatModel
from .lc_tools import get_db_tool
from .db_tool import SQLiteDBTool
from .sql_tool import validate_sql_syntax, extract_sql_from_response, parse_json_response
from .time_reason import get_time_reasoning_prompt
from .reflect import SQLReflector
from .result import format_results_as_table

logger = logging.getLogger("LCAgent")


class EHRSQLAgent:
    """基于LangChain的双模型EHRSQL Text-to-SQL智能体(5步)"""

    def __init__(self, api_key: str = None, db_dir: str = None, prompt_name: str = "prompt2"):
        if api_key is None:
            try:
                from config import API_KEY
                api_key = API_KEY or ""
            except ImportError:
                api_key = ""

        self.db_tool = SQLiteDBTool(db_dir)
        self.prompt_name = prompt_name
        self._thought_log: List[str] = []

        self.llm_flash = QwenChatModel(
            api_key=api_key,
            model_name="qwen3.5-flash",
            temperature=0.1,
            top_p=0.8,
            max_tokens=2048,
            enable_thinking=False,
        )

        self.llm_122b = QwenChatModel(
            api_key=api_key,
            model_name="qwen3.5-122b-a10b",
            temperature=0.0,
            top_p=0.9,
            max_tokens=4096,
            enable_thinking=False,
        )

        system_prompt = self._load_system_prompt()
        self.system_message = SystemMessage(content=system_prompt)
        logger.info(f"EHRSQL 5步双模型Agent初始化完成 | Flash + 122B-A10B | Prompt: {prompt_name}")

    def _log(self, step: str, content: str):
        entry = f"[{step}] {content}"
        self._thought_log.append(entry)
        logger.info(entry)

    def get_thought_log(self) -> List[str]:
        return self._thought_log.copy()

    def clear_log(self):
        self._thought_log = []

    def _load_system_prompt(self) -> str:
        import os
        prompt_file = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "prompts", f"{self.prompt_name}.txt"
        )
        if os.path.exists(prompt_file):
            with open(prompt_file, "r", encoding="utf-8") as f:
                return f.read().strip()
        return """你是一个专业的医疗Text-to-SQL助手。将自然语言问题转化为SQLite查询。"""

    def _call_llm(self, llm, label: str, prompt: str) -> str:
        messages = [self.system_message, HumanMessage(content=prompt)]
        response = llm.invoke(messages)
        content = response.content if hasattr(response, 'content') else str(response)
        self._log(f"{label}调用", f"响应长度: {len(content)}")
        return content

    def _call_flash(self, prompt: str) -> str:
        return self._call_llm(self.llm_flash, "Flash", prompt)

    def _call_122b(self, prompt: str) -> str:
        return self._call_llm(self.llm_122b, "122B", prompt)

    # ==================== Step 1: Schema过滤 (Flash) ====================

    def step1_schema_filter(self, question: str, db_id: str) -> Dict:
        """
        Step 1: 给定问题，调用Qwen3.5-Flash输入全部表格，过滤出必要的表格和列
        """
        self._log("Step1-Schema过滤", f"问题: {question[:50]}... | DB: {db_id}")

        full_schema = self.db_tool.get_schema_text(db_id)

        prompt = f"""你是EHRSQL数据库Schema分析专家。根据用户问题，从完整的数据库Schema中筛选出**必要**的表和列。

【完整数据库Schema】
{full_schema}

【用户问题】{question}

【任务要求】
1. 分析问题涉及哪些实体（患者、诊断、药物、实验室检查等）
2. 找出需要的表（通常2-5张表）
3. 对每张表，只保留问题相关的列（去除无关列）
4. 保持原有的表关系和外键引用

【输出格式】JSON:
{{
  "filtered_tables": [
    {{
      "table_name": "表名",
      "necessary_columns": ["列1", "列2", ...],
      "reason": "为什么需要这张表"
    }}
  ],
  "table_count": 数量,
  "total_columns": 总列数,
  "filtering_logic": "过滤逻辑说明"
}}

请严格按JSON格式输出，不要包含其他内容。"""

        response = self._call_flash(prompt)
        parsed = parse_json_response(response)

        if parsed and parsed.get("filtered_tables"):
            tables = parsed["filtered_tables"]
            self._log("Schema过滤完成", f"筛选出{len(tables)}张表, {parsed.get('total_columns', 0)}列")

            schema_text = ""
            for t in tables:
                cols = ", ".join(t.get("necessary_columns", []))
                schema_text += f"\n【{t['table_name']}】\n  列: {cols}\n  原因: {t.get('reason', '')}\n"

            parsed["schema_text"] = schema_text
            return parsed

        self._log("Schema过滤失败", "使用完整Schema作为后备")
        return {
            "filtered_tables": [],
            "table_count": 0,
            "schema_text": full_schema,
            "filtering_logic": "使用完整Schema"
        }

    # ==================== Step 2: 可答性判断 (Flash) ====================

    def step2_answerability_check(self, question: str, db_id: str, filtered_schema: Dict) -> Dict:
        """
        Step 2: 调用Qwen3.5-Flash，判断问题是否在数据库范围内
        """
        self._log("Step2-可答性判断", f"问题: {question[:50]}...")

        schema_text = filtered_schema.get("schema_text", "")

        prompt = f"""请严格判断以下问题能否用给定的数据库Schema回答。

【筛选后的Schema(相关表和列)】
{schema_text}

【用户问题】{question}

【拒答标准】仅以下情况返回answerable:false：
1. 主观建议类（应该用什么药、最佳治疗方案）
2. 数据库完全不包含的信息（如基因序列、家族病史）
3. 需要外部知识库或实时数据

其他情况（即使不确定SQL怎么写、即使需要复杂JOIN）都返回answerable:true。

JSON: {{"answerable": bool, "reason": "判断理由(中文)", "relevant_entities": ["相关实体"]}}"""

        response = self._call_flash(prompt)
        parsed = parse_json_response(response)

        if parsed:
            answerable = parsed.get("answerable", True)
            if not answerable:
                self._log("拒答", parsed.get("reason", ""))
            else:
                self._log("可答性通过", parsed.get("reason", ""))
            return parsed

        if "false" in response.lower() and ("不可" in response or "无法" in response):
            return {"answerable": False, "reason": "模型判断不可回答"}

        self._log("可答性默认通过", "放行")
        return {"answerable": True, "reason": "默认可回答"}

    # ==================== Step 3: 纯SQL生成 (122B) ====================

    def step3_sql_generation(self, question: str, db_id: str, filtered_schema: Dict) -> Dict:
        """
        Step 3: 调用Qwen3.5-122B-A10B生成SQL + 语法检查
        仅输出SQL语句，不输出思考过程（节约Token）
        自动检测并注入时间推理Prompt(仅prompt2)
        """
        self._log("Step3-SQL生成(122B)", f"开始调用大模型生成SQL... [Prompt: {self.prompt_name}]")

        schema_text = filtered_schema.get("schema_text", "")

        if self.prompt_name == "prompt1":
            prompt = f"""将以下问题转化为SQLite SELECT查询语句。

【数据库Schema】
{schema_text}

【问题】{question}
【数据库】{db_id}

【规则】
1. 仅使用SELECT语句
2. 表名/列名与Schema一致
3. 标准SQLite语法

直接输出一条SQL语句，以分号结尾。"""
            time_hint = ""
        else:
            time_prompt = get_time_reasoning_prompt(question, db_id)
            time_hint = ""
            if time_prompt and time_prompt.strip():
                time_hint = f"\n【⚠️ 时间推理约束（必须遵守）】\n{time_prompt}\n"

            prompt = f"""将以下医疗问题转化为精确的SQLite SELECT查询语句。

【数据库Schema（相关表和列）】
{schema_text}

【用户问题】{question}
【数据库ID】{db_id}
{time_hint}
【规则】
1. 仅使用SELECT语句
2. 表名/列名必须与Schema完全一致
3. 使用正确的JOIN连接多表
4. 处理NULL值和聚合函数
5. 时间处理: length of stay/住院天数用strftime('%j')差值; 其他时间差用julianday(); X天内用datetime()+N day
6. 大部分查询需要加上DISTINCT去重

【输出要求】直接且仅输出一条SQL语句，不要任何解释、注释、markdown标记或JSON包装。
SQL以SELECT开头，以分号;结尾。"""

        response = self._call_122b(prompt)

        sql = self._extract_sql_strict(response)
        if not sql:
            self._log("SQL生成失败(122B)", "无法从响应中提取有效SQL")
            return {"sql": "", "is_valid": False}
        self._log("SQL生成成功(122B)", f"SQL: {sql[:100]}...")

        is_valid, syntax_msg = validate_sql_syntax(sql)
        if not is_valid:
            self._log("语法检查失败", syntax_msg)
            corrected = self._syntax_correction_122b(sql, syntax_msg, schema_text, question)
            if corrected:
                sql = corrected
                self._log("语法纠错完成(122B)", f"修正SQL: {sql[:80]}...")
                is_valid = True

        return {"sql": sql, "is_valid": is_valid}

    def _extract_sql_strict(self, response: str) -> Optional[str]:
        """严格提取SQL，多策略降级"""
        if not response:
            return None

        response = response.strip()

        strategy1 = extract_sql_from_response(response)
        if strategy1 and strategy1.upper().startswith("SELECT") and len(strategy1) > 10:
            return strategy1

        lines = response.split("\n")
        for line in lines:
            line = line.strip()
            if line.upper().startswith("SELECT") and len(line) > 10:
                if ";" in line:
                    line = line[:line.index(";")+1]
                return line

        select_match = re.search(r'(SELECT\s+[\s\S]*?)(?:;|$)', response, re.IGNORECASE | re.DOTALL)
        if select_match:
            candidate = select_match.group(1).strip()
            if len(candidate) > 15 and candidate.upper().startswith("SELECT"):
                return candidate

        parsed = parse_json_response(response)
        if parsed and isinstance(parsed, dict):
            for key in ("sql", "query", "statement"):
                val = parsed.get(key, "")
                if val and isinstance(val, str) and val.upper().startswith("SELECT"):
                    return val.strip()

        return None

    def _syntax_correction_122b(self, sql: str, error_msg: str, schema: str, question: str) -> Optional[str]:
        """使用122B模型进行语法纠错"""
        self._log("语法纠错(122B)", f"错误: {error_msg[:50]}...")

        prompt = f"""以下SQL存在语法错误，请修正后仅输出修正的SQL：

【原始SQL】
{sql}

【错误信息】
{error_msg}

【可用Schema】
{schema}
【用户问题】{question}

要求：只修复语法错误，不改查询意图。仅输出SQL。"""

        response = self._call_122b(prompt)
        corrected = extract_sql_from_response(response)

        is_valid, _ = validate_sql_syntax(corrected) if corrected else (False, "")
        if is_valid:
            return corrected
        return None

    # ==================== Step 4: 执行 + 解读 + 反思纠错循环 ====================

    def step4_execute_interpret_reflect(self, question: str, db_id: str, sql: str) -> Dict:
        """
        Step 4: 执行SQL → 生成中文解读 → 反思答案合理性 → 不合理则修复SQL → 循环
        完整的"执行-解读-反思-纠错"闭环，直到结果合理或达到重试上限
        """
        self._log("Step4-执行+解读+反思", f"初始SQL: {sql[:80]}...")

        if not sql or not sql.strip():
            self._log("SQL为空", "跳过Step4")
            return {
                "original_sql": "", "final_sql": "", "results": [],
                "interpretation": "未能生成有效的SQL查询语句",
                "error": "SQL为空", "is_corrected": False,
                "retry_count": 0, "reflect_log": [],
                "success": False, "reasonableness": "sql_empty",
            }

        if not sql.upper().strip().startswith("SELECT"):
            self._log("SQL非SELECT", f"跳过Step4: {sql[:50]}")
            return {
                "original_sql": sql, "final_sql": sql, "results": [],
                "interpretation": f"生成的SQL不是有效的SELECT语句: {sql[:100]}",
                "error": "非SELECT语句", "is_corrected": False,
                "retry_count": 0, "reflect_log": [],
                "success": False, "reasonableness": "invalid_sql_type",
            }

        result_info = {
            "original_sql": sql,
            "final_sql": sql,
            "results": [],
            "interpretation": "",
            "error": "",
            "is_corrected": False,
            "retry_count": 0,
            "reflect_log": [],
            "success": False,
            "reasonableness": "",
        }

        current_sql = sql
        max_rounds = 3

        for round_idx in range(max_rounds):
            self._log(f"第{round_idx+1}轮", "="*40)

            # 4a. 执行SQL
            self._log("SQL执行", f"执行: {current_sql[:100]}...")
            results, error = self.db_tool.execute_sql(db_id, current_sql)

            if error:
                self._log("执行失败", error)
                result_info["reflect_log"].append({
                    "round": round_idx + 1,
                    "phase": "execute_error",
                    "sql": current_sql[:200],
                    "error": error[:300],
                })
                # 执行错误：直接修复SQL
                if round_idx < max_rounds - 1:
                    fixed = self._self_repair_122b(current_sql, error, question, db_id)
                    if fixed:
                        current_sql = fixed
                        result_info["is_corrected"] = True
                        result_info["retry_count"] = round_idx + 1
                        self._log("SQL已修复", fixed[:80])
                        continue
                result_info["final_sql"] = current_sql
                result_info["error"] = error
                return result_info

            # 4b. 生成中文解读
            self._log("生成解读", f"基于{len(results)}行结果生成中文回答...")
            interpretation = self._generate_interpretation_122b(question, current_sql, results)

            # 4c. 反思：检查答案是否合理
            self._log("反思校验", "检查解读结果的合理性...")
            is_reasonable, reflect_msg = self._reflect_answer(
                question, current_sql, results, interpretation
            )

            reasonableness = "合理 ✅" if is_reasonable else f"可疑 ❌ - {reflect_msg}"
            self._log("反思结果", reasonableness)

            result_info["reflect_log"].append({
                "round": round_idx + 1,
                "phase": "reflect",
                "sql": current_sql[:200],
                "row_count": len(results),
                "interpretation": interpretation[:300],
                "is_reasonable": is_reasonable,
                "reflect_message": reflect_msg,
            })

            if is_reasonable:
                self._log("通过", f"第{round_idx+1}轮反思通过")
                result_info["final_sql"] = current_sql
                result_info["results"] = results
                result_info["interpretation"] = interpretation
                result_info["success"] = True
                result_info["reasonableness"] = "reasonable"
                return result_info

            # 4d. 结果可疑：让122B根据反思意见修复SQL
            self._log("结果可疑", f"原因: {reflect_msg}，尝试修复SQL...")
            if round_idx < max_rounds - 1:
                fixed = self._reflect_repair_122b(
                    current_sql, reflect_msg, question, db_id, results, interpretation
                )
                if fixed:
                    current_sql = fixed
                    result_info["is_corrected"] = True
                    result_info["retry_count"] = round_idx + 1
                    self._log("反思后修复SQL", fixed[:80])
                else:
                    self._log("无法修复", "使用当前最佳结果")
                    break
            else:
                self._log("达到上限", "使用最后一轮结果")

        result_info["final_sql"] = current_sql
        last_results, last_error = self.db_tool.execute_sql(db_id, current_sql)
        result_info["results"] = last_results
        result_info["error"] = last_error or ""
        if not last_error and not result_info.get("interpretation"):
            result_info["interpretation"] = self._generate_interpretation_122b(
                question, current_sql, last_results
            )
        result_info["success"] = bool(not last_error)
        result_info["reasonableness"] = "max_rounds_reached"
        return result_info

    def _self_repair_122b(self, sql: str, error: str, question: str, db_id: str) -> Optional[str]:
        """执行错误时的SQL修复（仅处理语法/表不存在等硬错误）"""
        self._log("执行错误修复(122B)", f"错误: {error[:60]}...")

        schema_full = self.db_tool.get_schema_text(db_id)

        prompt = f"""以下SQL执行失败，请根据错误信息和Schema修复：

【问题】{question}
【数据库】{db_id}

【失败的SQL】
{sql}

【错误信息】
{error}

【完整Schema参考】
{schema_full[:2000]}

【修复原则】
1. 分析错误原因（表不存在？列名错误？类型不匹配？）
2. 参考Schema修正表名/列名
3. 不改变原查询意图
4. 仅输出修复后的SQL语句"""

        response = self._call_122b(prompt)
        fixed_sql = extract_sql_from_response(response)

        if fixed_sql and fixed_sql.upper().startswith("SELECT"):
            test_results, test_error = self.db_tool.execute_sql(db_id, fixed_sql)
            if not test_error:
                return fixed_sql
        return None

    def _generate_interpretation_122b(self, question: str, sql: str, results: List[Dict]) -> str:
        """调用122B生成自然语言中文解读"""
        if not results:
            prompt = f"""用户问题：{question}
执行的SQL：{sql}
查询返回0行数据。用简洁中文告诉用户没找到符合条件的数据。1-2句话。"""
        else:
            preview = format_results_as_table(results[:12])
            prompt = f"""你是医疗数据分析助手。根据查询结果用简洁中文直接回答问题。

【用户问题】{question}
【执行的SQL】{sql}
【查询结果】({len(results)}行)
{preview}

要求：
1. 直接回答问题，不要复述技术细节
2. 给出关键数据点
3. 3-6句话，专业但易懂"""

        response = self._call_122b(prompt)
        return response.strip() if response else "查询已完成"

    def _reflect_answer(self, question: str, sql: str, results: List[Dict], interpretation: str) -> tuple:
        """反思：检查生成的中文回答是否与查询结果一致、是否合理"""
        results_preview = format_results_as_table(results[:10]) if results else "(空结果)"

        has_results = len(results) > 0
        is_empty_result = not has_results

        if is_empty_result:
            prompt = f"""你是一个严格的医疗数据质量审核员。以下SQL查询返回了**0行结果（空结果）**，请判断这是否合理。

【用户原始问题】{question}

【执行的SQL】
{sql}

【查询结果】(0行 - 空结果)

【AI生成的中文回答】
{interpretation}

【审查标准 - 空结果场景】请依次检查：
1. SQL是否包含WHERE条件？如果没有WHERE条件，查询全表可能确实有数据，空结果可能意味着SQL写错了
2. WHERE条件是否过于严格？（如拼写错误的列名、不存在的值、错误的比较符）
3. 表名和列名是否与Schema一致？
4. 这个问题在数据库中是否应该有数据？（比如"所有患者"这种问题不应该返回空）
5. 如果SQL看起来正确但确实没数据，那"没找到数据"的回答是合理的

【输出格式】严格JSON:
{{"is_reasonable": true/false, "reason": "判断理由(中文)"}}"""
        else:
            prompt = f"""你是一个严格的医疗数据质量审核员。请审查以下SQL查询和回答是否合理一致。

【用户原始问题】{question}

【执行的SQL】
{sql}

【查询结果】({len(results)}行)
{results_preview}

【AI生成的中文回答】
{interpretation}

【审查标准】请依次检查以下项，任何一项不通过就判定为"不合理"：
1. 数字一致性：回答中的数字是否与查询结果一致？（如回答说"10个患者"但结果只有5行→不合理）
2. 空结果处理：如果查询结果为空，回答是否明确说明了没有数据？
3. 异常值：结果中是否有明显异常（如负数年龄、超大数值），回答是否提及或解释了？
4. 逻辑一致性：回答是否真的回答了用户的问题？是否答非所问？

【输出格式】严格JSON:
{{"is_reasonable": true/false, "reason": "判断理由(中文,20字以内)"}}"""

        response = self._call_122b(prompt)
        parsed = parse_json_response(response)

        if parsed:
            is_reasonable = parsed.get("is_reasonable", True)
            reason = parsed.get("reason", "")
            return is_reasonable, reason

        if "false" in response.lower() or "不合理" in response or "不一致" in response:
            return False, "模型判断结果不合理"

        if is_empty_result:
            return False, "空结果未通过合理性校验(SQL可能有误)"
        return True, "默认通过"

    def _reflect_repair_122b(self, sql: str, reflect_msg: str, question: str,
                              db_id: str, results: List[Dict], old_interpretation: str) -> Optional[str]:
        """根据反思意见，让122B修复SQL"""
        self._log("反思修复(122B)", f"问题: {reflect_msg[:60]}...")

        schema_full = self.db_tool.get_schema_text(db_id)
        results_preview = format_results_as_table(results[:8]) if results else "(空)"

        prompt = f"""以下SQL的查询结果被判定为不合理，请根据审查意见修复SQL。

【用户问题】{question}
【数据库】{db_id}

【当前SQL】
{sql}

【当前查询结果】({len(results)}行)
{results_preview}

【当前AI回答（被认为有问题）】
{old_interpretation}

【审查不通过的原因】
{reflect_msg}

【参考Schema】
{schema_full[:2000]}

【修复要求】
1. 分析为什么结果/回答不合理
2. 修改SQL以获得更合理的结果
3. 不要改变用户的原始问题意图
4. 仅输出修复后的SQL语句"""

        response = self._call_122b(prompt)
        fixed_sql = extract_sql_from_response(response)

        if fixed_sql and fixed_sql.upper().startswith("SELECT"):
            test_results, test_error = self.db_tool.execute_sql(db_id, fixed_sql)
            if not test_error:
                return fixed_sql
        return None

    # ==================== Step 5: 结果汇总 + 日志写入 ====================

    def step5_output_and_log(self, question: str, db_id: str,
                               filtered_schema: Dict, answerability: Dict,
                               gen_result: Dict, exec_result: Dict) -> Dict:
        """
        Step 5: 汇总所有输出为完整JSON，追加写入log jsonl文件
        返回最终结果字典
        """
        import os
        from datetime import datetime

        self._log("Step5-汇总+日志", "组装最终输出...")

        final_sql = exec_result.get("final_sql", gen_result.get("sql", ""))
        results = exec_result.get("results", [])
        interpretation = exec_result.get("interpretation", "")

        output = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pipeline": "dual-model-5step-v2",
            "question": question,
            "db_id": db_id,

            "step1_schema_filter": {
                "table_count": filtered_schema.get("table_count", 0),
                "total_columns": filtered_schema.get("total_columns", 0),
                "filtering_logic": filtered_schema.get("filtering_logic", ""),
                "tables": [
                    {"name": t["table_name"], "columns": t.get("necessary_columns", []), "reason": t.get("reason", "")}
                    for t in filtered_schema.get("filtered_tables", [])
                ],
            },

            "step2_answerability": {
                "answerable": answerability.get("answerable", True),
                "reason": answerability.get("reason", ""),
                "entities": answerability.get("relevant_entities", []),
            },

            "step3_sql_generation": {
                "original_sql": gen_result.get("sql", ""),
                "is_valid": gen_result.get("is_valid", False),
            },

            "step4_execute_reflect": {
                "original_sql": exec_result.get("original_sql", final_sql),
                "final_sql": final_sql,
                "is_corrected": exec_result.get("is_corrected", False),
                "retry_count": exec_result.get("retry_count", 0),
                "row_count": len(results),
                "success": exec_result.get("success", False),
                "reasonableness": exec_result.get("reasonableness", ""),
                "execution_error": exec_result.get("error", ""),
                "interpretation": interpretation,
                "reflect_log": exec_result.get("reflect_log", []),
            },

            "final_output": {
                "sql": final_sql,
                "results_table": format_results_as_table(results[:20]),
                "result_count": len(results),
                "interpretation": interpretation,
                "results_json": results[:50],
            },
        }

        log_line = json.dumps(output, ensure_ascii=False, default=str)

        log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, "agent_run_log.jsonl")

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(log_line + "\n")

        self._log("日志已写入", f"{log_file} ({len(log_line)} chars)")

        return output

    # ==================== 完整处理链路 ====================

    def process_question(self, question: str, db_id: str) -> Dict:
        """
        完整处理链路（5步双模型流程 v2）
        Step 1: Flash → Schema过滤
        Step 2: Flash → 可答性判断
        Step 3: 122B → 纯SQL生成 + 语法检查
        Step 4: 122B → 执行+解读+反思纠错循环
        Step 5: 汇总输出 + 写入jsonl日志
        """
        self.clear_log()
        self._log("流程开始", f"问题: {question[:80]}... | DB: {db_id}")

        filtered_schema = self.step1_schema_filter(question, db_id)
        answerability = self.step2_answerability_check(question, db_id, filtered_schema)

        if not answerability.get("answerable", True):
            self._log("流程结束(拒答)", answerability.get("reason", ""))
            return {
                "question": question, "db_id": db_id,
                "answerable": False, "reason": answerability.get("reason", ""),
                "sql": "", "final_sql": "", "results": [], "interpretation": "",
                "thought_log": self.get_thought_log(),
                "filtered_schema": filtered_schema,
                "step2_answerability": {
                    "answerable": False,
                    "reason": answerability.get("reason", ""),
                    "relevant_entities": answerability.get("relevant_entities", []),
                },
                "step3_sql_generation": {"original_sql": "", "is_valid": False},
                "step4_execute_reflect": {"success": False, "reasonableness": "rejected", "reflect_log": []},
            }

        gen_result = self.step3_sql_generation(question, db_id, filtered_schema)
        sql = gen_result.get("sql", "")

        if not sql or not gen_result.get("is_valid"):
            self._log("流程结束(SQL无效)", "未能生成有效SQL")
            return {
                "question": question, "db_id": db_id,
                "answerable": True, "sql": "", "final_sql": "", "results": [],
                "interpretation": "未能生成有效的SQL查询语句",
                "thought_log": self.get_thought_log(),
                "filtered_schema": filtered_schema,
                "step2_answerability": {
                    "answerable": answerability.get("answerable", True),
                    "reason": answerability.get("reason", ""),
                    "relevant_entities": answerability.get("relevant_entities", []),
                },
                "step3_sql_generation": {
                    "original_sql": gen_result.get("sql", ""),
                    "is_valid": gen_result.get("is_valid", False),
                },
                "step4_execute_reflect": {
                    "success": False, "reasonableness": "sql_empty",
                    "error": "SQL为空或无效", "reflect_log": [],
                },
            }

        exec_result = self.step4_execute_interpret_reflect(question, db_id, sql)

        output = self.step5_output_and_log(
            question, db_id, filtered_schema, answerability, gen_result, exec_result
        )

        output["thought_log"] = self.get_thought_log()
        output["filtered_schema"] = filtered_schema
        output["prompt_name"] = self.prompt_name

        output["final_sql"] = exec_result.get("final_sql", sql)
        output["original_sql"] = exec_result.get("original_sql", sql)
        output["results"] = exec_result.get("results", [])
        output["interpretation"] = exec_result.get("interpretation", "")
        output["error"] = exec_result.get("error", "")
        output["success"] = exec_result.get("success", False)
        output["answerable"] = True

        return output

    def process_question_full(self, question: str, db_id: str, prompt_name: str = None) -> Dict:
        """完整处理链路（支持动态切换Prompt）"""
        if prompt_name:
            self.set_prompt(prompt_name)
        return self.process_question(question, db_id)

    def batch_process(self, test_data: List[Dict], limit: int = None, prompt_name: str = None) -> List[Dict]:
        """批量处理测试数据"""
        if prompt_name:
            self.set_prompt(prompt_name)
        results = []
        items = test_data[:int(limit)] if limit else test_data

        for i, item in enumerate(items):
            question = item.get("question", "")
            db_id = item.get("db_id", "")
            gold_sql = item.get("query", "")
            is_impossible = item.get("is_impossible", False)
            t_tag = item.get("t_tag", [])

            logger.info(f"[{i+1}/{len(items)}] {question[:50]}...")

            try:
                r = self.process_question(question, db_id)
                r["gold_sql"] = gold_sql
                r["is_impossible"] = is_impossible
                r["t_tag"] = t_tag
                r["item_id"] = item.get("id", "")

                if gold_sql and gold_sql != "nan" and r.get("final_sql"):
                    r["eval_result"] = self._evaluate_sql(r["final_sql"], gold_sql, db_id)
                elif is_impossible and not r.get("answerable", True):
                    r["eval_result"] = "correct_reject"
                elif is_impossible and r.get("answerable", True):
                    r["eval_result"] = "wrong_accept"
                else:
                    r["eval_result"] = "no_gold"
                results.append(r)
            except Exception as e:
                logger.error(f"处理失败: {e}")
                results.append({
                    "question": question, "db_id": db_id,
                    "error": str(e), "gold_sql": gold_sql,
                    "is_impossible": is_impossible,
                    "eval_result": "error",
                })

        return results

    def _evaluate_sql(self, predicted: str, gold: str, db_id: str) -> str:
        try:
            pred_res, pred_err = self.db_tool.execute_sql(db_id, predicted)
            gold_res, gold_err = self.db_tool.execute_sql(db_id, gold)
            if pred_err or gold_err:
                return "execution_error"
            if pred_res == gold_res:
                return "exact_match"
            if set(str(r) for r in pred_res) == set(str(r) for r in gold_res):
                return "set_match"
            return "mismatch"
        except Exception as e:
            return "eval_error"

    def set_prompt(self, name: str):
        self.prompt_name = name
        self.system_message = SystemMessage(content=self._load_system_prompt())
        self._log("Prompt切换", name)

    def close(self):
        self.db_tool.close()
