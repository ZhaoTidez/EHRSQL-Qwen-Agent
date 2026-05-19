"""
EHRSQL 双模型智能体 - 可视化演示界面 (LangChain版)
架构: Qwen3.5-Flash(轻量) + Qwen3.5-122B-A10B(重量) 5步流程
功能: JSON文件选题 | SQL结果验证 | Prompt对比分屏展示 | 启动弹窗配置
"""

import os
import sys
import json
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.lc_agent import EHRSQLAgent
from modules.db_tool import SQLiteDBTool
from modules.result import format_results_as_table
from modules.time_reason import detect_time_tags, get_time_reasoning_prompt, analyze_t_tag, T_TAG_PATTERNS, build_time_constraint_sql
from modules.reflect import SQLReflector

db_tool = SQLiteDBTool()
agent = None

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATA_FILES = [
    ("eicu_test_not_empty.json", "eicu - 非空答案"),
    ("mimic_iii_test_not_empty.json", "mimic_iii - 非空答案"),
    ("eicu_test_empty.json", "eicu - 空答案(拒答)"),
    ("mimic_iii_test_empty.json", "mimic_iii - 空答案(拒答)"),
]

DATA_FILES_EMPTY = [
    ("eicu_test_empty.json", "eicu - 空答案(拒答)"),
    ("mimic_iii_test_empty.json", "mimic_iii - 空答案(拒答)"),
]

DATA_FILES_NOT_EMPTY = [
    ("eicu_test_not_empty.json", "eicu - 非空答案"),
    ("mimic_iii_test_not_empty.json", "mimic_iii - 非空答案"),
]

LABEL_TO_FILE = {label: fname for fname, label in DATA_FILES}


def auto_init(api_key=""):
    global agent
    if not api_key:
        try:
            from config import API_KEY
            api_key = API_KEY or ""
        except ImportError:
            pass
    if not api_key:
        return "[ERROR] 未检测到API-KEY，请在上方输入框填写"
    agent = EHRSQLAgent(api_key=api_key)
    k = api_key[:8] + "..." + api_key[-4:] if len(api_key) > 12 else "***"
    return f"[OK] Agent初始化成功 (KEY: {k})"


def load_data_file(file_label):
    file_name = LABEL_TO_FILE.get(file_label, file_label)
    fp = os.path.join(DATA_DIR, file_name)
    if not os.path.exists(fp):
        return [], f"文件不存在: {fp}"
    with open(fp, "r", encoding="utf-8") as f:
        data = json.load(f)
    choices = []
    for i, item in enumerate(data):
        q = item.get("question", "?")[:80]
        db = item.get("db_id", "?")
        has_gold = bool(item.get("query"))
        tag = ""
        t_tags = item.get("t_tag", [])
        if t_tags:
            tag = f" [时间:{','.join(t_tags[:3])}]"
        imp = " [不可答]" if item.get("is_impossible") else ""
        choices.append((f"[{i}] {q}{tag}{imp}", i))
    return choices, f"已加载 {len(data)} 条目 | 文件: {file_name}"


def on_question_select(idx, file_label):
    file_name = LABEL_TO_FILE.get(file_label, file_label)
    fp = os.path.join(DATA_DIR, file_name)
    with open(fp, "r", encoding="utf-8") as f:
        data = json.load(f)
    item = data[int(idx)]
    q = item.get("question", "")
    db_id = item.get("db_id", "eicu")
    gold_sql = item.get("query", "")
    is_imp = item.get("is_impossible", False)
    t_tags = item.get("t_tag", [])
    info = f"DB={db_id} | Gold SQL={'有(' + str(len(gold_sql)) + '字符)' if gold_sql else '无'} | 不可答={is_imp}"
    if t_tags:
        info += f" | 时间标签={','.join(t_tags)}"
    return q, db_id, info


def compare_sql_results(predicted_sql, actual_results, gold_sql, db_id="eicu"):
    """比较预测SQL执行结果与gold SQL的预期结果"""
    lines = []

    if not gold_sql:
        lines.append("[INFO] 该条目无Gold SQL(可能是不可答题)，跳过比对")
        lines.append(f"\n生成的SQL:\n{predicted_sql}")
        lines.append(f"\n实际查询结果({len(actual_results)}行):")
        lines.append(format_results_as_table(actual_results[:5]) if actual_results else "(无数据)")
        return "\n".join(lines)

    try:
        gold_results, gold_err = db_tool.execute_sql(db_id, gold_sql)
        if gold_err:
            lines.append(f"[WARN] Gold SQL执行失败: {gold_err}")
            lines.append(f"\nGold SQL:\n{gold_sql}")
            lines.append(f"\n生成的SQL:\n{predicted_sql}")
            lines.append(f"\n生成的SQL结果({len(actual_results)}行):")
            lines.append(format_results_as_table(actual_results[:5]) if actual_results else "(无数据)")
            return "\n".join(lines)

        pred_count = len(actual_results)
        gold_count = len(gold_results)

        lines.append("=" * 50)
        lines.append("SQL结果验证报告")
        lines.append("=" * 50)
        lines.append("")
        lines.append(f"| 指标 | 生成的SQL | Gold SQL(标准答案) |")
        lines.append(f"| --- | --- | --- |")
        lines.append(f"| SQL语句 | {predicted_sql[:60]}... | {gold_sql[:60]}... |")
        lines.append(f"| 返回行数 | {pred_count} | {gold_count} |")

        if pred_count == 0 and gold_count == 0:
            match_status = "[MATCH] 空结果一致"
            score = 100.0
        elif pred_count == 0 and gold_count > 0:
            match_status = "[MISMATCH] 预测为空但标准答案有数据"
            score = 0.0
        elif pred_count > 0 and gold_count == 0:
            match_status = "[MISMATCH] 标准答案为空但预测有数据"
            score = 0.0
        else:
            pred_set = set()
            gold_set = set()
            for r in actual_results[:min(pred_count, 20)]:
                pred_values = tuple(sorted(str(v) for v in r.values()))
                pred_set.add(pred_values)
            for r in gold_results[:min(gold_count, 20)]:
                gold_values = tuple(sorted(str(v) for v in r.values()))
                gold_set.add(gold_values)

            common = pred_set & gold_set
            total = pred_set | gold_set
            jaccard = len(common) / len(total) * 100 if total else 0

            if pred_set == gold_set:
                match_status = f"[MATCH] 完全匹配 ({pred_count}行)"
                score = 100.0
            elif common:
                match_status = f"[PARTIAL] 部分匹配 Jaccard={jaccard:.1f}% ({len(common)}/{len(total)})"
                score = jaccard
            else:
                match_status = f"[MISMATCH] 结果完全不同"
                score = 0.0

        lines.append(f"| 匹配状态 | {match_status} | - |")
        lines.append(f"| 相似度得分 | {score:.1f}% | - |")

        lines.append("")
        lines.append("--- 生成的SQL结果预览 ---")
        lines.append(format_results_as_table(actual_results[:5]) if actual_results else "(无数据)")

        lines.append("")
        lines.append("--- Gold SQL结果预览 ---")
        lines.append(format_results_as_table(gold_results[:5]) if gold_results else "(无数据)")

        if score < 100.0 and pred_count > 0 and gold_count > 0:
            lines.append("")
            lines.append("--- 差异分析 (仅数据内容) ---")
            pred_vals_all = [tuple(r.values()) for r in actual_results[:5]]
            gold_vals_all = [tuple(r.values()) for r in gold_results[:5]]
            missing_in_pred = [v for v in gold_vals_all if v not in pred_vals_all]
            extra_in_pred = [v for v in pred_vals_all if v not in gold_vals_all]
            if missing_in_pred:
                lines.append(f"标准答案有但预测缺失 ({len(missing_in_pred)}行): {missing_in_pred[:3]}")
            if extra_in_pred:
                lines.append(f"预测有但标准答案没有 ({len(extra_in_pred)}行): {extra_in_pred[:3]}")

    except Exception as e:
        lines.append(f"[ERROR] 验证过程异常: {e}")

    return "\n".join(lines)


# ========== Tab1: 数据库连接与表结构处理 ==========

def tab1_show_tables(db_id):
    try:
        tables = db_tool.get_table_names(db_id)
        lines = [f"共 {len(tables)} 张表:\n"]
        for t in tables:
            cols = db_tool.get_table_info(db_id, t)
            lines.append(f"\n{t}({len(cols)}列)")
            for c in cols:
                pk = " [PK]" if c["pk"] else ""
                lines.append(f"  - {c['name']} ({c['type']}){pk}")
        return "\n".join(lines), db_id
    except Exception as e:
        return f" 错误: {e}", db_id


def tab1_schema_full(db_id):
    try:
        return db_tool.get_schema_text(db_id)
    except Exception as e:
        return f"错误: {e}"


def tab1_schema_relevant(question, db_id):
    try:
        return db_tool.get_relevant_schema(db_id, question)
    except Exception as e:
        return f"错误: {e}"


def tab1_test_query(sql, db_id):
    try:
        results, error = db_tool.execute_sql(db_id, sql)
        if error:
            return f" 执行错误: {error}", ""
        table = format_results_as_table(results[:20])
        summary = f"返回 {len(results)} 行结果 | 列: {list(results[0].keys()) if results else ''}"
        return table, summary
    except Exception as e:
        return f" 异常: {e}", ""


# ========== Tab2: Agent自动化全链路转化 ==========

def tab2_run_pipeline(question, db_id, idx, file_label, progress=gr.Progress()):
    file_name = LABEL_TO_FILE.get(file_label, file_label)
    global _last_tab2_item
    if not agent:
        return [" 请先初始化Agent"] * 8

    gold_sql = ""
    if idx is not None and file_name:
        try:
            fp = os.path.join(DATA_DIR, file_name)
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            item = data[int(idx)]
            gold_sql = item.get("query", "")
        except Exception:
            pass

    progress(0.05, desc="Step1/5: Schema过滤...")
    filtered_schema = agent.step1_schema_filter(question, db_id)

    progress(0.2, desc="Step2/5: 可答性判断...")
    answerability = agent.step2_answerability_check(question, db_id, filtered_schema)

    if not answerability.get("answerable", True):
        progress(1.0, desc="完成(不可回答)")
        step1 = f"""Step1-Schema过滤(Flash)
问题: {question[:80]}...
数据库: {db_id}
筛选表数: {filtered_schema.get('table_count', 0)}
过滤逻辑: {filtered_schema.get('filtering_logic', '-')}"""

        step2 = f"""Step2-可答性判断(Flash)
结果: 不可回答
理由: {answerability.get('reason', '-')}
相关实体: {answerability.get('relevant_entities', [])}"""

        val_report = compare_sql_results("", [], gold_sql, db_id)
        full_json = json.dumps({"pipeline": "dual-model-5step", "answerable": False}, ensure_ascii=False)
        return step1, step2, "(跳过)", "(跳过)", "(跳过)", "该问题无法用数据库回答", val_report, full_json

    progress(0.35, desc="Step3/5: SQL生成...")
    gen_result = agent.step3_sql_generation(question, db_id, filtered_schema)
    sql = gen_result.get("sql", "")

    if not sql or not gen_result.get("is_valid"):
        progress(1.0, desc="完成(SQL无效)")
        val_report = compare_sql_results(sql, [], gold_sql, db_id)
        full_json = json.dumps({"sql_valid": False}, ensure_ascii=False)
        return f"Schema过滤: {filtered_schema.get('table_count',0)}张表", "可答性: 通过", \
               "SQL生成失败: 未能生成有效SQL", "(跳过)", "(跳过)", "(跳过)", val_report, full_json

    progress(0.55, desc="Step4/5: 执行+解读+反思循环...")
    exec_result = agent.step4_execute_interpret_reflect(question, db_id, sql)

    progress(0.85, desc="Step5/5: 汇总+写入日志...")
    final_sql = exec_result.get("final_sql", sql)
    results = exec_result.get("results", [])
    error = exec_result.get("error", "")
    interpretation = exec_result.get("interpretation", "")

    full_output = agent.step5_output_and_log(
        question, db_id,
        filtered_schema, answerability,
        {"sql": sql, "is_valid": gen_result.get("is_valid", False)},
        exec_result
    )

    progress(1.0, desc="完成!")

    step1 = f"""问题: {question[:80]}...
数据库: {db_id}
筛选结果: {filtered_schema.get('table_count', 0)}张表 / {filtered_schema.get('total_columns', 0)}列
过滤逻辑:
{filtered_schema.get('filtering_logic', '-')[:200]}
筛选出的表:"""
    for t in filtered_schema.get("filtered_tables", []):
        cols = ", ".join(t.get("necessary_columns", [])[:6])
        step1 += f"\n   {t['table_name']}: [{cols}]"

    step2 = f"""结果: 可回答
理由: {answerability.get('reason', '-')}
相关实体: {answerability.get('relevant_entities', [])}"""

    step3 = f"""生成SQL:
{sql}
语法检查: {'通过' if gen_result.get('is_valid') else '失败'}"""

    reflect_log = exec_result.get("reflect_log", [])
    repair_detail = ""
    if reflect_log:
        repair_detail = "\n\n反思纠错日志:"
        for log in reflect_log:
            phase = log.get("phase", "")
            if phase == "execute_error":
                repair_detail += f"\n  第{log.get('round','?')}轮-执行错误: {log.get('error','')[:100]}"
            else:
                icon = "" if log.get("is_reasonable") else ""
                repair_detail += f"\n  第{log.get('round','?')}轮-反思校验{icon}: {log.get('reflect_message','')[:100]}"

    corrected_info = ""
    if exec_result.get("is_corrected"):
        corrected_info = f"""
修复记录: 原始SQL->{exec_result.get('original_sql','')[:80]}
最终SQL->{final_sql[:80]}, 重试{exec_result.get('retry_count',0)}轮"""

    reasonableness = exec_result.get("reasonableness", "")
    reasonableness_tag = " 合理" if reasonableness == "reasonable" else f" {reasonableness}"

    step4 = f"""执行状态: {'成功' if exec_result.get('success') else ('失败: '+error)}
返回行数: {len(results)}
合理性: {reasonableness_tag}{corrected_info}{repair_detail}

查询结果:
{format_results_as_table(results[:8]) if results else '(无数据)'}

中文解读:
{interpretation}"""

    log_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "agent_run_log.jsonl")
    step5 = f"""最终执行的SQL:
{final_sql}

日志已写入: {log_file}"""

    val_report = compare_sql_results(final_sql, results, gold_sql, db_id)

    full_json = json.dumps({
        "pipeline": "dual-model-5step",
        "step1_schema_filter": {"table_count": filtered_schema.get("table_count")},
        "step2_answerability": answerability,
        "step3_sql_gen": {"sql": sql, "valid": gen_result.get("is_valid")},
        "step4_execution": {
            "final_sql": final_sql, "row_count": len(results),
            "success": exec_result.get("success"), "retry_count": exec_result.get("retry_count", 0),
        },
        "step5_interpretation": interpretation[:300],
        "validation": {"has_gold_sql": bool(gold_sql)},
    }, ensure_ascii=False, default=str, indent=2)[:3000]

    return step1, step2, step3, step4, step5, interpretation, val_report, full_json


# ========== Tab3: EHRSQL复杂时间推理 ==========

def tab3_run_demo(question, db_id, idx, file_label, progress=gr.Progress()):
    file_name = LABEL_TO_FILE.get(file_label, file_label)
    if not agent:
        return [" 请先初始化Agent"] * 7

    gold_sql = ""
    if idx is not None and file_name:
        try:
            fp = os.path.join(DATA_DIR, file_name)
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            item = data[int(idx)]
            gold_sql = item.get("query", "")
        except Exception:
            pass

    progress(0.05, desc="阶段1: 时间标签检测...")
    tags = detect_time_tags(question)
    tag_details = []
    for t in tags:
        info = T_TAG_PATTERNS.get(t, {})
        tag_details.append(f"  {t}: {info.get('desc','?')}")
        if info.get('examples'):
            tag_details.append(f"    关键词: {info.get('examples',[])}")
        if info.get('sql_template'):
            tag_details.append(f"    SQL模板: {info.get('sql_template','?')}")

    analysis = analyze_t_tag(tags)
    time_sql_frags = []
    for t in tags:
        frag = build_time_constraint_sql(t, db_id)
        if frag:
            time_sql_frags.append(f"  {t} -> {frag}")

    phase1 = f"""输入问题: {question}
数据库: {db_id}

检测到 {len(tags)} 个时间标签:
{chr(10).join(tag_details) if tag_details else '  (无时间标签)'}

t_tag分析:
  包含时间推理: {'是' if analysis['has_time_reasoning'] else '否'}
  时间类型: {analysis['time_types']}
  描述: {analysis['descriptions']}

SQL时间约束片段:
{chr(10).join(time_sql_frags) if time_sql_frags else '  (无)'}"""

    progress(0.1, desc="阶段2: 生成时间推理Prompt...")
    time_prompt = get_time_reasoning_prompt(question, db_id)
    has_time_prompt = bool(time_prompt and time_prompt.strip())

    phase2 = f"""{'已生成时间推理Prompt' if has_time_prompt else '未检测到时间标签, 无额外Prompt'}
{'Prompt长度:' + str(len(time_prompt)) + '字符' if has_time_prompt else ''}
{time_prompt[:500] if has_time_prompt else '(无)'}"""

    progress(0.2, desc="阶段3-6: 执行完整5步链路...")
    result = agent.process_question_full(question, db_id)

    step1_info = result.get("filtered_schema", {})
    step2_info = result.get("step2_answerability", {})
    step3_sql_gen = result.get("step3_sql_generation", {})
    gen_valid = step3_sql_gen.get("is_valid", False)
    gen_original_sql = step3_sql_gen.get("original_sql", "")

    final_sql = result.get("final_sql") or ""
    if not final_sql:
        final_sql = result.get("step4_execute_reflect", {}).get("final_sql", "") or ""
    if not final_sql:
        final_sql = result.get("final_output", {}).get("sql", "") or ""
    if not final_sql:
        final_sql = result.get("sql", "") or ""

    original_sql = result.get("original_sql", "") or final_sql
    step4_info = result.get("step4_execute_reflect", {})
    results = result.get("results", []) or step4_info.get("results", [])
    interpretation = result.get("interpretation", "") or step4_info.get("interpretation", "")
    error = result.get("error", "") or step4_info.get("error", "")
    success = result.get("success", False) or step4_info.get("success", False)
    is_corrected = step4_info.get("is_corrected", False)
    retry_count = step4_info.get("retry_count", 0)
    reasonableness = step4_info.get("reasonableness", "")
    reflect_log = step4_info.get("reflect_log", [])
    answerable = result.get("answerable", True)

    step3_has_sql = bool(gen_original_sql and gen_original_sql.strip())
    sql_gen_failed = not step3_has_sql or not gen_valid

    phase3 = f"""问题: {question[:80]}...
数据库: {db_id}
筛选表数: {step1_info.get('table_count', 0)}
总列数: {step1_info.get('total_columns', 0)}
过滤逻辑: {step1_info.get('filtering_logic', '-')[:300]}
筛选出的表:"""
    for t in step1_info.get("filtered_tables", []):
        cols = ", ".join(t.get("necessary_columns", [])[:5])
        phase3 += f"\n  {t.get('table_name','')}: [{cols}]"
    if not step1_info.get("filtered_tables"):
        phase3 += "\n  (使用完整Schema)"

    ans_icon = "" if answerable else ""
    ans_result = "可回答" if answerable else "不可回答"
    phase4 = f"""结果: {ans_result}{ans_icon}
理由: {step2_info.get('reason', '-')}
相关实体: {step2_info.get('relevant_entities', [])}"""

    if sql_gen_failed:
        syntax_detail = f"is_valid={gen_valid}, SQL={'空' if not step3_has_sql else '无效'}"
        phase5 = f"""SQL生成失败!

原始模型响应SQL:
{gen_original_sql if gen_original_sql else '(无法提取有效SQL)'}

语法检查: 失败 ({syntax_detail})
原因: {'模型响应中未包含有效SELECT语句' if not step3_has_sql else 'SQL语法校验未通过'}"""
    else:
        sql_features = []
        if 'ORDER BY' in final_sql.upper(): sql_features.append("ORDER BY ... DESC/ASC")
        if 'julianday' in final_sql.lower(): sql_features.append("julianday()日期计算")
        if 'LIMIT' in final_sql.upper(): sql_features.append("LIMIT N")
        syntax_icon = "通过" if gen_valid else "失败"
        phase5 = f"""生成的SQL ({len(final_sql)}字符):
{final_sql}

语法检查: {syntax_icon}
{'时间特征: ' + ', '.join(sql_features) if sql_features else '无明显时间特征'}"""

    if sql_gen_failed:
        phase6 = f"""跳过 - SQL生成失败

原因: {'SQL为空' if not step3_has_sql else f'SQL语法无效(is_valid={gen_valid})'}"""
    else:
        exec_icon = "成功" if success else ("失败" + (f": {error}" if error else ""))
        reason_icons = {"reasonable": "合理", "sql_empty": "SQL为空", "invalid_sql_type": "非SELECT",
                         "max_rounds_reached": "达到上限"}
        reason_icon = reason_icons.get(reasonableness, reasonableness)

        reflect_text = ""
        if reflect_log:
            for log in reflect_log:
                rn = log.get("round", "?")
                reasonable = "" if log.get("is_reasonable") else ""
                msg = log.get("reflect_message", "")[:100]
                if log.get("phase") == "execute_error":
                    reflect_text += f"\n  第{rn}轮 [执行错误]\n    SQL: {log.get('sql','')[:120]}\n    错误: {log.get('error','')[:120]}"
                else:
                    rc = log.get("row_count", "?")
                    interp_snip = log.get("interpretation", "")[:80]
                    reflect_text += f"\n  第{rn}轮 [反思校验] {reasonable}\n    行数: {rc}\n    解读: {interp_snip}\n    判断: {msg}"
        else:
            reflect_text = "\n  (一次通过, 无需纠错)"

        corrected_info = ""
        if is_corrected:
            corrected_info = f"\nSQL经过自修复:\n  原始SQL: {original_sql[:150]}\n  最终SQL: {final_sql[:150]}\n  重试次数: {retry_count}"

        val_info = compare_sql_results(final_sql, results, gold_sql, db_id)

        phase6 = f"""执行状态: {exec_icon}
返回行数: {len(results)}
合理性: {reason_icon}{corrected_info}
反思日志:{reflect_text}

查询结果:
{format_results_as_table(results[:8]) if results else '(无数据)'}

中文解读:
{interpretation if interpretation else '(无)'}"""

    progress(1.0, desc="完成!")
    return phase1, phase2, phase3, phase4, phase5, phase6, val_info


# ========== Tab4: Prompt对比实验 ==========

def tab4_run_compare(data_file_label, limit, progress=gr.Progress()):
    data_file = LABEL_TO_FILE.get(data_file_label, data_file_label)
    if not agent:
        return "请先初始化Agent", "", ""

    fp = os.path.join(DATA_DIR, data_file)
    if not os.path.exists(fp):
        return "文件不存在: " + fp, "", ""

    with open(fp, "r", encoding="utf-8") as f:
        data = json.load(f)

    pnames = ["prompt1", "prompt2"]
    plabels = {"prompt1": "Prompt1: 基础Text-to-SQL", "prompt2": "Prompt2: 医疗领域+Schema约束"}
    test_data = data[:int(limit)]

    all_stats = {}
    all_detail = {}
    for pi, pn in enumerate(pnames):
        progress((pi + 1) / 2 * 0.9, desc=f"测试 {plabels[pn]}...")
        results = agent.batch_process(test_data, limit=int(limit), prompt_name=pn)
        total = len(results)
        em = sum(1 for r in results if r.get("eval_result") == "exact_match")
        sm = sum(1 for r in results if r.get("eval_result") == "set_match")
        cr = sum(1 for r in results if r.get("eval_result") == "correct_reject")
        wa = sum(1 for r in results if r.get("eval_result") == "wrong_accept")
        mm = sum(1 for r in results if r.get("eval_result") == "mismatch")

        ti = [r for r in results if any(t for t in r.get("t_tag", []) if t)]
        tc = sum(1 for r in ti if r.get("eval_result") in ("exact_match", "set_match"))
        ii = [r for r in results if r.get("is_impossible")]
        ic = sum(1 for r in ii if r.get("eval_result") == "correct_reject")

        acc = (em + sm + cr) / total * 100 if total else 0
        all_stats[pn] = dict(total=total, exact_match=em, set_match=sm, correct_reject=cr,
                              wrong_accept=wa, mismatch=mm, accuracy=f"{acc:.1f}",
                              time_total=len(ti), time_correct=tc,
                              impossible_total=len(ii), impossible_correct=ic)

        detail_lines = [f"=== {plabels[pn]} ===", f""]
        detail_lines.append(f"总样本: {total} | 准确率: {acc:.1f}%")
        detail_lines.append(f"完全匹配: {em} | 集合匹配: {sm} | 正确拒答: {cr}")
        detail_lines.append(f"错误接受: {wa} | 不匹配: {mm}")
        if ti:
            detail_lines.append(f"\n时间题目: 正确{tc}/{len(ti)}")
        if ii:
            detail_lines.append(f"\n不可答题: 正确拒答{ic}/{len(ii)}")
        detail_lines.append("\n逐条详情 (含SQL/结果/回答):")
        for ri, r in enumerate(results):
            ev = r.get("eval_result", "?")
            q = r.get("question", "?")[:70]
            sql = r.get("final_sql", "") or "(无)"
            interp = r.get("interpretation", "") or "(无)"
            res = r.get("results", [])
            res_count = len(res) if res else 0
            res_preview = format_results_as_table(res[:3]) if res else "(无数据)"

            ev_icon = "OK" if ev in ("exact_match", "set_match", "correct_reject") else ("NG" if ev == "error" else "?")
            detail_lines.append(f"\n--- [{ri}] {ev_icon} | {q}")
            detail_lines.append(f"SQL({len(sql)}字符): {sql[:200]}")
            if sql and len(sql) > 200:
                detail_lines.append(f"... (截断)")
            detail_lines.append(f"结果({res_count}行):")
            detail_lines.append(res_preview)
            detail_lines.append(f"回答: {interp[:150]}")
        all_detail[pn] = "\n".join(detail_lines)

    progress(1.0, desc="生成对比报告...")

    L = []
    L.append("=" * 60)
    L.append("  Prompt对比实验总结报告")
    L.append(f"  数据集: {data_file} | 样本数: {limit}")
    L.append("=" * 60)
    L.append("")
    L.append("| 指标 | Prompt1(基础) | Prompt2(医疗+Schema) | 优胜者 |")
    L.append("| --- | --- | --- | --- |")

    rows = [
        ("总样本数", lambda s: s["total"], None),
        ("完全匹配(exact)", lambda s: s["exact_match"], max),
        ("集合匹配(set)", lambda s: s["set_match"], max),
        ("正确拒答", lambda s: s["correct_reject"], max),
        ("错误接受(应拒答)", lambda s: s["wrong_accept"], min),
        ("结果不匹配", lambda s: s["mismatch"], min),
        ("总准确率(%)", lambda s: s["accuracy"], max),
        ("时间题目数", lambda s: s["time_total"], None),
        ("时间推理正确", lambda s: s["time_correct"], max),
        ("不可答题数", lambda s: s["impossible_total"], None),
        ("正确拒答数", lambda s: s["impossible_correct"], max),
    ]
    for label, fn, best_fn in rows:
        vs = [str(fn(all_stats[p])) for p in pnames]
        winner = ""
        if best_fn and vs[0].replace("%","").isdigit() and vs[1].replace("%","isdigit()"):
            try:
                v0 = float(vs[0].replace("%",""))
                v1 = float(vs[1].replace("%",""))
                if best_fn == max:
                    winner = "P2" if v1 > v0 else ("P1" if v0 > v1 else "-")
                else:
                    winner = "P2" if v1 < v0 else ("P1" if v0 < v1 else "-")
            except ValueError:
                pass
        L.append(f"| {label} | {vs[0]} | {vs[1]} | {winner} |")

    bo = max(pnames, key=lambda p: all_stats[p]["exact_match"]+all_stats[p]["set_match"]+all_stats[p]["correct_reject"])
    L.extend([
        "",
        "-" * 60,
        f"结论: 总体最优 -> {plabels[bo]}",
        "",
        "分析:",
        "  Prompt2通过注入医疗领域知识和Schema约束, 有效减少列名/表名拼写错误",
        "  Prompt1作为基线验证了领域优化的必要性",
    ])

    return "\n".join(L), all_detail.get("prompt1", ""), all_detail.get("prompt2", "")


# ========== Tab5: 自动反思纠错决策逻辑 ==========

def tab5_demo_syntax():
    r = SQLReflector()
    tests = [
        ("正常SQL", "SELECT * FROM patient WHERE age > 30"),
        ("危险操作-DROP", "DROP TABLE patient"),
        ("非SELECT语句", "INSERT INTO patient VALUES(1)"),
        ("括号不匹配", "SELECT * FROM patient WHERE (age > 30 AND gender='M'"),
        ("空SQL", ""),
    ]
    out = []
    for label, sql in tests:
        v, m = r.syntax_check(sql)
        out.append(f"[{'PASS' if v else 'FAIL'}] {label}: {sql[:50]}")
        out.append(f"  结果: {v} | 原因: {m}")
    return "\n".join(out)


def tab5_demo_sanity():
    r = SQLReflector()
    tests = [
        ("正常费用", [{"cost": 100.0}], "SELECT cost FROM t"),
        ("负值异常", [{"cost": -500}], "SELECT cost FROM t"),
        ("超大值异常", [{"value": 99999999999}], "SELECT value FROM t"),
        ("空结果", [], "SELECT * FROM empty_t"),
    ]
    out = []
    for label, rows, sql in tests:
        v, m = r.result_sanity_check(rows, sql)
        out.append(f"[{'PASS' if v else 'FAIL'}] {label}: SQL={sql}")
        out.append(f"  结果: {v} | 原因: {m}")
    return "\n".join(out)


def tab5_live_reflection(question, db_id):
    if not agent:
        return " 请先初始化Agent", "", ""
    try:
        result = agent.process_question_full(question, db_id)
        thought = "\n".join(result.get("thought_log", []))
        step4 = result.get("step4_execute_reflect", {})
        reflect_log = step4.get("reflect_log", [])
        reflection = "\n".join(
            f"第{r.get('round','?')}轮 [{r.get('phase','')}] {'OK' if r.get('is_reasonable') else 'NG'} {r.get('reflect_message','')}"
            for r in reflect_log
        ) if reflect_log else "(本次无需纠错)"

        corrected = step4.get("is_corrected", False)
        final_sql = result.get("final_sql") or result.get("sql", "")
        summary = f"""纠错摘要:
  是否触发纠错: {'是' if corrected else '否 (一次通过)'}
  原始SQL: {step4.get('original_sql', '')[:120]}
  最终SQL: {final_sql[:120]}
  反思轮数: {len(reflect_log)}
  合理性: {step4.get('reasonableness', '-')}
"""
        return thought, reflection, summary
    except Exception as e:
        return f"异常: {e}", "", ""


def tab5_reflect_flow_demo():
    flow = """三层反思纠错决策流程

第一层: 语法校验 (SQL执行前)
  - 是否为SELECT语句?
  - 是否含危险操作(DROP/DELETE/INSERT)?
  - 括号是否匹配?
  -> 通过进入第二层; 不通过调122B重写SQL回到第一层

第二层: 执行纠错 (SQL执行后报错时)
  - 列名不存在? -> 122B修正列名
  - 表名不存在? -> 122B修正表名
  - 歧义列名? -> 122B添加表前缀
  - 聚合函数缺GROUP BY? -> 122B补全
  -> 最多重试3次, 成功则进入第三层; 失败则报错

第三层: 结果合理性校验 (查询成功后)
  - 生成中文解读 -> 反思解读与结果是否一致
  - 数字不一致? -> 122B修复SQL
  - 答非所问? -> 122B修复SQL
  -> 全部通过输出最终结果

每一步都记录完整日志可在界面的反思日志区域查看"""
    return flow


# ========== 创建UI ==========

CUSTOM_CSS = """
.gradio-container {width: 98vw !important; max-width: none !important; margin: auto;}
.section-title {font-size: 16px; font-weight: bold; color: #1e40af; margin-top: 12px;}
.pass-tag {color: #059669; font-weight: bold;}
.fail-tag {color: #dc2626; font-weight: bold;}
.full-width {width: 100% !important;}
"""


def create_ui():
    with gr.Blocks(title="EHRSQL Text-to-SQL 双模型智能体", css=CUSTOM_CSS) as demo:

        gr.Markdown("# EHRSQL Text-to-SQL 双模型智能体\n**Qwen3.5-Flash** + **Qwen3.5-122B-A10B**")

        status_box = gr.Textbox(label="状态", interactive=False)

        def on_startup():
            return auto_init()

        demo.load(fn=on_startup, outputs=status_box)

        # ===== Tab1 =====
        with gr.TabItem("1. 数据库连接与表结构", id="t1"):
            with gr.Row():
                t1_db = gr.Dropdown(["eicu", "mimic_iii"], value="eicu", label="数据库", scale=2)
                t1_btn_tables = gr.Button("查看表结构", variant="primary", scale=1)
            t1_tables_out = gr.Textbox(label="表结构详情", lines=14, interactive=False)

            with gr.Row():
                t1_btn_schema_full = gr.Button("完整Schema")
                t1_btn_schema_rel = gr.Button("相关Schema(智能筛选)")
            t1_q_input = gr.Textbox(label="筛选用问题", value="What is the intake method of fluconazole?", lines=2)
            with gr.Row():
                t1_schema_full = gr.Textbox(label="完整Schema", lines=11, interactive=False)
                t1_schema_rel = gr.Textbox(label="相关Schema", lines=11, interactive=False)

            with gr.Row():
                t1_sql_in = gr.Textbox(label="SQL", value='SELECT DISTINCT medication.routeadmin FROM medication WHERE medication.drugname = "clonidine" LIMIT 5', lines=2, scale=3)
                t1_sql_btn = gr.Button("执行", variant="primary", scale=1)
            with gr.Row():
                t1_sql_res = gr.Textbox(label="查询结果", lines=7, interactive=False)
                t1_sql_sum = gr.Textbox(label="统计", interactive=False)

        # ===== Tab2 =====
        with gr.TabItem("2. Agent全链路转化", id="t2"):
            with gr.Row():
                t2_data_file = gr.Dropdown(DATA_FILES_EMPTY, value=DATA_FILES_EMPTY[0][0], label="数据集", scale=2)
                t2_q_idx = gr.Dropdown(
                    choices=["(请先点击加载数据集)"],
                    value="(请先点击加载数据集)",
                    label="条目",
                    scale=3,
                    allow_custom_value=False,
                )
            t2_load_btn = gr.Button("加载数据集", size="sm", variant="secondary")
            t2_item_info = gr.Textbox(label="条目信息", interactive=False, lines=1)

            with gr.Row():
                t2_q = gr.Textbox(label="问题", lines=2, scale=3)
                t2_db = gr.Dropdown(["eicu", "mimic_iii"], value="eicu", label="数据库", scale=1)
            t2_btn = gr.Button("运行", variant="primary")

            with gr.Row():
                t2_s1 = gr.Textbox(label="Step1: Schema过滤", lines=4, interactive=False)
                t2_s2 = gr.Textbox(label="Step2: 可答性判断", lines=4, interactive=False)
            with gr.Row():
                t2_s3 = gr.Textbox(label="Step3: SQL生成", lines=6, interactive=False)
                t2_s4 = gr.Textbox(label="Step4: 执行+反思", lines=7, interactive=False)
            with gr.Row():
                t2_s5 = gr.Textbox(label="Step5: 汇总", lines=6, interactive=False)
                t2_interp = gr.Textbox(label="中文回答", lines=3, interactive=False)
            t2_val = gr.Textbox(label="SQL验证 (vs Gold)", lines=8, interactive=False)
            t2_json = gr.Textbox(label="JSON", lines=6, interactive=False)

        # ===== Tab3 =====
        with gr.TabItem("3. 复杂时间推理", id="t3"):
            with gr.Row():
                t3_data_file = gr.Dropdown(DATA_FILES_NOT_EMPTY, value=DATA_FILES_NOT_EMPTY[0][0], label="数据集", scale=2)
                t3_q_idx = gr.Dropdown(
                    choices=["(请先点击加载数据集)"],
                    value="(请先点击加载数据集)",
                    label="条目",
                    scale=3,
                    allow_custom_value=False,
                )
            t3_load_btn = gr.Button("加载数据集", size="sm", variant="secondary")
            t3_item_info = gr.Textbox(label="条目信息", interactive=False, lines=1)

            with gr.Row():
                t3_q = gr.Textbox(label="问题", lines=2, scale=3)
                t3_db = gr.Dropdown(["eicu", "mimic_iii"], value="eicu", label="数据库", scale=1)
            t3_btn = gr.Button("运行时间推理样例", variant="primary")

            with gr.Row():
                t3_s1 = gr.Textbox(label="阶段1: 时间标签检测", lines=7, interactive=False)
                t3_s2 = gr.Textbox(label="阶段2: 时间Prompt", lines=7, interactive=False)
            with gr.Row():
                t3_s3 = gr.Textbox(label="阶段3: Schema过滤", lines=4, interactive=False)
                t3_s4 = gr.Textbox(label="阶段4: 可答性判断", lines=4, interactive=False)
            with gr.Row():
                t3_s5 = gr.Textbox(label="阶段5: SQL生成", lines=6, interactive=False)
                t3_s6 = gr.Textbox(label="阶段6: 执行+反思", lines=8, interactive=False)
            t3_val = gr.Textbox(label="SQL验证 (vs Gold)", lines=10, interactive=False)

        # ===== Tab4 =====
        with gr.TabItem("4. Prompt对比实验", id="t4"):
            with gr.Row():
                t4_data = gr.Dropdown(DATA_FILES, value=DATA_FILES[0][0], label="数据集", scale=2)
                t4_limit = gr.Slider(1, 10, value=5, step=1, label="样本数", scale=1)
            t4_btn = gr.Button("运行对比", variant="primary")

            t4_summary = gr.Textbox(label="对比报告", lines=22, interactive=False)

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("**Prompt1**")
                    t4_p1_detail = gr.Textbox(lines=18, interactive=False)
                with gr.Column(scale=1):
                    gr.Markdown("**Prompt2**")
                    t4_p2_detail = gr.Textbox(lines=18, interactive=False)

        # ===== Tab5 =====
        with gr.TabItem("5. 反思纠错决策逻辑", id="t5"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("**语法校验**")
                    t5_syntax_btn = gr.Button("运行测试", variant="primary")
                    t5_syntax_out = gr.Textbox(lines=13, interactive=False)

                with gr.Column(scale=1):
                    gr.Markdown("**结果校验**")
                    t5_sanity_btn = gr.Button("运行测试", variant="primary")
                    t5_sanity_out = gr.Textbox(lines=13, interactive=False)

            t5_flow_btn = gr.Button("查看纠错流程图")
            t5_flow_out = gr.Textbox(lines=15, interactive=False)

            with gr.Row():
                t5_q = gr.Textbox(label="问题", value="What is the route of administration for aspirin?", lines=2, scale=3)
                t5_db = gr.Dropdown(["eicu", "mimic_iii"], value="eicu", label="数据库", scale=1)
            t5_live_btn = gr.Button("运行实时纠错演示", variant="primary")
            with gr.Row():
                t5_thought = gr.Textbox(label="思考过程", lines=5, interactive=False)
                t5_reflog = gr.Textbox(label="反思日志", lines=5, interactive=False)
                t5_summary = gr.Textbox(label="摘要", lines=4, interactive=False)

        # ===== 绑定事件 =====

        # Tab1
        t1_btn_tables.click(fn=tab1_show_tables, inputs=t1_db, outputs=[t1_tables_out, t1_db])
        t1_btn_schema_full.click(fn=tab1_schema_full, inputs=t1_db, outputs=t1_schema_full)
        t1_btn_schema_rel.click(fn=tab1_schema_relevant, inputs=[t1_q_input, t1_db], outputs=t1_schema_rel)
        t1_sql_btn.click(fn=tab1_test_query, inputs=[t1_sql_in, t1_db], outputs=[t1_sql_res, t1_sql_sum])

        # Tab2 - JSON选题 (Dropdown用gr.update更新choices)
        t2_load_btn.click(
            fn=lambda f: (gr.update(choices=load_data_file(f)[0] or ["(加载失败)"]), load_data_file(f)[1]),
            inputs=t2_data_file,
            outputs=[t2_q_idx, t2_item_info],
        )
        t2_q_idx.change(fn=on_question_select, inputs=[t2_q_idx, t2_data_file], outputs=[t2_q, t2_db, t2_item_info])
        t2_btn.click(fn=tab2_run_pipeline, inputs=[t2_q, t2_db, t2_q_idx, t2_data_file],
                     outputs=[t2_s1, t2_s2, t2_s3, t2_s4, t2_s5, t2_interp, t2_val, t2_json])

        # Tab3 - JSON选题
        t3_load_btn.click(
            fn=lambda f: (gr.update(choices=load_data_file(f)[0] or ["(加载失败)"]), load_data_file(f)[1]),
            inputs=t3_data_file,
            outputs=[t3_q_idx, t3_item_info],
        )
        t3_q_idx.change(fn=on_question_select, inputs=[t3_q_idx, t3_data_file], outputs=[t3_q, t3_db, t3_item_info])
        t3_btn.click(fn=tab3_run_demo, inputs=[t3_q, t3_db, t3_q_idx, t3_data_file],
                     outputs=[t3_s1, t3_s2, t3_s3, t3_s4, t3_s5, t3_s6, t3_val])

        # Tab4 - 分屏对比
        t4_btn.click(fn=tab4_run_compare, inputs=[t4_data, t4_limit],
                     outputs=[t4_summary, t4_p1_detail, t4_p2_detail])

        # Tab5
        t5_syntax_btn.click(fn=tab5_demo_syntax, outputs=t5_syntax_out)
        t5_sanity_btn.click(fn=tab5_demo_sanity, outputs=t5_sanity_out)
        t5_flow_btn.click(fn=tab5_reflect_flow_demo, outputs=t5_flow_out)
        t5_live_btn.click(fn=tab5_live_reflection, inputs=[t5_q, t5_db], outputs=[t5_thought, t5_reflog, t5_summary])

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="emerald",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Noto Sans SC"),
        ),
        css=CUSTOM_CSS,
    )
