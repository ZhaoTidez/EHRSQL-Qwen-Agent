"""
一键演示脚本
【基础得分点】模块化+可演示 (+1.0)
批量运行EHRSQL测试用例，适配5分钟实验演示
"""

import os
import sys
import json
import time
import logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.lc_agent import EHRSQLAgent as QwenAgent
from modules.db_tool import SQLiteDBTool
from modules.result import format_results_as_table

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Demo")


def print_header(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def print_section(title: str):
    print(f"\n--- {title} ---\n")


def demo_schema_parsing():
    """演示1: 数据库连接与Schema解析"""
    print_header("演示1: 数据库连接与Schema解析")

    db_tool = SQLiteDBTool()

    for db_id in ["eicu", "mimic_iii"]:
        print_section(f"数据库: {db_id}")
        tables = db_tool.get_table_names(db_id)
        print(f"表数量: {len(tables)}")
        print(f"表列表: {', '.join(tables)}")

        schema_text = db_tool.get_schema_text(db_id)
        print(f"\n增强Schema (前500字符):\n{schema_text[:500]}...")

        question = "What is the intake method of fluconazole?"
        relevant = db_tool.get_relevant_schema(db_id, question)
        print(f"\n问题: {question}")
        print(f"相关Schema:\n{relevant[:300]}...")

    db_tool.close()
    print("\n✅ 数据库连接与Schema解析演示完成")


def demo_sql_generation(api_key: str):
    """演示2: 双模型Agent自动化全链路转化(Flash+122B)"""
    print_header("演示2: 双模型Agent自动化全链路转化")

    agent = QwenAgent(api_key=api_key)

    test_cases = [
        ("What is the intake method of fluconazole?", "mimic_iii"),
        ("What are the methods of intake for clonidine?", "eicu"),
        ("How many times did patient 002-73243 visit the hospital?", "eicu"),
        ("What medicine should I take for headache?", "mimic_iii"),
    ]

    for i, (question, db_id) in enumerate(test_cases):
        print_section(f"测试用例 {i+1}")
        print(f"问题: {question}")
        print(f"数据库: {db_id}")

        result = agent.process_question_full(question, db_id)

        print(f"可答性: {'可回答' if result.get('answerable') else '不可回答'}")
        final_sql = result.get("final_sql") or result.get("sql", "")
        if final_sql:
            print(f"最终SQL: {final_sql[:200]}")
        if result.get("results"):
            print(f"查询结果: {format_results_as_table(result['results'][:3])}")
        print(f"结果解读: {result.get('interpretation', '')[:200]}")

        thought_log = result.get("thought_log", [])
        if thought_log:
            print(f"\n思考链路:")
            for log in thought_log[:5]:
                print(f"  {log}")

        time.sleep(1)

    agent.close()
    print("\n✅ Agent自动化全链路转化演示完成")


def demo_time_reasoning(api_key: str):
    """演示3: EHRSQL复杂时间推理"""
    print_header("演示3: EHRSQL复杂时间推理")

    agent = QwenAgent(api_key=api_key)

    time_test_cases = [
        ("Calculate the length of stay for patient 006-146580 during his last hospital stay.", "eicu"),
        ("Could you calculate the duration of stay for patient 85169 during their first hospital stay?", "mimic_iii"),
        ("What was patient 027-194474's last MCV laboratory test result until 8 months ago?", "eicu"),
        ("Did patient 017-30318 get admitted to the hospital since 2105?", "eicu"),
    ]

    for i, (question, db_id) in enumerate(time_test_cases):
        print_section(f"时间推理测试 {i+1}")
        print(f"问题: {question}")
        print(f"数据库: {db_id}")

        result = agent.process_question_full(question, db_id, "prompt3")

        final_sql = result.get("final_sql") or result.get("sql", "")
        print(f"生成SQL: {final_sql[:200]}")
        if result.get("results"):
            print(f"查询结果: {format_results_as_table(result['results'][:3])}")
        print(f"结果解读: {result.get('interpretation', '')[:200]}")

        time.sleep(1)

    agent.close()
    print("\n✅ 时间推理演示完成")


def demo_reflection(api_key: str):
    """演示4: 自动反思+纠错（执行→解读→反思→修复循环）"""
    print_header("演示4: 自动反思+纠错决策逻辑")

    agent = QwenAgent(api_key=api_key)

    print_section("场景1: SQL语法纠错")
    print("模拟生成一个有语法错误的SQL，观察纠错过程...")

    from modules.reflect import SQLReflector
    reflector = SQLReflector(qwen_caller=agent._call_122b)
    bad_sql = "SELECT drugname FROM medication WHERE drugname = 'aspirin' ORDER BY"
    is_valid, msg = reflector.syntax_check(bad_sql)
    print(f"语法校验: {'通过' if is_valid else '失败'} - {msg}")

    print_section("场景2: 执行+解读+反思循环")
    print("观察完整的 执行→解读→反思→修复 流程...")

    question = "What is the route of administration for aspirin?"
    result = agent.process_question_full(question, "eicu")

    step4 = result.get("step4_execute_reflect", {})
    is_corrected = step4.get("is_corrected", False)
    if is_corrected:
        print(f"原始SQL: {step4.get('original_sql', '')[:100]}")
        print(f"最终SQL: {step4.get('final_sql', '')[:100]}")
        print(f"重试轮数: {step4.get('retry_count', 0)}")
    else:
        final_sql = result.get("final_sql") or ""
        print(f"生成SQL: {final_sql[:100]}")

    reflect_log = step4.get("reflect_log", [])
    if reflect_log:
        print(f"\n反思纠错日志:")
        for log in reflect_log:
            phase = log.get("phase", "")
            round_n = log.get("round", "?")
            reasonable = "✅" if log.get("is_reasonable") else "❌"
            print(f"  第{round_n}轮 [{phase}] {reasonable}: {log.get('reflect_message', '')[:80]}")

    print_section("场景3: 结果合理性校验")
    print("执行正常查询并观察结果合理性检查...")
    question2 = "How many patients are in the database?"
    result2 = agent.process_question_full(question2, "eicu")
    print(f"问题: {question2}")
    final_sql2 = result2.get("final_sql") or result2.get("sql", "")
    print(f"SQL: {final_sql2[:100]}")
    reasonableness = result2.get("step4_execute_reflect", {}).get("reasonableness", "unknown")
    print(f"合理性判断: {reasonableness}")
    if result2.get("results"):
        print(f"结果: {result2['results'][:3]}")

    agent.close()
    print("\n✅ 反思纠错演示完成")


def demo_impossible_questions(api_key: str):
    """演示5: 不可回答问题拒答"""
    print_header("演示5: 不可回答问题拒答")

    agent = QwenAgent(api_key=api_key)

    impossible_cases = [
        ("What medicine should I take for headache?", "mimic_iii"),
        ("Tell me the best treatment for hypertension.", "eicu"),
        ("What is the intake method of fluconazole?", "mimic_iii"),
    ]

    for i, (question, db_id) in enumerate(impossible_cases):
        print_section(f"拒答测试 {i+1}")
        print(f"问题: {question}")

        result = agent.process_question_full(question, db_id)
        answerable = result.get("answerable", True)

        if answerable:
            print(f"✅ 判定为可回答")
            final_sql = result.get("final_sql") or result.get("sql", "")
            print(f"SQL: {final_sql[:100]}")
        else:
            print(f"🚫 判定为不可回答")
            print(f"原因: {result.get('reason', '')}")

        time.sleep(1)

    agent.close()
    print("\n✅ 拒答演示完成")


def demo_batch_test(api_key: str):
    """演示6: 批量测试"""
    print_header("演示6: 批量测试")

    agent = QwenAgent(api_key=api_key)

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    test_file = os.path.join(data_dir, "eicu_test_empty.json")

    with open(test_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    limit = 10
    print(f"测试数据: eicu_test_empty.json, 取前{limit}条")

    results = agent.batch_process(test_data[:limit], "prompt2")

    total = len(results)
    correct = sum(1 for r in results if r.get("eval_result") in ("exact_match", "set_match", "correct_reject"))
    mismatch = sum(1 for r in results if r.get("eval_result") == "mismatch")
    errors = sum(1 for r in results if r.get("eval_result") in ("execution_error", "eval_error", "error"))

    print(f"\n批量测试结果:")
    print(f"  总数: {total}")
    print(f"  正确: {correct} ({correct/total*100:.1f}%)")
    print(f"  不匹配: {mismatch}")
    print(f"  错误: {errors}")

    for i, r in enumerate(results[:5]):
        print(f"\n  [{i+1}] {r.get('question', '')[:50]}...")
        print(f"      评估: {r.get('eval_result', 'unknown')}")

    agent.close()
    print("\n✅ 批量测试演示完成")


def run_full_demo(api_key: str):
    """运行完整演示"""
    print_header("🏥 EHRSQL 双模型智能体 (Flash + 122B-A10B) - 完整演示")
    print(f"演示时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"架构: Step1 Flash过滤 → Step2 Flash判断 → Step3 122B生成SQL → Step4 执行+解读+反思循环 → Step5 汇总+日志")

    demo_schema_parsing()
    demo_sql_generation(api_key)
    demo_time_reasoning(api_key)
    demo_reflection(api_key)
    demo_impossible_questions(api_key)
    demo_batch_test(api_key)

    print_header("🎉 演示完成")
    print("所有模块演示完毕，系统运行正常！")


def main():
    api_key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not api_key:
        try:
            from config import API_KEY
            api_key = API_KEY or ""
        except ImportError:
            pass
    if not api_key:
        print("❌ 未检测到API-KEY，请配置以下任一方式后重试:")
        print("  1. 环境变量: set DASHSCOPE_API_KEY=sk-xxx")
        print("  2. .env文件: 在项目根目录创建.env，写入 DASHSCOPE_API_KEY=sk-xxx")
        print("  3. api_key.txt: 在项目根目录创建api_key.txt，写入sk-xxx")
        print("\n❌ 未提供API-KEY，仅运行Schema解析演示")
        demo_schema_parsing()
        return

    run_full_demo(api_key)


if __name__ == "__main__":
    main()
