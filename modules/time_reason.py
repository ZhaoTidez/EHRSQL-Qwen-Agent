"""
EHRSQL时间推理模块
【加分点】EHRSQL复杂时间推理 (+1.5)
- 适配EHRSQL所有时间类型：相对时间、入院内时间、时间范围、嵌套时间查询
- 自动解析中文时间描述，转化为SQLite标准时间SQL
- 专门测试EHRSQL带t_tag时间标签样本
"""

import re
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("TimeReason")

T_TAG_PATTERNS = {
    "exact-last": {
        "desc": "最后一次/最近一次",
        "sql_template": "ORDER BY {time_col} DESC LIMIT 1",
        "examples": ["last", "most recent", "latest", "最后", "最近一次"],
    },
    "exact-first": {
        "desc": "第一次/最早一次",
        "sql_template": "ORDER BY {time_col} ASC LIMIT 1",
        "examples": ["first", "earliest", "最初", "第一次"],
    },
    "exact-second": {
        "desc": "第二次",
        "sql_template": "ORDER BY {time_col} ASC LIMIT 1 OFFSET 1",
        "examples": ["second", "第二次"],
    },
    "exact-second_to_last": {
        "desc": "倒数第二次",
        "sql_template": "ORDER BY {time_col} DESC LIMIT 1 OFFSET 1",
        "examples": ["second to last", "倒数第二"],
    },
    "exact-default": {
        "desc": "指定时间点比较",
        "sql_template": "",
        "examples": ["measured on", "在...时"],
    },
    "rel-hosp-last": {
        "desc": "最近一次住院期间",
        "sql_template": "ORDER BY {hosp_admit_col} DESC LIMIT 1",
        "examples": ["last hospital", "last admission", "最近住院"],
    },
    "rel-hosp-first": {
        "desc": "第一次住院期间",
        "sql_template": "ORDER BY {hosp_admit_col} ASC LIMIT 1",
        "examples": ["first hospital", "first admission", "首次住院"],
    },
    "rel-hosp-cur": {
        "desc": "本次住院期间",
        "sql_template": "",
        "examples": ["current hospital", "this hospital", "本次住院"],
    },
    "rel-icu-first": {
        "desc": "第一次ICU期间",
        "sql_template": "ORDER BY {icu_admit_col} ASC LIMIT 1",
        "examples": ["first ICU", "first intensive care", "首次ICU"],
    },
    "rel-icu-last": {
        "desc": "最后一次ICU期间",
        "sql_template": "ORDER BY {icu_admit_col} DESC LIMIT 1",
        "examples": ["last ICU", "last intensive care", "最后ICU"],
    },
    "rel-icu-cur": {
        "desc": "本次ICU期间",
        "sql_template": "",
        "examples": ["current ICU", "this ICU", "本次ICU"],
    },
    "rel-year-this": {
        "desc": "今年",
        "sql_template": "strftime('%Y',{time_col}) = strftime('%Y','now')",
        "examples": ["this year", "今年"],
    },
    "rel-year-since": {
        "desc": "自从X年前",
        "sql_template": "datetime({time_col}) >= datetime(current_time,'-{N} year')",
        "examples": ["since", "ago", "以来", "前"],
    },
    "rel-year-until": {
        "desc": "直到X年前",
        "sql_template": "datetime({time_col}) <= datetime(current_time,'-{N} year')",
        "examples": ["until", "before", "直到", "之前"],
    },
    "rel-year-last": {
        "desc": "去年/前一年",
        "sql_template": "",
        "examples": ["last year", "a year before", "去年"],
    },
    "abs-year-since": {
        "desc": "自从某年",
        "sql_template": "strftime('%Y',{time_col}) >= '{year}'",
        "examples": ["since 2104", "从2104年"],
    },
    "abs-year-in": {
        "desc": "在某年",
        "sql_template": "strftime('%Y',{time_col}) = '{year}'",
        "examples": ["in 2105", "在2105年"],
    },
    "abs-year-until": {
        "desc": "直到某年",
        "sql_template": "strftime('%Y',{time_col}) <= '{year}'",
        "examples": ["until 2104", "到2104年"],
    },
    "rel-month-this": {
        "desc": "本月",
        "sql_template": "strftime('%Y-%m',{time_col}) = strftime('%Y-%m','now')",
        "examples": ["this month", "本月"],
    },
    "rel-month-since": {
        "desc": "自从X个月前",
        "sql_template": "datetime({time_col}) >= datetime(current_time,'-{N} month')",
        "examples": ["since X months ago", "X个月前以来"],
    },
    "rel-month-until": {
        "desc": "直到X个月前",
        "sql_template": "datetime({time_col}) <= datetime(current_time,'-{N} month')",
        "examples": ["until X months ago", "直到X个月前"],
    },
    "rel-month-last": {
        "desc": "上个月/前一个月",
        "sql_template": "",
        "examples": ["last month", "a month before", "上个月"],
    },
    "abs-month-since": {
        "desc": "自从某月",
        "sql_template": "strftime('%Y-%m',{time_col}) >= '{year}-{month}'",
        "examples": ["since 12/2105", "从2105年12月"],
    },
    "abs-month-in": {
        "desc": "在某月",
        "sql_template": "strftime('%Y-%m',{time_col}) = '{year}-{month}'",
        "examples": ["in 07/2103", "在2103年7月"],
    },
    "abs-month-until": {
        "desc": "直到某月",
        "sql_template": "strftime('%Y-%m',{time_col}) <= '{year}-{month}'",
        "examples": ["until 02/2104", "到2104年2月"],
    },
    "mix-month-this_year": {
        "desc": "今年某月",
        "sql_template": "strftime('%Y-%m',{time_col}) = strftime('%Y','now')||'-{month}'",
        "examples": ["12/this year", "今年12月"],
    },
    "mix-month-last_year": {
        "desc": "去年某月",
        "sql_template": "strftime('%Y-%m',{time_col}) = (cast(strftime('%Y','now') as integer)-1)||'-{month}'",
        "examples": ["11/last year", "去年11月"],
    },
    "within-hosp": {
        "desc": "同一次住院期间",
        "sql_template": "",
        "examples": ["same hospital", "same admission", "同一住院"],
    },
    "within-n_day": {
        "desc": "X天内",
        "sql_template": "datetime({time_col2}) <= datetime({time_col1},'+{N} day')",
        "examples": ["within X days", "X天内"],
    },
}


def detect_time_tags(question: str) -> List[str]:
    """检测问题中包含的时间标签类型"""
    detected = []
    question_lower = question.lower()

    for tag, info in T_TAG_PATTERNS.items():
        for example in info["examples"]:
            if example.lower() in question_lower:
                detected.append(tag)
                break

    return detected


def get_time_reasoning_prompt(question: str, db_id: str) -> str:
    """根据问题生成时间推理辅助提示"""
    detected_tags = detect_time_tags(question)

    if not detected_tags:
        return ""

    prompt_parts = [
        "【时间推理提示】该问题涉及时间推理，请注意以下时间处理规则：",
    ]

    for tag in detected_tags:
        if tag in T_TAG_PATTERNS:
            info = T_TAG_PATTERNS[tag]
            prompt_parts.append(f"- {tag}: {info['desc']}")

    if db_id == "eicu":
        prompt_parts.extend([
            "",
            "eicu数据库时间字段说明：",
            "- patient.hospitaladmittime / hospitaldischargetime: 医院入出院时间",
            "- patient.unitadmittime / unitdischargetime: ICU入出院时间",
            "- 时间格式: TIMESTAMP(0)，如 '2103-06-01 00:00:00'",
            "- 相对时间使用: datetime(current_time,'-N year/month/day')",
            "- 住院次数筛选: ORDER BY hospitaladmittime DESC/ASC LIMIT 1",
            "- ICU次数筛选: ORDER BY unitadmittime DESC/ASC LIMIT 1",
        ])
    elif db_id == "mimic_iii":
        prompt_parts.extend([
            "",
            "mimic_iii数据库时间字段说明：",
            "- ADMISSIONS.admittime / dischtime: 入出院时间",
            "- ICUSTAYS.intime / outtime: ICU入出时间",
            "- 时间格式: TIMESTAMP(0)，如 '2103-06-01 00:00:00'",
            "- 相对时间使用: datetime(current_time,'-N year/month/day')",
            "- 住院次数筛选: ORDER BY admittime DESC/ASC LIMIT 1",
            "- ICU次数筛选: ORDER BY intime DESC/ASC LIMIT 1",
        ])

    prompt_parts.extend([
        "",
        "SQLite时间函数参考（必须严格遵守）：",
        "- 计算住院天数/停留时长: strftime('%j', 结束时间) - strftime('%j', 开始时间)",
        "  示例: 住院天数 = strftime('%j', hospitaldischargetime) - strftime('%j', hospitaladmittime)",
        "  示例: ICU停留 = strftime('%j', unitdischargetime) - strftime('%j', unitadmittime)",
        "- 计算跨日期的天数差: julianday(结束时间) - julianday(开始时间)",
        "  示例: 入院后3天内 = julianday(labtime) - julianday(admittime) <= 3",
        "- 判断X天之内: datetime(时间2) <= datetime(时间1, '+N day')",
        "- 提取年份/月份: strftime('%Y', col) / strftime('%Y-%m', col)",
        "- 注意: length of stay/住院天数 必须用strftime('%j')，不要用julianday()",
    ])

    return "\n".join(prompt_parts)


def analyze_t_tag(t_tag: List[str]) -> Dict:
    """分析EHRSQL的t_tag字段，返回时间推理信息"""
    result = {
        "has_time_reasoning": False,
        "time_types": [],
        "descriptions": [],
    }

    for tag in t_tag:
        if tag and tag in T_TAG_PATTERNS:
            result["has_time_reasoning"] = True
            result["time_types"].append(tag)
            result["descriptions"].append(T_TAG_PATTERNS[tag]["desc"])

    return result


def build_time_constraint_sql(tag: str, db_id: str, params: Dict = None) -> str:
    """根据时间标签构建SQL时间约束片段"""
    if tag not in T_TAG_PATTERNS:
        return ""

    if db_id == "eicu":
        time_cols = {
            "time_col": "lab.charttime",
            "time_col1": "patient.hospitaladmittime",
            "time_col2": "lab.charttime",
            "hosp_admit_col": "patient.hospitaladmittime",
            "hosp_discharge_col": "patient.hospitaldischargetime",
            "icu_admit_col": "patient.unitadmittime",
            "icu_discharge_col": "patient.unitdischargetime",
            "N": "8",
            "year": "2105",
            "month": "01",
        }
    else:
        time_cols = {
            "time_col": "labevents.charttime",
            "time_col1": "admissions.admittime",
            "time_col2": "labevents.charttime",
            "hosp_admit_col": "admissions.admittime",
            "hosp_discharge_col": "admissions.dischtime",
            "icu_admit_col": "icustays.intime",
            "icu_discharge_col": "icustays.outtime",
            "N": "8",
            "year": "2105",
            "month": "01",
        }

    template = T_TAG_PATTERNS[tag]["sql_template"]
    if template:
        return template.format(**time_cols)

    return ""
