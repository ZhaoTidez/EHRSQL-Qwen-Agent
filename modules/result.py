"""
结果解析模块
- 将SQL查询结果转为中文自然语言解释
- 格式化结果展示
"""

import logging
from typing import Dict, List

logger = logging.getLogger("Result")


def format_results_as_table(results: List[Dict]) -> str:
    """将查询结果格式化为表格文本"""
    if not results:
        return "(查询结果为空)"

    columns = list(results[0].keys())
    col_widths = {}
    for col in columns:
        max_width = len(str(col))
        for row in results[:20]:
            val_len = len(str(row.get(col, "")))
            if val_len > max_width:
                max_width = val_len
        col_widths[col] = min(max_width, 30)

    header = " | ".join(str(col).ljust(col_widths[col]) for col in columns)
    separator = "-+-".join("-" * col_widths[col] for col in columns)

    rows = []
    for row in results[:20]:
        row_str = " | ".join(str(row.get(col, "")).ljust(col_widths[col]) for col in columns)
        rows.append(row_str)

    table = f"{header}\n{separator}\n" + "\n".join(rows)

    if len(results) > 20:
        table += f"\n... 共{len(results)}行结果, 仅显示前20行"

    return table
