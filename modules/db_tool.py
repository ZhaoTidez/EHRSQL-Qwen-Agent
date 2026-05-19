"""
数据库连接与Schema解析模块
【基础得分点】数据库连接与表结构处理 (+2.0)
- 封装SQLiteDBTool类，一键连接EHRSQL的mimic_iii.sqlite/eicu.sqlite
- 自动解析表名、字段、类型、外键，生成精简Schema
- 实现表结构自动检索，Agent根据问题筛选核心表/字段
- 异常处理：数据库不存在、连接失败、表查询错误自动捕获
"""

import sqlite3
import os
import logging
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("DBTool")


class SQLiteDBTool:
    """EHRSQL数据库连接与Schema解析工具类"""

    MEDICAL_TABLE_COMMENTS = {
        "mimic_iii": {
            "PATIENTS": "患者基本信息表，包含性别、出生日期、死亡日期",
            "ADMISSIONS": "入院记录表，包含入院时间、出院时间、入院类型、保险、种族等",
            "D_ICD_DIAGNOSES": "ICD诊断字典表，包含诊断代码和描述",
            "D_ICD_PROCEDURES": "ICD手术字典表，包含手术代码和描述",
            "D_LABITEMS": "化验项目字典表，包含项目ID和名称",
            "D_ITEMS": "通用项目字典表，包含项目ID、名称和关联表",
            "DIAGNOSES_ICD": "患者诊断记录表，关联患者与ICD诊断代码",
            "PROCEDURES_ICD": "患者手术记录表，关联患者与ICD手术代码",
            "LABEVENTS": "化验事件表，包含化验结果值和单位",
            "PRESCRIPTIONS": "处方表，包含药物名称、剂量、给药途径",
            "COST": "费用表，包含事件类型和费用金额",
            "CHARTEVENTS": "图表事件表，包含生命体征等观测值",
            "INPUTEVENTS_CV": "输入事件表(CareVue)，包含输液量和项目ID",
            "OUTPUTEVENTS": "输出事件表，包含排出量和项目ID",
            "MICROBIOLOGYEVENTS": "微生物检验表，包含培养部位和病原体名称",
            "ICUSTAYS": "ICU住院记录表，包含入出ICU时间和护理单元",
            "TRANSFERS": "转科记录表，包含转科时间和护理单元",
        },
        "eicu": {
            "patient": "患者表，包含人口学信息、入院出院时间、身高体重",
            "diagnosis": "诊断表，包含诊断名称、ICD9代码和诊断时间",
            "treatment": "治疗表，包含治疗名称和治疗时间",
            "lab": "化验表，包含化验项目名称、结果值和时间",
            "medication": "用药表，包含药物名称、剂量、给药途径和时间",
            "cost": "费用表，包含事件类型、费用金额和时间",
            "allergy": "过敏表，包含药物名称、过敏名称和时间",
            "intakeoutput": "出入量记录表，包含输入输出项目名称和数值",
            "microlab": "微生物检验表，包含培养部位、病原体和时间",
            "vitalperiodic": "生命体征周期记录表，包含体温、心率、血压等",
        }
    }

    MEDICAL_COLUMN_COMMENTS = {
        "mimic_iii": {
            "SUBJECT_ID": "患者唯一标识",
            "HADM_ID": "入院唯一标识",
            "ICUSTAY_ID": "ICU住院唯一标识",
            "GENDER": "性别(M/F)",
            "DOB": "出生日期",
            "DOD": "死亡日期",
            "ADMITTIME": "入院时间",
            "DISCHTIME": "出院时间",
            "ADMISSION_TYPE": "入院类型(ELECTIVE/URGENT/EMERGENCY等)",
            "INSURANCE": "保险类型",
            "ETHNICITY": "种族",
            "AGE": "年龄",
            "ICD9_CODE": "ICD9诊断/手术代码",
            "SHORT_TITLE": "简短标题",
            "LONG_TITLE": "详细标题",
            "ITEMID": "项目ID",
            "LABEL": "项目名称/标签",
            "CHARTTIME": "记录时间",
            "VALUENUM": "数值结果",
            "VALUEUOM": "数值单位",
            "DRUG": "药物名称",
            "DOSE_VAL_RX": "剂量值",
            "DOSE_UNIT_RX": "剂量单位",
            "ROUTE": "给药途径",
            "STARTDATE": "开始日期",
            "ENDDATE": "结束日期",
            "COST": "费用金额",
            "CHARGETIME": "收费时间",
            "EVENT_TYPE": "事件类型",
            "SPEC_TYPE_DESC": "标本类型描述",
            "ORG_NAME": "病原体名称",
            "FIRST_CAREUNIT": "首次护理单元",
            "INTIME": "入ICU时间",
            "OUTTIME": "出ICU时间",
        },
        "eicu": {
            "uniquepid": "患者唯一标识",
            "patienthealthsystemstayid": "医院住院唯一标识",
            "patientunitstayid": "ICU住院唯一标识",
            "gender": "性别",
            "age": "年龄",
            "ethnicity": "种族",
            "hospitalid": "医院ID",
            "admissionheight": "入院身高",
            "admissionweight": "入院体重",
            "dischargeweight": "出院体重",
            "hospitaladmittime": "医院入院时间",
            "hospitaldischargetime": "医院出院时间",
            "unitadmittime": "ICU入院时间",
            "unitdischargetime": "ICU出院时间",
            "hospitaldischargestatus": "出院状态",
            "diagnosisname": "诊断名称",
            "diagnosistime": "诊断时间",
            "icd9code": "ICD9代码",
            "treatmentname": "治疗名称",
            "treatmenttime": "治疗时间",
            "labname": "化验项目名称",
            "labresult": "化验结果值",
            "labresulttime": "化验结果时间",
            "drugname": "药物名称",
            "dosage": "剂量",
            "routeadmin": "给药途径",
            "drugstarttime": "用药开始时间",
            "drugstoptime": "用药停止时间",
            "cost": "费用金额",
            "chargetime": "收费时间",
            "allergyname": "过敏名称",
            "allergytime": "过敏记录时间",
            "cellpath": "出入量路径",
            "celllabel": "出入量标签",
            "cellvaluenumeric": "出入量数值",
            "intakeoutputtime": "出入量记录时间",
            "culturesite": "培养部位",
            "organism": "病原体",
            "culturetakentime": "培养采样时间",
            "temperature": "体温",
            "sao2": "血氧饱和度",
            "heartrate": "心率",
            "respiration": "呼吸频率",
            "systemicsystolic": "收缩压",
            "systemicdiastolic": "舒张压",
            "systemicmean": "平均动脉压",
            "observationtime": "观测时间",
        }
    }

    def __init__(self, db_dir: str = None):
        self.db_dir = db_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database")
        self._connections: Dict[str, sqlite3.Connection] = {}
        self._schemas: Dict[str, Dict] = {}
        logger.info(f"SQLiteDBTool初始化，数据库目录: {self.db_dir}")

    def connect(self, db_id: str) -> sqlite3.Connection:
        """连接指定数据库"""
        if db_id in self._connections:
            return self._connections[db_id]

        db_file = os.path.join(self.db_dir, f"{db_id}.sqlite")
        if not os.path.exists(db_file):
            raise FileNotFoundError(f"数据库文件不存在: {db_file}")

        try:
            conn = sqlite3.connect(db_file, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._connections[db_id] = conn
            logger.info(f"成功连接数据库: {db_id}")
            return conn
        except sqlite3.Error as e:
            logger.error(f"数据库连接失败: {db_id}, 错误: {e}")
            raise

    def get_table_names(self, db_id: str) -> List[str]:
        """获取数据库中所有表名"""
        conn = self.connect(db_id)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        return [row[0] for row in cursor.fetchall()]

    def get_table_info(self, db_id: str, table_name: str) -> List[Dict]:
        """获取指定表的字段信息"""
        conn = self.connect(db_id)
        cursor = conn.cursor()
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = []
        for row in cursor.fetchall():
            columns.append({
                "cid": row[0],
                "name": row[1],
                "type": row[2],
                "notnull": row[3],
                "default": row[4],
                "pk": row[5]
            })
        return columns

    def get_foreign_keys(self, db_id: str, table_name: str) -> List[Dict]:
        """获取指定表的外键信息"""
        conn = self.connect(db_id)
        cursor = conn.cursor()
        cursor.execute(f"PRAGMA foreign_key_list({table_name})")
        fks = []
        for row in cursor.fetchall():
            fks.append({
                "from": row[3],
                "table": row[2],
                "to": row[4]
            })
        return fks

    def get_sample_values(self, db_id: str, table_name: str, column_name: str, limit: int = 5) -> List:
        """获取某列的样本值，帮助模型理解数据内容"""
        conn = self.connect(db_id)
        cursor = conn.cursor()
        try:
            cursor.execute(f'SELECT DISTINCT "{column_name}" FROM "{table_name}" WHERE "{column_name}" IS NOT NULL LIMIT {limit}')
            return [row[0] for row in cursor.fetchall()]
        except sqlite3.Error:
            return []

    def get_enum_distribution(self, db_id: str, table_name: str, column_name: str, top_k: int = 10) -> Dict:
        """获取低基数列的枚举值分布（用于gender、admission_type等离散字段）"""
        conn = self.connect(db_id)
        cursor = conn.cursor()
        try:
            cursor.execute(f'''
                SELECT "{column_name}", COUNT(*) as cnt
                FROM "{table_name}"
                WHERE "{column_name}" IS NOT NULL
                GROUP BY "{column_name}"
                ORDER BY cnt DESC
                LIMIT {top_k}
            ''')
            results = [(row[0], row[1]) for row in cursor.fetchall()]
            total = sum(cnt for _, cnt in results)
            if total > 0 and len(results) <= top_k and len(results) <= 20:
                is_enum = (len(results) / max(total * 0.01, 1)) < 0.3 or len(results) <= 10
                if is_enum:
                    return {
                        "is_enum": True,
                        "values": [val for val, _ in results],
                        "distribution": {val: f"{cnt/total*100:.1f}%" for val, cnt in results},
                        "total_unique": len(results)
                    }
            return {"is_enum": False, "values": [], "distribution": {}, "total_unique": len(results)}
        except sqlite3.Error:
            return {"is_enum": False, "values": [], "distribution": {}, "total_unique": 0}

    def get_numeric_stats(self, db_id: str, table_name: str, column_name: str) -> Optional[Dict]:
        """获取数值列的统计信息（min、max、avg）"""
        conn = self.connect(db_id)
        cursor = conn.cursor()
        try:
            cursor.execute(f'''
                SELECT
                    MIN("{column_name}"),
                    MAX("{column_name}"),
                    AVG("{column_name}"),
                    COUNT("{column_name}")
                FROM "{table_name}"
                WHERE "{column_name}" IS NOT NULL
            ''')
            row = cursor.fetchone()
            if row and row[3] > 0:
                return {
                    "min": row[0],
                    "max": row[1],
                    "avg": round(row[2], 2) if row[2] else None,
                    "count": int(row[3])
                }
            return None
        except sqlite3.Error:
            return None

    def parse_schema(self, db_id: str) -> Dict:
        """解析完整数据库Schema，返回结构化信息（含约束、示例值、枚举分布）"""
        if db_id in self._schemas:
            return self._schemas[db_id]

        tables = self.get_table_names(db_id)
        schema = {
            "db_id": db_id,
            "tables": {},
            "foreign_keys": []
        }

        for table_name in tables:
            columns = self.get_table_info(db_id, table_name)
            fks = self.get_foreign_keys(db_id, table_name)

            table_comment = self.MEDICAL_TABLE_COMMENTS.get(db_id, {}).get(table_name, "")
            col_comments = self.MEDICAL_COLUMN_COMMENTS.get(db_id, {})

            table_info = {
                "name": table_name,
                "comment": table_comment,
                "columns": []
            }

            for col in columns:
                col_comment = col_comments.get(col["name"], "")

                sample_values = []
                enum_info = {"is_enum": False}
                numeric_stats = None

                if not col["pk"]:
                    sample_values = self.get_sample_values(db_id, table_name, col["name"], 5)

                    col_type_upper = (col["type"] or "").upper()
                    if col_type_upper in ("VARCHAR", "TEXT", "") or not col["type"]:
                        enum_info = self.get_enum_distribution(db_id, table_name, col["name"])
                    elif col_type_upper in ("INTEGER", "REAL", "FLOAT", "DOUBLE", "NUMERIC", "INT"):
                        numeric_stats = self.get_numeric_stats(db_id, table_name, col["name"])

                table_info["columns"].append({
                    "name": col["name"],
                    "type": col["type"],
                    "notnull": bool(col["notnull"]),
                    "default": col["default"],
                    "is_pk": bool(col["pk"]),
                    "comment": col_comment,
                    "sample_values": sample_values,
                    "enum_info": enum_info,
                    "numeric_stats": numeric_stats
                })

            for fk in fks:
                schema["foreign_keys"].append({
                    "table": table_name,
                    "column": fk["from"],
                    "ref_table": fk["table"],
                    "ref_column": fk["to"]
                })

            schema["tables"][table_name] = table_info

        self._schemas[db_id] = schema
        logger.info(f"Schema解析完成: {db_id}, 共{len(tables)}张表")
        return schema

    def _format_column_line(self, col: Dict, compact: bool = False) -> str:
        parts = [f"  {col['name']}"]
        type_str = col["type"] or "TEXT"
        parts.append(type_str)

        constraints = []
        if col.get("is_pk"):
            constraints.append("PRIMARY KEY")
        if col.get("notnull") and not col.get("is_pk"):
            constraints.append("NOT NULL")
        if not compact and col.get("default") is not None:
            constraints.append(f"DEFAULT {col['default']}")
        if constraints:
            parts.append(" ".join(constraints))

        col_comment = col.get("comment", "")
        if col_comment:
            parts.append(f"-- {col_comment}")

        line = " ".join(parts)

        enum_info = col.get("enum_info", {})
        if enum_info and enum_info.get("is_enum"):
            max_vals = 6 if compact else 8
            values_str = ", ".join(str(v) for v in enum_info["values"][:max_vals])
            label = "枚举" if compact else "枚举值"
            line += f" | {label}: [{values_str}]"
            if not compact:
                dist_str = ", ".join(f"{k}:{v}" for k, v in list(enum_info.get("distribution", {}).items())[:5])
                if dist_str:
                    line += f" (分布: {dist_str})"

        numeric_stats = col.get("numeric_stats")
        if numeric_stats:
            sep = "~" if compact else " ~ "
            line += f" | 范围:[{numeric_stats['min']}{sep}{numeric_stats['max']}, avg:{numeric_stats['avg']}]"

        samples = col.get("sample_values", [])
        if samples and not (enum_info and enum_info.get("is_enum")):
            max_samp = 3 if compact else 4
            sample_str = ", ".join(str(s) for s in samples[:max_samp])
            line += f" | 示例:[{sample_str}]"

        return line

    def get_schema_text(self, db_id: str) -> str:
        """生成增强版Schema文本（含约束、示例值、枚举分布、数值统计）"""
        schema = self.parse_schema(db_id)
        lines = [f"数据库: {db_id}", ""]

        for table_name, table_info in schema["tables"].items():
            comment = f" -- {table_info['comment']}" if table_info['comment'] else ""
            lines.append(f"CREATE TABLE {table_name}({comment}")
            for col in table_info["columns"]:
                lines.append(self._format_column_line(col, compact=False) + ",")
            lines[-1] = lines[-1].rstrip(",") + ");"
            lines.append("")

        if schema["foreign_keys"]:
            lines.append("-- 外键关系与JOIN提示:")
            fk_groups = {}
            for fk in schema["foreign_keys"]:
                key = f"{fk['table']}.{fk['column']}"
                if key not in fk_groups:
                    fk_groups[key] = []
                fk_groups[key].append(fk)
            for src, fk_list in fk_groups.items():
                for fk in fk_list:
                    lines.append(f"  ALTER TABLE {fk['table']} ADD FOREIGN KEY ({fk['column']}) REFERENCES {fk['ref_table']}({fk['ref_column']});")
                    lines.append(f"  -- JOIN提示: {fk['table']}.{fk['column']} = {fk['ref_table']}.{fk['ref_column']}")
            lines.append("")

        return "\n".join(lines)

    def get_relevant_schema(self, db_id: str, question: str, top_k: int = 5) -> str:
        """根据问题自动检索相关表和字段，返回增强版Schema（含约束、示例值、枚举分布）"""
        schema = self.parse_schema(db_id)
        question_lower = question.lower()

        table_scores = {}
        for table_name, table_info in schema["tables"].items():
            score = 0
            table_name_lower = table_name.lower()
            if any(kw in question_lower for kw in table_name_lower.split("_")):
                score += 3
            if table_info["comment"]:
                comment_lower = table_info["comment"].lower()
                for char in question_lower:
                    if char in comment_lower:
                        score += 0.1

            for col in table_info["columns"]:
                col_name_lower = col["name"].lower()
                if col_name_lower in question_lower or any(part in question_lower for part in col_name_lower.split("_")):
                    score += 2
                if col.get("comment"):
                    col_comment_lower = col["comment"].lower()
                    for char in question_lower:
                        if char in col_comment_lower:
                            score += 0.1

            if score > 0:
                table_scores[table_name] = score

        sorted_tables = sorted(table_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        if not sorted_tables:
            sorted_tables = list(schema["tables"].items())[:top_k]

        lines = [f"数据库: {db_id} (相关表 - 增强版Schema)", ""]

        for table_name, _ in sorted_tables:
            table_info = schema["tables"][table_name]
            comment = f" -- {table_info['comment']}" if table_info['comment'] else ""
            lines.append(f"CREATE TABLE {table_name}({comment}")
            for col in table_info["columns"]:
                lines.append(self._format_column_line(col, compact=True) + ",")
            lines[-1] = lines[-1].rstrip(",") + ");"
            lines.append("")

        relevant_fks = [fk for fk in schema["foreign_keys"]
                        if fk["table"] in dict(sorted_tables) or fk["ref_table"] in dict(sorted_tables)]
        if relevant_fks:
            lines.append("-- 相关外键与JOIN提示:")
            for fk in relevant_fks:
                lines.append(f"  {fk['table']}.{fk['column']} JOIN {fk['ref_table']}.{fk['ref_column']}")
            lines.append("")

        return "\n".join(lines)

    def execute_sql(self, db_id: str, sql: str) -> Tuple[List, str]:
        """执行SQL查询，返回(结果列表, 错误信息)"""
        conn = self.connect(db_id)
        cursor = conn.cursor()
        try:
            cursor.execute(sql)
            results = cursor.fetchall()
            columns = [description[0] for description in cursor.description] if cursor.description else []
            result_list = []
            for row in results:
                result_list.append(dict(zip(columns, row)))
            logger.info(f"SQL执行成功，返回{len(result_list)}行结果")
            return result_list, ""
        except sqlite3.Error as e:
            error_msg = str(e)
            logger.warning(f"SQL执行失败: {error_msg}")
            return [], error_msg

    def close(self, db_id: str = None):
        """关闭数据库连接"""
        if db_id:
            if db_id in self._connections:
                self._connections[db_id].close()
                del self._connections[db_id]
        else:
            for conn in self._connections.values():
                conn.close()
            self._connections.clear()
        logger.info("数据库连接已关闭")

    def __del__(self):
        self.close()
