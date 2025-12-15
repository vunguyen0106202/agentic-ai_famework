import os
from pathlib import Path

# ===== THIẾT LẬP DATABASE_URI TRƯỚC KHI IMPORT LANGGRAPH_API =====
data_dir = Path("./data")
data_dir.mkdir(exist_ok=True)
db_path = data_dir / "langgraph_checkpoints.db"
os.environ["DATABASE_URI"] = f"sqlite:///{db_path.absolute()}"
print(f"✅ Sử dụng SQLite database: {db_path.absolute()}")

# ===== BÂY GIỜ MỚI IMPORT =====
import sqlite3
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph_api.server import launch_graph_app
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable
from dotenv import load_dotenv
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64

load_dotenv()

# ==============================
# ĐỊNH NGHĨA STATE
# ==============================
class AgentState(TypedDict):
    user_input: str
    schema_info: str
    sql_query: str
    query_result: str
    final_answer: str
    error: str
    show_visualization: bool
    visualization_data: dict


# ==============================
# KHAI BÁO LLM GROQ
# ==============================
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)


# ==============================
# KẾT NỐI DATABASE
# ==============================
def get_db_connection():
    conn = sqlite3.connect("data1.db")
    return conn


# ==============================
# NODE 1: LẤY SCHEMA
# ==============================
@traceable
def get_schema(state: AgentState) -> AgentState:
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(auto_table)")
        columns = cursor.fetchall()

        schema_info = "Bảng: auto_table\nCác cột:\n"
        for col in columns:
            schema_info += f"  - {col[1]} ({col[2]})\n"

        cursor.execute("SELECT * FROM auto_table LIMIT 3")
        samples = cursor.fetchall()
        schema_info += f"\nDữ liệu mẫu (3 dòng đầu):\n{samples}"

        conn.close()
        state["schema_info"] = schema_info
        state["error"] = ""
    except Exception as e:
        state["error"] = f"Lỗi khi lấy schema: {str(e)}"
        state["schema_info"] = ""
    return state


# ==============================
# NODE 2: SINH SQL
# ==============================
@traceable
def generate_sql(state: AgentState) -> AgentState:
    if state.get("error"):
        return state
    try:
        system_prompt = f"""
        Bạn là chuyên gia SQL. Hãy tạo câu SQL truy vấn chính xác dựa trên yêu cầu người dùng.
        Thông tin bảng:
        {state['schema_info']}
        Quy tắc:
        - Chỉ trả về câu SQL, không giải thích
        - Tên bảng: auto_table
        - Syntax SQLite chuẩn
        - Không có dấu chấm phẩy cuối
        """
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Yêu cầu: {state['user_input']}")
        ]
        response = llm.invoke(messages)
        sql_query = response.content.strip()
        if sql_query.startswith("```"):
            sql_query = sql_query.split("\n", 1)[1].rsplit("```", 1)[0]
        state["sql_query"] = sql_query
    except Exception as e:
        state["error"] = f"Lỗi khi sinh SQL: {str(e)}"
        state["sql_query"] = ""
    return state


# ==============================
# NODE 3: THỰC THI SQL
# ==============================
@traceable
def execute_sql(state: AgentState) -> AgentState:
    if state.get("error"):
        return state
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(state["sql_query"])
        results = cursor.fetchall()
        column_names = [desc[0] for desc in cursor.description]
        conn.close()

        result_str = f"Cột: {column_names}\n\nKết quả ({len(results)} dòng):\n"
        for row in results[:10]:
            result_str += f"{row}\n"
        if len(results) > 10:
            result_str += f"\n... và {len(results) - 10} dòng khác"

        state["query_result"] = result_str
    except Exception as e:
        state["error"] = f"Lỗi khi thực thi SQL: {str(e)}"
        state["query_result"] = ""
    return state


# ==============================
# NODE 4: KIỂM TRA CẦN VẼ BIỂU ĐỒ KHÔNG
# ==============================
@traceable
def check_visualization(state: AgentState) -> AgentState:
    user_input = state["user_input"].lower()
    has_viz_keyword = any(k in user_input for k in ["tháng", "ngày", "downtime", "biểu đồ", "chart"])
    state["show_visualization"] = has_viz_keyword
    return state


# ==============================
# NODE 5: VẼ BIỂU ĐỒ
# ==============================
@traceable
def create_visualization(state: AgentState) -> AgentState:
    if not state.get("show_visualization", False):
        return state

    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(state["sql_query"])
        results = cursor.fetchall()
        column_names = [desc[0] for desc in cursor.description]
        conn.close()

        df = pd.DataFrame(results, columns=column_names)

        # Giả định có 2 cột thời gian
        if "Report_Time" in df.columns and "Clear_Time" in df.columns:
            df["Report_Time"] = pd.to_datetime(df["Report_Time"])
            df["Clear_Time"] = pd.to_datetime(df["Clear_Time"])
            df["Downtime_hours"] = (df["Clear_Time"] - df["Report_Time"]).dt.total_seconds() / 3600
            df["Date"] = df["Report_Time"].dt.date
            daily_downtime = df.groupby("Date")["Downtime_hours"].sum()

            plt.figure(figsize=(10, 5))
            daily_downtime.plot(kind="bar", color="steelblue")
            plt.title("Tổng thời gian downtime theo ngày")
            plt.xlabel("Ngày")
            plt.ylabel("Giờ downtime")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()

            # Encode ảnh vào base64
            buf = io.BytesIO()
            plt.savefig(buf, format="png")
            buf.seek(0)
            img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            plt.close()

            state["visualization_data"] = {"image_base64": img_base64}
    except Exception as e:
        print(f"⚠️ Lỗi khi tạo biểu đồ: {e}")
        state["visualization_data"] = {}

    return state


# ==============================
# NODE 6: SINH CÂU TRẢ LỜI
# ==============================
@traceable
def generate_answer(state: AgentState) -> AgentState:
    if state.get("error"):
        state["final_answer"] = f"❌ {state['error']}"
        return state

    try:
        system_prompt = "Bạn là trợ lý phân tích dữ liệu. Tóm tắt kết quả truy vấn một cách dễ hiểu."
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"""
            Người dùng hỏi: {state['user_input']}
            SQL đã chạy: {state['sql_query']}
            Kết quả:
            {state['query_result']}
            """)
        ]
        response = llm.invoke(messages)
        state["final_answer"] = response.content
    except Exception as e:
        state["final_answer"] = f"Kết quả truy vấn:\n{state['query_result']}"
    
    return state


# ==============================
# ROUTING: PHÂN NHÁNH SAU CHECK
# ==============================
def route_after_check(state: AgentState) -> Literal["create_visualization", "generate_answer"]:
    if state.get("show_visualization", False):
        return "create_visualization"
    return "generate_answer"


# ==============================
# BUILD GRAPH
# ==============================
def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("get_schema", get_schema)
    workflow.add_node("generate_sql", generate_sql)
    workflow.add_node("execute_sql", execute_sql)
    workflow.add_node("check_visualization", check_visualization)
    workflow.add_node("create_visualization", create_visualization)
    workflow.add_node("generate_answer", generate_answer)

    workflow.set_entry_point("get_schema")
    workflow.add_edge("get_schema", "generate_sql")
    workflow.add_edge("generate_sql", "execute_sql")
    workflow.add_edge("execute_sql", "check_visualization")

    workflow.add_conditional_edges(
        "check_visualization",
        route_after_check,
        {
            "create_visualization": "create_visualization",
            "generate_answer": "generate_answer",
        },
    )

    workflow.add_edge("create_visualization", "generate_answer")
    workflow.add_edge("generate_answer", END)

    return workflow


# ==============================
# KHỞI CHẠY LANGGRAPH UI
# ==============================
if __name__ == "__main__":
    print("🚀 Khởi động LangGraph UI...")
    print("📍 Server sẽ chạy tại: http://localhost:8123")
    print("📊 API docs tại: http://localhost:8123/docs")
    
    graph = build_graph()
    memory = MemorySaver()
    app = graph.compile(checkpointer=memory)
    
    launch_graph_app(
        app, 
        title="SQL Agent with Visualization",
        port=8123,
        host="0.0.0.0"
    )