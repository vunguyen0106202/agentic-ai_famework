
from multiprocessing.spawn import _main
from langgraph.graph import StateGraph, END, START
from typing import TypedDict
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
import dotenv

dotenv.load_dotenv()
llm = ChatGroq(model="llama-3.1-8b-instant")

class ChainState(TypedDict):
    job_description: str
    resume_summary: str
    cover_letter: str

def print_workflow_info(workflow, app=None):
    """In ra thông tin chi tiết về workflow LangGraph."""
    print("THÔNG TIN WORKFLOW")
    print("====================")
    print(f"Các node: {workflow.nodes}")
    print(f"Các cạnh: {workflow.edges}")

    try:
        finish_points = workflow.finish_points
        print(f"Điểm kết thúc: {finish_points}")
    except:
        try:
            print(f"Điểm kết thúc: {workflow._finish_point}")
        except:
            print("Không thể truy cập trực tiếp finish points")

# ----- Node 1: Tóm tắt CV -----
def generate_resume_summary(state: ChainState) -> ChainState:
    prompt = f"""
    Bạn là một trợ lý viết CV. Hãy đọc mô tả công việc dưới đây và tóm tắt các kỹ năng,
    kinh nghiệm chính mà ứng viên lý tưởng cần có, viết theo góc nhìn của một ứng viên mạnh.

    Mô tả công việc:
    {state['job_description']}
    """
    response = llm.invoke(prompt)
    return {**state, "resume_summary": response.content}

# ----- Node 2: Viết thư xin việc -----
def generate_cover_letter(state: ChainState) -> ChainState:
    prompt = f"""
    Bạn là một trợ lý viết thư xin việc. Hãy dùng phần tóm tắt CV dưới đây để viết
    một bức thư xin việc chuyên nghiệp và cá nhân hóa cho công việc sau.

    Tóm tắt CV:
    {state['resume_summary']}

    Mô tả công việc:
    {state['job_description']}
    """
    response = llm.invoke(prompt)
    return {**state, "cover_letter": response.content}

# ----- Xây dựng workflow -----
workflow = StateGraph(ChainState)
workflow.add_node("generate_resume_summary", generate_resume_summary)
workflow.add_node("generate_cover_letter", generate_cover_letter)
workflow.set_entry_point("generate_resume_summary")
workflow.add_edge("generate_resume_summary", "generate_cover_letter")
workflow.set_finish_point("generate_cover_letter")

# print_workflow_info(workflow)

app = workflow.compile()

# ----- Test -----
input_state = {
    "job_description": "Chúng tôi đang tìm kiếm một chuyên gia dữ liệu có kinh nghiệm về Machine Learning, NLP và Python. Ứng viên cần có kinh nghiệm làm việc với bigdata và đã từng triển khai mô hình vào môi trường sản xuất."
}

result = app.invoke(input_state)

print("Tóm tắt CV:\n", result['resume_summary'])
print("\nThư xin việc:\n", result['cover_letter'])
