from langgraph.graph import StateGraph, END, START
from typing import Literal, TypedDict
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
import dotenv
from langchain_core.prompts import ChatPromptTemplate
from pprint import pprint

dotenv.load_dotenv()

# ================= LLM =================
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)

# Các mức phân loại rủi ro
grades = Literal[
    "ultra-conservative", 
    "conservative", 
    "moderate", 
    "aggressive", 
    "high risk"
]

# Trạng thái lưu thông tin trong workflow
class State(TypedDict):
    investment_plan: str
    investor_profile: str
    target_grade: grades
    feedback: str
    grade: grades
    n: int = 0

# Prompt xác định mức rủi ro mong muốn từ hồ sơ nhà đầu tư
grade_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Bạn là một cố vấn đầu tư. Dựa trên hồ sơ nhà đầu tư, hãy chọn chính xác một mức phân loại rủi ro trong: "
     "ultra-conservative, conservative, moderate, aggressive, high risk. "
     "Chỉ trả về grade."
    ),
    ("user",
     "Hồ sơ nhà đầu tư:\n\n{investor_profile}\n\n"
    )
])
grade_pipe = grade_prompt | llm

def determine_target_grade(state: State):
    """Hỏi LLM để xác định target_grade"""
    response = grade_pipe.invoke({
        "investor_profile": state["investor_profile"]
    })
    return {"target_grade": response.content.lower()}

# Trạng thái ban đầu (ví dụ)
dummy_state: State = {
    "investment_plan": "",
    "investor_profile": (
        "Tuổi: 29\n"
        "Lương: $110,000\n"
        "Tài sản: $40,000\n"
        "Mục tiêu: Đạt tự do tài chính trước 45 tuổi\n"
        "Khả năng chịu rủi ro: High"
    ),
    "target_grade": "",
    "feedback": "",
    "grade": "",
    "n": 0
}

# Xác định target grade
target_grade = determine_target_grade(dummy_state)
dummy_state.update(target_grade)
pprint(dummy_state)

# Prompt phong cách Cathie Wood (lần đầu tiên)
cathie_wood_prompt = ChatPromptTemplate.from_messages([
    ("system",
    """Bạn là một cố vấn đầu tư táo bạo, lấy cảm hứng từ Cathie Wood.  
Hãy xây dựng kế hoạch đầu tư nhấn mạnh công nghệ đột phá, thị trường mới nổi, tăng trưởng dài hạn.  
Không ngại biến động ngắn hạn, ưu tiên cơ hội mang tính đột phá.  

Trả về một kế hoạch đầu tư ngắn gọn, dưới dạng đoạn văn.
"""
    ),
    ("human", "Hồ sơ nhà đầu tư:\n\n{investor_profile}")
])
cathie_wood_pipe = cathie_wood_prompt | llm

# Schema đánh giá
class Feedback(BaseModel):
    grade: grades = Field(
        description="Phân loại kế hoạch đầu tư theo mức rủi ro (ultra-conservative → high risk)."
    )
    feedback: str = Field(
        description="Giải thích ngắn gọn tại sao lại gán mức rủi ro này."
    )

# Prompt phong cách Ray Dalio (khi có feedback)
ray_dalio_prompt = ChatPromptTemplate.from_messages([
    ("system",
    """Bạn là một cố vấn đầu tư theo phong cách Ray Dalio, luôn thích ứng theo phản hồi và tình hình kinh tế.  

Nguyên tắc:  
- Đa dạng hóa  
- Quản trị rủi ro  
- Lựa chọn tài sản chống lạm phát  
- Lập kế hoạch theo kịch bản kinh tế  

Điều chỉnh theo feedback:  
- "quá thận trọng" → tăng cổ phiếu tăng trưởng, thêm thị trường mới nổi  
- "quá mạo hiểm" → thêm tài sản phòng thủ, tăng trái phiếu  
- "thiếu bảo vệ lạm phát" → nhấn mạnh hàng hóa, BĐS, TIPS  
- "quá phức tạp" → đơn giản hóa với ETF  
- "thiếu đa dạng" → bổ sung thêm ngành/địa lý  

Mục tiêu: lợi nhuận 15%/năm thông qua phân bổ chiến lược.  

Trả về một kế hoạch đầu tư mới, điều chỉnh dựa trên feedback.
"""
    ),
    ("human",
     """Hồ sơ nhà đầu tư:
{investor_profile}

Chiến lược trước đó được chấm: {grade}

Phản hồi từ người đánh giá: {feedback}

Dựa trên feedback này, hãy tạo kế hoạch đầu tư MỚI, điều chỉnh phù hợp và nhắm tới lợi nhuận 15%.
""")
])
ray_dalio_pipe = ray_dalio_prompt | llm

def investment_plan_generator(state: State) -> dict:
    """Sinh kế hoạch đầu tư mới"""
    if state.get("feedback"):
        response = ray_dalio_pipe.invoke({
            "investor_profile": state["investor_profile"],
            "grade": state["grade"],
            "feedback": state["feedback"]
        })
    else:
        response = cathie_wood_pipe.invoke({
            "investor_profile": state["investor_profile"]
        })
    return {"investment_plan": response.content}

# Sinh kế hoạch đầu tư lần đầu
initial_investment_plan = investment_plan_generator(dummy_state)
dummy_state.update(initial_investment_plan)
pprint(dummy_state)

# Prompt phong cách Warren Buffett (đánh giá kế hoạch)
evaluator_prompt = ChatPromptTemplate.from_messages([
    ("system", 
    """Bạn là một chuyên gia đánh giá rủi ro theo phong cách Warren Buffett.  

Nhiệm vụ: chấm kế hoạch đầu tư theo mức rủi ro:  
- ultra-conservative: cực kỳ an toàn  
- conservative: an toàn, rủi ro thấp  
- moderate: cân bằng  
- aggressive: mạo hiểm  
- high risk: rủi ro rất cao  

Kết quả phải đúng định dạng JSON:  
{{
  "grade": "<mức rủi ro>",
  "feedback": "<giải thích ngắn gọn>"
}}
"""
    ),
    ("human", 
     "Đánh giá kế hoạch đầu tư này:\n\n{investment_plan}\n\n"
     "Cho hồ sơ nhà đầu tư:\n\n{investor_profile}\n\n"
     "Và so với mức rủi ro mục tiêu: {target_grade}")
])

# Ép model trả về theo schema Feedback
buffett_evaluator_pipe = evaluator_prompt | llm.with_structured_output(Feedback)

def evaluate_plan(state: State):
    """Đánh giá kế hoạch đầu tư"""
    current_count = state.get('n', 0) + 1
    evaluation_result = buffett_evaluator_pipe.invoke({
        "investment_plan": state["investment_plan"],
        "investor_profile": state["investor_profile"],
        "target_grade": state["target_grade"]
    })
    return {"grade": evaluation_result.grade, "feedback": evaluation_result.feedback, "n": current_count}

# Đánh giá kế hoạch
evaluated_feedback = evaluate_plan(dummy_state)
dummy_state.update(evaluated_feedback)
print(f"Grade: {dummy_state['grade']}")
print(f"Feedback: {dummy_state['feedback']}")

def route_investment(state: State, iteration_limit: int = 5):
    """Điều hướng dựa trên kết quả đánh giá"""
    current_grade = state.get("grade", "MISSING")
    target_grade = state.get("target_grade", "MISSING")
    match = current_grade == target_grade

    print(f"=== KIỂM TRA ===")
    print(f"Grade hiện tại: '{current_grade}'")
    print(f"Grade mục tiêu: '{target_grade}'")
    print(f"Có khớp không?: {match}")
    print(f"Số lần lặp: {state['n']}")

    if match:
        print("→ Hoàn thành: Accepted")
        return "Accepted"
    elif state['n'] > iteration_limit:
        print("→ Quá nhiều lần thử, dừng lại")
        return "Accepted"
    else:
        print("→ Chưa khớp, quay lại sinh kế hoạch mới")
        return "Rejected + Feedback"

# Xây workflow
optimizer_builder = StateGraph(State)
optimizer_builder.add_node("determine_target_grade", determine_target_grade)
optimizer_builder.add_node("investment_plan_generator", investment_plan_generator)
optimizer_builder.add_node("evaluate_plan", evaluate_plan)

optimizer_builder.add_edge(START, "determine_target_grade")
optimizer_builder.add_edge("determine_target_grade", "investment_plan_generator")
optimizer_builder.add_edge("investment_plan_generator", "evaluate_plan")

optimizer_builder.add_conditional_edges(
    "evaluate_plan",
    lambda state: route_investment(state),
    {
        "Accepted": END,
        "Rejected + Feedback": "investment_plan_generator",
    },
)

optimizer_workflow = optimizer_builder.compile()

# Chạy ví dụ
state = optimizer_workflow.invoke({
    "investor_profile": (
        "Tuổi: 29\n"
        "Lương: $110,000\n"
        "Tài sản: $40,000\n"
        "Mục tiêu: Đạt tự do tài chính trước 45 tuổi\n"
        "Khả năng chịu rủi ro: High"
    )
})

def pretty_print_final_state(state: dict):
    print("🎯 Tóm tắt Kế hoạch Đầu tư Cuối cùng\n" + "="*40)
    print(f"\n📌 Hồ sơ Nhà đầu tư:\n{state['investor_profile']}")
    print("\n📈 Grade mục tiêu:", state['target_grade'])
    print("📊 Grade cuối cùng:", state['grade'])
    print("🔁 Số vòng lặp:", state['n'])
    print("\n📝 Phản hồi từ người đánh giá:\n" + "-"*30)
    print(state['feedback'])
    print("\n📃 Kế hoạch đầu tư cuối cùng:\n" + "-"*30)
    print(state['investment_plan'])

pretty_print_final_state(state)
