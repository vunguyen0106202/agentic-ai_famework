
from langgraph.graph import StateGraph
from typing import TypedDict
from langchain_groq import ChatGroq
import dotenv

dotenv.load_dotenv()

# Khởi tạo LLM Groq
llm = ChatGroq(model="llama-3.1-8b-instant",temperature=0.7)

# -------------------
# State (trạng thái luồng)
# -------------------
class RouterState(TypedDict):
    user_input: str
    task_type: str
    output: str

# -------------------
# Node Router: phân loại tác vụ
# -------------------
def router_node(state: RouterState) -> RouterState:
    routing_prompt = f"""
    Bạn là một bộ phân loại tác vụ.
    Nhiệm vụ: Quyết định xem người dùng muốn làm gì.
    
    - Nếu người dùng muốn tóm tắt văn bản → trả lời: summarize
    - Nếu người dùng muốn dịch sang tiếng Pháp → trả lời: translate
    
    Chỉ trả về duy nhất một từ: summarize hoặc translate.
    
    Văn bản của người dùng: "{state['user_input']}"
    """

    response = llm.invoke(routing_prompt)
    task_type = response.content.strip().lower()

    return {**state, "task_type": task_type}

def router(state: RouterState) -> str:
    return state['task_type']

# -------------------
# Node Tóm tắt
# -------------------
def summarize_node(state: RouterState) -> RouterState:
    prompt = f"Hãy tóm tắt ngắn gọn đoạn văn sau:\n\n{state['user_input']}"
    response = llm.invoke(prompt)
    return {**state, "task_type": "summarize", "output": response.content}

# -------------------
# Node Dịch sang tiếng Pháp
# -------------------
def translate_node(state: RouterState) -> RouterState:
    prompt = f"Hãy dịch đoạn văn sau sang tiếng Pháp:\n\n{state['user_input']}"
    response = llm.invoke(prompt)
    return {**state, "task_type": "translate", "output": response.content}

# -------------------
# Xây dựng workflow
# -------------------

workflow = StateGraph(RouterState)
workflow.add_node("router", router_node)
workflow.add_node("summarize", summarize_node)
workflow.add_node("translate", translate_node)

workflow.set_entry_point("router")
workflow.add_conditional_edges("router", router, {
    "summarize": "summarize",
    "translate": "translate"
})

workflow.set_finish_point("summarize")
workflow.set_finish_point("translate")

app = workflow.compile()

# -------------------
# Test
# -------------------
# Trường hợp 1: Dịch
input_text = {"user_input": "Bạn có thể dịch câu này sang tiếng Pháp: Tôi yêu lập trình?"}
result = app.invoke(input_text)
print("=== Kết quả 1 ===")
print("Tác vụ:", result['task_type'])
print("Kết quả:", result['output'])

# Trường hợp 2: Tóm tắt
# input_text = {"user_input": "Bạn có thể tóm tắt đoạn này: Tôi yêu lập trình rất nhiều, nó là điều tuyệt vời nhất. Tôi chỉ muốn lập trình suốt ngày."}
# result = app.invoke(input_text)
# print("\n=== Kết quả 2 ===")
# print("Tác vụ:", result['task_type'])
# print("Kết quả:", result['output'])
