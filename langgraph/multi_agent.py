from langgraph.graph import StateGraph
from typing import TypedDict
from langchain_groq import ChatGroq
import dotenv
from pydantic import BaseModel, Field

dotenv.load_dotenv()

# Init LLM
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)

class Router(BaseModel):
    role: str = Field(
        ..., 
        description="Classify the user request. Return exactly one of: 'ride_hailing_call', 'restaurant_order', 'groceries', 'default_handler'."
    )

llm_router = llm.bind_tools([Router])

class RouterState(TypedDict):
    user_input: str
    task_type: str
    output: str

def router_node(state: RouterState) -> RouterState:
    response = llm_router.invoke(state['user_input'])
    if response.tool_calls:
        tool_call = response.tool_calls[0]['args']['role']
        return {**state, "task_type": tool_call}
    else:
        return {**state, "task_type": "default_handler"}

def router(state: RouterState) -> str:
    return state['task_type']

# ----- Ride hailing -----
def ride_hailing_node(state: RouterState) -> RouterState:
    prompt = f"""
    Bạn là một trợ lý đặt xe. Hãy trích xuất các thông tin:

    - Điểm đón
    - Điểm đến
    - Loại xe (nếu có)
    - Yêu cầu đặc biệt
    - Thời gian mong muốn

    Yêu cầu người dùng: "{state['user_input']}"
    """
    response = llm.invoke(prompt)
    return {**state, "task_type": "ride_hailing_call", "output": response.content.strip()}

# ----- Restaurant order -----
def restaurant_order_node(state: RouterState) -> RouterState:
    prompt = f"""
    Bạn là một trợ lý đặt món ăn. Hãy phân tích yêu cầu và trích xuất:

    - Món ăn
    - Số lượng
    - Yêu cầu đặc biệt / ăn kiêng
    - Giao hàng hay mang đi
    - Thời gian mong muốn

    Yêu cầu người dùng: "{state['user_input']}"
    """
    response = llm.invoke(prompt)
    return {**state, "task_type": "restaurant_order", "output": response.content.strip()}

# ----- Groceries -----
def groceries_node(state: RouterState) -> RouterState:
    prompt = f"""
    Bạn là một trợ lý mua sắm tạp hóa. Hãy phân tích yêu cầu và tổ chức thông tin:

    - Danh sách món cần mua + số lượng
    - Thương hiệu ưa thích (nếu có)
    - Cửa hàng
    - Ngân sách
    - Địa chỉ giao, thời gian, hướng dẫn
    - Yêu cầu đặc biệt (hết hàng, bảo quản...)

    Yêu cầu người dùng: "{state['user_input']}"
    """
    response = llm.invoke(prompt)
    return {**state, "task_type": "groceries", "output": response.content.strip()}

# ----- Default handler -----
def default_handler_node(state: RouterState) -> RouterState:
    prompt = f"""
    Tôi không thể phân loại yêu cầu của bạn: "{state['user_input']}"

    Tôi hỗ trợ được:
    - Gọi xe
    - Đặt món ăn
    - Mua sắm tạp hóa

    Vui lòng viết lại hoặc tôi sẽ kết nối bạn với hỗ trợ viên.
    """
    response = llm.invoke(prompt)
    return {**state, "task_type": "default_handler", "output": response.content.strip()}

# Build workflow
workflow = StateGraph(RouterState)
workflow.add_node("ride_hailing_call", ride_hailing_node)
workflow.add_node("restaurant_order", restaurant_order_node)
workflow.add_node("groceries", groceries_node)
workflow.add_node("default_handler", default_handler_node)
workflow.add_node("router", router_node)

workflow.set_entry_point("router")
workflow.add_conditional_edges(
    "router", router,
    {
        "groceries": "groceries",
        "restaurant_order": "restaurant_order",
        "ride_hailing_call": "ride_hailing_call",
        "default_handler": "default_handler"
    }
)

workflow.set_finish_point("ride_hailing_call")
workflow.set_finish_point("restaurant_order")
workflow.set_finish_point("groceries")

app = workflow.compile()

# Test
test_cases = [
    {"user_input": "Tôi cần xe từ trung tâm ra sân bay lúc 3 giờ chiều"},
    {"user_input": "Tôi muốn đặt 2 pizza hải sản cỡ lớn"},
    {"user_input": "Tôi cần mua sữa, trứng, bánh mì"},
    {"user_input": "Thời tiết hôm nay thế nào?"}, # default
]

for tc in test_cases:
    result = app.invoke(tc)
    print(f"Yêu cầu: {tc['user_input']}")
    print(f"Loại tác vụ: {result['task_type']}")
    print(f"Kết quả:\n{result['output']}")
    print("--------------------------------------------------")
