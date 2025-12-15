from langgraph.graph import StateGraph, END, START
from typing import TypedDict, Annotated, List
from langchain_groq import ChatGroq
from langgraph.types import Send
from pydantic import BaseModel, Field
import operator
import dotenv
from langchain_core.prompts import ChatPromptTemplate

dotenv.load_dotenv()

# ================= LLM =================
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)

# ================= Schema =================
# danh sách 1 món
class Dish(BaseModel):
    name: str = Field(
        description="Tên của món ăn (ví dụ: Mì Ý Bolognese, Cà ri gà)."
    )
    ingredients: List[str] = Field(
        description="Danh sách nguyên liệu dưới dạng mảng JSON (ví dụ: [\"chuối\", \"sữa\", \"đường\"])."
    )
    location: str = Field(
        description="Ẩm thực hoặc nguồn gốc văn hóa của món ăn (ví dụ: Ý, Ấn Độ, Mexico)."
    )
#danh sách các món
class Dishes(BaseModel):
    sections: List[Dish] = Field(
        description="Danh sách các món ăn, mỗi món gồm tên, nguyên liệu, và nguồn gốc."
    )

# ================= Prompt cho Planner =================
dish_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Bạn là một trợ lý tạo danh sách nguyên liệu có cấu trúc.\n\n"
        "Người dùng muốn nấu những món sau: {meals}\n\n"
        "Với mỗi món ăn, hãy trả về:\n"
        "- tên món ăn\n"
        "- danh sách nguyên liệu dưới dạng MẢNG JSON (ví dụ: [\"chuối\", \"sữa\", \"đường\"])\n"
        "- nguồn gốc ẩm thực hoặc văn hóa của món"
    )
])

planner_pipe = dish_prompt | llm.with_structured_output(Dishes)

# ================= State =================
class State(TypedDict):
    meals: str
    sections: List[Dish]
    completed_menu: Annotated[List[str], operator.add]
    final_meal_guide: str

# ================= Orchestrator =================
def orchestrator(state: State):
    """Sinh danh sách món ăn từ input của user"""
    dish_descriptions = planner_pipe.invoke({"meals": state["meals"]})
    return {"sections": dish_descriptions.sections}

# ================= Prompt cho Chef =================
chef_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Bạn là một đầu bếp hàng đầu đến từ {location}.\n\n"
        "Hãy giới thiệu bản thân ngắn gọn và trình bày chi tiết cách nấu món: {name}.\n"
        "Câu trả lời nên bao gồm:\n"
        "- Chào hỏi với tên và nền tảng ẩm thực của bạn\n"
        "- Danh sách các bước chuẩn bị\n"
        "- Giải thích đầy đủ quá trình nấu ăn\n\n"
        "Sử dụng các nguyên liệu sau: {ingredients}."
    )
])

chef_pipe = chef_prompt | llm

# ================= WorkerState =================
class WorkerState(TypedDict):
    section: Dish
    completed_menu: Annotated[list, operator.add]

def assign_workers(state: State):
    """Gán worker cho từng món"""
    return [Send("chef_worker", {"section": s}) for s in state["sections"]]

def chef_worker(state: WorkerState):
    """Sinh hướng dẫn nấu ăn cho 1 món"""
    meal_plan = chef_pipe.invoke({
        "name": state["section"].name,
        "location": state["section"].location,
        "ingredients": state["section"].ingredients
    })
    return {"completed_menu": [meal_plan.content]}

# ================= Synthesizer =================
def synthesizer(state: State):
    """Tổng hợp báo cáo cuối cùng"""
    completed_sections = state["completed_menu"]
    completed_menu = "\n\n========================\n\n".join(completed_sections)
    return {"final_meal_guide": completed_menu}

# ================= Xây workflow =================
orchestrator_worker_builder = StateGraph(State)

orchestrator_worker_builder.add_node("orchestrator", orchestrator)
orchestrator_worker_builder.add_node("chef_worker", chef_worker)
orchestrator_worker_builder.add_node("synthesizer", synthesizer)

orchestrator_worker_builder.add_conditional_edges(
    "orchestrator", assign_workers, ["chef_worker"]
)

orchestrator_worker_builder.add_edge(START, "orchestrator")
orchestrator_worker_builder.add_edge("chef_worker", "synthesizer")
orchestrator_worker_builder.add_edge("synthesizer", END)

orchestrator_worker = orchestrator_worker_builder.compile()

# ================= Run thử =================
state = orchestrator_worker.invoke({"meals": "Gà rán, Thịt Kho, Tacos Pháp"})

# In danh sách món ăn
print("\n================= DANH SÁCH MÓN ĂN =================")
for i, section in enumerate(state["sections"], 1):
    print(f"\nMón {i}:")
    print(f"Tên món: {section.name}")
    print(f" Ẩm thực/Văn hóa: {section.location}")
    print(f" Nguyên liệu: {', '.join(section.ingredients)}")

# In hướng dẫn nấu ăn
print("\n================= HƯỚNG DẪN NẤU ĂN =================")
for i, recipe in enumerate(state["completed_menu"], 1):
    print(f"\n Hướng dẫn cho Món {i}:\n")
    print(recipe)
    print("\n--------------------------------------")

# In báo cáo tổng hợp cuối cùng
# print("\n================= BÁO CÁO TỔNG HỢP =================")
# print(state["final_meal_guide"][:2000])  # in tối đa 2000 ký tự
