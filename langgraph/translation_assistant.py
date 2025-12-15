from langgraph.graph import StateGraph,START,END
from typing import TypedDict
from langchain_groq import ChatGroq
import dotenv
import os
dotenv.load_dotenv()
llm =ChatGroq(model="llama-3.1-8b-instant")

class State(TypedDict):
    text: str
    french: str
    spanish: str
    japanese: str
    combined_output: str

def translate_vn(state: State) -> dict:
    response = llm.invoke(f"Translate the following text to VietNamese:\n\n{state['text']}")
    return {"french": response.content.strip()}
def translate_spanish(state: State) -> dict:
    response = llm.invoke(f"Translate the following text to Spanish:\n\n{state['text']}")
    return {"spanish": response.content.strip()}
def translate_japanese(state: State) -> dict:
    response = llm.invoke(f"Translate the following text to Japanese:\n\n{state['text']}")
    return {"japanese": response.content.strip()}
def aggregator(state: State) -> dict:
    combined = f"Original Text: {state['text']}\n\n"
    combined += f"VietNam: {state['french']}\n\n"
    combined += f"Spanish: {state['spanish']}\n\n"
    combined += f"Japanese: {state['japanese']}\n"
    return {"combined_output": combined}


graph = StateGraph(State)
graph.add_node("translate_vn", translate_vn)
graph.add_node("translate_spanish", translate_spanish)
graph.add_node("translate_japanese", translate_japanese)
graph.add_node("aggregator", aggregator)
graph.add_edge(START, "translate_vn")
graph.add_edge(START, "translate_spanish")
graph.add_edge(START, "translate_japanese")
graph.add_edge("translate_vn", "aggregator")
graph.add_edge("translate_spanish", "aggregator")
graph.add_edge("translate_japanese", "aggregator")
graph.add_edge("aggregator", END)
app = graph.compile()#tạo ứng dụng runnable từ graph.
input_text = {
        "text": "Good morning! I hope you have a wonderful day."
}

result = app.invoke(input_text)
print(result["combined_output"])