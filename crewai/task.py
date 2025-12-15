from crewai import Agent, Task, Crew, Process
from crewai import LLM
from crewai_tools import PDFSearchTool, SerperDevTool
import os
from langchain_huggingface import HuggingFaceEmbeddings

import dotenv
from langchain_groq import ChatGroq

llm = LLM(
    model="groq/llama-3.1-8b-instant",  # 👈 phải thêm "groq/"
    api_key=os.getenv("GROQ_API_KEY")
)
# resp = llm.invoke("Hello, how are you?")
# print(resp.content)

# API key cho tìm kiếm web 
os.environ['SERPER_API_KEY'] = '8d084e63c606a3d02ed41eb0633d588ff4cf80ad'
web_search_tool = SerperDevTool()

# warnings.filterwarnings('ignore')

#  Công cụ tìm trong PDF 
pdf_search_tool = PDFSearchTool(
    pdf="https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/7vgNfis17dQfjHAiIKkBOg/The-Daily-Dish-FAQ.pdf",
    config=dict(
        embedder=dict(
            provider="huggingface",
            config=dict(
                model="sentence-transformers/all-MiniLM-L6-v2"
            )
        )
    )
)

#  Định nghĩa Agent 
task_centric_agent = Agent(
    role="Chuyên viên chăm sóc khách hàng",
    goal="Hỗ trợ khách hàng của nhà hàng The Daily Dish bằng cách tìm và trả lời chính xác, thân thiện.",
    backstory="""Bạn là một trợ lý AI của nhà hàng 'The Daily Dish'.
    Bạn am hiểu thực đơn, quy định, và thông tin trong file FAQ.
    Nhiệm vụ của bạn là trả lời câu hỏi khách hàng bằng tiếng Việt rõ ràng, dễ hiểu.""",
    tools=[],  # Agent không giữ tool, tool sẽ gắn cho Task
    verbose=True,
    allow_delegation=False,#Không cho Agent giao việc cho Agent khác.
    llm=llm
)

#  Các nhiệm vụ 
faq_search_task = Task(
    description="Tìm trong file FAQ thông tin liên quan đến câu hỏi khách hàng: '{customer_query}'.",
    expected_output="Một đoạn thông tin ngắn gọn, chính xác từ PDF, hoặc thông báo không tìm thấy.",
    tools=[pdf_search_tool],
    agent=task_centric_agent
)

response_drafting_task = Task(
    description="Dựa vào thông tin tìm được từ FAQ, soạn câu trả lời thân thiện và đầy đủ cho khách hàng bằng tiếng Việt: '{customer_query}'.",
    expected_output="Câu trả lời cuối cùng để gửi cho khách hàng.",
    agent=task_centric_agent,
    context=[faq_search_task]
)

# Crew (quy trình nhiều bước)
task_centric_crew = Crew(
    agents=[task_centric_agent],
    tasks=[faq_search_task, response_drafting_task],
    process=Process.sequential,
    verbose=True
)

#  Chạy chatbot 
print("\nXin chào! Tôi là trợ lý AI của The Daily Dish.")
print("Bạn muốn hỏi gì? (Gõ 'exit' để kết thúc)")

while True:
    user_input = input("\nCâu hỏi của bạn: ").strip().lower()
    if user_input == 'exit':
        print("Cảm ơn bạn đã trò chuyện. Chúc bạn một ngày tốt lành!")
        break

    if not user_input:
        print("Vui lòng nhập câu hỏi.")
        continue

    try:
        result_task_centric = task_centric_crew.kickoff(inputs={'customer_query': user_input})
        print("\n--- Trợ lý The Daily Dish ---")
        print(result_task_centric)
        print("--------------------------------")
    except Exception as e:
        print(f"Đã xảy ra lỗi: {e}")
