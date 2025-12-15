from autogen import ConversableAgent, GroupChat, GroupChatManager
from openai import OpenAI
import logging
import os

# Tắt log cảnh báo không cần thiết từ autogen
logging.getLogger("autogen.oai.client").setLevel(logging.ERROR)

# Khởi tạo client OpenAI (API key sẽ tự động lấy từ môi trường hoặc config)
client = OpenAI()

# Cấu hình để tắt chạy code trong Docker (tránh lỗi runtime)
code_execution_config = {"use_docker": False}

# Cấu hình mô hình LLM (cần thay bằng API key thực tế nếu dùng thật)
llm_config = {"config_list": [{"model": "gpt-4", "api_key":None}]}

# =========================
# 1. Định nghĩa các Agent
# =========================

# Agent Bệnh nhân: chỉ có nhiệm vụ mô tả triệu chứng ban đầu
patient_agent = ConversableAgent(
    name="benh_nhan", 
    system_message="Bạn là bệnh nhân, mô tả triệu chứng và đặt câu hỏi về sức khoẻ.",
    llm_config=llm_config
)

# Agent Chẩn đoán: phân tích triệu chứng và đưa ra chẩn đoán
diagnosis_agent = ConversableAgent(
    name="chan_doan", 
    system_message="Bạn là bác sĩ. Hãy phân tích triệu chứng và đưa ra chẩn đoán sơ bộ. "
                   "Chỉ cần tóm tắt những điểm chính trong một câu trả lời.",
    llm_config=llm_config
)

# Agent Dược sĩ: dựa trên chẩn đoán, gợi ý thuốc phù hợp
pharmacy_agent = ConversableAgent(
    name="duoc_si", 
    system_message="Bạn là dược sĩ. Hãy gợi ý loại thuốc phù hợp dựa trên chẩn đoán. "
                   "Chỉ trả lời một lần duy nhất.",
    llm_config=llm_config
)

# Agent Tư vấn: quyết định có cần đi khám bác sĩ không, đưa ra hướng dẫn cuối cùng
consultation_agent = ConversableAgent(
    name="tu_van", 
    system_message="Bạn là chuyên gia tư vấn. Hãy đưa ra quyết định xem người bệnh có cần đi khám trực tiếp không. "
                   "Cung cấp bước tiếp theo rõ ràng. "
                   "LƯU Ý: Kết thúc câu trả lời bằng 'KET_THUC_TU_VAN' để báo hiệu kết thúc cuộc trò chuyện.",
    llm_config=llm_config
)

# =========================
# 2. Tạo GroupChat
# =========================
# - Các agent sẽ trao đổi với nhau trong groupchat này
# - Bệnh nhân KHÔNG tham gia trực tiếp, chỉ là điểm khởi đầu
groupchat = GroupChat(
    agents=[diagnosis_agent, pharmacy_agent, consultation_agent],
    messages=[], 
    max_round=5,  # Giới hạn tối đa 5 vòng trao đổi
    speaker_selection_method="round_robin"  # Điều phối lần lượt từng agent
)

# =========================
# 3. Quản lý GroupChat
# =========================
manager = GroupChatManager(name="quan_ly", groupchat=groupchat)

# =========================
# 4. Chạy chương trình
# =========================
print("\n🤖 Chào mừng bạn đến với Hệ thống Tư vấn Sức khoẻ AI!")
trieu_chung = input("🩺 Vui lòng mô tả triệu chứng của bạn: ")

print("\n🩺 Đang phân tích triệu chứng...")

# Bệnh nhân khởi đầu cuộc trò chuyện
response = patient_agent.initiate_chat(
    manager, 
    message=f"Tôi đang cảm thấy {trieu_chung}. Bạn có thể giúp tôi không?"
)

# In ra phản hồi cuối cùng từ các agent
print("\n=== Kết quả tư vấn ===")
print(response)
