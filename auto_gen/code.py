import os
from autogen import ConversableAgent, GroupChat, GroupChatManager
api_key=os.getenv("GROQ_API_KEY")
# Cấu hình Groq API
config_list = [
    {
        "model": "llama-3.1-8b-instant",  
        "api_key": "",
        "base_url": "https://api.groq.com/openai/v1",
        "api_type": "openai",
        "price": [0, 0]
    }
]

# Cấu hình LLM
llm_config = {
    "config_list": config_list,
    "temperature": 0.2, 
    "timeout": 120,
}

# Agent User - Đưa ra yêu cầu
user_agent = ConversableAgent(
    name="user",
    system_message="""Bạn là người dùng cần viết Python script.
    Chỉ mô tả yêu cầu ban đầu, không tham gia vào quá trình coding.""",
    llm_config=llm_config,
    max_consecutive_auto_reply=0
)

# Agent Python Analyst - Phân tích yêu cầu
analyst_agent = ConversableAgent(
    name="python_analyst",
    system_message="""Bạn là Python Data Analyst chuyên nghiệp.

    NHIỆM VỤ:
    - Phân tích yêu cầu của người dùng
    - Xác định loại script cần viết (biểu đồ, phân tích dữ liệu, automation, v.v.)
    - Đề xuất thư viện Python phù hợp (matplotlib, pandas, seaborn, plotly)
    - Lập kế hoạch step-by-step để thực hiện
    - Chuẩn bị sample data nếu cần

    CHUYÊN MÔN:
    - Data visualization (matplotlib, seaborn, plotly)
    - Data analysis (pandas, numpy)
    - File processing (csv, excel, json)
    - Basic automation scripts

    OUTPUT: 
    - Phân tích yêu cầu chi tiết
    - Danh sách thư viện cần dùng
    - Kế hoạch thực hiện từng bước
    - Sample data structure""",
        llm_config=llm_config
)

# Agent Python Coder - Viết code
coder_agent = ConversableAgent(
    name="python_coder",
    system_message="""Bạn là Senior Python Developer chuyên viết scripts đơn giản và hiệu quả.

    CHUYÊN MÔN:
    - Data visualization: matplotlib, seaborn, plotly
    - Data processing: pandas, numpy
    - File I/O: csv, json, excel files  
    - Web scraping: requests, BeautifulSoup
    - Automation: os
    NGUYÊN TẮC VIẾT CODE:
    - Hàm viết bằng tiếng anh
    - Code đơn giản, dễ hiểu
    - Comment chi tiết từng bước
    - Handle errors cơ bản
    - Đặt tên biến/function rõ ràng
    - Code có thể chạy standalone

    OUTPUT:
    - Complete Python script
    - Requirements.txt nếu cần
    - Hướng dẫn chạy code
    - Sample data nếu cần thiết

    FOCUS: Code quality, readability, functionality""",
    llm_config=llm_config
)

# Agent Code Tester - Test và cải thiện
tester_agent = ConversableAgent(
    name="code_tester",
    system_message="""Bạn là Python Code Tester và Quality Assurance.

    TRÁCH NHIỆM:
    - Review code về syntax và logic
    - Kiểm tra potential bugs và errors
    - Test với sample data
    - Đề xuất improvements
    - Optimize performance nếu cần
    - Viết usage examples
    KIỂM TRA:
    - Syntax correctness
    - Import statements
    - Error handling
    - Code efficiency  
    - Documentation quality
    - User-friendly output

    FINAL DELIVERABLE:
    - Tested & verified code
    - Bug fixes nếu có
    KẾT THÚC: Luôn kết thúc bằng 'CODE_HOAN_THANH' khi hoàn tất.""",
    llm_config=llm_config,
    is_termination_msg=lambda msg: "CODE_HOAN_THANH" in msg.get("content", "")
)

# Tạo group chat
groupchat = GroupChat(
    agents=[analyst_agent, coder_agent, tester_agent],
    messages=[],
    max_round=5,
    speaker_selection_method="round_robin",
    allow_repeat_speaker=False
)

manager = GroupChatManager(
    name="coding_manager",
    groupchat=groupchat,
    llm_config=llm_config
)

def show_script_examples():
    """Hiển thị ví dụ các script có thể viết"""
    print("VÍ DỤ CÁC PYTHON SCRIPTS CÓ THỂ VIẾT:")
    print("-" * 60)
    
    categories = {
        "BIỂU ĐỒ & VISUALIZATION": [
            "Biểu đồ cột (bar chart) từ dữ liệu",
            "Biểu đồ tròn (pie chart)",  
            "Biểu đồ đường (line chart)",
            "Histogram phân bố dữ liệu",
            "Scatter plot tương quan",
            "Heatmap matrix"
        ],
        "DATA ANALYSIS": [
            "Phân tích file CSV", 
            "Thống kê mô tả cơ bản",
            "Tính toán trung bình, median, mode",
            "Tìm outliers trong dữ liệu",
            "Group by và aggregation",
            "Data cleaning cơ bản"
        ],
        "AUTOMATION": [
            "Đổi tên hàng loạt files",
            "Backup files tự động",
            "Download files từ URLs",
            "Gửi email tự động",
            "Schedule tasks",
            "Web scraping đơn giản"
        ],
        "UTILITIES": [
            "Calculator với GUI",
            "Password generator",
            "QR code generator", 
            "File converter (csv to excel)",
            "Image resizer",
            "Text processor"
        ]
    }
    
    for category, examples in categories.items():
        print(f"\n{category}:")
        for i, example in enumerate(examples, 1):
            print(f"   {i}. {example}")
    
    print("\n" + "-" * 60)
    print("   Hoặc mô tả script tùy chỉnh của bạn! 🚀")

def main():
    
    # show_script_examples()
    
    # Nhập yêu cầu
    print(f"\nMÔ TẢ SCRIPT PYTHON CẦN VIẾT:")
    yeu_cau = input("\n Yêu cầu của bạn: ")
    
    if not yeu_cau.strip():
        print("Vui lòng mô tả script cần viết!")
        return
    
    try:
        # Khởi tạo coding session
        response = user_agent.initiate_chat(
            manager,
            message=f"""PYTHON SCRIPT CẦN VIẾT: {yeu_cau}
            BẮT ĐẦU CODING!""",
                        silent=False #Autogen sẽ in ra quá trình hội thoại
        )
        
        
    except Exception as e:
        print(f"\n Lỗi hệ thống: {str(e)}")


if __name__ == "__main__":
    main()



    # usecase: langchain + file input + báo cáo: input "báo cáo sự cố hôm nay" + kết quả danh sách sự cố 
    # lập lịch hàng ngày báo cáo + danh sách sự cố + thời gian sự có từ ví dụ 1h-2h, 4-5h
    # rag+vectordb+llm+langgraph 
    # mở rộng: agent+ tool+ chức năng +
    # lập sinh với dữ liệu mới cứ 6h sáng chạy ra báo cáo với dữ liệu mới ví dụ: sự cố a sảy ra lúc 3h sáng....
