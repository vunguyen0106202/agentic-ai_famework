import os
from crewai import LLM, Agent, Task, Crew, Process
from crewai_tools import PDFSearchTool, DirectoryReadTool, FileReadTool
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import json
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()

llm = LLM(
    model="groq/llama-3.1-8b-instant", 
    api_key=os.getenv("GROQ_API_KEY")
)

pdf_tool = PDFSearchTool(
    
    config=dict(
        embedder=dict(
            provider="huggingface",
            config=dict(
                model="sentence-transformers/all-MiniLM-L6-v2"
            )
        )
    )
)
directory_tool = DirectoryReadTool(directory='./tender_docs')  # Folder chứa PDF hồ sơ thầu
file_tool = FileReadTool()

# agent phân tích list thông tin thầu
tender_analyzer = Agent(
    role='Chuyên gia phân tích hồ sơ thầu',
    goal='Trích xuất và phân tích thông tin từ các file PDF hồ sơ thầu',
    backstory="""Bạn là chuyên gia với 10 năm kinh nghiệm phân tích hồ sơ đấu thầu tại Việt Nam. 
    Bạn hiểu rõ cấu trúc hồ sơ thầu và có thể trích xuất chính xác các thông tin quan trọng.""",
    verbose=True,
    allow_delegation=False,
    tools=[directory_tool, pdf_tool, file_tool],
    llm=llm
)

# agent đánh giá năng lực công ty 
capability_analyzer = Agent(
    role='Chuyên gia đánh giá năng lực doanh nghiệp',
    goal='Phân tích năng lực công ty từ hồ sơ năng lực',
    backstory="""Bạn là chuyên gia đánh giá năng lực doanh nghiệp với kinh nghiệm 8 năm. 
    Bạn có thể đọc hiểu và phân tích năng lực tài chính, kỹ thuật, nhân sự của công ty.""",
    verbose=True,
    allow_delegation=False,
    tools=[pdf_tool, file_tool],
    llm=llm
)

# agent so sánh cơ hội thầu
matching_agent = Agent(
    role='Chuyên gia so sánh và xếp hạng cơ hội thầu',
    goal='So sánh năng lực công ty với yêu cầu dự án và xếp hạng độ phù hợp',
    backstory="""Bạn là chuyên gia phân tích với khả năng so sánh và đánh giá độ phù hợp giữa 
    năng lực công ty và yêu cầu dự án. Bạn có thể đưa ra điểm số và ranking chính xác.""",
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# agent chuẩn bị hồ sơ thầu
bid_prep_agent = Agent(
    role='Chuyên gia chuẩn bị hồ sơ dự thầu',
    goal='Tạo outline và khuyến nghị cho việc chuẩn bị hồ sơ dự thầu',
    backstory="""Bạn là chuyên gia chuẩn bị hồ sơ thầu với 12 năm kinh nghiệm. 
    Bạn biết cách tối ưu hóa hồ sơ để tăng tỷ lệ thắng thầu.""",
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# Task 1: Phân tích hồ sơ thầu
analyze_tenders = Task(
    description="""
    Đọc tất cả các file PDF trong folder './tender_docs' và trích xuất thông tin sau cho MỖI hồ sơ thầu:
    
    1. TÊN DỰ ÁN: Tên chính thức của dự án/gói thầu
    2. CHỦ ĐẦU TƯ: Tên tổ chức, doanh nghiệp chủ đầu tư  
    3. GIÁ TRỊ HỢP ĐỒNG: Giá trị/ngân sách dự kiến (VND)
    4. THỜI HAN NỘP: Deadline nộp hồ sơ
    5. ĐỊA ĐIỂM: Nơi triển khai dự án
    6. LOẠI CÔNG VIỆC: Lĩnh vực/ngành nghề của dự án
    7. YÊU CẦU KỸ THUẬT: Các yêu cầu kỹ thuật, chuyên môn chính
    8. YÊU CẦU PHÁP LÝ: Giấy phép, chứng chỉ cần thiết
    
    Lưu ý: Nếu thông tin không có trong file, ghi "Không rõ"
    """,
    agent=tender_analyzer,
    expected_output="""
    Danh sách JSON với thông tin chi tiết của tất cả hồ sơ thầu:
    [
      {
        "file_name": "tender_01.pdf",
        "ten_du_an": "...",
        "chu_dau_tu": "...",
        "gia_tri_hop_dong": "...",
        "thoi_han_nop": "...",
        "dia_diem": "...",
        "loai_cong_viec": "...",
        "yeu_cau_ky_thuat": "...",
        "yeu_cau_phap_ly": "..."
      }
    ]
    """
)

# Task 2: Phân tích năng lực công ty
analyze_capability = Task(
    description="""
    Đọc file năng lực công ty (company_profile.pdf) và trích xuất:
    
    1. THÔNG TIN CÔNG TY:
       - Tên công ty, địa chỉ
       - Loại hình doanh nghiệp
       - Năm thành lập
    
    2. NĂNG LỰC TÀI CHÍNH:
       - Vốn điều lệ
       - Doanh thu năm gần nhất
       - Khả năng bảo lãnh
    
    3. NĂNG LỰC KỸ THUẬT:
       - Lĩnh vực chuyên môn chính
       - Công nghệ, thiết bị
       - Đội ngũ kỹ thuật
    
    4. KINH NGHIỆM:
       - Các dự án đã thực hiện
       - Khách hàng chính
       - Quy mô dự án lớn nhất
    
    5. CHỨNG CHỈ & GIẤY PHÉP:
       - Các chứng chỉ ISO, chứng chỉ chuyên ngành
       - Giấy phép kinh doanh liên quan
    
    6. KHU VỰC HOẠT ĐỘNG:
       - Địa bàn hoạt động chính
       - Khả năng triển khai tại các tỉnh/thành
    """,
    agent=capability_analyzer,
    expected_output="""
    Profile năng lực công ty dưới dạng JSON có cấu trúc:
    {
      "thong_tin_cong_ty": {...},
      "nang_luc_tai_chinh": {...},
      "nang_luc_ky_thuat": {...},
      "kinh_nghiem": {...},
      "chung_chi_giay_phep": {...},
      "khu_vuc_hoat_dong": {...}
    }
    """
)

# Task 3: Matching và Ranking
match_opportunities = Task(
    description="""
    Dựa vào kết quả từ 2 task trước, thực hiện so sánh và xếp hạng:
    
    1. SO SÁNH TỪNG DỰ ÁN:
       - Lĩnh vực công việc có match không?
       - Quy mô tài chính có phù hợp không?
       - Yêu cầu kỹ thuật công ty có đáp ứng được không?
       - Địa điểm có trong khu vực hoạt động không?
       - Chứng chỉ pháp lý có đủ không?
    
    2. CHẤM ĐIỂM (0-100):
       - Độ phù hợp lĩnh vực: 25 điểm
       - Năng lực tài chính: 20 điểm  
       - Năng lực kỹ thuật: 25 điểm
       - Địa lý: 15 điểm
       - Pháp lý: 15 điểm
    
    3. XẾP HẠNG:
       - Sắp xếp theo điểm từ cao xuống thấp
       - Phân loại: Rất phù hợp (80-100), Phù hợp (60-79), Cần cân nhắc (40-59), Không phù hợp (<40)
    
    4. KHUYẾN NGHỊ:
       - Lý do nên/không nên tham gia
       - Điểm mạnh/yếu của công ty với dự án này
       - Cơ hội thắng thầu dự kiến
    """,
    agent=matching_agent,
    expected_output="""
    Danh sách dự án được xếp hạng theo độ phù hợp:
    [
      {
        "ten_du_an": "...",
        "diem_so": 85,
        "xep_hang": "Rất phù hợp",
        "phan_tich_chi_tiet": {
          "linh_vuc": {"diem": 23, "nhan_xet": "..."},
          "tai_chinh": {"diem": 18, "nhan_xet": "..."},
          "ky_thuat": {"diem": 24, "nhan_xet": "..."},
          "dia_ly": {"diem": 12, "nhan_xet": "..."},
          "phap_ly": {"diem": 8, "nhan_xet": "..."}
        },
        "khuyen_nghi": "...",
        "co_hoi_thang_thau": "Cao/Trung bình/Thấp"
      }
    ]
    """
)

# Task 4: Chuẩn bị hồ sơ thầu
prepare_bid_docs = Task(
    description="""
    Dựa vào TOP 3 dự án có điểm cao nhất từ task matching, tạo outline chuẩn bị hồ sơ dự thầu:
    
    1. CHECKLIST TÀI LIỆU:
       - Danh sách tài liệu bắt buộc
       - Tài liệu cần bổ sung (nếu có)
       - Tài liệu cần gia hạn/làm mới
    
    2. ĐỀ XUẤT KỸ THUẬT:
       - Phương pháp thực hiện
       - Timeline dự án
       - Đội ngũ thực hiện
       - Công nghệ/thiết bị sử dụng
    
    3. ĐỀ XUẤT TÀI CHÍNH:
       - Cấu trúc giá dự thầu
       - Chi phí chính (nhân công, vật tư, thiết bị)
       - Margin lợi nhuận đề xuất
       - Phương thức thanh toán
    
    4. QUẢN LÝ RỦI RO:
       - Các rủi ro tiềm ẩn
       - Biện pháp phòng ngừa
       - Kế hoạch contingency
    
    5. TIMELINE CHUẨN BỊ:
       - Lịch trình chuẩn bị hồ sơ
       - Deadline các công việc
       - Phân công trách nhiệm
    """,
    agent=bid_prep_agent,
    expected_output="""
    Kế hoạch chuẩn bị hồ sơ thầu chi tiết cho TOP 3 dự án:
    {
      "du_an_1": {
        "ten_du_an": "...",
        "checklist_tai_lieu": [...],
        "de_xuat_ky_thuat": {...},
        "de_xuat_tai_chinh": {...},
        "quan_ly_rui_ro": {...},
        "timeline_chuan_bi": {...}
      },
      "du_an_2": {...},
      "du_an_3": {...}
    }
    """
)

# CREW SETUP
tender_crew = Crew(
    agents=[tender_analyzer, capability_analyzer, matching_agent, bid_prep_agent],
    tasks=[analyze_tenders, analyze_capability, match_opportunities, prepare_bid_docs],
    process=Process.sequential,
    verbose=True
)

# MAIN EXECUTION
if __name__ == "__main__":
    print(" Khởi động hệ thống phân tích hồ sơ thầu...")
    try:
        # Chạy crew
        result = tender_crew.kickoff()
        
        # Lưu kết quả
        with open('tender_analysis_result.json', 'w', encoding='utf-8') as f:
            json.dump(str(result), f, ensure_ascii=False, indent=2)
        print("KẾT QUẢ PHÂN TÍCH:")
        print("="*50)
        print(result)
        
    except Exception as e:
        print(f"❌ Lỗi: {str(e)}")

