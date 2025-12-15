import sqlite3
from typing import List, Any


class DatabaseManager:
    def __init__(self, db_path: str = "database.db"):
        self.db_path = db_path

    def get_schema(self) -> str:
        """Lấy schema (thông tin cấu trúc các bảng trong database)."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Lấy danh sách tất cả các bảng
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()

            schema_info = []
            for (table_name,) in tables:
                # Lấy thông tin các cột trong từng bảng
                cursor.execute(f"PRAGMA table_info({table_name});")
                columns = cursor.fetchall()
                schema_info.append({
                    "table": table_name,
                    "columns": [
                        {"cid": c[0], "name": c[1], "type": c[2], "notnull": c[3], "default_value": c[4], "pk": c[5]}
                        for c in columns
                    ]
                })

            conn.close()
            return schema_info

        except sqlite3.Error as e:
            raise Exception(f"Lỗi khi lấy schema: {str(e)}")

    def execute_query(self, query: str) -> List[Any]:
        """Thực thi câu truy vấn SQL trên SQLite local và trả về kết quả."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(query)

            # Nếu là SELECT, trả về kết quả
            if query.strip().lower().startswith("select"):
                results = cursor.fetchall()
                columns = [desc[0] for desc in cursor.description]
                conn.close()
                return {"columns": columns, "rows": results}
            else:
                # Nếu là INSERT/UPDATE/DELETE thì commit thay đổi
                conn.commit()
                affected = cursor.rowcount
                conn.close()
                return {"affected_rows": affected}

        except sqlite3.Error as e:
            raise Exception(f"Lỗi khi thực thi query: {str(e)}")
