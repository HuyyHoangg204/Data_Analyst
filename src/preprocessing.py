import pandas as pd
import numpy as np
import os


def preprocess_data(input_path=None, output_dir=None, verbose=True):
    """
    Tiền xử lý dữ liệu bán hàng quán cà phê.
    
    Parameters:
    -----------
    input_path : str, optional
        Đường dẫn đến file CSV gốc. Mặc định: 'data/raw/dirty_cafe_sales.csv'
    output_dir : str, optional
        Thư mục lưu file output. Mặc định: 'data/processed'
    verbose : bool, optional
        In thông tin quá trình xử lý. Mặc định: True
    
    Returns:
    --------
    df : pandas.DataFrame
        DataFrame đã được xử lý
    daily_total : pandas.DataFrame
        DataFrame tổng tiền theo ngày
    """
    # Thiết lập đường dẫn mặc định
    if input_path is None:
        input_path = os.path.join('data', 'raw', 'dirty_cafe_sales.csv')
    if output_dir is None:
        output_dir = 'data/processed'
    
    # Tạo thư mục output nếu chưa có
    os.makedirs(output_dir, exist_ok=True)
    
    # Đọc dữ liệu từ file CSV
    if verbose:
        print("Đang đọc dữ liệu...")
    df = pd.read_csv(input_path)
    if verbose:
        print(f"Số dòng ban đầu: {len(df)}")
        print(f"Số cột: {len(df.columns)}")
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 1: Thay thế các giá trị lỗi phổ biến bằng NaN
    # ============================================================
    if verbose:
        print("\nBƯỚC 1: Thay thế các giá trị lỗi phổ biến bằng NaN")
        print("Dữ liệu thường có các giá trị không hợp lệ như 'UNKNOWN', 'ERROR', 'N/A', '-', hoặc chuỗi rỗng '' nên cần chuẩn hóa về NaN để xử lý sau dễ dàng")
    
    df.replace(["UNKNOWN", "ERROR", "N/A", "-", ""], np.nan, inplace=True)
    if verbose:
        print(f"\nSau khi thay thế giá trị lỗi:")
        print(df.head())
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 2: Chuyển kiểu dữ liệu số
    # ============================================================
    if verbose:
        print("\nBƯỚC 2: Chuyển kiểu dữ liệu số")
        print("Chuyển các cột 'Quantity', 'Price Per Unit', 'Total Spent' thành kiểu số (float) tránh lỗi không tính toán được")
    
    cols_to_float = ['Quantity', 'Price Per Unit', 'Total Spent']
    for col in cols_to_float:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    if verbose:
        print(f"\nSau khi chuyển đổi kiểu dữ liệu:")
        print(df.head())
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 3: Loại bỏ các dòng thiếu 2/3 giá trị định lượng
    # ============================================================
    if verbose:
        print("\nBƯỚC 3: Loại bỏ các dòng thiếu 2/3 giá trị định lượng")
        print("Nếu một dòng thiếu hơn 1 trong 3 cột quan trọng 'Quantity', 'Price Per Unit', 'Total Spent' thì không thể suy luận được giá trị còn lại = loại bỏ")
    
    df.dropna(subset=['Quantity', 'Price Per Unit', 'Total Spent'], thresh=2, inplace=True)
    if verbose:
        print(f"\nSố dòng sau khi loại bỏ: {len(df)}")
        print(df.head())
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 4: Làm sạch logic giữa 3 biến có liên hệ toán học
    # ============================================================
    if verbose:
        print("\nBƯỚC 4: Làm sạch logic giữa 3 biến có liên hệ toán học")
        print("Điền giá trị thiếu dựa vào công thức liên quan: Tổng tiền = Số lượng * Giá trên 1 đơn vị")
    
    # Điền Price Per Unit nếu thiếu
    df['Price Per Unit'] = df['Price Per Unit'].fillna(df['Total Spent'] / df['Quantity'])
    
    # Điền Total Spent nếu thiếu
    df['Total Spent'] = df['Total Spent'].fillna(df['Price Per Unit'] * df['Quantity'])
    
    # Điền Quantity nếu thiếu
    df['Quantity'] = df['Quantity'].fillna(df['Total Spent'] / df['Price Per Unit'])
    
    if verbose:
        print(f"\nSau khi điền giá trị thiếu bằng công thức:")
        print(df.head())
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 5: Chuyển đổi định dạng ngày giao dịch
    # ============================================================
    if verbose:
        print("\nBƯỚC 5: Chuyển đổi định dạng ngày giao dịch")
        print("Dữ liệu dạng chuỗi ngày cần chuyển về dạng datetime để xử lý thời gian")
    
    df['Transaction Date'] = pd.to_datetime(df['Transaction Date'], errors='coerce')
    if verbose:
        print(f"\nSau khi chuyển đổi sang datetime:")
        print(df.head())
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 6: Sắp xếp tăng dần theo ngày giao dịch
    # ============================================================
    if verbose:
        print("\nBƯỚC 6: Sắp xếp tăng dần theo ngày giao dịch")
    
    df = df.sort_values('Transaction Date')
    if verbose:
        print(f"\nSau khi sắp xếp:")
        print(df.head())
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 7: Xóa dòng bị thiếu ngày
    # ============================================================
    if verbose:
        print("\nBƯỚC 7: Xóa dòng bị thiếu ngày")
    
    df = df.dropna(subset=['Transaction Date'])
    if verbose:
        print(f"\nSố dòng sau khi xóa dòng thiếu ngày: {len(df)}")
        print(df.head())
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 8: Điền giá trị phân loại còn thiếu
    # ============================================================
    if verbose:
        print("\nBƯỚC 8: Điền giá trị phân loại còn thiếu")
        print("Một số cột dạng phân loại như 'Item', 'Payment Method', 'Location' có thể thiếu, điền bằng giá trị mặc định 'Unknown' để tránh lỗi khi mã hóa")
    
    df['Item'] = df['Item'].fillna("Unknown")
    df['Payment Method'] = df['Payment Method'].fillna("Unknown")
    df['Location'] = df['Location'].fillna("Unknown")
    
    if verbose:
        print(f"\nSau khi điền giá trị phân loại:")
        print(df.head())
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 9: Tạo cột ngày trong tuần (Weekday)
    # ============================================================
    if verbose:
        print("\nBƯỚC 9: Tạo cột ngày trong tuần (Weekday)")
        print("Việc thêm cột 'Weekday_Num' giúp mô hình nhận biết được quy luật theo thứ trong tuần (ví dụ: cuối tuần thường mua nhiều hơn)")
    
    df['Weekday_Num'] = df['Transaction Date'].dt.weekday
    if verbose:
        print(f"\nSau khi thêm cột Weekday_Num:")
        print(df.head())
        print("\n" + "="*50)
    
    # ============================================================
    # BƯỚC 10: Tính tổng tiền từng ngày (Total Spent Per Day)
    # ============================================================
    if verbose:
        print("\nBƯỚC 10: Tính tổng tiền từng ngày Total Spent Per Day")
    
    daily_total = df.groupby('Transaction Date')['Total Spent'].sum().reset_index()
    daily_total.rename(columns={'Total Spent': 'Total Spent Per Day'}, inplace=True)
    
    if verbose:
        print(f"\nTổng tiền từng ngày (5 dòng đầu):")
        print(daily_total.head())
        print("\n" + "="*50)
    
    # Gộp vào DataFrame gốc
    df = df.merge(daily_total, on='Transaction Date', how='left')
    
    # ============================================================
    # TÓM TẮT KẾT QUẢ
    # ============================================================
    if verbose:
        print("\n" + "="*50)
        print("TÓM TẮT KẾT QUẢ TIỀN XỬ LÝ DỮ LIỆU")
        print("="*50)
        print(f"Số dòng sau khi xử lý: {len(df)}")
        print(f"Số cột: {len(df.columns)}")
        print(f"\nThông tin về dữ liệu:")
        print(df.info())
        print(f"\nThống kê mô tả:")
        print(df.describe())
        print(f"\nKiểm tra giá trị thiếu:")
        print(df.isnull().sum())
    
    # Lưu dữ liệu đã xử lý
    if verbose:
        print("\n" + "="*50)
        print("Đang lưu dữ liệu đã xử lý...")
    
    clean_path = os.path.join(output_dir, 'clean_cafe_sales.csv')
    daily_path = os.path.join(output_dir, 'daily_total_sales.csv')
    
    df.to_csv(clean_path, index=False)
    daily_total.to_csv(daily_path, index=False)
    
    if verbose:
        print("Đã lưu:")
        print(f"- {clean_path}: Dữ liệu đã được làm sạch")
        print(f"- {daily_path}: Tổng tiền từng ngày")
        print("\nHoàn thành tiền xử lý dữ liệu!")
    
    return df, daily_total


if __name__ == "__main__":
    # Chạy tiền xử lý khi gọi trực tiếp
    df, daily_total = preprocess_data()

