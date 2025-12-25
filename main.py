"""
Script chính để chạy toàn bộ pipeline: Tiền xử lý -> Phân tích -> Huấn luyện mô hình
"""

import os
from src.preprocessing import preprocess_data
from src.analysis import run_analysis
from src.modeling import train_total_spent_model, train_total_spent_per_day_model


def main():
    """
    Chạy toàn bộ pipeline phân tích và dự đoán doanh thu.
    """
    print("="*70)
    print("PHÂN TÍCH VÀ DỰ ĐOÁN DOANH THU QUÁN CÀ PHÊ")
    print("="*70)
    
    # Bước 1: Tiền xử lý dữ liệu
    print("\n" + "="*70)
    print("BƯỚC 1: TIỀN XỬ LÝ DỮ LIỆU")
    print("="*70)
    df, daily_total = preprocess_data()
    
    # Bước 2: Phân tích thống kê
    print("\n" + "="*70)
    print("BƯỚC 2: PHÂN TÍCH THỐNG KÊ")
    print("="*70)
    run_analysis(show_plots=False)  # Không hiển thị biểu đồ khi chạy batch
    
    # Bước 3: Huấn luyện mô hình
    print("\n" + "="*70)
    print("BƯỚC 3: HUẤN LUYỆN MÔ HÌNH")
    print("="*70)
    
    print("\n--- Mô hình 1: Total Spent (theo giao dịch) ---")
    train_total_spent_model(show_plots=False)
    
    print("\n--- Mô hình 2: Total Spent Per Day (theo ngày) ---")
    train_total_spent_per_day_model(show_plots=False)
    
    print("\n" + "="*70)
    print("HOÀN THÀNH! Tất cả các bước đã được thực hiện.")
    print("="*70)
    print("\nKết quả:")
    print(f"- Dữ liệu đã xử lý: data/processed/clean_cafe_sales.csv")
    print(f"- Biểu đồ: outputs/figures/")
    print(f"- Mô hình: models/")


if __name__ == "__main__":
    main()

