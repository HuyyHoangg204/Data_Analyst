import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
import os


def train_total_spent_model(input_path=None, model_dir=None, output_dir=None, show_plots=True):
    """
    Huấn luyện mô hình hồi quy tuyến tính để dự đoán Total Spent (theo giao dịch).
    
    Parameters:
    -----------
    input_path : str, optional
        Đường dẫn đến file CSV đã xử lý. Mặc định: 'data/processed/clean_cafe_sales.csv'
    model_dir : str, optional
        Thư mục lưu mô hình. Mặc định: 'models'
    output_dir : str, optional
        Thư mục lưu biểu đồ. Mặc định: 'outputs/figures'
    show_plots : bool, optional
        Hiển thị biểu đồ. Mặc định: True
    
    Returns:
    --------
    model : sklearn.linear_model.LinearRegression
        Mô hình đã được huấn luyện
    """
    # Thiết lập đường dẫn mặc định
    if input_path is None:
        input_path = os.path.join('data', 'processed', 'clean_cafe_sales.csv')
    if model_dir is None:
        model_dir = 'models'
    if output_dir is None:
        output_dir = 'outputs/figures'
    
    # Tạo thư mục nếu chưa có
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Đọc dữ liệu
    df = pd.read_csv(input_path)
    
    # Mã hóa biến phân loại
    df_encoded = pd.get_dummies(df, columns=['Payment Method', 'Location'], drop_first=True)
    
    # Chọn biến đầu vào và đầu ra
    features = ['Quantity', 'Price Per Unit', 'Weekday_Num'] + \
               [col for col in df_encoded.columns if 'Payment Method_' in col or 'Location_' in col]
    X = df_encoded[features]
    y = df_encoded['Total Spent']
    
    # Chia dữ liệu train/test (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Huấn luyện mô hình hồi quy tuyến tính
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Dự đoán và đánh giá
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print("* ĐÁNH GIÁ MÔ HÌNH HỒI QUY TUYẾN TÍNH CHO TOTAL SPENT")
    print(f"=> MAE: {mae:.2f}")
    print(f"=> RMSE: {rmse:.2f}")
    print(f"=> R2: {r2:.4f}")
    
    # Hiển thị hệ số hồi quy
    print("\nHệ số hồi quy cho Total Spent:")
    for name, coef in zip(features, model.coef_):
        print(f" => {name}: {coef:.2f}")
    print(f" => Intercept: {model.intercept_:.2f}")
    
    # Vẽ biểu đồ scatter
    plt.figure(figsize=(10, 8))
    plt.scatter(y_test, y_pred, alpha=0.6, color='orange')
    
    # Vẽ đường chéo y = x
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    line_range = np.linspace(min_val, max_val, 100)
    plt.plot(line_range, line_range, color='red', linestyle='--', linewidth=2)
    
    plt.title("Dự đoán Total Spent (Giá trị Thực tế vs Dự đoán)")
    plt.xlabel("Total Spent thực tế")
    plt.ylabel("Total Spent dự đoán")
    plt.grid(True)
    
    scatter_path = os.path.join(output_dir, 'scatter_total_spent_prediction.png')
    plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
    if show_plots:
        plt.show()
    else:
        plt.close()
    print(f"Đã lưu biểu đồ tại: {scatter_path}")
    
    # Lưu mô hình
    model_path = os.path.join(model_dir, 'linear_regression_total_spent.pkl')
    joblib.dump(model, model_path)
    print(f"Mô hình đã được lưu tại: {model_path}")
    
    return model


def train_total_spent_per_day_model(input_path=None, model_dir=None, output_dir=None, show_plots=True):
    """
    Huấn luyện mô hình hồi quy tuyến tính để dự đoán Total Spent Per Day (theo ngày).
    
    Parameters:
    -----------
    input_path : str, optional
        Đường dẫn đến file CSV đã xử lý. Mặc định: 'data/processed/clean_cafe_sales.csv'
    model_dir : str, optional
        Thư mục lưu mô hình. Mặc định: 'models'
    output_dir : str, optional
        Thư mục lưu biểu đồ. Mặc định: 'outputs/figures'
    show_plots : bool, optional
        Hiển thị biểu đồ. Mặc định: True
    
    Returns:
    --------
    model : sklearn.linear_model.LinearRegression
        Mô hình đã được huấn luyện
    """
    # Thiết lập đường dẫn mặc định
    if input_path is None:
        input_path = os.path.join('data', 'processed', 'clean_cafe_sales.csv')
    if model_dir is None:
        model_dir = 'models'
    if output_dir is None:
        output_dir = 'outputs/figures'
    
    # Tạo thư mục nếu chưa có
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Đọc dữ liệu
    df = pd.read_csv(input_path)
    
    # Tổng hợp dữ liệu theo ngày
    daily_data = df.groupby('Transaction Date').agg({
        'Quantity': 'sum',
        'Price Per Unit': 'mean',
        'Total Spent Per Day': 'first',
        'Weekday_Num': 'first'
    }).reset_index()
    
    # Chọn biến đầu vào và biến đầu ra
    X_daily = daily_data[['Quantity', 'Price Per Unit', 'Weekday_Num']]
    y_daily = daily_data[['Total Spent Per Day']]
    
    # Chia dữ liệu train/test
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
        X_daily, y_daily, test_size=0.2, random_state=42
    )
    
    # Huấn luyện mô hình
    model_d = LinearRegression()
    model_d.fit(X_train_d, y_train_d)
    
    # Dự đoán và đánh giá
    y_pred = model_d.predict(X_test_d)
    
    mae = mean_absolute_error(y_test_d, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_d, y_pred))
    r2 = r2_score(y_test_d, y_pred)
    
    print("ĐÁNH GIÁ MÔ HÌNH HỒI QUY CHO TOTAL SPENT PER DAY")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R2   : {r2:.4f}")
    
    # In hệ số hồi quy đầy đủ
    print("\nHỆ SỐ HỒI QUY (Coefficients):")
    for feature, coef in zip(X_daily.columns, model_d.coef_[0]):
        print(f"- {feature}: {coef:.4f}")
    
    print(f"\nIntercept (hệ số chặn): {model_d.intercept_[0]:.4f}")
    
    # Vẽ biểu đồ phân tán so sánh giá trị thực tế và dự đoán
    plt.figure(figsize=(10, 8))
    plt.scatter(y_test_d, y_pred, alpha=0.6, color='orange')
    
    # Thêm đường chéo y = x
    min_val = min(y_test_d['Total Spent Per Day'].min(), y_pred.min())
    max_val = max(y_test_d['Total Spent Per Day'].max(), y_pred.max())
    line_range = np.linspace(min_val, max_val, 100)
    plt.plot(line_range, line_range, color='red', linestyle='--', linewidth=2)
    
    plt.title("Dự đoán Total Spent Per Day (Giá trị Thực tế vs Dự đoán)")
    plt.xlabel("Doanh thu thực tế theo ngày")
    plt.ylabel("Doanh thu dự đoán")
    plt.grid(True)
    
    scatter_path = os.path.join(output_dir, 'scatter_total_spent_per_day_prediction.png')
    plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
    if show_plots:
        plt.show()
    else:
        plt.close()
    print(f"Đã lưu biểu đồ tại: {scatter_path}")
    
    # Lưu mô hình
    model_path = os.path.join(model_dir, 'linear_regression_total_spent_per_day.pkl')
    joblib.dump(model_d, model_path)
    print(f"Mô hình đã được lưu tại: {model_path}")
    
    return model_d


if __name__ == "__main__":
    # Chạy huấn luyện mô hình khi gọi trực tiếp
    print("="*60)
    print("HUẤN LUYỆN MÔ HÌNH 1: TOTAL SPENT")
    print("="*60)
    train_total_spent_model()
    
    print("\n" + "="*60)
    print("HUẤN LUYỆN MÔ HÌNH 2: TOTAL SPENT PER DAY")
    print("="*60)
    train_total_spent_per_day_model()

