# Phân tích và Dự đoán Doanh thu Quán Cà phê

Dự án phân tích dữ liệu bán hàng và xây dựng mô hình dự đoán doanh thu cho quán cà phê.

## 📋 Mô tả

Dự án này bao gồm:
- **Tiền xử lý dữ liệu**: Làm sạch và chuẩn hóa dữ liệu bán hàng
- **Phân tích thống kê**: Thống kê mô tả, tương quan, và trực quan hóa
- **Mô hình Machine Learning**: Hồi quy tuyến tính để dự đoán doanh thu

## 🚀 Cài đặt

### Yêu cầu
- Python 3.8 trở lên

### Cài đặt thư viện

```bash
pip install -r requirements.txt
```

## 📁 Cấu trúc dự án

```
pttdll/
├── data/
│   ├── raw/                          # Dữ liệu gốc
│   │   └── dirty_cafe_sales.csv
│   └── processed/                    # Dữ liệu đã xử lý (tự động tạo)
│       ├── clean_cafe_sales.csv
│       └── daily_total_sales.csv
├── src/
│   ├── __init__.py
│   ├── preprocessing.py              # Tiền xử lý dữ liệu
│   ├── analysis.py                   # Phân tích thống kê
│   └── modeling.py                   # Xây dựng mô hình ML
├── models/                           # Mô hình đã train (tự động tạo)
│   ├── linear_regression_total_spent.pkl
│   └── linear_regression_total_spent_per_day.pkl
├── outputs/
│   └── figures/                      # Biểu đồ, hình ảnh (tự động tạo)
├── requirements.txt
├── README.md
└── .gitignore
```

## 🔧 Sử dụng

### 0. Khởi chạy Web Application (Giao diện)

Sau khi đã train mô hình, bạn có thể chạy web app:

```bash
python app.py
```

Sau đó truy cập: http://127.0.0.1:5000

**Lưu ý**: Cần train mô hình trước bằng `python src/modeling.py` hoặc `python main.py`

### 1. Tiền xử lý dữ liệu

Chạy script để làm sạch dữ liệu:

```bash
python src/preprocessing.py
```

Hoặc sử dụng như module:

```python
from src.preprocessing import preprocess_data

df, daily_total = preprocess_data()
```

### 2. Phân tích thống kê

Chạy phân tích và tạo biểu đồ:

```bash
python src/analysis.py
```

Hoặc sử dụng như module:

```python
from src.analysis import run_analysis

run_analysis()
```

### 3. Huấn luyện mô hình

Huấn luyện cả 2 mô hình:

```bash
python src/modeling.py
```

Hoặc huấn luyện từng mô hình:

```python
from src.modeling import train_total_spent_model, train_total_spent_per_day_model

# Mô hình 1: Dự đoán Total Spent (theo giao dịch)
model1 = train_total_spent_model()

# Mô hình 2: Dự đoán Total Spent Per Day (theo ngày)
model2 = train_total_spent_per_day_model()
```

## 📊 Kết quả

Sau khi chạy các script, bạn sẽ có:

- **Dữ liệu đã xử lý**: `data/processed/clean_cafe_sales.csv`
- **Biểu đồ phân tích**: `outputs/figures/*.png`
- **Mô hình đã train**: `models/*.pkl`

## 🌐 Web Application

Dự án bao gồm Flask web application để dự đoán doanh thu trực tuyến:

- **Giao diện web**: Truy cập http://127.0.0.1:5000 sau khi chạy `python app.py`
- **API endpoint**: `/predict` - POST request với JSON data
- **Health check**: `/health` - Kiểm tra trạng thái server

## 📈 Mô hình

### Mô hình 1: Total Spent (theo giao dịch)
- **Features**: Quantity, Price Per Unit, Weekday_Num, Payment Method (one-hot), Location (one-hot)
- **Target**: Total Spent
- **Mô hình**: Linear Regression

### Mô hình 2: Total Spent Per Day (theo ngày)
- **Features**: Quantity (tổng), Price Per Unit (trung bình), Weekday_Num
- **Target**: Total Spent Per Day
- **Mô hình**: Linear Regression

## 📝 Ghi chú

- Đảm bảo file `data/raw/dirty_cafe_sales.csv` tồn tại trước khi chạy
- Các thư mục `data/processed/`, `models/`, `outputs/` sẽ được tạo tự động
- Biểu đồ có thể được lưu hoặc chỉ hiển thị tùy vào tham số `show_plots`

## 👥 Tác giả

Nhóm phân tích dữ liệu

## 📄 License

MIT

