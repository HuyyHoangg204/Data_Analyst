from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__, template_folder='templates')

# Đường dẫn mô hình
MODEL_PATH = os.path.join('models', 'linear_regression_total_spent_per_day.pkl')

# Kiểm tra và tải mô hình
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Mô hình không tồn tại tại: {MODEL_PATH}.\n"
        "Vui lòng chạy 'python src/modeling.py' hoặc 'python main.py' để train mô hình trước."
    )

model = joblib.load(MODEL_PATH)
print(f"✅ Đã tải mô hình từ: {MODEL_PATH}")


@app.route('/')
def index():
    """Trang chủ với form nhập liệu."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint để dự đoán doanh thu theo ngày.
    
    Input JSON:
    {
        "Quantity": số lượng (tổng số lượng bán trong ngày),
        "Price Per Unit": giá trung bình mỗi đơn vị
    }
    """
    try:
        data = request.get_json()
        
        # Kiểm tra dữ liệu đầu vào
        if 'Quantity' not in data or 'Price Per Unit' not in data:
            return jsonify({
                'error': 'Thiếu thông tin. Vui lòng nhập Quantity và Price Per Unit.'
            }), 400
        
        quantity = float(data['Quantity'])
        price_per_unit = float(data['Price Per Unit'])
        
        # Kiểm tra giá trị hợp lệ
        if quantity < 0 or price_per_unit < 0:
            return jsonify({
                'error': 'Quantity và Price Per Unit phải là số dương.'
            }), 400
        
        # Mặc định Weekday_Num = 0 (Thứ 2) - không cần người dùng nhập
        weekday_num = 0
        
        # Tạo DataFrame với đúng thứ tự features
        # Mô hình Total Spent Per Day cần: Quantity, Price Per Unit, Weekday_Num
        df = pd.DataFrame({
            'Quantity': [quantity],
            'Price Per Unit': [price_per_unit],
            'Weekday_Num': [weekday_num]
        })
        
        # Dự đoán
        prediction = model.predict(df)[0]
        
        # Đảm bảo kết quả không âm và làm tròn 2 chữ số
        prediction = max(0, round(float(prediction), 2))
        
        return jsonify({
            'prediction': prediction,
            'quantity': quantity,
            'price_per_unit': price_per_unit
        })
        
    except ValueError as e:
        return jsonify({
            'error': f'Dữ liệu không hợp lệ: {str(e)}'
        }), 400
    except Exception as e:
        return jsonify({
            'error': f'Lỗi khi dự đoán: {str(e)}'
        }), 500


@app.route('/health')
def health():
    """Endpoint kiểm tra trạng thái server."""
    return jsonify({
        'status': 'ok',
        'model_loaded': os.path.exists(MODEL_PATH)
    })


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 KHỞI ĐỘNG FLASK WEB APPLICATION")
    print("="*60)
    print(f"📊 Mô hình: {MODEL_PATH}")
    print("🌐 Truy cập: http://127.0.0.1:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)

