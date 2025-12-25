import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import os


def descriptive(df):
    """
    Lập bảng tóm lược mô tả cho các biến số.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame chứa dữ liệu
    
    Returns:
    --------
    df_complete : pandas.DataFrame
        Bảng tóm lược thống kê mô tả
    """
    df_num = df.select_dtypes(include=["number"])
    df_count = df_num.count()
    df_min = df_num.min()
    df_max = df_num.max()
    df_mean = df_num.mean()
    df_median = df_num.median()
    df_q1 = df_num.quantile(0.25)
    df_q2 = df_num.quantile(0.5)
    df_q3 = df_num.quantile(0.75)
    df_iqr = df_q3 - df_q1
    df_var = df_num.var()
    df_stdev = df_num.std()
    data = {
        "Count": [i for i in df_count],
        "Min": [i for i in df_min],
        "Max": [i for i in df_max],
        "Mean": [i for i in df_mean],
        "Median": [i for i in df_median],
        "Q1": [i for i in df_q1],
        "Q2": [i for i in df_q2],
        "Q3": [i for i in df_q3],
        "IQR": [i for i in df_iqr],
        "Variance": [i for i in df_var],
        "Std_dev": [i for i in df_stdev]
    }
    df_data = pd.DataFrame(data)
    df_data.index = df_num.keys()
    df_complete = df_data.transpose()
    print(df_complete.to_string())
    return df_complete


def draw_hist_combined(df, save_path=None, show=True):
    """
    Vẽ biểu đồ Histogram cho tất cả các biến số.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame chứa dữ liệu
    save_path : str, optional
        Đường dẫn lưu biểu đồ. Mặc định: None (không lưu)
    show : bool, optional
        Hiển thị biểu đồ. Mặc định: True
    """
    df_num = df.select_dtypes(include=["number"])
    n_cols = len(df_num.columns)

    plt.figure(figsize=(6 * n_cols, 5))

    for i, col in enumerate(df_num.columns, 1):
        data = df[col].dropna()

        # Tính số lượng bins hợp lý
        range_width = data.max() - data.min()
        bin_width = range_width / 10
        bins_count = int(range_width / bin_width)

        plt.subplot(1, n_cols, i)
        counts, bins, patches = plt.hist(data, bins=bins_count, edgecolor='black', color='skyblue')

        # Thiết lập trục y với khoảng cách 10 đơn vị
        max_freq = counts.max()
        y_max = 90 if max_freq > 80 else (np.ceil(max_freq / 10) * 10)
        plt.yticks(np.arange(0, y_max + 1, 10))

        plt.title(f"Histogram of {col}", fontsize=14, fontweight='bold')
        plt.xlabel(col, fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(alpha=0.3)

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Đã lưu biểu đồ tại: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def draw_scatter_clean(data, x_col, y_col, title, save_path=None, show=True):
    """
    Vẽ biểu đồ Scatter Plot với đường hồi quy.
    
    Parameters:
    -----------
    data : pandas.DataFrame
        DataFrame chứa dữ liệu
    x_col : str
        Tên cột trục X
    y_col : str
        Tên cột trục Y
    title : str
        Tiêu đề biểu đồ
    save_path : str, optional
        Đường dẫn lưu biểu đồ. Mặc định: None (không lưu)
    show : bool, optional
        Hiển thị biểu đồ. Mặc định: True
    
    Returns:
    --------
    model : sklearn.linear_model.LinearRegression
        Mô hình hồi quy tuyến tính đã fit
    """
    # Tính toán phương trình hồi quy
    X = data[[x_col]].values
    y = data[y_col].values
    model = LinearRegression()
    model.fit(X, y)

    # Vẽ biểu đồ
    plt.figure(figsize=(10, 6))

    # Sử dụng sns.regplot:
    sns.regplot(x=x_col, y=y_col, data=data,
                scatter_kws={'color': 'skyblue', 'alpha': 0.8, 's': 30, 'label': 'Dữ liệu thực tế'},
                line_kws={'color': 'red', 'linewidth': 2, 'label': 'Đường hồi quy'},
                ci=95)

    # Trang trí biểu đồ
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(x_col, fontsize=12)
    plt.ylabel('Doanh thu ngày (Daily_Total_Spent)', fontsize=12)

    # Hiện hộp chú giải (Legend)
    plt.legend()

    plt.grid(linestyle='--', alpha=0.5)  # Kẻ lưới mờ
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Đã lưu biểu đồ tại: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()

    # In phương trình hồi quy ra màn hình
    print(f"Phương trình hồi quy ({x_col}): y = {model.coef_[0]:.2f}x + {model.intercept_:.2f}")
    
    return model


def run_analysis(input_path=None, output_dir=None, show_plots=True):
    """
    Chạy phân tích thống kê mô tả và trực quan hóa dữ liệu.
    
    Parameters:
    -----------
    input_path : str, optional
        Đường dẫn đến file CSV đã xử lý. Mặc định: 'data/processed/clean_cafe_sales.csv'
    output_dir : str, optional
        Thư mục lưu biểu đồ. Mặc định: 'outputs/figures'
    show_plots : bool, optional
        Hiển thị biểu đồ. Mặc định: True
    """
    # Thiết lập đường dẫn mặc định
    if input_path is None:
        input_path = os.path.join('data', 'processed', 'clean_cafe_sales.csv')
    if output_dir is None:
        output_dir = 'outputs/figures'
    
    # Tạo thư mục output nếu chưa có
    os.makedirs(output_dir, exist_ok=True)
    
    # Thiết lập hiển thị pandas
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.expand_frame_repr', False)
    
    # Đọc dữ liệu
    print('Đọc dữ liệu')
    df = pd.read_csv(input_path)
    print(df.head())
    
    # Lập bảng tóm lược mô tả
    print("\nBảng tóm lược: ")
    descriptive(df)
    
    # Tổng hợp dữ liệu theo ngày
    daily_stats = df.groupby('Transaction Date').agg(
        Daily_Total_Spent=('Total Spent', 'sum'),
        Daily_Quantity=('Quantity', 'sum'),
        Daily_Avg_Price=('Price Per Unit', 'mean')
    ).reset_index()
    
    # Vẽ biểu đồ Histogram
    hist_path = os.path.join(output_dir, 'histogram_daily_stats.png')
    draw_hist_combined(daily_stats, save_path=hist_path, show=show_plots)
    
    # Mã hóa và chuẩn bị dữ liệu cho Heatmap
    le = LabelEncoder()
    df['Item_enc'] = le.fit_transform(df['Item'].astype(str))
    df['Location_enc'] = le.fit_transform(df['Location'].astype(str))
    df['Payment_enc'] = le.fit_transform(df['Payment Method'].astype(str))
    
    # Gộp dữ liệu thống kê ngày vào bảng chính để tính tương quan tổng thể
    df_heatmap = df.merge(daily_stats[['Transaction Date', 'Daily_Quantity', 'Daily_Avg_Price']],
                          on='Transaction Date',
                          how='left')
    
    # Danh sách các cột cần đưa vào ma trận tương quan
    cols_to_corr = [
        'Total Spent Per Day',
        'Daily_Quantity',
        'Daily_Avg_Price',
        'Weekday_Num',
        'Item_enc',
        'Location_enc',
        'Payment_enc'
    ]
    
    # Tính ma trận tương quan giữa các biến
    corr_matrix = df_heatmap[cols_to_corr].corr()
    
    # Đổi tên cột hiển thị
    corr_matrix.rename(index={'Total Spent Per Day': 'Daily_Total_Spent'},
                       columns={'Total Spent Per Day': 'Daily_Total_Spent'}, inplace=True)
    
    # Vẽ biểu đồ Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Biểu đồ Heatmap tương quan các biến', fontsize=14, fontweight='bold')
    heatmap_path = os.path.join(output_dir, 'heatmap_correlation.png')
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    if show_plots:
        plt.show()
    else:
        plt.close()
    print(f"Đã lưu biểu đồ tại: {heatmap_path}")
    
    # Vẽ Scatter 1: Tương quan giữa Số lượng sản phẩm bán ra và Doanh thu
    scatter1_path = os.path.join(output_dir, 'scatter_quantity_vs_revenue.png')
    draw_scatter_clean(
        daily_stats,
        x_col='Daily_Quantity',
        y_col='Daily_Total_Spent',
        title='Tương quan giữa Số lượng sản phẩm và Doanh thu ngày',
        save_path=scatter1_path,
        show=show_plots
    )
    
    # Vẽ Scatter 2: Tương quan giữa Giá trung bình và Doanh thu
    scatter2_path = os.path.join(output_dir, 'scatter_price_vs_revenue.png')
    draw_scatter_clean(
        daily_stats,
        x_col='Daily_Avg_Price',
        y_col='Daily_Total_Spent',
        title='Tương quan giữa Giá trung bình và Doanh thu ngày',
        save_path=scatter2_path,
        show=show_plots
    )
    
    print("\nHoàn thành phân tích thống kê!")


if __name__ == "__main__":
    # Chạy phân tích khi gọi trực tiếp
    run_analysis()

