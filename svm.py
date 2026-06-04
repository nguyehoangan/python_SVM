import pandas as pd  # thư viện để xử lý dữ liệu dạng bảng
import matplotlib.pyplot as plt  # thư viện để vẽ biểu đồ

from sklearn.datasets import load_iris  # thư viện để tải dataset Iris có sẵn
from sklearn.model_selection import train_test_split  # thư viện để chia dữ liệu thành train/test
from sklearn.preprocessing import StandardScaler  # thư viện để chuẩn hóa dữ liệu
from sklearn.svm import SVC  # thư viện để xây dựng mô hình SVM
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report  # thư viện để đánh giá mô hình


# 1. Tải dữ liệu Iris
iris = load_iris()  # tải bộ dữ liệu Iris có sẵn trong sklearn

X = iris.data  # lấy dữ liệu đặc trưng, gồm 4 cột: chiều dài/rộng đài hoa và cánh hoa
y = iris.target  # lấy nhãn thật của từng mẫu hoa

df = pd.DataFrame(X, columns=iris.feature_names)  # chuyển dữ liệu X thành DataFrame để dễ quan sát
df["Label"] = y  # thêm cột nhãn thật vào DataFrame

print("5 dòng đầu của dữ liệu:")
print(df.head())  # in 5 dòng đầu tiên của dataset

print("\nTên các lớp hoa:")
print(iris.target_names)  # in tên các loài hoa trong dataset


# 2. Chia dữ liệu thành tập train và tập test
X_train, X_test, y_train, y_test = train_test_split(
    X,                  # dữ liệu đặc trưng
    y,                  # nhãn thật
    test_size=0.2,      # 20% dữ liệu dùng để test, 80% dùng để train
    random_state=42,    # giúp kết quả chia dữ liệu cố định mỗi lần chạy
    stratify=y          # giữ tỉ lệ các lớp trong train/test giống dữ liệu ban đầu
)

print("\nKích thước tập train:", X_train.shape)
print("Kích thước tập test:", X_test.shape)


# 3. Chuẩn hóa dữ liệu
# SVM cũng bị ảnh hưởng bởi thang đo của dữ liệu, đặc biệt khi dùng kernel RBF.
# Vì vậy cần chuẩn hóa dữ liệu để các đặc trưng có cùng thang đo.
scaler = StandardScaler()  # tạo bộ chuẩn hóa dữ liệu

X_train_scaled = scaler.fit_transform(X_train)
# fit: tính trung bình và độ lệch chuẩn trên tập train
# transform: chuẩn hóa tập train theo công thức x_scaled = (x - mean) / standard_deviation

X_test_scaled = scaler.transform(X_test)
# chỉ dùng transform cho tập test, không dùng fit_transform
# vì tập test phải được chuẩn hóa theo trung bình và độ lệch chuẩn của tập train


# 4. Tạo mô hình SVM
svm_model = SVC(
    kernel="rbf",        # kernel RBF giúp SVM xử lý dữ liệu phi tuyến
    C=1.0,               # C là tham số phạt lỗi; C lớn thì phạt lỗi nặng hơn
    gamma="scale",       # gamma quyết định mức ảnh hưởng của từng điểm dữ liệu
    random_state=42
)

# Một số kernel có thể thay:
# kernel="linear"      dùng khi dữ liệu gần phân tách tuyến tính
# kernel="poly"        dùng kernel đa thức
# kernel="rbf"         dùng phổ biến nhất cho dữ liệu phi tuyến
# kernel="sigmoid"     ít dùng hơn


# 5. Huấn luyện mô hình SVM
svm_model.fit(X_train_scaled, y_train)
# Mô hình SVM sẽ học cách tìm đường/siêu phẳng phân chia các lớp dữ liệu
# Với kernel RBF, mô hình có thể tạo ranh giới phân loại phi tuyến


# 6. Dự đoán trên tập test
y_pred = svm_model.predict(X_test_scaled)
# dùng mô hình đã học để dự đoán nhãn cho tập test


# 7. Đánh giá mô hình
accuracy = accuracy_score(y_test, y_pred)
# so sánh nhãn dự đoán y_pred với nhãn thật y_test để tính độ chính xác

print("\nAccuracy của mô hình SVM:")
print(accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# ma trận nhầm lẫn cho biết mô hình dự đoán đúng/sai ở từng lớp

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))
# báo cáo gồm precision, recall, f1-score cho từng lớp hoa


# 8. Dự đoán một mẫu mới
new_sample = [[5.1, 3.5, 1.4, 0.2]]
# tạo một mẫu hoa mới gồm 4 đặc trưng:
# sepal length, sepal width, petal length, petal width

new_sample_scaled = scaler.transform(new_sample)
# chuẩn hóa mẫu mới theo cùng bộ scaler đã fit trên tập train

prediction = svm_model.predict(new_sample_scaled)
# dự đoán lớp của mẫu hoa mới

print("\nMẫu mới được dự đoán là:")
print(iris.target_names[prediction[0]])
# prediction[0] là nhãn dạng số
# iris.target_names[prediction[0]] chuyển nhãn số thành tên loài hoa