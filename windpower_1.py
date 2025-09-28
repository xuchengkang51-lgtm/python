
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
from numpy.f2py.crackfortran import beforethisafter
from sklearn.model_selection import train_test_split

#數據導入
folder_path = r'D:\xuchengkang\download\T1.csv\T1.csv'
file_name = 'T1.csv'
data = pd.read_csv(folder_path)



#基本數據瞭解
print(f'殘缺值數量為{data.isnull().sum()}')
print(f'風速最大為{data['Wind Speed (m/s)'].max()}，最小為{data['Wind Speed (m/s)'].min()}')
print(f'實際功率量最大為{data['LV ActivePower (kW)'].max()}，最小為{data['LV ActivePower (kW)'].min()}')
print(f'實際風向量最大為{data['Wind Direction (°)'].max()}，最小為{data['Wind Direction (°)'].min()}\n')


#數據處理
# 後續觀察數據看出風速為三以下，發電機不運行，先對數據分區處理異常值
key_wind_speed=3
Untreated_low_speed=data[data['Wind Speed (m/s)']<key_wind_speed].copy()
#觀察低風速的微弱發電是否合理

plt.hist(Untreated_low_speed['LV ActivePower (kW)'])
plt.show()
#決定保留大部分微弱發電，刪除小部分異常值


Untreated_high_speed=data[data['Wind Speed (m/s)'] >= key_wind_speed].copy()
reason_1=Untreated_low_speed['LV ActivePower (kW)']<=10#低風速的功率需要對於0，但保留會有微弱發電的情況
reason_2=Untreated_high_speed['LV ActivePower (kW)'] >0#高風速的功率需要大於0
data_low_valid = Untreated_low_speed[reason_1].copy()
data_high_valid = Untreated_high_speed[reason_2].copy()


high_low_data_1 = pd.concat([data_low_valid, data_high_valid]) # 要合并的两个数据集
print(f"处理前总样本数：{len(data)}")
print(f'初步處理后數據數量{len(high_low_data_1)}\n')



#處理大於3風速中的異常值
data_high_valid['Date/Time'] = pd.to_datetime(data_high_valid['Date/Time'], format='%d %m %Y %H:%M')
data_high_valid['different']=(data_high_valid['LV ActivePower (kW)']-data_high_valid['Theoretical_Power_Curve (KWh)'])/data_high_valid['Theoretical_Power_Curve (KWh)']
#瞭解基本數據分佈
plt.figure(figsize=(12, 5))
plt.plot(data_high_valid['different'],'g--',label="Deviation ratio")
plt.title('Distribution map before treatment')
plt.legend()
plt.show()
#發現有異常值偏差，有異常數值遠遠大於理論數值
print(f'含有異常值高風速數據數量{len(data_high_valid)}')
#設定心理理想偏差
Deviation_max=0.4
clean_data = data_high_valid[abs(data_high_valid['different']) <= Deviation_max ].copy()

print(f"高風速假設偏差值小於百分之40处理后剩余样本数：{len(clean_data)}")

#另外一種方法
q1 = data_high_valid['different'].quantile(0.25)
q3 = data_high_valid['different'].quantile(0.75)
iqr = q3 - q1
# 四分法筛选正常数据
clean_data_1 = data_high_valid[(data_high_valid['different'] >= q1 - 1.5*iqr) &
                    (data_high_valid['different'] <= q3 + 1.5*iqr)]

print(f"四分衛法处理后剩余样本数：{len(clean_data_1)}")

plt.figure(figsize=(12, 5))
plt.plot(clean_data_1['different'],'g--',label="Post-processing bias")
plt.title('Distribution map after treatment')
plt.legend()
plt.show()

#展示處理完數據分佈圖
high_low_data_2 = pd.concat([data_low_valid, clean_data_1]) # 要合并的两个数据集

print(f'處理后數據數量{len(high_low_data_2)}\n')

X = high_low_data_2[['Wind Speed (m/s)', 'Wind Direction (°)']]
y = high_low_data_2['LV ActivePower (kW)']

from sklearn.model_selection import train_test_split#分組
from sklearn.linear_model import LinearRegression  #綫性回歸
from sklearn.ensemble import RandomForestRegressor#隨機森林
from sklearn.metrics import mean_squared_error, r2_score#判斷權重
#綫性回歸
# 將數據分類，42是確定隨機種類，一個信仰數字
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("训练集样本数：", X_train.shape[0])
print(f'测试集样本数： {X_test.shape[0]}\n')

#雖然數據非綫性但爲了學習還是使用綫性回歸
lr_model = LinearRegression()  # 创建一個模型
lr_model.fit(X_train, y_train)  #生成關係

# 模型預測
y_pred_lr = lr_model.predict(X_test)  # 計算測試集

#模型效果計算
lr_mse = mean_squared_error(y_test, y_pred_lr)  # 均方误差
lr_rmse = lr_mse **0.5  # 均方根误差
lr_r2 = r2_score(y_test, y_pred_lr)  # 决定系数（评估拟合优度）

# 評估模型數據
print(f"綫性回歸 均方誤差 RMSE：{lr_rmse:.2f} kW")
# 有三種差值指標，絕對值平均，均方平均值，均方根误差，均方根誤差更凸顯極端誤差，值又和原數值差不多
print(f"线性回归 - R²：{lr_r2:.4f}")  # 拟合度


#隨機森林
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)#生產空模型，以及神秘數字42

rf_model.fit(X_train, y_train)#生成模型關係
y_pred_rf = rf_model.predict(X_test)

# 3. 评估随机森林
rf_rmse = mean_squared_error(y_test, y_pred_rf) ** 0.5
rf_r2 = r2_score(y_test, y_pred_rf)

print(f"隨機森林 均方誤差 RMSE：{rf_rmse:.2f} kW")
# 有三種差值指標，絕對值平均，均方平均值，均方根误差，均方根誤差更凸顯極端誤差，值又和原數值差不多
print(f"线性回归 - R²：{rf_r2:.4f}")


# 對比
print("\n线性回归 vs 随机森林】效果对比")
print(f"线性回归 - RMSE：{lr_rmse:.2f} kW | R²：{lr_r2:.4f}")
print(f"随机森林 - RMSE：{rf_rmse:.2f} kW | R²：{rf_r2:.4f}")




plt.figure(figsize=(12, 5))

# 左图：线性回归的预测结果
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred_lr, color='blue', label='线性回归')  # 散點
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')

plt.title(f'linear (R²={lr_r2:.4f})')

# 右图：随机森林的预测结果
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred_rf, color='green', label='随机森林')  # 散點
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')

plt.title(f'random forest (R²={rf_r2:.4f})')

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))



# 按风速排序（让曲线平滑）
sorted_idx = X_test['Wind Speed (m/s)'].argsort()#按大小排序
x_sorted = X_test['Wind Speed (m/s)'].iloc[sorted_idx]#按位置對應排序
y_test_sorted = y_test.iloc[sorted_idx]
y_pred_lr_sorted = y_pred_lr[sorted_idx]
y_pred_rf_sorted = y_pred_rf[sorted_idx]

# 繪製風俗功率對照圖
plt.plot(x_sorted, y_test_sorted, 'b-', label='real')  # 蓝色：实际发电情况
plt.plot(x_sorted, y_pred_lr_sorted, 'r-', label='linear')  # 红色：线性模型预测
plt.plot(x_sorted, y_pred_rf_sorted, 'g-', label='random')  # 绿色：隨機森林
plt.axvline(x=3, color='black', linestyle='--')  # 虚线風速3

plt.xlabel('wind speed')
plt.ylabel('power')
plt.legend()
plt.show()


high_low_data_2['Date/Time'] = pd.to_datetime(high_low_data_2['Date/Time'], format='%d %m %Y %H:%M')


test_mask = high_low_data_2.index.isin(X_test.index)  # 测试集样本
test_data = high_low_data_2[test_mask]
first_day = str(test_data['Date/Time'].dt.date.min())  # 测试集第一天日期
first_day_data = test_data[test_data['Date/Time'].dt.date.astype(str) == first_day]  # 第一天数据

first_day_time = first_day_data['Date/Time']
first_day_y_test = y_test.loc[first_day_data.index]  # 真实功率
first_day_y_rf = y_pred_rf[first_day_data.index.get_indexer(X_test.index)]  # 随机森林预测
first_day_y_lr = y_pred_lr[first_day_data.index.get_indexer(X_test.index)]  # 线性回归预测


plt.figure(figsize=(12, 6))
plt.plot(first_day_time, first_day_y_test, color='green')  # 真实功率
plt.plot(first_day_time, first_day_y_rf, color='blue')     # 随机森林预测


plt.show()