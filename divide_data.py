#划分数据集，总5万份，成功，不要再动了
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
import csv
import random

# 设置文件路径
comments_file = 'E:\\pythonProject\\.idea\\dataProcess\\cleaned_reviews.csv'
sampled_comments_file = 'E:\\pythonProject\\.idea\\dataProcess\\sampled_reviews.csv'
# 读取原始CSV文件
df = pd.read_csv('E:\\pythonProject\\.idea\\dataProcess\\cleaned_reviews.csv')
sampled_df = df.sample(n=50000, random_state=42)  # 设置random_state以确保结果的可重复性
sampled_df.to_csv('E:\\pythonProject\\.idea\\dataProcess\\sampled_reviews.csv', index=False)

df = pd.read_csv(sampled_comments_file)
df['RATING'] = df['RATING'].astype(int)
df['clean_comment'].fillna('', inplace=True)  # 使用空字符串替换NaN

X = df['clean_comment']  # 评论文本作为特征
y = df['RATING']  # 评分作为标签（情感标签）

# 划分数据集
X_train_temp, X_test, y_train_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_temp, y_train_temp, test_size=0.25, random_state=42)

# 打印数据集大小
print(f"训练集大小: {len(X_train)}, 验证集大小: {len(X_val)}, 测试集大小: {len(X_test)}")


df_train = pd.DataFrame({'RATING': y_train,'clean_comment': X_train })
df_val = pd.DataFrame({'clean_comment': X_val, 'RATING': y_val})
df_test = pd.DataFrame({'clean_comment': X_test, 'RATING': y_test})

df_train.to_csv('train_dataset.csv', index=False)
df_val.to_csv('val_dataset.csv', index=False)
df_test.to_csv('test_dataset.csv', index=False)


