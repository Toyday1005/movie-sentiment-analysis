import pandas as pd
import numpy as np
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from gensim.models import KeyedVectors
from keras.models import Sequential
from keras.layers import Embedding, LSTM, Dense
from sklearn.model_selection import train_test_split
from keras.models import load_model
import pickle

# 加载模型
model = load_model('myLSTM_10_0.001_50_good')

test_df = pd.read_csv('E:\\pythonProject\\.idea\\dataProcess\\test_dataset.csv')

test_df['clean_comment'].fillna('', inplace=True)
assert all(test_df['clean_comment'].apply(lambda x: isinstance(x, str)))


with open('E:\\pythonProject\\.idea\\LSTM\\tokenizer.pkl', 'rb') as handle:
    tokenizer = pickle.load(handle)

test_sequences = tokenizer.texts_to_sequences(test_df['clean_comment'])

max_seq_len = 100
test_data = pad_sequences(test_sequences, maxlen=max_seq_len)
true_labels = test_df['RATING'].values

# 在测试集上进行预测
predictions = model.predict(test_data)

# 将预测结果转换为二分类标签
threshold = 0.5
predicted_labels = (predictions > threshold).astype('int32')

# 展示预测结果，同时包括原始标签
for idx, (review, true_sentiment) in enumerate(zip(test_df['clean_comment'], true_labels)):
    predicted_sentiment = predicted_labels[idx]
    print(f"Review: {review}")
    print(f"原始情感: {'积极' if true_sentiment == 1 else '消极'}")
    print(f"模型预测的情感: {'积极' if predicted_sentiment == 1 else '消极'}")
    print()  # 打印一个空行以分隔不同的评论