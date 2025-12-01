import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from gensim.models import KeyedVectors
from keras.models import Sequential
from keras.layers import Embedding, LSTM, Dense, Bidirectional, Dropout
from sklearn.model_selection import train_test_split
from keras.optimizers import Adam
import time
from sklearn.metrics import f1_score, recall_score
from keras.callbacks import Callback
import pickle


# 数据
train_df = pd.read_csv('E:\\pythonProject\\.idea\\dataProcess\\train_dataset.csv')
val_df = pd.read_csv('E:\\pythonProject\\.idea\\dataProcess\\val_dataset.csv')
test_df = pd.read_csv('E:\\pythonProject\\.idea\\dataProcess\\test_dataset.csv')

# 打印非字符串值
non_string_indices = train_df[~train_df['clean_comment'].apply(lambda x: isinstance(x, str))].index
print(train_df.loc[non_string_indices, 'clean_comment'])

# 用空字符串替换NaN值
train_df['clean_comment'].fillna('', inplace=True)
val_df['clean_comment'].fillna('', inplace=True)
test_df['clean_comment'].fillna('', inplace=True)

assert all(train_df['clean_comment'].apply(lambda x: isinstance(x, str)))
assert all(val_df['clean_comment'].apply(lambda x: isinstance(x, str)))
assert all(test_df['clean_comment'].apply(lambda x: isinstance(x, str)))

train_df = train_df[train_df['clean_comment'].apply(lambda x: isinstance(x, str) or pd.isnull(x))]
test_df = test_df[test_df['clean_comment'].apply(lambda x: isinstance(x, str) or pd.isnull(x))]
val_df = val_df[val_df['clean_comment'].apply(lambda x: isinstance(x, str) or pd.isnull(x))]

# 构建词汇表
max_features = 50000  # 根据实际情况设置
tokenizer = Tokenizer(num_words=max_features)
tokenizer.fit_on_texts(
    train_df['clean_comment'].tolist() + val_df['clean_comment'].tolist() + test_df['clean_comment'].tolist())

# 将文本转换为序列
train_sequences = tokenizer.texts_to_sequences(train_df['clean_comment'])
val_sequences = tokenizer.texts_to_sequences(val_df['clean_comment'])
test_sequences = tokenizer.texts_to_sequences(test_df['clean_comment'])

# 加载预训练的词向量模型
model_path = 'E:\\pythonProject\\.idea\\dataProcess\\wiki_word2vec_50.bin'
word2vec_model = KeyedVectors.load_word2vec_format(model_path, binary=True)

# 获取词汇表中每个词的词向量
word_index = tokenizer.word_index
embedding_matrix = np.zeros((len(word_index) + 1, 50))  # 假设词向量的维度是50
for word, i in word_index.items():
    embedding_vector = word2vec_model.get_vector(word) if word in word2vec_model else np.random.random((50,))
    embedding_matrix[i] = embedding_vector

with open('tokenizer.pkl', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

# 设置序列的最大长度
max_seq_len = 100  # 根据你的数据设置合适的长度
train_data = pad_sequences(train_sequences, maxlen=max_seq_len)
val_data = pad_sequences(val_sequences, maxlen=max_seq_len)
test_data = pad_sequences(test_sequences, maxlen=max_seq_len)


"""
# 构建LSTM模型
model = Sequential()
model.add(Embedding(len(word_index) + 1, 50,
                    weights=[embedding_matrix],
                    input_length=max_seq_len,
                    trainable=False))
model.add(LSTM(64, dropout=0.3, recurrent_dropout=0.2))
model.add(Dense(1, activation='sigmoid'))

# 编译模型并收集历史数据
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

"""

#升级款模型
model = Sequential()

# 使用预训练的词嵌入
model.add(Embedding(len(word_index) + 1, 50,
                    weights=[embedding_matrix],
                    input_length=max_seq_len,
                    trainable=False))

# 添加双向LSTM层
model.add(Bidirectional(LSTM(64, dropout=0.3, recurrent_dropout=0.2, return_sequences=True)))
model.add(Dropout(0.2))

# 添加另一个双向LSTM层
model.add(Bidirectional(LSTM(32, dropout=0.2, recurrent_dropout=0.2)))

# 添加全连接层
#model.add(Dense(32, activation='relu'))
model.add(Dense(64, activation='tanh'))
model.add(Dropout(0.2))
model.add(Dense(1, activation='sigmoid'))# 输出层

optimizer = Adam(learning_rate=0.001)  # 设置学习率 （为超参数可更改）

class F1Score(Callback):
    def __init__(self, training_data, training_labels, validation_data, validation_labels):
        super(F1Score, self).__init__()
        self.x_train, self.y_train = training_data, training_labels
        self.x_val, self.y_val = validation_data, validation_labels
        self.f1_scores = []
        self.recall_scores = []

    def on_epoch_end(self, epoch, logs=None):
        # 训练集上的评估
        y_train_pred = (self.model.predict(self.x_train) > 0.5).astype(int)
        train_f1 = f1_score(self.y_train, y_train_pred)
        train_recall = recall_score(self.y_train, y_train_pred)
        logs['f1_score_train'] = train_f1
        logs['recall_score_train'] = train_recall
        self.f1_scores.append(train_f1)
        self.recall_scores.append(train_recall)

        # 验证集上的评估
        y_val_pred = (self.model.predict(self.x_val) > 0.5).astype(int)
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_recall = recall_score(self.y_val, y_val_pred)
        logs['f1_score_val'] = val_f1
        logs['recall_score_val'] = val_recall

        print(
            f'Epoch {epoch + 1}, F1 Score Train: {train_f1:.4f}, Recall Train: {train_recall:.4f}, F1 Score Val: {val_f1:.4f}, Recall Val: {val_recall:.4f}')

# 准备标签
train_labels = train_df['RATING'].values
val_labels = val_df['RATING'].values

f1_callback = F1Score(train_data, train_labels, val_data, val_labels)


# 编译模型
model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# 训练模型，加入自定义回调函数
history = model.fit(train_data, train_labels, epochs=10, batch_size=50,
                    validation_data=(val_data, val_labels), callbacks=[f1_callback])

# 在测试集上评估模型，F1和召回率需要手动计算
test_labels = test_df['RATING'].values
loss, accuracy = model.evaluate(test_data, test_labels)
y_test_pred = (model.predict(test_data) > 0.5).astype(int)
test_f1 = f1_score(test_labels, y_test_pred)
test_recall = recall_score(test_labels, y_test_pred)

print(f'Test loss: {loss}, Test accuracy: {accuracy},Test F1 Score: {test_f1:.4f}, Test Recall Score: {test_recall:.4f}')



# 从历史数据中提取损失和准确率
train_loss = history.history['loss']
val_loss = history.history['val_loss']
train_accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']

# 提取验证的F1分数和召回率
val_f1 = [logs['val_f1'] for logs in history.history if 'val_f1' in logs]
val_recall = [logs['val_recall'] for logs in history.history if 'val_recall' in logs]


# 在测试集上评估模型
test_labels = test_df['RATING'].values
loss, accuracy = model.evaluate(test_data, test_labels)
print(f'Test loss: {loss}, Test accuracy: {accuracy}')


# 绘制损失和准确率的曲线图
plt.figure(figsize=(10, 5))

# 损失
plt.subplot(1, 2, 1)
plt.title('Loss')
plt.plot(train_loss, label='Train Loss')
plt.plot(val_loss, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# 准确率
plt.subplot(1, 2, 2)
plt.title('Accuracy')
plt.plot(train_accuracy, label='Train Accuracy')
plt.plot(val_accuracy, label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()


# 显示图表
plt.tight_layout()
plt.show()

model_save_path = 'myLSTM_10_0.001_50'
model.save(model_save_path)
