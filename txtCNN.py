
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import time
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from collections import Counter
from torch.utils.data import TensorDataset,DataLoader
from torch.optim.lr_scheduler import StepLR, ExponentialLR, CosineAnnealingLR
import pandas as pd
from gensim.models import KeyedVectors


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
max_features = 20000  # 根据实际情况设置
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

# 设置序列的最大长度
max_seq_len = 100  # 根据你的数据设置合适的长度
train_data = pad_sequences(train_sequences, maxlen=max_seq_len)
val_data = pad_sequences(val_sequences, maxlen=max_seq_len)
test_data = pad_sequences(test_sequences, maxlen=max_seq_len)


print(embedding_matrix.shape)
assert embedding_matrix.shape == (len(word_index) + 1, 50)

#模型配置
class CONFIG():
    update_w2v = True
    vocab_size = len(word_index) + 1  # 词汇量，与embedding_matrix中的词汇量一致
    n_class = 2                       # 分类数：分别为pos和neg
    embedding_dim = 50                # 词向量维度
    drop_keep_prob = 0.7              # dropout层，参数keep的比例
    kernel_num = 32                   # 卷积层filter的数量
    kernel_size = [3 ,4 ,5]           # 卷积核的尺寸
    pretrained_embed =embedding_matrix # 预训练的词嵌入模型

"""
class CONFIG:  
    def __init__(self, update_w2v=False, embedding_dim=50, drop_keep_prob=0.7, kernel_num=64, kernel_size=[3, 4, 5]):  
        self.update_w2v = update_w2v  
        self.embedding_dim = embedding_dim  
        self.drop_keep_prob = drop_keep_prob  
        self.kernel_num = kernel_num  
        self.kernel_size = kernel_size  
        self.n_class = 2  # 假设您始终进行二元分类  
        self.pretrained_embed = None  # 初始化预训练词嵌入为None，稍后再设置  
        self.vocab_size = None  # 初始化词汇量大小为None，稍后再设置  
  
    def set_pretrained_embed(self, embedding_matrix):  
        self.vocab_size = embedding_matrix.shape[0]  
        self.pretrained_embed = embedding_matrix  
  
# 实例化CONFIG类，并设置参数  
config = CONFIG()  
  
# 在需要的时候设置预训练的词嵌入  
config.set_pretrained_embed(embedding_matrix)
"""


class TextCNN(nn.Module):
    def __init__(self, config):
        super(TextCNN, self).__init__()
        update_w2v = config.update_w2v
        vocab_size = config.vocab_size
        n_class = config.n_class
        embedding_dim = config.embedding_dim
        kernel_num = config.kernel_num
        kernel_size = config.kernel_size
        drop_keep_prob = config.drop_keep_prob
        pretrained_embed = config.pretrained_embed

        # 使用预训练的词向量
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embed))
        self.embedding.weight.requires_grad = update_w2v
        # 卷积层
        self.conv1 = nn.Conv2d(1, kernel_num, (kernel_size[0], embedding_dim))
        self.conv2 = nn.Conv2d(1, kernel_num, (kernel_size[1], embedding_dim))
        self.conv3 = nn.Conv2d(1, kernel_num, (kernel_size[2], embedding_dim))
        # Dropout
        self.dropout = nn.Dropout(drop_keep_prob)
        # 全连接层
        self.fc = nn.Linear(len(kernel_size) * kernel_num, n_class)

    @staticmethod
    def conv_and_pool(x, conv):
        # x: (batch, 1, sentence_length,  )
        x = conv(x)
        # x: (batch, kernel_num, H_out, 1)
        x = F.relu(x.squeeze(3))
        # x: (batch, kernel_num, H_out)
        x = F.max_pool1d(x, x.size(2)).squeeze(2)
        #  (batch, kernel_num)
        return x

    def forward(self, x):
        x = x.to(torch.int64)
        x = self.embedding(x)
        x = x.unsqueeze(1)
        x1 = self.conv_and_pool(x, self.conv1)  # (batch, kernel_num)
        x2 = self.conv_and_pool(x, self.conv2)  # (batch, kernel_num)
        x3 = self.conv_and_pool(x, self.conv3)  # (batch, kernel_num)
        x = torch.cat((x1, x2, x3), dim=1)  # (batch, 3 * kernel_num)
        x = self.dropout(x)
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


config = CONFIG()          # 配置模型参数
learning_rate = 0.001    # 学习率
BATCH_SIZE = 50            # 训练批量
EPOCHS = 10                 # 训练轮数
model_path = None          # 预训练模型路径
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

train_labels = train_df['RATING'].values
val_labels = val_df['RATING'].values
test_labels = test_df['RATING'].values

# print(type(embedding_matrix))
# print(type(train_labels))
# print(type(train_sequences))

if isinstance(train_data, list):
    train_data = np.array(train_data)
else:
    # 如果它已经是 numpy 数组，则直接使用它
    train_data = train_data

if isinstance(val_data, list):
    val_data = np.array(val_data)
else:
    # 如果它已经是 numpy 数组，则直接使用它
    val_data = val_data
#加载训练数据
train_dataset = TensorDataset(torch.from_numpy(train_data).type(torch.float),
                              torch.from_numpy(train_labels).type(torch.long))
train_dataloader = DataLoader(dataset = train_dataset, batch_size = BATCH_SIZE,
                              shuffle = True, num_workers = 0)

val_dataset = TensorDataset(torch.from_numpy(val_data).type(torch.float),
                              torch.from_numpy(val_labels).type(torch.long))
val_dataloader = DataLoader(dataset = val_dataset, batch_size = BATCH_SIZE,
                              shuffle = False, num_workers = 0)

#训练
# 配置模型，是否继续上一次的训练
model = TextCNN(config)
if model_path:
    model.load_state_dict(torch.load(model_path))
model.to(DEVICE)


optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,weight_decay=1e-5)

# 设置损失函数
criterion = nn.CrossEntropyLoss()
scheduler = StepLR(optimizer, step_size=5)

def train(dataloader, epoch):
    # 定义训练过程
    train_loss, train_acc = 0.0, 0.0
    count, correct = 0, 0
    for batch_idx, (x,y) in enumerate(dataloader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        correct += (output.argmax(1) == y).float().sum().item()
        count += len(x)

        if (batch_idx + 1) % 100 == 0:
            print('train epoch: {} [{}/{} ({:.0f}%)]\tloss: {:.6f}'.format(
                epoch, batch_idx * len(x), len(dataloader.dataset),
                       100. * batch_idx / len(dataloader), loss.item()))

    train_loss *= BATCH_SIZE
    train_loss /= len(dataloader.dataset)
    train_acc = correct / count
    print('\ntrain epoch: {}\taverage loss: {:.6f}\taccuracy:{:.4f}%\n'.format(epoch, train_loss, 100. * train_acc))
    scheduler.step()
    return train_loss, train_acc


def validation(dataloader, epoch):
    model.eval()
    # 验证过程
    val_loss, val_acc = 0.0, 0.0
    count, correct = 0, 0
    for _, (x, y) in enumerate(dataloader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        output = model(x)
        loss = criterion(output, y)
        val_loss += loss.item()
        correct += (output.argmax(1) == y).float().sum().item()
        count += len(x)

    val_loss *= BATCH_SIZE
    val_loss /= len(dataloader.dataset)
    val_acc = correct / count
    # 打印准确率
    #print('validation:train epoch: {}\taverage loss: {:.6f}\t accuracy:{:.2f}%\n'.format(epoch, val_loss, 100 * val_acc))
    print('Validation: Epoch {}, Average loss: {:.6f}, Accuracy: {:.2f}%'.format(epoch, val_loss, 100 * val_acc))
    return val_loss, val_acc


train_losses = []
train_acces = []
val_losses = []
val_acces = []

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = train(train_dataloader, epoch)
    val_loss, val_acc = validation(val_dataloader, epoch)
    train_losses.append(tr_loss)
    train_acces.append(tr_acc)
    val_losses.append(val_loss)
    val_acces.append(val_acc)

model_pth = 'model_' + str(time.time()) + '.pth'
torch.save(model.state_dict(), model_pth)

plt.figure(figsize=(10, 5))

# 绘制损失曲线
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.title('Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# 绘制准确率曲线
plt.subplot(1, 2, 2)
plt.plot(train_acces, label='Training Accuracy')
plt.plot(val_acces, label='Validation Accuracy')
plt.title('Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()


if isinstance(test_data, list):
    test_data = np.array(test_data)
else:
    # 如果它已经是 numpy 数组，则直接使用它
    test_data = test_data
# 设置超参数
model_path = model_pth    # 模型路径
# 加载测试集
test_dataset = TensorDataset(torch.from_numpy(test_data).type(torch.float),
                            torch.from_numpy(test_labels).type(torch.long))
test_dataloader = DataLoader(dataset = test_dataset, batch_size = BATCH_SIZE,
                            shuffle = False, num_workers = 0)

"""
# 读取模型
model = TextCNN(config)
model.load_state_dict(torch.load(model_path))

def test(dataloader):
    model.eval()
    model.to(DEVICE)
    # 测试过程
    count, correct = 0, 0
    for _, (x, y) in enumerate(dataloader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        output = model(x)
        correct += (output.argmax(1) == y).float().sum().item()
        count += len(x)

    # 打印准确率
    print('test accuracy:{:.2f}%.'.format(100 * correct / count))

test(test_dataloader)
"""


# 读取模型
model = TextCNN(config)
model.load_state_dict(torch.load(model_pth))
model.to(DEVICE)  # 确保模型在正确的设备上
model.eval()  # 设置模型为评估模式

# 定义测试函数
def test(dataloader):
    count, correct = 0, 0
    with torch.no_grad():  # 不需要计算梯度，节省内存和计算资源
        for _, (x, y) in enumerate(dataloader):
            x, y = x.to(DEVICE), y.to(DEVICE)
            output = model(x)
            _, predicted = torch.max(output, 1)  # 获取预测结果
            correct += (predicted == y).sum().item()
            count += len(x)
    accuracy = 100 * correct / count
    print('Test accuracy: {:.2f}%.'.format(accuracy))


# 调用测试函数
test(test_dataloader)