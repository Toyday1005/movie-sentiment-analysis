"""

"""


from collections import Counter
import numpy as np
import gensim.models
import pandas as pd

classes = {'pos':0, 'neg':1}

def build_word2id():
    '''
    :return: word2id 语料文本中包含的词汇集
    '''
    word2id = {'_PAD_':0}
    path = ['E:\\pythonProject\\.idea\dataProcess\\train_dataset.csv',
             'E:\\pythonProject\\.idea\dataProcess\\val_dataset.csv']
    for _path in path:
        with open(_path, encoding='utf-8') as f:
            for line in f.readlines():
                sp = line.strip().split()
                # 根据数据集，sp[0]是label，即0,1，因此在构建词汇表时除去
                for word in sp[1:]:
                    if word not in word2id.keys():
                        word2id[word] = len(word2id)
    return word2id

word2id = build_word2id()
vocab_size = len(word2id)
print('词汇量：',vocab_size)

def build_word2vec(fname, word2id, save_to_path=None):
    '''
    :param fname: 预训练的Word2vec
    :param word2id: 语料文本中包含的词汇集
    :param save_to_path: 保存训练语料库中的词组对应的word2vec到本地
    :return: 语料文本中词汇集对应的word2vec向量{id:word2vec}
    '''
    n_words = max(word2id.values()) + 1
    model = gensim.models.KeyedVectors.load_word2vec_format(fname, binary=True)
    word_vecs = np.array(np.random.uniform(-1.,1.,[n_words, model.vector_size]))
    for word in word2id.keys():
        try:
            word_vecs[word2id[word]] = model[word]
        except KeyError:
            pass
    if save_to_path:
        with open(save_to_path, 'w', encoding='utf-8') as f:
            for vec in word_vecs:
                vec = [str(w) for w in vec]
                f.write(''.join(vec))
                f.write('\n')
    return word_vecs

word2vec = build_word2vec('data/Dataset/wiki_word2vec_50.bin',word2id)
# 将预训练的词向量转换为paddlepaddle中embedding层的权重，同时允许微调
w_param_attrs = fluid.ParamAttr(
    name = 'emb_weight',
    learning_rate=0.01,
    initializer=fluid.initializer.NumpyArrayInitializer(word2vec),
    trainable=True
)
print('shape of word2vec：', word2vec.shape)
print(word2vec[0])