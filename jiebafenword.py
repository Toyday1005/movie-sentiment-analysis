# 清洗数据
import jieba
import pandas as pd
import re



df = pd.read_csv('E:\pythonProject\.idea\classified_dataset.csv')
#去停用词
path_stopwords = r'E:\pythonProject\.idea\stopwords.txt'
def load_stopwords(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        stopwords = [line.strip() for line in lines]
    return stopwords

stopwords = load_stopwords(path_stopwords)
stopwords_list = list(set(stopwords))  # 转换为集合以去重，然后再转回列表


def clean_text(text, stopwords_list):
    # 去除HTML标签
    text = re.sub(r'<[^>]*>', '', text)
    # 去除URL
    text = re.sub(r'http\S+', '', text)
    # 去除非中英文字符、空格，并转换为小写（仅对英文）
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z\s]', '', text)
    text = text.lower()  # 将整个文本转换为小写，以处理英文文本

    # 分词
    seg_words = []
    words = re.findall(r'[\u4e00-\u9fa5]+|[a-zA-Z]+\'[a-zA-Z]+|[a-zA-Z]+', text)
    for word in words:
        if re.match(r'[\u4e00-\u9fa5]+', word):
            seg_words.extend(jieba.cut(word))

            # 过滤停用词
    filtered_words = [word for word in seg_words if word not in stopwords_list]

    # 去除多余的空格，并返回过滤后的文本
    filtered_text = ' '.join(filtered_words).strip()
    return filtered_text

df['CONTENT'] = df['CONTENT'].astype(str)

df['clean_comment'] = df['CONTENT'].apply(lambda x: clean_text(x, stopwords_list))
# 选择需要的列：RATING 和 清洗分词后的列
selected_columns = ['RATING', 'clean_comment']
df_selected = df[selected_columns]

# 保存新的CSV文件，只包含所选的列
df_selected.to_csv('cleaned_reviews.csv', index=False, encoding='utf-8-sig')

# 查看清洗和分词后的评论
print(df_selected.head())




"""
def clean_chinese_text(text):
    text = re.sub(r'<[^>]*>', '', text)  # 去除HTML标签
    text = re.sub(r'http\S+', '', text)  # 去除URL
    text = re.sub(r'[^\u4e00-\u9fa5\w\s]', '', text)  # 去除非中文字符、字母、数字、空格
    text = re.sub(r'\s+', ' ', text).strip()  # 去除多余的空格
    # 分词
    if 'seg_words' in locals() or 'seg_words' in globals():  # 检查变量是否已定义，避免重复分词
        return text
    seg_list = jieba.cut(text, cut_all=False)
    seg_words = ' '.join(seg_list)
    return seg_words

# 应用清洗函数到评论列
"""




