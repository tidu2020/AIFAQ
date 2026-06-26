# -*- coding: utf-8 -*-
"""
知识库与问答匹配逻辑模块

"""

import re


# ============================================================
# 一、构建知识库：预设 20 个 AI 基础相关问题及答案
# ============================================================
knowledge_base = {
    "什么是人工智能": "人工智能（AI）是研究、开发用于模拟、延伸和扩展人类智能的理论、方法、技术及应用系统的一门新兴技术科学。",
    "Python在人工智能中的作用": "Python 语法简洁、生态丰富，拥有 NumPy、Pandas、TensorFlow、PyTorch 等库，是人工智能开发的主流语言，便于算法实现与模型训练。",
    "机器学习和深度学习的区别": "机器学习是通过数据训练模型以完成预测的统称；深度学习是机器学习的子集，使用多层神经网络自动提取特征，适合处理图像、语音等非结构化数据。",
    "什么是监督学习": "监督学习是利用带有标签的训练数据进行模型学习，常见任务包括分类和回归，例如垃圾邮件识别、房价预测。",
    "什么是无监督学习": "无监督学习是在无标签数据上发现内在结构，常见方法有聚类（K-Means）、降维（PCA）等。",
    "什么是神经网络": "神经网络是一种模拟生物神经元结构的计算模型，由输入层、隐藏层、输出层组成，通过权重和激活函数处理信息。",
    "什么是过拟合": "过拟合指模型在训练集上表现过好，但在测试集或新数据上泛化能力差，常通过正则化、增加数据、Dropout 等方式缓解。",
    "什么是梯度下降": "梯度下降是一种优化算法，通过沿损失函数负梯度方向迭代更新参数，以最小化损失函数，是训练神经网络的核心方法。",
    "什么是卷积神经网络（CNN）": "卷积神经网络（CNN）是一种带有卷积层和池化层的深度学习模型，特别适用于图像识别、计算机视觉等任务。",
    "什么是循环神经网络（RNN）": "循环神经网络（RNN）通过隐藏状态保存历史信息，适合处理序列数据，如自然语言处理、时间序列预测。",
    "什么是自然语言处理": "自然语言处理（NLP）是让计算机理解、生成和处理人类自然语言的技术，典型应用包括机器翻译、问答系统、文本分类。",
    "什么是强化学习": "强化学习通过智能体与环境交互，根据奖励信号学习最优策略，典型例子为 AlphaGo 和机器人控制。",
    "什么是决策树": "决策树是一种基于树形结构进行决策的监督学习算法，内部节点为特征测试，叶子节点为类别或值，易于理解和解释。",
    "什么是损失函数": "损失函数用于衡量模型预测值与真实值之间的差距，常见有均方误差（MSE）、交叉熵等，是模型优化的目标。",
    "什么是激活函数": "激活函数为神经网络引入非线性，常见有 Sigmoid、Tanh、ReLU 等，使网络能够拟合复杂函数关系。",
    "什么是过拟合的解决办法": "缓解过拟合的方法包括：增加训练数据、正则化（L1/L2）、Dropout、早停、数据增强、降低模型复杂度等。",
    "什么是迁移学习": "迁移学习是将已训练好的模型参数迁移到新任务上，通过微调获得良好性能，可节省训练时间与数据量。",
    "什么是生成对抗网络": "生成对抗网络（GAN）由生成器和判别器组成，通过博弈训练生成逼真数据，常用于图像生成、风格迁移。",
    "什么是人工智能的三大学派": "AI 三大学派为符号主义（基于逻辑推理）、连接主义（基于神经网络）、行为主义（基于进化与强化学习）。",
    "什么是特征工程": "特征工程是从原始数据中构造有效特征的过程，包括特征提取、特征选择、特征变换等，对模型性能影响重大。",
}

# ============================================================
# 二、提取核心关键词并存入集合（去重）；按关键词分类
# ============================================================
STOP_WORDS = {
    "什么", "是", "的", "在", "和", "与", "及", "了", "吗", "呢", "啊",
    "作用", "区别", "之间", "中", "等", "主要", "通常", "一般", "如何", "怎么",
    # 无实义单字（防止噪声匹配）
    "一", "下", "上", "个", "们", "这", "那", "之", "其", "也", "都", "就",
    "把", "被", "让", "给", "到", "从", "对", "为", "以", "于", "而", "及",
    "介", "绍", "种", "类", "样", "些", "此", "该", "某", "每", "各", "另",
    "说", "讲", "谈", "论", "请", "能", "可", "会", "应", "该", "要", "想",
    "有", "无", "没", "不", "未", "已", "曾", "正", "将", "且", "并", "或",
    # 疑问/语气/动作单字（"怎么办"、"是什么"等高频噪声字）
    "么", "怎", "办", "啥", "吗", "呢", "吧", "哦", "呀", "哎",
    "啥", "哪", "谁", "哪", "几", "多", "少", "什",
}


def extract_keywords(text):
    """从文本中提取核心关键词：双字词为主，单字/英文/数字为辅，严格过滤停用词。

    返回 (keywords, bigram_keywords) 二元组:
      - keywords: 全部关键词集合（含单字+双字+英文）
      - bigram_keywords: 仅双字关键词集合（用于强匹配，避免单字噪声）
    """
    tokens = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fa5]", text)
    chinese_chars = [t for t in tokens if re.match(r"[\u4e00-\u9fa5]", t)]
    keywords = set()
    bigrams = set()
    # 单字关键词：仅保留非停用字
    for ch in chinese_chars:
        if ch not in STOP_WORDS:
            keywords.add(ch)
    # 双字关键词：双字中任一字为停用字则跳过
    for i in range(len(chinese_chars) - 1):
        a, b = chinese_chars[i], chinese_chars[i + 1]
        if a in STOP_WORDS or b in STOP_WORDS:
            continue
        bi = a + b
        if bi not in STOP_WORDS:
            keywords.add(bi)
            bigrams.add(bi)
    # 英文/数字关键词
    for t in tokens:
        if re.match(r"[A-Za-z0-9]+", t) and t.lower() not in STOP_WORDS:
            keywords.add(t.lower())
    return keywords, bigrams


def _build_index():
    """构建知识库索引，返回 (question_keywords, question_bigrams)。"""
    qk = {}
    qb = {}
    for q in knowledge_base.keys():
        kws, bis = extract_keywords(q)
        qk[q] = kws
        qb[q] = bis
    return qk, qb


# 每个知识库问题对应的核心关键词集合
question_keywords, question_bigrams = _build_index()

# 所有核心关键词的集合（自动去重）
all_keywords = set()
for kws in question_keywords.values():
    all_keywords.update(kws)

# 按关键词分类：{关键词: [相关问题列表]}（倒排索引，优化查询）
keyword_index = {}
for q, kws in question_keywords.items():
    for kw in kws:
        keyword_index.setdefault(kw, []).append(q)


# ============================================================
# 三、问答匹配：关键词集合求交集，交集最大者即最佳匹配
# ============================================================
def match_answer(user_question):
    """根据用户问题返回最佳匹配答案，未匹配返回提示语。

    匹配策略（双轨强匹配，避免单字噪声）：
      1. 提取用户问题的双字关键词集合 user_bigrams
      2. 与每个知识库问题的双字关键词集合求交集
      3. 取双字交集最大者为最佳匹配
      4. 若所有双字交集均为空（即无实义词命中），视为未匹配
      5. 特殊：纯英文提问（如"CNN"）按全部关键词集合匹配
    """
    user_kws, user_bigrams = extract_keywords(user_question)
    if not user_kws:
        return "抱歉，未找到相关答案，请尝试其他问题"

    best_question = None
    best_score = 0

    # 主策略：双字关键词交集（实义匹配，抗噪声）
    if user_bigrams:
        for q, q_bis in question_bigrams.items():
            intersection = user_bigrams & q_bis
            score = len(intersection)
            if score > best_score:
                best_score = score
                best_question = q

    # 兜底：纯英文/数字提问（无双字但有关键词），按全部关键词集合匹配
    if best_question is None and not user_bigrams:
        for q, q_kws in question_keywords.items():
            intersection = user_kws & q_kws
            score = len(intersection)
            if score > best_score:
                best_score = score
                best_question = q

    if best_question is None or best_score == 0:
        return "抱歉，未找到相关答案，请尝试其他问题"
    return knowledge_base[best_question]


def get_stats():
    """返回知识库统计信息，供前端展示。"""
    return {
        "question_count": len(knowledge_base),
        "keyword_count": len(all_keywords),
        "questions": list(knowledge_base.keys()),
    }
