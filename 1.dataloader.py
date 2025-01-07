import pandas as pd
import numpy as np
from scipy.stats import norm
from lifelines import CoxPHFitter
from statsmodels.stats.multitest import multipletests
# 设置工作目录（Python通常用不同的方式处理文件路径和工作目录）
import os
#os.chdir("E:\\单细胞scRNA-Seq相关课题\\SC-DeepGraph\\SC-DeepGraph\\")
# 加载生存数据
survival_data = pd.read_csv("../datasets/clinical_data/TCGA_discovery_cohort.csv")
# 如果有多个列，确保列名与之后使用的列名一致，例如：
survival_data.columns = ['SampleID', 'Survival.time', 'Survival.statue']
# 加载基因表达数据
gene_expression_data = pd.read_csv("../datasets/RNAseq_expression/TCGA_discovery_cohort.csv")

#print(gene_expression_data.isnull().sum())
# 使用列的均值填充空值
#data_filled = gene_expression_data.fillna(gene_expression_data.mean())
# 使用中位数填充空值
#data_filled = gene_expression_data.fillna(gene_expression_data.median())
# 使用特定值填充空值，例如0
#gene_expression_data = gene_expression_data.fillna(0)
#print(gene_expression_data.isnull().sum())
# 转置基因表达数据以匹配生存数据的结构（行为样本，列为基因）
#gene_expression_data = gene_expression_data.transpose()
# 通常第一行转置后成为列名，所以可能需要修正
geneid = gene_expression_data.iloc[:, 0] # 抓取第一行为header
gene_expression_data = gene_expression_data.iloc[:, 1:] # 取数据少掉header行
gene_expression_data.index = geneid # 设置新header
#gene_expression_data.columns[0] = ['SampleID']
SampleID = gene_expression_data.columns
# 删除含有空值的列
#data_cleaned = data.loc[~(data == 0).all(axis=1)]
# 确保两个DataFrame的索引是样本ID，以便可以按样本ID合并
# 删除所有值全为0的列
gene_expression_data = gene_expression_data.loc[:, ~(gene_expression_data == 0).all(axis=0)]

survival_data.set_index('SampleID', inplace=True)
#gene_expression_data.set_index('SampleID', inplace=True)

# 合并DataFrame
#data = pd.concat([survival_data, gene_expression_data], axis=1)
print("开始提取预后特征")

# 进行Cox比例风险模型分析
def compute_coxph(data, column):
    cph = CoxPHFitter()
    cph.fit(data[['Survival.time', 'Survival.statue', column]], duration_col='Survival.time', event_col='Survival.statue')
    summary = cph.summary
    return cph.concordance_index_, summary.loc[column, 'p'], summary.loc[column, 'exp(coef)']

#cols = data.columns[2:]
#results = {col: compute_coxph(data, col) for col in cols}
#cc = pd.DataFrame(results, index=['Cindex', 'Pvalue', 'HR']).transpose()

# 清理数据并选出显著的基因
#cc = cc.dropna()
#prognosis_genes = cc.index[cc['Pvalue'] < 0.05]

# 过滤基因表达数据
prognosis_genes = pd.read_csv("../datasets/Prognosis.gene.csv")

genes_of_interest = [gene for gene in prognosis_genes.iloc[:, 0] if gene in gene_expression_data.index]

gene_expression = gene_expression_data.loc[genes_of_interest]

# 计算均值和标准差
gene_means = gene_expression.mean(axis=1)
gene_sds = gene_expression.std(axis=1)

# 计算Z得分
z_scores = (gene_expression.sub(gene_means, axis=0)).div(gene_sds, axis=0)

# 计算p值和FDR校正
p_values = 2 * norm.sf(np.abs(z_scores))
p_score = -np.log2(p_values)
p_score = pd.DataFrame(p_score, index=genes_of_interest, columns=SampleID)

key_genes_dict = {}  # 使用字典来存储每列的关键基因列表，键为列名
# 遍历每一列
for column in p_score.columns:
    # 获取一列，按值降序排序
    sorted_scores = p_score[column].sort_values(ascending=False)
    # 获取前100个基因名
    top_genes = sorted_scores.head(100).index.tolist()
    # 将基因名列表与列名关联并存储在字典中
    key_genes_dict[column] = top_genes

np.save(f'../datasets/TopGene/Discovery_TopGene.npy', np.array(key_genes_dict, dtype=object))
print("提取top100基因完成")
