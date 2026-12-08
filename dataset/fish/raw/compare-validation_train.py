import pandas as pd
from rdkit import Chem


# 1. 定义 SMILES 标准化函数 (Canonicalization)
def canonicalize_smiles(smiles_str):
    """将 SMILES 转换为标准的 Canonical SMILES；若无效则返回 None"""
    if pd.isna(smiles_str):
        return None
    try:
        mol = Chem.MolFromSmiles(str(smiles_str).strip())
        if mol is not None:
            return Chem.MolToSmiles(mol, canonical=True)
        return None
    except Exception:
        return None


# 2. 兼容不同编码的安全读取函数
def read_csv_safe(file_path):
    for enc in ["gbk"]:
        try:
            return pd.read_csv(file_path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法正确读取文件: {file_path}")


# 3. 读取数据文件
fish_processed_path = "ecotox-fish_processed.csv"
fish_train_path = "fish.csv"

df_processed = read_csv_safe(fish_processed_path)
df_train = read_csv_safe(fish_train_path)

# 4. 生成标准化 SMILES 列 (用于精准比对)
print("正在对 SMILES 进行标准化处理...")
df_processed["canonical_smiles"] = df_processed["smiles"].apply(
    canonicalize_smiles
)
df_train["canonical_smiles"] = df_train["smiles"].apply(canonicalize_smiles)

# 过滤掉无法解析的无效 SMILES 记录
df_processed_valid = df_processed.dropna(
    subset=["canonical_smiles"]
).copy()
df_train_valid = df_train.dropna(subset=["canonical_smiles"]).copy()

# ==========================================
# 需求一：在 fish_processd 中存在，但在 fish_train 中不存在的分子
# ==========================================
train_canonical_set = set(df_train_valid["canonical_smiles"])

# 筛选出不在训练集中的分子
df_only_in_processed = df_processed_valid[
    ~df_processed_valid["canonical_smiles"].isin(train_canonical_set)
].copy()

# 删除辅助列，保留 fish_processd 的原始列及结构
df_only_in_processed = df_only_in_processed.drop(columns=["canonical_smiles"])

output_diff_file = "fish_processed_only.csv"
df_only_in_processed.to_csv(
    output_diff_file, index=False, encoding="gbk"
)
print(
    f"1. 仅存在于 fish_processd.csv 的分子已保存至: {output_diff_file} (共 {len(df_only_in_processed)} 条)"
)

# ==========================================
# 需求二：在两个文件中都存在的分子，保留两个文件的所有数据（同一行）
# ==========================================
# 使用 inner join 合并，指定后缀区分两个文件中重名的列（如 smiles -> smiles_processed, smiles_train）
df_common = pd.merge(
    df_processed_valid,
    df_train_valid,
    on="canonical_smiles",
    how="inner",
    suffixes=("_processed", "_train"),
)

# 整理列顺序：将比对的标准化 SMILES 放到最前，后续接两表的所有字段
columns_order = ["canonical_smiles"] + [
    col for col in df_common.columns if col != "canonical_smiles"
]
df_common = df_common[columns_order]

output_common_file = "fish_common_molecules.csv"
df_common.to_csv(output_common_file, index=False, encoding="gbk")
print(
    f"2. 两个文件中均存在的交集分子已合并保存至: {output_common_file} (共 {len(df_common)} 条)"
)
