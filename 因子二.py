import pandas as pd
import os

struct_path = r"C:\Users\windy\Desktop\结构化建模(滚动20日).excel"
text_path = r"C:\Users\windy\Desktop\非结构化文本映射表(2).excel"

print("1. 检查物理文件是否存在:")
print("结构化文件存在:", os.path.exists(struct_path))
print("非结构化文件存在:", os.path.exists(text_path))

print("\n2. 尝试读取前5行并打印列名:")
try:
    df1 = pd.read_csv(struct_path)
    print("结构化表列名:", df1.columns.tolist()[:5])
    df2 = pd.read_csv(text_path)
    print("非结构化表列名:", df2.columns.tolist()[:5])
except Exception as e:
    print("读取发生错误，具体信息为:", str(e))