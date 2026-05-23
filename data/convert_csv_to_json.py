import csv
import json
import os
from pathlib import Path

def convert_csv_to_json_folder(csv_file_path, output_base_dir="./"):
    """
    将CSV文件中的每行数据转换为单独的JSON文件
    
    Args:
        csv_file_path: CSV文件路径
        output_base_dir: 输出基础目录
    """
    # 获取CSV文件名（不含扩展名）
    csv_filename = Path(csv_file_path).stem
    
    # 创建以CSV文件名命名的输出文件夹
    output_dir = os.path.join(output_base_dir, csv_filename)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"正在处理文件: {csv_file_path}")
    print(f"输出目录: {output_dir}")
    
    # 读取CSV文件并转换每一行为JSON
    with open(csv_file_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        
        for row_num, row in enumerate(reader, 1):
            try:
                # 获取uid作为文件名
                uid = row.get('uid')
                if not uid:
                    print(f"警告: 第{row_num}行缺少uid字段，跳过")
                    continue
                
                # 处理hard_logic_py字段 - 将其转换为列表
                if 'hard_logic_py' in row and row['hard_logic_py']:
                    # 如果hard_logic_py是字符串格式，需要解析为列表
                    hard_logic_str = row['hard_logic_py']
                    # 尝试解析为Python列表格式
                    try:
                        # 移除可能的引号和转义字符
                        if hard_logic_str.startswith('[') and hard_logic_str.endswith(']'):
                            # 简单的字符串分割处理
                            items = []
                            current_item = ""
                            in_quotes = False
                            i = 1  # 跳过开头的[
                            while i < len(hard_logic_str) - 1:  # 跳过结尾的]
                                char = hard_logic_str[i]
                                if char == '"' and (i == 0 or hard_logic_str[i-1] != '\\'):
                                    in_quotes = not in_quotes
                                elif char == ',' and not in_quotes:
                                    if current_item.strip():
                                        # 清理项目
                                        item = current_item.strip().strip('"').replace('\\"', '"')
                                        items.append(item)
                                    current_item = ""
                                else:
                                    current_item += char
                                i += 1
                            if current_item.strip():
                                item = current_item.strip().strip('"').replace('\\"', '"')
                                items.append(item)
                            row['hard_logic_py'] = items
                        else:
                            # 如果不是列表格式，保持原样或设为空列表
                            row['hard_logic_py'] = [hard_logic_str] if hard_logic_str else []
                    except Exception as e:
                        print(f"警告: 解析hard_logic_py失败 (uid: {uid}): {e}")
                        row['hard_logic_py'] = []
                
                # 处理其他可能需要转换的字段
                # 将布尔字符串转换为布尔值
                for bool_field in ['limit_rooms', 'limits_room_type']:
                    if bool_field in row:
                        val = row[bool_field]
                        if isinstance(val, str):
                            row[bool_field] = val.lower() in ['true', '1', 'yes']
                
                # 将数字字符串转换为数字
                for num_field in ['days', 'people_number']:
                    if num_field in row and row[num_field]:
                        try:
                            row[num_field] = int(row[num_field])
                        except ValueError:
                            pass
                
                # 创建JSON文件
                json_filename = f"{uid}.json"
                json_filepath = os.path.join(output_dir, json_filename)
                
                with open(json_filepath, 'w', encoding='utf-8') as jsonfile:
                    json.dump(row, jsonfile, ensure_ascii=False, indent=4)
                
                if row_num % 100 == 0:
                    print(f"已处理 {row_num} 行...")
                    
            except Exception as e:
                print(f"错误: 处理第{row_num}行时出错: {e}")
                continue
    
    print(f"完成! 共处理 {row_num} 行数据")
    print(f"JSON文件保存在: {output_dir}")

def process_all_csv_files(preference_dir="data/preference", output_base_dir="data/preference_json"):
    """
    处理preference目录下的所有CSV文件
    """
    csv_files = list(Path(preference_dir).glob("*.csv"))
    
    if not csv_files:
        print(f"在 {preference_dir} 目录下没有找到CSV文件")
        return
    
    print(f"找到 {len(csv_files)} 个CSV文件")
    
    for csv_file in csv_files:
        try:
            convert_csv_to_json_folder(str(csv_file), output_base_dir)
            print("-" * 50)
        except Exception as e:
            print(f"处理文件 {csv_file} 时出错: {e}")
            print("-" * 50)

if __name__ == "__main__":
    convert_csv_to_json_folder("preference/preference1_base50.csv")
