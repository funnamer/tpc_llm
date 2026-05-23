#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
遍历 dpo_data 目录下所有 JSON 文件，去除字符串值中的单引号，将 \\n 转换为 \n，并覆盖原文件
"""

import json
import os
from pathlib import Path


def remove_single_quotes_from_strings(obj):
    """
    递归处理对象，去除字符串值两端的单引号
    例如: "'result=(day_count(plan)==1)'" -> "result=(day_count(plan)==1)"
    """
    if isinstance(obj, dict):
        return {key: remove_single_quotes_from_strings(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [remove_single_quotes_from_strings(item) for item in obj]
    elif isinstance(obj, str):
        # 如果字符串以单引号开始和结束，去掉它们
        if obj.startswith("'") and obj.endswith("'") and len(obj) >= 2:
            return obj[1:-1]
        return obj
    else:
        return obj


def process_hard_logic_py_strings(obj):
    """
    递归处理对象，只针对 hard_logic_py 字段中的字符串进行处理：
    1. 去除字符串值两端的单引号
    2. 将字符串中的 \\n 转换为 \n
    """
    if isinstance(obj, dict):
        result = {}
        for key, value in obj.items():
            if key == 'hard_logic_py' and isinstance(value, list):
                # 对 hard_logic_py 列表中的每个字符串进行特殊处理
                result[key] = [process_string_for_hard_logic(item) if isinstance(item, str) else item for item in value]
            else:
                # 其他字段递归处理
                result[key] = process_hard_logic_py_strings(value)
        return result
    elif isinstance(obj, list):
        return [process_hard_logic_py_strings(item) for item in obj]
    else:
        return obj


def process_string_for_hard_logic(s):
    """
    处理 hard_logic_py 中的单个字符串：
    1. 去除两端的单引号
    2. 将 \\n 转换为 \n
    """
    # 如果字符串以单引号开始和结束，去掉它们
    if s.startswith("'") and s.endswith("'") and len(s) >= 2:
        s = s[1:-1]
    # 将字符串中的 \\n 转换为 \n
    s = s.replace('\\n', '\n')
    return s


def process_json_file(file_path):
    """处理单个 JSON 文件"""
    try:
        # 读取 JSON 文件
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 处理数据，只处理 hard_logic_py 字段
        processed_data = process_hard_logic_py_strings(data)
        
        # 写回文件（覆盖）
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, ensure_ascii=False, indent=2)
        
        return True
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {e}")
        return False


def main():
    """主函数：遍历 dpo_data 目录下的所有 JSON 文件"""
    base_dir = Path(__file__).parent
    
    # 统计信息
    total_files = 0
    processed_files = 0
    failed_files = 0
    
    # 遍历所有子目录
    for json_file in base_dir.rglob('*.json'):
        total_files += 1
        print(f"正在处理: {json_file.relative_to(base_dir)}")
        
        if process_json_file(json_file):
            processed_files += 1
        else:
            failed_files += 1
    
    # 输出统计信息
    print("\n" + "="*50)
    print(f"处理完成！")
    print(f"总文件数: {total_files}")
    print(f"成功处理: {processed_files}")
    print(f"失败: {failed_files}")
    print("="*50)


if __name__ == '__main__':
    main()
