#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
脚本功能：检查 dpo_res 文件夹下所有 JSON 文件的 hard_logic_py 字段
如果缺少天数和人数的检查行，则自动添加
"""

import json
import os
import glob


def check_and_add_logic(file_path):
    """检查并添加天数和人数检查逻辑"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取必要字段
        days = data.get('days')
        people_number = data.get('people_number')
        hard_logic_py = data.get('hard_logic_py', [])
        
        if days is None or people_number is None:
            print(f"跳过 {os.path.basename(file_path)}: 缺少 days 或 people_number 字段")
            return False
        
        # 检查是否已存在独立的天数和人数的检查行
        has_day_check = any(line.strip() == f"result=(day_count(plan)=={days})" for line in hard_logic_py)
        has_people_check = any(line.strip() == f"result=(people_count(plan)=={people_number})" for line in hard_logic_py)
        
        # 如果都存在，无需修改
        if has_day_check and has_people_check:
            return False
        
        # 在 hard_logic_py 开头插入新行（保持逻辑顺序：天数、人数优先）
        new_hard_logic = []
        if not has_day_check:
            new_hard_logic.append(f"result=(day_count(plan)=={days})")
        if not has_people_check:
            new_hard_logic.append(f"result=(people_count(plan)=={people_number})")
        
        # 将原有内容追加到后面
        new_hard_logic.extend(hard_logic_py)
        data['hard_logic_py'] = new_hard_logic
        
        # 写回文件
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        
        added_desc = []
        if not has_day_check:
            added_desc.append(f"result=(day_count(plan)=={days})")
        if not has_people_check:
            added_desc.append(f"result=(people_count(plan)=={people_number})")
        
        print(f"✓ 已更新: {os.path.basename(file_path)}")
        print(f"  添加了: {added_desc}")
        return True
        
    except Exception as e:
        print(f"✗ 处理失败 {os.path.basename(file_path)}: {str(e)}")
        return False


def main():
    """主函数"""
    # 设置路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dpo_res_dir = os.path.join(script_dir, 'dpo_res')
    
    if not os.path.exists(dpo_res_dir):
        print(f"错误: 目录不存在 - {dpo_res_dir}")
        return
    
    # 获取所有 JSON 文件
    json_files = glob.glob(os.path.join(dpo_res_dir, '*.json'))
    
    if not json_files:
        print(f"未找到 JSON 文件: {dpo_res_dir}")
        return
    
    print(f"找到 {len(json_files)} 个 JSON 文件")
    print("=" * 60)
    
    # 处理所有文件
    updated_count = 0
    for file_path in sorted(json_files):
        if check_and_add_logic(file_path):
            updated_count += 1
    
    print("=" * 60)
    print(f"处理完成! 共更新 {updated_count} 个文件")


if __name__ == '__main__':
    main()
