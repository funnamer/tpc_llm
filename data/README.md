---
license: cc-by-nc-sa-4.0
configs:
- config_name: default
  data_files:
  - split: easy
    path: easy.csv
  - split: medium
    path: medium.csv
  - split: human
    path: human.csv
  - split: preference_base50
    path: preference_base50.csv
- config_name: test
  data_files:
  - split: human1000
    path: human1000.csv
- config_name: preference
  data_files:
  - split: preference0_base50
    path: preference0_base50.csv
  - split: preference1_base50
    path: preference1_base50.csv
  - split: preference2_base50
    path: preference2_base50.csv
  - split: preference3_base50
    path: preference3_base50.csv
  - split: preference4_base50
    path: preference4_base50.csv
  - split: preference5_base50
    path: preference5_base50.csv
task_categories:
  - text-generation
  - text2text-generation
language:
- zh
---

# ChinaTravel 数据集

ChinaTravel 是一个精心设计的基准测试，旨在为语言智能体在多日多景点旅行规划中提供一个全面且可扩展的评估框架。更多详情请参阅我们的[论文](https://arxiv.org/pdf/2412.13682)。

## 简介

在 ChinaTravel 中，对于给定的查询，语言智能体需要使用沙盒中提供的工具收集信息，并以 JSON 格式生成旅行计划。该计划应包括每天的景点列表（餐厅、景点、住宿和城际交通枢纽）以及市内交通路线。

## 数据划分

- **默认划分**
  - **简单 (Easy)**：300 个查询，最多包含一个额外约束条件。
  - **中等 (Medium)**：150 个查询，包含复杂约束条件。
  - **人工 (Human)**：154 个人工生成的查询。此划分中的查询更加多样化，可能包含简单和中等划分中未见过的约束条件。
  - **偏好基础50 (Preference_base50)**：50 个用于偏好配置的基础查询。

- **测试划分**
  - **人工1000 (Human1000)**：1000 个测试查询。
  
- **偏好划分**
  - **Preference0_base50**：更多景点。
  - **Preference1_base50**：更少的市内交通时间。
  - **Preference2_base50**：更少的平均餐厅交通时间。
  - **Preference3_base50**：更高的餐饮消费。
  - **Preference4_base50**：更低的住宿消费。
  - **Preference5_base50**：到 [景点] 的距离更短。


## 记录结构

- "uid"：每个查询的唯一标识符。
- "tag"：查询的标签。
- "start_city"：出发城市。
- "target_city"：目的地城市。
- "days"：旅行天数。
- "people_number"：参与旅行的人数。
- "limit_rooms"：是否有房间数量限制。
- "limits_room_type"：是否有房型限制。
- "hard_logic_py"：约束条件的 Python 代码。
- "nature_language"：与旅行计划相关的自然语言描述或请求。
- "nature_language_en"：自然语言描述的英文翻译。

以下键仅存在于偏好配置中：

- "preference"：偏好描述。
- "preference_en"：偏好描述的英文翻译。
- "preference_py"：偏好设置的 Python 代码。

## 引用

如果我们的论文或相关资源对您的研究有价值，恳请您进行引用。如有任何疑问，请随时联系我们。

```bib
@article{Shao2024ChinaTravel,
      title={ChinaTravel: A Real-World Benchmark for Language Agents in Chinese Travel Planning}, 
      author={Jie-Jing Shao and Xiao-Wen Yang and Bo-Wen Zhang and Baizhi Chen and Wen-Da Wei and Guohao Cai and Zhenhua Dong and Lan-Zhe Guo and Yu-feng Li},
      year={2024},
      journal={arXiv preprint arXiv: 2412.13682},
      url={https://arxiv.org/abs/2412.13682}, 
}
```