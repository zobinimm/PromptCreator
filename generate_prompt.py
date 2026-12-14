import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载本地模型和分词器
model_path = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"  # 替换为你的实际路径
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

# 关键修复1：显式设置特殊token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.add_special_tokens({'sep_token': '<|im_end|>'})

# 关键修复2：强制设备设置
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)


def generate_response(user_input):
    # 构建符合Qwen格式的对话历史
    dialogue = [
        {"role": "user", "content": "帮我通过一句话写出用于文生图的关键词，格式为：keyword:用逗号分割的英语关键词，OK？"},
        {"role": "assistant", "content": "当然！请提供你的句子，我将按照格式生成关键词。"},
        {"role": "user", "content": user_input}
    ]

    # 关键修复3：使用正确的模板格式
    prompt = tokenizer.apply_chat_template(
        dialogue,
        tokenize=False,
        add_generation_prompt=True
    ).replace('<|im_end|>', '') + '\n'

    # 关键修复4：改进输入处理
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    ).to(device)

    # 关键修复5：优化生成参数
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        pad_token_id=tokenizer.eos_token_id,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        repetition_penalty=1.1,
        early_stopping=True
    )

    # 关键修复6：强化输出处理
    full_response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=False
    ).split('<|im_end|>')[0]

    # 精确提取最后回复
    if 'assistant\n' in full_response:
        return full_response.split('assistant\n')[-1].strip()
    return full_response


# 测试案例
test_cases = [
    ("美丽的日落海滩，有棕榈树和清澈海水，宁静且色彩鲜艳",
     "keyword:beautiful, sunset beach, palm trees, crystal clear water, peaceful, vibrant colors"),

    ("拜托，兰姆达是希腊字母！按这逻辑，F-22的菱形机头是不是抄金字塔？",
     "keyword:lambda, Greek alphabet, F-22 Raptor, diamond-shaped nose cone, pyramid, aerodynamics, stealth technology, ancient inspiration, geometric similarity")
]

for query, expected in test_cases:
    print(f"输入：{query}")
    result = generate_response(query)
    print(f"生成结果：{result}")
    print(f"预期结果：{expected}\n")



# from transformers import AutoModelForCausalLM, AutoTokenizer
# from transformers.utils import logging
# import torch
#
# logging.set_verbosity_info()
#
# # 加载本地DeepSeek r1模型和分词器
# model_path = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"  # 替换为你的模型路径
# tokenizer = AutoTokenizer.from_pretrained(model_path)
# model = AutoModelForCausalLM.from_pretrained(model_path)
#
# print("模型和分词器加载完成！")
#
# # 设置设备
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model = model.to(device)
#
# # 第一句话
# input_text_1 = """
# Generate a stable diffusion prompt for the following sentence. The prompt should be a list of comma-separated keywords, like 'military, serious, ruined, joke, image, destruction'. The number of keywords should not exceed 75. Here is the sentence: 'This is really ruining the serious military image they have always created, it's like a big joke.' Respond only with the prompt in the format: 'keyword1, keyword2, keyword3'. Do not include any additional text.
#
# Example 1:
# Sentence: 'A beautiful sunset over the mountains.'
# Prompt: 'sunset, mountains, beautiful, nature, landscape, serene'
#
# Example 2:
# Sentence: 'A futuristic city with flying cars.'
# Prompt: 'futuristic, city, flying cars, technology, urban, sci-fi'
#
# Now generate a prompt for the following sentence:
# Sentence: 'This is really ruining the serious military image they have always created, it's like a big joke.'
# Prompt:
# """
#
# # 编码并生成第一句话的响应
# input_ids_1 = tokenizer.encode(input_text_1, return_tensors="pt").to(device)
# try:
#     output_1 = model.generate(
#         input_ids_1,
#         max_length=100,  # 限制生成长度
#         temperature=0.1,  # 进一步降低随机性
#         top_p=0.5,  # 进一步限制采样范围
#         top_k=10,  # 进一步限制采样范围
#         num_return_sequences=1,  # 只生成一个结果
#         do_sample=False,  # 禁用采样，使用贪婪搜索
#     )
#     response_1 = tokenizer.decode(output_1[0], skip_special_tokens=True)
#     print("模型回复 1:", response_1)
# except Exception as e:
#     print("生成失败:", e)
#     response_1 = ""
#
# # 检查第一句话的响应是否为 "OK"
# if response_1.strip() == "OK":
#     # 第二句话
#     input_text_2 = "原文: 这可太毁他们一贯营造的严肃军事形象了，简直像个大笑话。"
#
#     # 编码并生成第二句话的响应
#     input_ids_2 = tokenizer.encode(input_text_2, return_tensors="pt").to(device)
#     try:
#         output_2 = model.generate(
#             input_ids_2,
#             max_length=100,  # 适当增加生成长度
#             temperature=0.1,  # 进一步降低随机性
#             top_p=0.5,  # 进一步限制采样范围
#             top_k=10,  # 进一步限制采样范围
#         )
#         response_2 = tokenizer.decode(output_2[0], skip_special_tokens=True)
#         print("模型回复 2:", response_2)
#     except Exception as e:
#         print("生成失败:", e)
# else:
#     print("模型未返回OK，无法继续对话。")

# from transformers import AutoModelForCausalLM, AutoTokenizer
#
# # 加载模型和 tokenizer
# model_name = "DrishtiSharma/StableDiffusion-Prompt-Generator-GPT-Neo-125M"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(model_name)
#
#
# def generate_prompt(input_text, style="realistic", max_length=100):
#     """根据不同风格生成提示词"""
#     style_prefix = {
#         "realistic": "A highly detailed, ultra-realistic scene of",
#         "fantasy": "A magical, fantasy-themed illustration of",
#         "cyberpunk": "A futuristic cyberpunk-style depiction of"
#     }
#
#     # 组合输入文本和风格前缀
#     input_prompt = f"{style_prefix.get(style, '')} {input_text}"
#
#     inputs = tokenizer(input_prompt, return_tensors="pt")
#     output = model.generate(**inputs, max_length=max_length, do_sample=True, top_p=0.95, temperature=0.7)
#
#     return tokenizer.decode(output[0], skip_special_tokens=True)
#
#
# # 示例输入文本
# input_text = "This is really ruining the serious military image they have always created, it's like a big joke."
#
# # 生成三个不同风格的提示词
# realistic_prompt = generate_prompt(input_text, style="realistic")
# fantasy_prompt = generate_prompt(input_text, style="fantasy")
# cyberpunk_prompt = generate_prompt(input_text, style="cyberpunk")
#
# # 输出结果
# print("\n[Realistic Prompt]:", realistic_prompt)
# print("\n[Fantasy Prompt]:", fantasy_prompt)
# print("\n[Cyberpunk Prompt]:", cyberpunk_prompt)

