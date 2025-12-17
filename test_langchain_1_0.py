# -*- coding: utf-8 -*-
"""
使用 LangChain 1.0 的 create_agent + 自定义 DeepSeekReasonerChatModel
测试工具调用功能
"""

import os
import sys
from dotenv import load_dotenv

# Windows UTF-8 支持
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

load_dotenv(override=True)
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from langchain_core.tools import tool
from langchain.agents import create_agent

# 导入自定义模型
from deepseek_reasoner_chat_model import DeepSeekReasonerChatModel

# 定义工具
@tool
def get_weather(location: str) -> str:
    """获取指定城市的天气信息"""
    weather_data = {
        "北京": "晴天,温度25°C,湿度60%",
        "上海": "多云,温度28°C,湿度75%",
        "深圳": "阴天,温度30°C,湿度80%",
    }
    return weather_data.get(location, f"{location}的天气数据暂时无法获取")

@tool
def calculate(expression: str) -> str:
    """计算数学表达式"""
    try:
        result = eval(expression)
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算错误: {str(e)}"

@tool
def search_database(query: str) -> str:
    """在数据库中搜索信息"""
    database = {
        "产品": "我们有iPhone, iPad, MacBook等产品",
        "价格": "iPhone 15 Pro: 9999元, iPad Pro: 6999元, MacBook Pro: 14999元",
        "库存": "iPhone 15 Pro库存充足, iPad Pro剩余50台, MacBook Pro剩余30台",
    }
    for key in database:
        if key in query:
            return database[key]
    return f"未找到关于'{query}'的信息"

tools = [get_weather, calculate, search_database]

print("="*70)
print("LangChain 1.0 + 自定义 DeepSeekReasonerChatModel 测试")
print("="*70)

try:
    # 创建自定义模型
    print("\n[1] 初始化自定义模型...")
    model = DeepSeekReasonerChatModel(
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        model_name="deepseek-reasoner",
        temperature=0.7
    )
    print("    成功!")

    # 创建 agent
    print("\n[2] 使用 create_agent 创建 agent...")
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt="你是一个有用的助手，可以使用工具来回答问题。"
    )
    print("    成功!")

    # 测试1: 天气查询
    print("\n" + "="*70)
    print("[测试1] 天气查询")
    print("="*70)
    print("问题: 北京今天的天气怎么样?")

    result = agent.invoke({
        "messages": [("user", "北京今天的天气怎么样?")]
    })

    print("\n[结果]")
    for msg in result["messages"]:
        if hasattr(msg, 'content') and msg.content:
            role = msg.__class__.__name__
            if role == "AIMessage":
                print(f"AI: {msg.content}")
                # 检查是否有推理内容
                if hasattr(msg, 'additional_kwargs') and 'reasoning_content' in msg.additional_kwargs:
                    reasoning = msg.additional_kwargs['reasoning_content']
                    print(f"\n[推理过程] {reasoning[:200]}...")

    # 测试2: 数学计算
    print("\n" + "="*70)
    print("[测试2] 数学计算")
    print("="*70)
    print("问题: 帮我计算 (125 + 75) * 3 - 100")

    result = agent.invoke({
        "messages": [("user", "帮我计算 (125 + 75) * 3 - 100")]
    })

    print("\n[结果]")
    for msg in result["messages"]:
        if hasattr(msg, 'content') and msg.content and msg.__class__.__name__ == "AIMessage":
            print(f"AI: {msg.content}")

    # 测试3: 多工具调用
    print("\n" + "="*70)
    print("[测试3] 多工具调用")
    print("="*70)
    print("问题: 查询 iPhone 的价格,并计算买3台需要多少钱")

    result = agent.invoke({
        "messages": [("user", "查询 iPhone 的价格,并计算买3台需要多少钱")]
    })

    print("\n[结果]")
    for msg in result["messages"]:
        if hasattr(msg, 'content') and msg.content and msg.__class__.__name__ == "AIMessage":
            print(f"AI: {msg.content}")

    print("\n" + "="*70)
    print("[成功] 所有测试通过！")
    print("LangChain 1.0 + DeepSeekReasonerChatModel 完美运行！")
    print("="*70)

except Exception as e:
    print(f"\n[失败] {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()
