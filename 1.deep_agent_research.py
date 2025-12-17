"""
Deep Agents 研究智能体示例
完整的研究智能体实现，包含环境配置、工具创建、模型初始化和智能体运行
"""

import os
from typing import Literal
from dotenv import load_dotenv
from tavily import TavilyClient
from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent

# 尝试导入 Rich 库用于美化输出
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False

# ============================================================================
# 步骤 1：环境变量设置和检查
# ============================================================================

# 加载 .env 文件中的环境变量（如果存在）
load_dotenv(override=True)

# 检查环境变量是否已设置
deepseek_api_key = os.environ.get("DEEPSEEK_API_KEY")
tavily_key = os.environ.get("TAVILY_API_KEY")

# 检查必要的 API 密钥
if not tavily_key:
    print("警告：未找到 TAVILY_API_KEY 环境变量")
    print("请设置环境变量：export TAVILY_API_KEY='your-tavily-api-key'")
    raise ValueError("TAVILY_API_KEY 未设置，请设置环境变量后重试")

if not deepseek_api_key:
    print("警告：未找到 DEEPSEEK_API_KEY 环境变量")
    print("请设置环境变量：export DEEPSEEK_API_KEY='your-deepseek-api-key'")
    raise ValueError("DEEPSEEK_API_KEY 未设置，请设置环境变量后重试")

print("[OK] 环境变量检查完成")
print("[OK] DEEPSEEK_API_KEY 已设置")
print("[OK] TAVILY_API_KEY 已设置")

# ============================================================================
# 步骤 2：创建搜索工具
# ============================================================================

# 初始化 Tavily 客户端
tavily_client = TavilyClient(api_key=tavily_key)

def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """运行网络搜索
    
    这是一个用于网络搜索的工具函数，封装了 Tavily 的搜索功能。
    
    参数说明：
    - query: 搜索查询字符串，例如 "LangGraph tutorial"
    - max_results: 最大返回结果数量，默认为 5
    - topic: 搜索主题类型，可选 "general"、"news" 或 "finance"
    - include_raw_content: 是否包含原始内容，默认为 False
    
    返回：
    - 搜索结果字典，包含标题、URL、摘要等信息
    """
    try:
        result = tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )
        return result
    except Exception as e:
        return {"error": f"搜索失败: {str(e)}"}

print("[OK] 搜索工具创建完成")

# ============================================================================
# 步骤 3：初始化模型
# ============================================================================

# 使用 DeepSeek 模型
model = init_chat_model(
    "deepseek-chat",
    model_provider="deepseek",
    api_key=deepseek_api_key
)
print("[OK] DeepSeek 模型初始化完成")

# ============================================================================
# 步骤 4：创建 Deep Agent
# ============================================================================

# 系统提示词：指导智能体成为专家研究员
research_instructions = """您是一位资深的研究人员。您的工作是进行深入的研究，然后撰写一份精美的报告。

您可以通过互联网搜索引擎作为主要的信息收集工具。

## `互联网搜索`

使用此功能针对给定的查询进行互联网搜索。您可以指定要返回的最大结果数量、主题以及是否包含原始内容。

在进行研究时：
1. 首先将研究任务分解为清晰的步骤
2. 使用互联网搜索来收集全面的信息
3. 如果内容太大，将重要发现保存到文件中
4. 将信息整合成一份结构清晰的报告
5. 务必引用你的资料来源
"""

# 创建 Deep Agent
agent = create_deep_agent(
    model=model,
    tools=[internet_search],
    system_prompt=research_instructions
)

print("[OK] Deep Agent 创建成功！")

# ============================================================================
# 打印 Agent 加载的所有工具
# ============================================================================

def print_agent_tools(agent):
    """
    打印 Agent 中加载的所有工具
    包括用户自定义工具、文件系统工具、系统工具等
    """
    # 获取 agent 的 nodes (LangGraph 的节点)
    if hasattr(agent, 'nodes') and 'tools' in agent.nodes:
        tools_node = agent.nodes['tools']

        # tools_node 是 PregelNode，真正的 ToolNode 在 bound 属性中
        if hasattr(tools_node, 'bound'):
            tool_node = tools_node.bound

            # 从 ToolNode 获取工具
            if hasattr(tool_node, 'tools_by_name'):
                tools = tool_node.tools_by_name

                # 分类工具
                user_tools = []
                filesystem_tools = []
                system_tools = []

                for tool_name, tool in tools.items():
                    tool_info = {
                        'name': tool_name,
                        'description': getattr(tool, 'description', '无描述')
                    }

                    # 分类
                    if tool_name in ['ls', 'read_file', 'write_file', 'edit_file', 'glob', 'grep', 'execute']:
                        filesystem_tools.append(tool_info)
                    elif tool_name in ['write_todos', 'task']:
                        system_tools.append(tool_info)
                    else:
                        user_tools.append(tool_info)

                # 使用 Rich 美化输出 (如果可用)
                if RICH_AVAILABLE:
                    _print_tools_rich(user_tools, filesystem_tools, system_tools)
                else:
                    _print_tools_simple(user_tools, filesystem_tools, system_tools)
            else:
                print("[WARNING] 无法获取工具列表 (tools_by_name 不存在)")
        else:
            print("[WARNING] 无法获取工具列表 (bound 属性不存在)")
    else:
        print("[WARNING] 无法获取工具列表 (nodes 结构不符合预期)")

def _print_tools_rich(user_tools, filesystem_tools, system_tools):
    """使用 Rich 库美化打印工具列表"""
    console.print()

    # 创建表格
    table = Table(title="Agent 加载的工具列表", show_header=True, header_style="bold magenta")
    table.add_column("类别", style="cyan", width=20)
    table.add_column("工具名称", style="green", width=20)
    table.add_column("描述", style="white", width=60)

    # 添加用户工具
    for i, tool in enumerate(user_tools):
        category = "[用户工具]" if i == 0 else ""
        desc = tool['description'][:80] + "..." if len(tool['description']) > 80 else tool['description']
        table.add_row(category, tool['name'], desc)

    # 添加文件系统工具
    for i, tool in enumerate(filesystem_tools):
        category = "[文件系统工具]" if i == 0 else ""
        desc = tool['description'][:80] + "..." if len(tool['description']) > 80 else tool['description']
        table.add_row(category, tool['name'], desc)

    # 添加系统工具
    for i, tool in enumerate(system_tools):
        category = "[系统工具]" if i == 0 else ""
        desc = tool['description'][:80] + "..." if len(tool['description']) > 80 else tool['description']
        table.add_row(category, tool['name'], desc)

    console.print(table)

    # 打印统计
    total = len(user_tools) + len(filesystem_tools) + len(system_tools)
    console.print(Panel(
        f"[bold green][OK] 共计 {total} 个工具[/bold green]\n\n"
        f"- 用户工具: {len(user_tools)} 个\n"
        f"- 文件系统工具: {len(filesystem_tools)} 个\n"
        f"- 系统工具: {len(system_tools)} 个",
        title="统计信息",
        border_style="green"
    ))
    console.print()

def _print_tools_simple(user_tools, filesystem_tools, system_tools):
    """简单格式打印工具列表"""
    print("\n" + "=" * 80)
    print("Agent 加载的工具列表")
    print("=" * 80)

    # 打印用户自定义工具
    if user_tools:
        print(f"\n[用户自定义工具] ({len(user_tools)} 个):")
        print("-" * 80)
        for i, tool in enumerate(user_tools, 1):
            print(f"{i}. {tool['name']}")
            desc = tool['description'][:100] + "..." if len(tool['description']) > 100 else tool['description']
            print(f"   描述: {desc}")
            print()

    # 打印文件系统工具
    if filesystem_tools:
        print(f"\n[文件系统工具] ({len(filesystem_tools)} 个):")
        print("-" * 80)
        for i, tool in enumerate(filesystem_tools, 1):
            print(f"{i}. {tool['name']}")
            desc = tool['description'][:100] + "..." if len(tool['description']) > 100 else tool['description']
            print(f"   描述: {desc}")
            print()

    # 打印系统工具
    if system_tools:
        print(f"\n[系统工具] ({len(system_tools)} 个):")
        print("-" * 80)
        for i, tool in enumerate(system_tools, 1):
            print(f"{i}. {tool['name']}")
            desc = tool['description'][:100] + "..." if len(tool['description']) > 100 else tool['description']
            print(f"   描述: {desc}")
            print()

    # 打印总结
    total = len(user_tools) + len(filesystem_tools) + len(system_tools)
    print("\n" + "=" * 80)
    print(f"[OK] 共计 {total} 个工具")
    print(f"   - 用户工具: {len(user_tools)} 个")
    print(f"   - 文件系统工具: {len(filesystem_tools)} 个")
    print(f"   - 系统工具: {len(system_tools)} 个")
    print("=" * 80 + "\n")

# 调用打印函数
print_agent_tools(agent)

# ============================================================================
# 步骤 5：运行智能体
# ============================================================================

def run_research(query: str):
    """运行研究任务
    
    参数:
        query (str): 研究查询字符串
    
    返回:
        str: 研究结果
    """
    print(f"[START] 开始研究: {query}")
    print("=" * 60)

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": query}
        ]
    })

    print("\n" + "=" * 60)
    print("[RESPONSE] 智能体的最终响应：")
    print("=" * 60)
    print(result["messages"][-1].content)
    
    return result["messages"][-1].content

# ============================================================================
# 主程序入口
# ============================================================================

if __name__ == "__main__":
    # 示例：运行研究任务
    query = "详细调研 LangChain 的最新发展并写一份总结。"
    
    try:
        result = run_research(query)
        print("\n[OK] 研究任务完成！")
    except Exception as e:
        print(f"\n[ERROR] 发生错误: {str(e)}")
        raise

