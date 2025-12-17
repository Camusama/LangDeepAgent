"""
Deep Agent 调试工具 - 直接输出版本
要求 AI 直接输出内容而不是保存到沙箱文件
"""

import os
from typing import Literal
from dotenv import load_dotenv
from tavily import TavilyClient
from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.json import JSON
import json

console = Console()

# ============================================================================
# 环境配置
# ============================================================================

load_dotenv(override=True)

tavily_client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))

def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """网络搜索工具"""
    try:
        return tavily_client.search(query, max_results=max_results,
                                   include_raw_content=include_raw_content, topic=topic)
    except Exception as e:
        return {"error": f"搜索失败: {str(e)}"}

# 模型初始化 - 使用 DeepSeek
model = init_chat_model(
    "deepseek-chat",
    model_provider="deepseek",
    api_key=os.environ.get("DEEPSEEK_API_KEY")
)
console.print("[OK] 模型初始化完成\n", style="green")

# 修改系统提示词:要求直接输出而不是保存文件
research_instructions = """您是一位资深的研究人员。您的工作是进行深入的研究,然后撰写一份精美的报告。

您可以通过互联网搜索引擎作为主要的信息收集工具。

在进行研究时:
1. 首先将研究任务分解为清晰的步骤
2. 使用互联网搜索来收集全面的信息
3. 将信息整合成一份结构清晰的报告
4. 务必引用你的资料来源

**重要**: 请直接在最终回复中输出完整的研究报告内容,不要保存到文件。
用户需要直接看到完整的报告内容。
"""

agent = create_deep_agent(
    model=model,
    tools=[internet_search],
    system_prompt=research_instructions
)

console.print("[OK] Deep Agent 创建成功\n", style="green")

# ============================================================================
# 调试函数
# ============================================================================

def debug_agent(query: str, save_to_file: str = None):
    """
    运行智能体并打印中间过程

    参数:
        query: 用户查询
        save_to_file: 保存最终输出到文件(可选)
    """
    console.print(Panel.fit(
        f"[bold cyan][QUERY] 查询:[/bold cyan] {query}",
        border_style="cyan"
    ))

    step_num = 0
    final_response = None
    last_event = None

    # 实时流式输出
    for event in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values"
    ):
        step_num += 1
        last_event = event  # 保存最后一个事件

        console.print(f"\n[bold yellow]{'─' * 80}[/bold yellow]")
        console.print(f"[bold yellow]步骤 {step_num}[/bold yellow]")
        console.print(f"[bold yellow]{'─' * 80}[/bold yellow]")

        if "messages" in event:
            messages = event["messages"]

            if messages:
                msg = messages[-1]

                # 检查是否为 AIMessage 且没有 tool_calls（这是最终的 AI 响应）
                msg_type = msg.__class__.__name__ if hasattr(msg, '__class__') else None
                has_tool_calls = hasattr(msg, 'tool_calls') and msg.tool_calls
                
                if (msg_type == "AIMessage" and 
                    hasattr(msg, 'content') and msg.content and 
                    not has_tool_calls):
                    final_response = msg.content

                # AI 思考
                if hasattr(msg, 'content') and msg.content:
                    # 如果内容太长,只显示前300字符作为预览
                    content = msg.content
                    if len(content) > 300 and hasattr(msg, 'tool_calls') and not msg.tool_calls:
                        preview = content[:300] + "..."
                        console.print(Panel(
                            f"{preview}\n\n[dim](内容较长,完整内容将在最后显示)[/dim]",
                            title="[bold green][AI THINKING][/bold green]",
                            border_style="green"
                        ))
                    else:
                        console.print(Panel(
                            content,
                            title="[bold green][AI THINKING][/bold green]",
                            border_style="green"
                        ))

                # 工具调用
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        tool_info = {
                            "工具名称": tool_call.get('name', 'unknown'),
                            "参数": tool_call.get('args', {})
                        }
                        console.print(Panel(
                            JSON(json.dumps(tool_info, ensure_ascii=False)),
                            title="[bold blue][TOOL CALL][/bold blue]",
                            border_style="blue"
                        ))

                # 工具响应
                if hasattr(msg, 'name') and msg.name:
                    response = str(msg.content)[:500]
                    if len(str(msg.content)) > 500:
                        response += f"\n... (共 {len(str(msg.content))} 字符)"

                    console.print(Panel(
                        response,
                        title=f"[bold magenta][TOOL RESPONSE]: {msg.name}[/bold magenta]",
                        border_style="magenta"
                    ))

    console.print("\n[bold green][OK] 任务完成![/bold green]\n")

    # 如果流式处理中没有捕获到最终响应，从最后一个事件中获取
    if not final_response and last_event and "messages" in last_event:
        messages = last_event["messages"]
        # 从后往前查找最后一条 AIMessage（没有 tool_calls 的）
        for msg in reversed(messages):
            msg_type = msg.__class__.__name__ if hasattr(msg, '__class__') else None
            has_tool_calls = hasattr(msg, 'tool_calls') and msg.tool_calls
            if (msg_type == "AIMessage" and 
                hasattr(msg, 'content') and msg.content and 
                not has_tool_calls):
                final_response = msg.content
                break
    
    # 备用方案：如果仍然没有捕获到，使用 invoke() 方法
    if not final_response:
        console.print("[yellow][WARNING] 流式处理未捕获到最终响应，使用 invoke() 方法获取...[/yellow]\n")
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": query}]})
            if "messages" in result:
                messages = result["messages"]
                # 从后往前查找最后一条 AIMessage（没有 tool_calls 的）
                for msg in reversed(messages):
                    msg_type = msg.__class__.__name__ if hasattr(msg, '__class__') else None
                    has_tool_calls = hasattr(msg, 'tool_calls') and msg.tool_calls
                    if (msg_type == "AIMessage" and 
                        hasattr(msg, 'content') and msg.content and 
                        not has_tool_calls):
                        final_response = msg.content
                        break
        except Exception as e:
            console.print(f"[red][ERROR] 备用方案也失败: {str(e)}[/red]\n")

    # 显示完整的最终报告
    if final_response:
        console.print("=" * 80)
        console.print("[bold cyan][REPORT] 完整研究报告:[/bold cyan]\n")

        # 尝试用 Markdown 渲染
        try:
            md = Markdown(final_response)
            console.print(md)
        except:
            console.print(final_response)

        console.print("\n" + "=" * 80)

        # 保存到文件
        if save_to_file:
            with open(save_to_file, 'w', encoding='utf-8') as f:
                f.write(final_response)
            console.print(f"\n[green][OK] 报告已保存到: {save_to_file}[/green]")
            console.print(f"[dim]报告长度: {len(final_response)} 字符[/dim]")
    else:
        console.print("[red][ERROR] 未能捕获到最终报告！[/red]")
        console.print("[yellow]提示: 请检查流式输出中是否有完整的 AI 响应[/yellow]")

    return final_response

# ============================================================================
# 简化版(不需要 rich)
# ============================================================================

def debug_agent_simple(query: str, save_to_file: str = None):
    """简化版调试"""
    print("\n" + "=" * 80)
    print(f"[QUERY] 查询: {query}")
    print("=" * 80)

    step_num = 0
    final_response = None
    last_event = None

    for event in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values"
    ):
        step_num += 1
        last_event = event  # 保存最后一个事件

        print(f"\n{'─' * 80}")
        print(f"步骤 {step_num}")
        print(f"{'─' * 80}")

        if "messages" in event:
            messages = event["messages"]

            if messages:
                msg = messages[-1]

                # 检查是否为 AIMessage 且没有 tool_calls（这是最终的 AI 响应）
                msg_type = msg.__class__.__name__ if hasattr(msg, '__class__') else None
                has_tool_calls = hasattr(msg, 'tool_calls') and msg.tool_calls
                
                if (msg_type == "AIMessage" and 
                    hasattr(msg, 'content') and msg.content and 
                    not has_tool_calls):
                    final_response = msg.content

                # AI 思考
                if hasattr(msg, 'content') and msg.content:
                    print(f"\n[AI THINKING]:")
                    content = msg.content
                    if len(content) > 300 and not (hasattr(msg, 'tool_calls') and msg.tool_calls):
                        print(f"  {content[:300]}...")
                        print(f"  (内容较长,完整内容将在最后显示)\n")
                    else:
                        print(f"  {content}\n")

                # 工具调用
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        print(f"\n[TOOL CALL]:")
                        print(f"  名称: {tool_call.get('name', 'unknown')}")
                        print(f"  参数: {json.dumps(tool_call.get('args', {}), ensure_ascii=False, indent=4)}\n")

                # 工具响应
                if hasattr(msg, 'name') and msg.name:
                    response = str(msg.content)[:500]
                    if len(str(msg.content)) > 500:
                        response += f"\n... (响应过长,总共 {len(str(msg.content))} 字符)"
                    print(f"\n[TOOL RESPONSE] ({msg.name}):")
                    print(f"  {response}\n")

    print("\n" + "=" * 80)
    print("[OK] 任务完成!")
    print("=" * 80 + "\n")

    # 如果流式处理中没有捕获到最终响应，从最后一个事件中获取
    if not final_response and last_event and "messages" in last_event:
        messages = last_event["messages"]
        # 从后往前查找最后一条 AIMessage（没有 tool_calls 的）
        for msg in reversed(messages):
            msg_type = msg.__class__.__name__ if hasattr(msg, '__class__') else None
            has_tool_calls = hasattr(msg, 'tool_calls') and msg.tool_calls
            if (msg_type == "AIMessage" and 
                hasattr(msg, 'content') and msg.content and 
                not has_tool_calls):
                final_response = msg.content
                break
    
    # 备用方案：如果仍然没有捕获到，使用 invoke() 方法
    if not final_response:
        print("[WARNING] 流式处理未捕获到最终响应，使用 invoke() 方法获取...\n")
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": query}]})
            if "messages" in result:
                messages = result["messages"]
                # 从后往前查找最后一条 AIMessage（没有 tool_calls 的）
                for msg in reversed(messages):
                    msg_type = msg.__class__.__name__ if hasattr(msg, '__class__') else None
                    has_tool_calls = hasattr(msg, 'tool_calls') and msg.tool_calls
                    if (msg_type == "AIMessage" and 
                        hasattr(msg, 'content') and msg.content and 
                        not has_tool_calls):
                        final_response = msg.content
                        break
        except Exception as e:
            print(f"[ERROR] 备用方案也失败: {str(e)}\n")

    # 显示完整报告
    if final_response:
        print("=" * 80)
        print("[REPORT] 完整研究报告:")
        print("=" * 80)
        print(final_response)
        print("\n" + "=" * 80)

        # 保存到文件
        if save_to_file:
            with open(save_to_file, 'w', encoding='utf-8') as f:
                f.write(final_response)
            print(f"\n[OK] 报告已保存到: {save_to_file}")
            print(f"报告长度: {len(final_response)} 字符")
    else:
        print("\n[ERROR] 未能捕获到最终报告！")
        print("提示: 请检查流式输出中是否有完整的 AI 响应")

    return final_response

# ============================================================================
# 主程序
# ============================================================================

if __name__ == "__main__":
    query = "调研 Python 异步编程的最佳实践,并生成一份完整的中文报告"

    try:
        import rich
        print("[OK] 使用 Rich 美化输出模式\n")
        debug_agent(query, save_to_file="python_async_report.md")
    except ImportError:
        print("[WARNING] 使用简化输出模式\n")
        debug_agent_simple(query, save_to_file="python_async_report.md")
