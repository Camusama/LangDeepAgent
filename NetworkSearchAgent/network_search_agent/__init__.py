"""Network Search Agent.

This module demonstrates building a network search agent using the deepagents package
with internet search capabilities via Tavily API.
"""

from network_search_agent.prompts import SYSTEM_PROMPT
from network_search_agent.tools import internet_search

__all__ = [
    "internet_search",
    "SYSTEM_PROMPT",
]
