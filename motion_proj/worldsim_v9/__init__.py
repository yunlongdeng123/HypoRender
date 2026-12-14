"""WorldSim v9：分层颜色传递与既有编辑结果的局部时序控制。"""
from .local_edit import LocalEditConfig
from .visibility import aligned_delta, display, transfer

__all__ = ["LocalEditConfig", "aligned_delta", "display", "transfer"]
