"""事后 CPU 强控制：白底提取不在底部单独提高颜色对比阈值。"""
from __future__ import annotations

import ast
import inspect

import numpy as np
from scipy import ndimage as ndi


def uniform_foreground_seed(module):
    """只替换旧 cutout 中一次底部 >205 的种子筛选，其余代码不变。"""
    tree = ast.parse(inspect.getsource(module.cutout))
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        if not isinstance(node.targets[0], ast.Name) or node.targets[0].id != "mask":
            continue
        call = node.value
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "main_component":
            continue
        if len(call.args) == 1 and any(isinstance(value, ast.Constant) and value.value == 205 for value in ast.walk(call.args[0])):
            matches.append(call)
    if len(matches) != 1:
        raise RuntimeError(f"旧白底提取分支不符合已知版本：匹配 {len(matches)} 处")
    matches[0].args[0] = ast.parse("delta > 110", mode="eval").body
    ast.fix_missing_locations(tree)
    text = ast.unparse(tree)
    # 模块已由调用者从冻结可信来源加载；仅在本进程重定义该函数，不修改磁盘来源。
    exec(compile(tree, str(module.__file__) + ":uniform_foreground_seed", "exec"), module.__dict__)
    return {"name": "uniform_foreground_seed", "scope": "post-hoc CPU alpha extraction control",
            "changed_expression_count": 1, "new_cutout_function": text,
            "claim": "uniform foreground seed, not a semantic tire or shadow mask"}


def keep_adjacent_components(mask):
    labels, count = ndi.label(mask)
    if not count:
        return mask.copy()
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    largest = int(areas.argmax())
    main = labels == largest
    yy, xx = np.nonzero(main)
    radius = max(2., .03 * np.hypot(np.ptp(xx) + 1, np.ptp(yy) + 1))
    distances = ndi.distance_transform_edt(~main)
    selected = main.copy()
    for index in range(1, count + 1):
        if index == largest or areas[index] < max(32, .01 * areas[largest]):
            continue
        component = labels == index
        if distances[component].min() <= radius:
            selected |= component
    return selected


def adjacent_foreground_components(module):
    """仅改变白底颜色分支的连通域保留；底部阈值与后续处理沿用原算法。"""
    tree = ast.parse(inspect.getsource(module.cutout))
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        if not isinstance(node.targets[0], ast.Name) or node.targets[0].id != "mask":
            continue
        call = node.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "main_component"
                and any(isinstance(value, ast.Name) and value.id == "delta" for value in ast.walk(call))):
            matches.append(call)
    if len(matches) != 2:
        raise RuntimeError(f"旧白底提取分支不符合已知版本：匹配 {len(matches)} 处")
    for call in matches:
        call.func.id = "_reference_keep_adjacent_components"
    ast.fix_missing_locations(tree)
    module.__dict__["_reference_keep_adjacent_components"] = keep_adjacent_components
    exec(compile(tree, str(module.__file__) + ":adjacent_foreground_components", "exec"), module.__dict__)
    return {"name": "adjacent_foreground_components", "scope": "post-hoc CPU alpha extraction control",
            "changed_expression_count": 2, "new_cutout_function": ast.unparse(tree),
            "component_rule": "fixed largest seed; area >= max(32px,1% seed); distance <= max(2px,3% seed bbox diagonal); no chaining",
            "claim": "foreground component coverage, not a semantic tire or shadow mask"}
