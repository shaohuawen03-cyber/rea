#!/usr/bin/env python3
"""派发前的静态体检：把「跑 10 分钟才在 Kaggle 上炸」的低级错误提前到本地。

上一轮 NameError: name 'WINDOW' is not defined 就是这样浪费了一次内核运行
（下载 33 GB 权重 + 缓存之后才崩）。这里检查：
  1. 模块级常量在用到之前都已定义
  2. 引用的环境变量与 queue.json 的 env 对得上
  3. 语法可编译
用法: python3 cloud-gpu/krea2/lint_payload.py <payload.py> [job_id]
"""
from __future__ import annotations

import ast
import json
import sys


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: lint_payload.py <payload.py> [job_id]")
        return 2
    path = sys.argv[1]
    job_id = sys.argv[2] if len(sys.argv) > 2 else None
    src = open(path, encoding="utf-8").read()
    problems = []

    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        print(f"SYNTAX ERROR: {exc}")
        return 1

    # 模块级赋值（按行号）
    defined = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    defined[tgt.id] = node.lineno
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined[node.target.id] = node.lineno
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined[node.name] = node.lineno

    # 函数体内用到的全局名
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        local = set()
        # 参数（含 *args/**kwargs/仅关键字）
        args = fn.args
        for a in list(args.args) + list(args.posonlyargs) + list(args.kwonlyargs):
            local.add(a.arg)
        if args.vararg:
            local.add(args.vararg.arg)
        if args.kwarg:
            local.add(args.kwarg.arg)
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                local.add(n.id)
            if isinstance(n, ast.ExceptHandler) and n.name:
                local.add(n.name)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not fn:
                local.add(n.name)
        for n in ast.walk(fn):
            if not (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)):
                continue
            name = n.id
            if name in local or name in defined:
                continue
            if name in dir(__builtins__) or name in {
                    "json", "os", "sys", "time", "shutil", "subprocess", "urllib", "re",
                    "traceback", "math", "base64", "Image", "stage", "run", "download"}:
                continue
            # 允许 import 进来的名字
            if any(isinstance(x, (ast.Import, ast.ImportFrom)) for x in ast.walk(tree)):
                imported = set()
                for x in ast.walk(tree):
                    if isinstance(x, ast.Import):
                        imported.update(a.asname or a.name.split(".")[0] for a in x.names)
                    elif isinstance(x, ast.ImportFrom):
                        imported.update(a.asname or a.name for a in x.names)
                if name in imported:
                    continue
            problems.append(f"{path}:{n.lineno} uses undefined name '{name}' in {fn.name}()")

    # 环境变量交叉检查
    import re as _re
    used_env = set(_re.findall(r'environ\.get\("([A-Z0-9_]+)"', src))
    if job_id:
        try:
            q = json.load(open("cloud-gpu/jobs/queue.json"))
            job = next(j for j in q["jobs"] if j["id"] == job_id)
            provided = set(job.get("env") or {})
            missing = used_env - provided
            if missing:
                print(f"NOTE: {job_id} does not set {sorted(missing)} (script defaults apply)")
        except Exception as exc:  # noqa: BLE001
            print(f"NOTE: could not cross-check queue env: {exc}")

    if problems:
        print("\n".join(problems))
        print(f"\n{len(problems)} problem(s)")
        return 1
    print(f"{path}: OK ({len(used_env)} env vars, {len(defined)} module constants)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
