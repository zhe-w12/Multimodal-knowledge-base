from __future__ import annotations

import argparse
import os
from pathlib import Path
import xml.etree.ElementTree as ET


def read_junit(path: Path) -> tuple[int, int, int, int, list[tuple[str, str]]]:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag.endswith("testsuite") else [
        node for node in root.iter() if node.tag.endswith("testsuite")
    ]
    tests = failures = errors = skipped = 0
    failed_cases = []
    for suite in suites:
        tests += int(suite.attrib.get("tests", 0))
        failures += int(suite.attrib.get("failures", 0))
        errors += int(suite.attrib.get("errors", 0))
        skipped += int(suite.attrib.get("skipped", 0))
        for case in suite.findall("testcase"):
            failure = case.find("failure")
            error = case.find("error")
            problem = failure if failure is not None else error
            if problem is not None:
                failed_cases.append((case.attrib.get("name", "unknown test"), problem.tag))
    return tests, failures, errors, skipped, failed_cases


def build_report(junit: Path) -> tuple[str, str]:
    backend_outcomes = {
        "安装依赖": os.getenv("P08_BACKEND_INSTALL_OUTCOME", "unknown"),
        "Python 编译": os.getenv("P08_BACKEND_COMPILE_OUTCOME", "unknown"),
        "pytest": os.getenv("P08_BACKEND_TEST_OUTCOME", "unknown"),
    }
    frontend_outcomes = {
        "安装依赖": os.getenv("P08_FRONTEND_INSTALL_OUTCOME", "unknown"),
        "生产构建": os.getenv("P08_FRONTEND_BUILD_OUTCOME", "unknown"),
    }
    if junit.is_file():
        tests, failures, errors, skipped, failed_cases = read_junit(junit)
    else:
        tests = failures = errors = skipped = 0
        failed_cases = []

    outcomes = [*backend_outcomes.values(), *frontend_outcomes.values()]
    if "failure" in outcomes or failures or errors:
        status = "FAIL"
    elif any(outcome != "success" for outcome in outcomes):
        status = "NOT_RUN"
    elif tests == 0:
        status = "NOT_RUN"
    elif skipped:
        status = "REVIEW_REQUIRED"
    else:
        status = "PASS"

    lines = [
        "# P08 P02 客服与商品交易 Agent 测评报告",
        "",
        f"- 验收状态：**{status}**",
        f"- Commit SHA：`{os.getenv('GITHUB_SHA', 'local')}`",
        f"- 基线 SHA：`{os.getenv('GITHUB_BASE_SHA', 'not provided')}`",
        f"- 分支/标签：`{os.getenv('GITHUB_REF_NAME', 'local')}`",
        f"- 触发事件：`{os.getenv('GITHUB_EVENT_NAME', 'manual')}`",
        f"- 后端步骤：安装 `{backend_outcomes['安装依赖']}`，编译 `{backend_outcomes['Python 编译']}`，测试 `{backend_outcomes['pytest']}`",
        f"- 前端步骤：安装 `{frontend_outcomes['安装依赖']}`，构建 `{frontend_outcomes['生产构建']}`",
        "",
        "## 自动化测试",
        "",
        f"- 测试总数：{tests}",
        f"- 失败：{failures}",
        f"- 错误：{errors}",
        f"- 跳过：{skipped}",
        "",
        "## AI 测试分析",
        "",
        "- 状态：**NOT_RUN**",
        "- 依据：此工作流尚未配置 P08 AI 分析服务，验收状态只依据自动化执行证据和规则。",
        "",
        "## 失败用例",
        "",
    ]
    lines.extend(f"- `{name}`：{kind}" for name, kind in failed_cases)
    if not failed_cases:
        lines.append("- 无自动化失败记录。")
    lines.extend([
        "",
        f"- JUnit 证据：`{junit.as_posix()}`" if junit.is_file() else "- JUnit 证据：未生成。",
        "",
    ])
    return status, "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a P08 report from test evidence.")
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--github-output")
    args = parser.parse_args()

    status, report = build_report(args.junit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    if args.github_output:
        with Path(args.github_output).open("a", encoding="utf-8") as output:
            output.write(f"status={status}\n")
    print(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
