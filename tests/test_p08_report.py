from scripts.p08_report import build_report


def test_report_pass_requires_successful_backend_frontend_and_nonempty_junit(tmp_path, monkeypatch):
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<testsuites><testsuite tests="2" failures="0" errors="0" skipped="0" />'
        '</testsuites>',
        encoding="utf-8",
    )
    monkeypatch.setenv("P08_BACKEND_INSTALL_OUTCOME", "success")
    monkeypatch.setenv("P08_BACKEND_COMPILE_OUTCOME", "success")
    monkeypatch.setenv("P08_BACKEND_TEST_OUTCOME", "success")
    monkeypatch.setenv("P08_FRONTEND_INSTALL_OUTCOME", "success")
    monkeypatch.setenv("P08_FRONTEND_BUILD_OUTCOME", "success")

    status, report = build_report(junit)

    assert status == "PASS"
    assert "测试总数：2" in report
    assert "AI 测试分析" in report
    assert "NOT_RUN" in report


def test_report_marks_skipped_cases_for_review_and_failed_frontend_as_fail(tmp_path, monkeypatch):
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<testsuites><testsuite tests="2" failures="0" errors="0" skipped="1" />'
        '</testsuites>',
        encoding="utf-8",
    )
    monkeypatch.setenv("P08_BACKEND_INSTALL_OUTCOME", "success")
    monkeypatch.setenv("P08_BACKEND_COMPILE_OUTCOME", "success")
    monkeypatch.setenv("P08_BACKEND_TEST_OUTCOME", "success")
    monkeypatch.setenv("P08_FRONTEND_INSTALL_OUTCOME", "success")
    monkeypatch.setenv("P08_FRONTEND_BUILD_OUTCOME", "success")
    assert build_report(junit)[0] == "REVIEW_REQUIRED"

    monkeypatch.setenv("P08_FRONTEND_BUILD_OUTCOME", "failure")
    assert build_report(junit)[0] == "FAIL"

    monkeypatch.setenv("P08_FRONTEND_BUILD_OUTCOME", "success")
    monkeypatch.setenv("P08_BACKEND_INSTALL_OUTCOME", "failure")
    assert build_report(junit)[0] == "FAIL"


def test_report_marks_missing_junit_not_run(tmp_path, monkeypatch):
    monkeypatch.setenv("P08_BACKEND_INSTALL_OUTCOME", "success")
    monkeypatch.setenv("P08_BACKEND_COMPILE_OUTCOME", "success")
    monkeypatch.setenv("P08_BACKEND_TEST_OUTCOME", "success")
    monkeypatch.setenv("P08_FRONTEND_INSTALL_OUTCOME", "success")
    monkeypatch.setenv("P08_FRONTEND_BUILD_OUTCOME", "success")

    status, report = build_report(tmp_path / "missing.xml")

    assert status == "NOT_RUN"
    assert "JUnit 证据：未生成" in report
