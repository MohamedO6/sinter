import pwd

from harness import agent


def test_the_result_is_the_last_json_line_of_the_log(tmp_path):
    log = tmp_path / "session.json"
    log.write_text('[claude-code:warning] {"model": "x"}\n{"total_cost_usd": 0.5, "result": "done"}\n')
    assert agent.outcome(log) == {"total_cost_usd": 0.5, "result": "done"}
    log.write_text("no login\n")
    assert agent.outcome(log)["is_error"] and "no login" in agent.outcome(log)["result"]


def test_the_session_gets_no_keys_and_no_user_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("SOME_OTHER_TOKEN", "secret")
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "login")
    monkeypatch.setenv("HARNESS_AGENT_USER", "agent")  # it counts only when the harness is root
    monkeypatch.setattr("os.geteuid", lambda: 1000)
    env = agent.environment()
    assert "secret" not in env.values() and env["CLAUDE_CODE_OAUTH_TOKEN"] == "login" and agent.other_user() is None
    assert env["PATH"] and env["LC_ALL"] == "C"
    made = agent.settings(tmp_path)
    assert made["sandbox"]["enabled"] and made["sandbox"]["network"]["allowedDomains"] == agent.SHELL_DOMAINS
    assert "*" not in agent.SHELL_DOMAINS and not made["sandbox"]["allowUnsandboxedCommands"]
    line = agent.command("prompt", tmp_path / "s.json", None, 10, 1.0)
    assert "--restricted" in line and "dontAsk" in line
    assert "WebFetch" in line[line.index("--tools") + 1] and "WebFetch" not in line[line.index("--disallowedTools"):]


def test_as_root_the_session_runs_as_the_named_user(monkeypatch):
    user = pwd.struct_passwd(("agent", "x", 1001, 1001, "", "/home/agent", "/bin/sh"))
    monkeypatch.setenv("HARNESS_AGENT_USER", "agent")
    monkeypatch.setattr("os.geteuid", lambda: 0)
    monkeypatch.setattr("pwd.getpwnam", lambda name: {"agent": user}[name])
    env = agent.environment()
    assert agent.other_user() == user and (env["HOME"], env["USER"], env["LOGNAME"]) == ("/home/agent", "agent", "agent")
