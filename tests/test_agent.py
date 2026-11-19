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
    env = agent.environment()
    assert "AWS_SECRET_ACCESS_KEY" not in env and "ANTHROPIC_API_KEY" not in env
    made = agent.settings(tmp_path)
    assert made["sandbox"]["enabled"] and made["sandbox"]["network"]["allowedDomains"] == []
    line = agent.command("prompt", tmp_path / "s.json", None, 10, 1.0)
    assert "--restricted" in line and "dontAsk" in line
