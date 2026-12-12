"""
Unit tests for DataMate Terminal REPL, Agent Engine, and Tools
(Claude Code & Antigravity agy parity).
"""

import os
import sys
import tempfile
from pathlib import Path
import pytest

from backend.cli.repl import (
    FileBackupManager,
    tool_read_file,
    tool_write_file,
    tool_edit_file,
    tool_list_dir,
    tool_grep_search,
    tool_find_files,
    tool_run_command,
    tool_view_diff,
    dispatch_tool,
    DataMateCompleter,
    DataMateAgentEngine,
    DATAMATE_VERSION,
)
from backend.cli.main import app
from prompt_toolkit.document import Document
from typer.testing import CliRunner

runner = CliRunner()


def test_datamate_version():
    assert DATAMATE_VERSION == "2.0.0"


def test_tool_read_file(tmp_path):
    test_file = tmp_path / "sample.py"
    test_file.write_text("line 1\nline 2\nline 3\nline 4\nline 5\n", encoding="utf-8")

    # Read entire file
    out = tool_read_file(str(test_file))
    assert "line 1" in out
    assert "line 5" in out
    assert "1: line 1" in out

    # Read line range
    out_range = tool_read_file(str(test_file), start_line=2, end_line=4)
    assert "line 1" not in out_range
    assert "2: line 2" in out_range
    assert "4: line 4" in out_range

    # Nonexistent file
    err = tool_read_file(str(tmp_path / "missing.py"))
    assert "Error: File" in err


def test_tool_write_file_and_backup(tmp_path):
    mgr = FileBackupManager()
    mgr.backup_dir = tmp_path / ".datamate" / "backups"
    mgr.history.clear()

    target = tmp_path / "test_write.txt"
    
    # 1. Create new file
    res = tool_write_file(str(target), "Initial content\n")
    assert "Created" in res
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "Initial content\n"

    # 2. Overwrite file
    res2 = tool_write_file(str(target), "Updated content\n")
    assert "Updated" in res2
    assert target.read_text(encoding="utf-8") == "Updated content\n"

    # 3. Undo overwrite
    ok, msg = mgr.undo_last()
    assert ok
    assert target.read_text(encoding="utf-8") == "Initial content\n"


def test_tool_edit_file_and_undo(tmp_path):
    mgr = FileBackupManager()
    mgr.backup_dir = tmp_path / ".datamate" / "backups"
    mgr.history.clear()

    target = tmp_path / "code.py"
    target.write_text("def hello():\n    return 'world'\n", encoding="utf-8")

    # Edit file
    res = tool_edit_file(str(target), target="return 'world'", replacement="return 'datamate'")
    assert "Edited" in res
    assert "Diff:" in res
    assert target.read_text(encoding="utf-8") == "def hello():\n    return 'datamate'\n"

    # Target not found
    err = tool_edit_file(str(target), target="nonexistent", replacement="foo")
    assert "Error: Target text not found" in err

    # Undo edit
    ok, msg = mgr.undo_last()
    assert ok
    assert target.read_text(encoding="utf-8") == "def hello():\n    return 'world'\n"


def test_tool_list_dir(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "file1.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "file2.py").write_text("print(1)", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "junk.pyc").write_text("junk", encoding="utf-8")

    out = tool_list_dir(str(tmp_path), max_depth=2)
    assert "sub/" in out
    assert "file2.py" in out
    assert "__pycache__" not in out  # Ignored junk


def test_tool_grep_search(tmp_path):
    (tmp_path / "a.py").write_text("def find_me_token():\n    pass\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("nothing here\n", encoding="utf-8")

    out = tool_grep_search("find_me_token", path=str(tmp_path))
    assert "Found 1 match" in out
    assert "a.py:1: def find_me_token():" in out


def test_tool_find_files(tmp_path):
    (tmp_path / "needle.py").write_text("# needle", encoding="utf-8")
    (tmp_path / "haystack.txt").write_text("# hay", encoding="utf-8")

    out = tool_find_files("*.py", path=str(tmp_path))
    assert "needle.py" in out
    assert "haystack.txt" not in out


def test_tool_run_command():
    code, stdout, stderr = tool_run_command("python -c \"print('datamate_test_ok')\"")
    assert code == 0
    assert "datamate_test_ok" in stdout


def test_dispatch_tool(tmp_path):
    f = tmp_path / "test.txt"
    out_write = dispatch_tool("write_file", {"path": str(f), "content": "hello dispatch"})
    assert "Created" in out_write

    out_read = dispatch_tool("read_file", {"path": str(f)})
    assert "hello dispatch" in out_read

    out_unknown = dispatch_tool("nonexistent_tool", {})
    assert "Error: Unknown tool" in out_unknown


def test_datamate_completer():
    completer = DataMateCompleter()
    
    # Slash command completion
    doc = Document(text="/do", cursor_position=3)
    completions = list(completer.get_completions(doc, None))
    texts = [c.text for c in completions]
    assert "/doctor" in texts

    # Help command
    doc_help = Document(text="/he", cursor_position=3)
    completions_help = list(completer.get_completions(doc_help, None))
    assert any(c.text == "/help" for c in completions_help)


def test_agent_engine_tool_parsing():
    engine = DataMateAgentEngine()
    
    xml_reply = """I need to check the file.
<tool_call>
{"name": "read_file", "arguments": {"path": "backend/cli/main.py"}}
</tool_call>
"""
    parsed = engine.parse_tool_call(xml_reply)
    assert parsed is not None
    assert parsed["name"] == "read_file"
    assert parsed["arguments"]["path"] == "backend/cli/main.py"

    no_tool_reply = "Here is the final answer to your question."
    assert engine.parse_tool_call(no_tool_reply) is None


def test_cli_subcommands(tmp_path, monkeypatch):
    # Test doctor command
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "DataMate Doctor" in result.stdout

    # Test diff command
    result_diff = runner.invoke(app, ["diff"])
    assert result_diff.exit_code == 0

    # Test undo command
    result_undo = runner.invoke(app, ["undo"])
    assert result_undo.exit_code == 0

    # Test init command inside isolated tmp_path so tests never mutate repo root
    (tmp_path / "sample.py").write_text("print('ok')\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    result_init = runner.invoke(app, ["init"])
    assert result_init.exit_code == 0
    assert "DATAMATE.md" in result_init.stdout
    assert (tmp_path / "DATAMATE.md").is_file()


def test_cli_init_handles_permission_error_gracefully(tmp_path, monkeypatch):
    """Ensure datamate init catches PermissionError without crashing with an uncaught exception."""
    monkeypatch.chdir(tmp_path)

    def _deny_write(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "write_text", _deny_write)
    result_init = runner.invoke(app, ["init"])
    assert result_init.exit_code == 1
    assert result_init.exception is None or isinstance(result_init.exception, SystemExit)
    assert "Cannot write" in result_init.stdout
    assert "Permission denied" in result_init.stdout


def test_submodule_exports():
    """Verify agent_tools, agent_engine, and agent_completer modules exist across namespaces."""
    from backend.cli.agent_tools import FileBackupManager as FBM, dispatch_tool as dt, tool_read_file as trf
    from backend.cli.agent_engine import DataMateAgentEngine as DMAE, execute_agent_prompt as eap
    from backend.cli.agent_completer import DataMateCompleter as DMC

    assert FBM is FileBackupManager
    assert dt is dispatch_tool
    assert trf is tool_read_file
    assert DMAE is DataMateAgentEngine
    assert DMC is DataMateCompleter

    import agent_tools
    import agent_engine
    import agent_completer
    assert hasattr(agent_tools, "FileBackupManager")
    assert hasattr(agent_engine, "DataMateAgentEngine")
    assert hasattr(agent_completer, "DataMateCompleter")

    import datamate.cli.agent_tools
    import datamate.cli.agent_engine
    import datamate.cli.agent_completer
    assert hasattr(datamate.cli.agent_tools, "dispatch_tool")
    assert hasattr(datamate.cli.agent_engine, "execute_agent_prompt")
    assert hasattr(datamate.cli.agent_completer, "DataMateCompleter")


def test_claude_code_and_antigravity_parameter_aliases(tmp_path):
    """Verify tool parameter aliases (filePath, old_string/new_string, offset/limit, cmd, glob)."""
    f = tmp_path / "alias_test.py"
    
    # 1. write_file with filePath
    res_w = tool_write_file(filePath=str(f), content="line A\nline B\nline C\nline D\n")
    assert "Created" in res_w
    assert f.exists()

    # 2. read_file with filePath and offset/limit
    res_r = tool_read_file(filePath=str(f), offset=2, limit=2)
    assert "line B" in res_r
    assert "line C" in res_r
    assert "line A" not in res_r

    # 3. edit_file with filePath, old_string, new_string
    res_e1 = tool_edit_file(filePath=str(f), old_string="line B", new_string="line BRAVO")
    assert "Edited" in res_e1
    assert "line BRAVO" in f.read_text(encoding="utf-8")

    # 4. edit_file with old_str, new_str
    res_e2 = tool_edit_file(filePath=str(f), old_str="line C", new_str="line CHARLIE")
    assert "Edited" in res_e2
    assert "line CHARLIE" in f.read_text(encoding="utf-8")

    # 5. list_dir with dir_path and depth
    res_l = tool_list_dir(dir_path=str(tmp_path), depth=1)
    assert "alias_test.py" in res_l

    # 6. grep_search with pattern and glob
    res_g = tool_grep_search(pattern="CHARLIE", path=str(tmp_path), glob="*.py")
    assert "CHARLIE" in res_g

    # 7. find_files with glob
    res_f = tool_find_files(glob="*.py", path=str(tmp_path))
    assert "alias_test.py" in res_f

    # 8. run_command with cmd
    code, stdout, stderr = tool_run_command(cmd="python --version")
    assert code == 0
    assert "Python" in stdout or "Python" in stderr

    # 9. view_diff with staged
    diff_out = tool_view_diff(staged=False)
    assert isinstance(diff_out, str)


def test_dispatch_tool_aliases(tmp_path):
    """Verify dispatch_tool normalizes tool aliases (read, write, edit, ls, grep, find, bash)."""
    f = tmp_path / "dispatch_alias.txt"

    # write alias
    out_w = dispatch_tool("write", {"filePath": str(f), "content": "alpha beta gamma"})
    assert "Created" in out_w

    # read alias
    out_r = dispatch_tool("read", {"filePath": str(f)})
    assert "alpha beta gamma" in out_r

    # edit alias
    out_e = dispatch_tool("edit", {"filePath": str(f), "old_string": "beta", "new_string": "omega"})
    assert "Edited" in out_e
    assert "omega" in f.read_text(encoding="utf-8")

    # ls alias
    out_ls = dispatch_tool("ls", {"dir_path": str(tmp_path)})
    assert "dispatch_alias.txt" in out_ls

    # grep alias
    out_grep = dispatch_tool("grep", {"pattern": "omega", "path": str(tmp_path)})
    assert "omega" in out_grep

    # find alias
    out_find = dispatch_tool("find", {"glob": "*.txt", "path": str(tmp_path)})
    assert "dispatch_alias.txt" in out_find

    # bash / cmd alias
    out_bash = dispatch_tool("bash", {"cmd": "python --version"})
    assert "Exit code: 0" in out_bash


def test_realtime_context_tracking():
    """Verify DataMateAgentEngine context summary and real-time tracking."""
    engine = DataMateAgentEngine(auto_approve=False, model_override="meta/llama-3.3-70b-instruct")
    assert engine.get_active_model() == "meta/llama-3.3-70b-instruct"
    assert isinstance(engine.get_git_branch(), str)

    summary = engine.get_context_summary()
    assert summary["model"] == "meta/llama-3.3-70b-instruct"
    assert "workspace" in summary
    assert "branch" in summary
    assert "estimated_tokens" in summary
    assert "tool_calls" in summary
    assert summary["auto_approve"] is False
    assert summary["history_turns"] == 0


def test_direct_prompt_cli_execution(monkeypatch):
    """Verify that running datamate directly with a prompt string executes the agent."""
    called_prompts = []
    
    def fake_execute(prompt, auto_approve=False, model=None):
        called_prompts.append((prompt, auto_approve, model))

    monkeypatch.setattr("backend.cli.repl.execute_agent_prompt", fake_execute)

    # 1. Direct prompt without flag: datamate "audit the test files"
    res1 = runner.invoke(app, ["audit the test files"])
    assert res1.exit_code == 0, f"Error: {res1.output}"
    assert len(called_prompts) == 1
    assert called_prompts[0][0] == "audit the test files"
    assert called_prompts[0][1] is False

    # 2. Direct prompt with -y flag: datamate "fix bugs" -y
    called_prompts.clear()
    res2 = runner.invoke(app, ["fix", "bugs", "-y"])
    assert res2.exit_code == 0
    assert len(called_prompts) == 1
    assert called_prompts[0][0] == "fix bugs"
    assert called_prompts[0][1] is True


def test_file_backup_manager_edge_cases(tmp_path):
    """Verify backup manager edge cases (empty history, missing file, etc.)."""
    mgr = FileBackupManager()
    mgr.clear()

    # Empty history
    ok, msg = mgr.undo_last()
    assert not ok
    assert "No file modifications to undo" in msg

    # Nonexistent file backup returns None
    missing = tmp_path / "does_not_exist.txt"
    bak = mgr.create_backup(missing)
    assert bak is None

    # New file creation recorded and undone
    new_f = tmp_path / "brand_new.txt"
    tool_write_file(str(new_f), "created freshly")
    assert new_f.exists()
    ok_undo, msg_undo = mgr.undo_last()
    assert ok_undo
    assert "deleted" in msg_undo
    assert not new_f.exists()



def test_completer_ignores_plain_sentences():
    c = DataMateCompleter()
    for text in ["analyze my data ", "hello world", "hello world ", "what is 2+2", "list everything here please"]:
        doc = Document(text=text, cursor_position=len(text))
        assert list(c.get_completions(doc, None)) == [], f"expected no completions for {text!r}"


def test_completer_at_trigger_lists_and_filters_paths(tmp_path, monkeypatch):
    (tmp_path / "dataset_a.csv").write_text("x", encoding="utf-8")
    (tmp_path / "dataset_b.png").write_text("x", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    monkeypatch.chdir(tmp_path)
    c = DataMateCompleter()

    doc = Document(text="read @dat", cursor_position=len("read @dat"))
    texts = [x.text for x in c.get_completions(doc, None)]
    assert "dataset_a.csv" in texts and "dataset_b.png" in texts
    assert "docs/" not in texts

    # Bare "@" lists everything in the current directory (dirs first)
    doc = Document(text="read @", cursor_position=len("read @"))
    texts = [x.text for x in c.get_completions(doc, None)]
    assert "docs/" in texts and "dataset_a.csv" in texts
    assert texts[0] == "docs/"  # directories sort first


def test_completer_at_trigger_subdirectory(tmp_path, monkeypatch):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "target.txt").write_text("x", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    c = DataMateCompleter()
    doc = Document(text="open @sub/tar", cursor_position=len("open @sub/tar"))
    texts = [x.text for x in c.get_completions(doc, None)]
    assert texts == ["sub/target.txt"]


def test_completer_open_command_trigger(tmp_path, monkeypatch):
    (tmp_path / "notes.md").write_text("x", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    c = DataMateCompleter()
    doc = Document(text="/open ", cursor_position=len("/open "))
    texts = [x.text for x in c.get_completions(doc, None)]
    assert "notes.md" in texts
    doc = Document(text="/open xyz", cursor_position=len("/open xyz"))
    assert list(c.get_completions(doc, None)) == []


def test_completer_slash_commands_line_start_only():
    c = DataMateCompleter()
    # mid-sentence slash yields nothing
    doc = Document(text="please /help me", cursor_position=len("please /help me"))
    assert list(c.get_completions(doc, None)) == []
    # line starting with slash still completes commands
    doc = Document(text="/do", cursor_position=3)
    assert "/doctor" in [x.text for x in c.get_completions(doc, None)]


def test_completer_email_like_at_not_triggered():
    c = DataMateCompleter()
    doc = Document(text="mail bob@example.com", cursor_position=len("mail bob@example.com"))
    assert list(c.get_completions(doc, None)) == []



def test_open_command_registered_and_completable():
    c = DataMateCompleter()
    assert "/open" in c.COMMANDS
    doc = Document(text="/op", cursor_position=3)
    assert "/open" in [x.text for x in c.get_completions(doc, None)]


def test_open_reads_first_40_lines(tmp_path):
    f = tmp_path / "big.txt"
    f.write_text("\n".join(f"line{i}" for i in range(1, 101)), encoding="utf-8")
    out = tool_read_file(path=str(f), start_line=1, limit=40)
    assert "line1" in out
    assert "line40" in out
    assert "line41" not in out


def test_theme_style_dicts_have_no_light_grays():
    from backend.cli.onboarding import THEMES
    assert set(THEMES) == {"obsidian", "ansi"}
    for theme_name, spec in THEMES.items():
        for key, value in spec["style"].items():
            low = value.lower()
            for f in ("white", "lightgray", "lightgrey", "#ccc", "#ddd", "#eee", "#fff"):
                assert f not in low, (theme_name, key, value)


def test_show_welcome_renders_session_panel(monkeypatch):
    """Banner shows the real agent state (model, branch, mode, tokens, tools)."""
    import io
    from rich.console import Console

    import backend.cli.repl as repl

    class StubAgent:
        total_tokens_approx = 1337
        tool_calls_count = 7

        def get_git_branch(self):
            return "part2-experiments"

    buf = io.StringIO()
    monkeypatch.setattr(repl, "console", Console(file=buf, force_terminal=False, width=100))
    repl.show_welcome(True, "some/model-x", agent=StubAgent())
    out = buf.getvalue()
    assert "model-x" in out
    assert "branch" in out and "part2-experiments" in out
    assert "mode AUTO" in out
    assert "1337" in out
    assert "tools" in out
    assert "DataMate CLI v" in out
