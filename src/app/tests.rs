use super::*;
use std::path::PathBuf;

fn config() -> Config {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let config_dir = std::env::temp_dir().join(format!(
        "rust-agent-app-test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    Config {
        api_mode: crate::agent::ApiMode::Chat,
        base_url: "https://example.invalid/v1".into(),
        api_key: "test".into(),
        model: "test-model".into(),
        reasoning_effort: None,
        reasoning_efforts: vec!["low".into(), "high".into()],
        config_dir,
        root: PathBuf::from("."),
        max_steps: crate::agent::DEFAULT_MAX_STEPS,
        context_tokens: crate::agent::DEFAULT_CONTEXT_TOKENS,
        auto_approve: false,
    }
}

#[tokio::test]
async fn shutdown_waits_for_latest_session_save() {
    let (mut app, mut rx) = app();
    app.history = vec![json!({"role": "user", "content": "save on shutdown"})];
    app.shutdown(&mut rx).await.unwrap();
    let saved = app.session_store.load(&app.session.id).unwrap().unwrap();
    assert_eq!(saved.history, app.history);
}

#[tokio::test]
async fn shutdown_reports_session_save_failure() {
    let (mut app, mut rx) = app();
    let temp = app
        .cfg
        .config_dir
        .join("sessions")
        .join(format!("{}.tmp", app.session.id));
    std::fs::create_dir(&temp).unwrap();
    assert!(app.shutdown(&mut rx).await.is_err());
    std::fs::remove_dir(temp).unwrap();
}

#[test]
fn history_patches_are_persisted_without_replacing_the_prefix() {
    let (mut app, _rx) = app();
    let prefix = json!({"role": "user", "content": "inspect"});
    app.on_agent(AgentEvent::Sync(vec![prefix.clone()]));
    app.on_agent(AgentEvent::HistoryPatch {
        start: 1,
        end: 1,
        messages: vec![
            json!({"role": "assistant", "tool_calls": [{"id": "read"}]}),
            json!({"role": "tool", "tool_call_id": "read", "content": "pending"}),
        ],
    });
    app.on_agent(AgentEvent::HistoryPatch {
        start: 2,
        end: 3,
        messages: vec![json!({"role": "tool", "tool_call_id": "read", "content": "done"})],
    });
    assert_eq!(app.history[0], prefix);
    assert_eq!(app.history[2]["content"], "done");
    assert_eq!(app.history_mark, app.history.len());
    assert_eq!(app.session.history, app.history);
    let saved = app.session_store.load(&app.session.id).unwrap().unwrap();
    assert_eq!(saved.history, app.history);
    app.rollback_unanswered();
    assert_eq!(app.history, saved.history);
}

fn usage(prompt: u64, completion: u64, cached: Option<u64>) -> TokenUsage {
    TokenUsage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt + completion,
        cached_tokens: cached,
    }
}

fn app() -> (App, agent::Rx) {
    let (tx, rx) = crate::agent::event_channel();
    (App::new(config(), tx).expect("app"), rx)
}

#[test]
fn resize_and_ctrl_l_request_repaint_without_changing_input() {
    let (mut app, _rx) = app();
    app.input.set("draft");
    app.on_event(Event::Resize(100, 30));
    assert!(app.clear_terminal);
    app.clear_terminal = false;
    app.on_event(Event::Key(KeyEvent::new(
        KeyCode::Char('l'),
        KeyModifiers::CONTROL,
    )));
    assert!(app.clear_terminal);
    assert_eq!(app.input.text(), "draft");
    app.clear_terminal = false;
    app.on_event(Event::Key(KeyEvent::new_with_kind(
        KeyCode::Char('l'),
        KeyModifiers::CONTROL,
        KeyEventKind::Release,
    )));
    assert!(!app.clear_terminal);
    app.on_event(Event::Paste("\u{000c}paste".into()));
    assert!(
        !app.clear_terminal,
        "paste must not be interpreted as a shortcut"
    );
}

#[test]
fn external_tool_completion_requests_one_repaint() {
    for label in ["Shell", "MCP mcp_test_browser", "Read", "Edit"] {
        for status in [ToolStatus::Ok, ToolStatus::Failed] {
            let (mut app, _rx) = app();
            app.on_agent(AgentEvent::ToolStart {
                id: "tool".into(),
                label: label.into(),
                target: "test".into(),
            });
            assert!(!app.clear_terminal);
            app.on_agent(AgentEvent::ToolEnd {
                id: "tool".into(),
                status,
                summary: "done".into(),
            });
            assert_eq!(
                app.clear_terminal,
                label == "Shell" || label.starts_with("MCP ")
            );
            app.clear_terminal = false;
            app.on_agent(AgentEvent::ToolEnd {
                id: "tool".into(),
                status,
                summary: "done again".into(),
            });
            assert!(
                !app.clear_terminal,
                "duplicate completion must not clear again"
            );
        }
    }
}

#[tokio::test]
async fn windows_multiline_paste_stays_in_the_editor_until_explicit_enter() {
    use futures_util::stream;

    let (mut app, _rx) = app();
    app.input.set("prefix suffix");
    app.input.cursor = 7;
    let mut events = stream::iter([
        Ok(Event::Key(KeyEvent::new(
            KeyCode::Enter,
            KeyModifiers::NONE,
        ))),
        Ok(Event::Key(KeyEvent::new(
            KeyCode::Char('я'),
            KeyModifiers::NONE,
        ))),
        Ok(Event::Key(KeyEvent::new(
            KeyCode::Enter,
            KeyModifiers::NONE,
        ))),
    ]);
    let first = Event::Key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
    for event in crate::terminal_input::collect_burst(&mut events, first)
        .await
        .unwrap()
    {
        app.on_event(event);
    }
    assert_eq!(app.input.text(), "prefix a\nя\nsuffix");
    assert_eq!(app.input.cursor, 11);
    assert!(!app.running);
    assert!(app.history.is_empty());
    assert!(!app
        .entries
        .iter()
        .any(|entry| matches!(entry, Entry::User(_))));
}

#[tokio::test]
async fn windows_paste_does_not_answer_an_approval_prompt() {
    use futures_util::stream;

    let (mut app, _rx) = app();
    let (reply, mut receiver) = oneshot::channel();
    app.on_agent(AgentEvent::ToolApproval {
        id: "shell".into(),
        prompt: "Run command".into(),
        reply,
    });
    app.pending.as_mut().unwrap().can_approve = true;
    let first = Event::Key(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE));
    let mut events = stream::iter([Ok(Event::Key(KeyEvent::new(
        KeyCode::Enter,
        KeyModifiers::NONE,
    )))]);
    for event in crate::terminal_input::collect_burst(&mut events, first)
        .await
        .unwrap()
    {
        app.on_event(event);
    }
    assert!(app.pending.is_some());
    assert!(receiver.try_recv().is_err());
    assert!(app.input.is_empty());
}

#[test]
fn bracketed_paste_normalizes_line_endings_without_submitting() {
    let (mut app, _rx) = app();
    app.on_event(Event::Paste("one\r\ntwo\rthree\n\tend\n".into()));
    assert_eq!(app.input.text(), "one\ntwo\nthree\n    end\n");
    assert!(!app.running);
    assert!(app.history.is_empty());
}

#[test]
fn queued_approvals_are_shown_one_at_a_time_and_resolve_the_matching_tool() {
    let (mut app, _rx) = app();
    for id in ["shell-1", "shell-2"] {
        app.on_agent(AgentEvent::ToolStart {
            id: id.into(),
            label: "Shell".into(),
            target: id.into(),
        });
    }
    let (reply1, mut receiver1) = oneshot::channel();
    let (reply2, mut receiver2) = oneshot::channel();
    app.on_agent(AgentEvent::ToolApproval {
        id: "shell-1".into(),
        prompt: "Run first".into(),
        reply: reply1,
    });
    app.on_agent(AgentEvent::ToolApproval {
        id: "shell-2".into(),
        prompt: "Run second".into(),
        reply: reply2,
    });
    assert_eq!(app.pending.as_ref().unwrap().id, "shell-1");
    assert_eq!(app.pending_approval_count(), 2);
    app.pending.as_mut().unwrap().can_approve = true;
    app.on_event(Event::Key(KeyEvent::new(
        KeyCode::Enter,
        KeyModifiers::NONE,
    )));
    assert!(matches!(receiver1.try_recv(), Ok(Approval::Yes)));
    assert_eq!(app.pending.as_ref().unwrap().id, "shell-2");
    assert_eq!(app.pending_approval_count(), 1);
    assert!(matches!(
        app.tool_mut("shell-1").unwrap().status,
        ToolStatus::Running
    ));
    assert!(matches!(
        app.tool_mut("shell-2").unwrap().status,
        ToolStatus::Waiting
    ));
    app.pending.as_mut().unwrap().can_approve = true;
    app.on_event(Event::Key(KeyEvent::new(
        KeyCode::Char('n'),
        KeyModifiers::NONE,
    )));
    assert!(matches!(receiver2.try_recv(), Ok(Approval::No)));
    assert!(app.pending.is_none());
    assert_eq!(app.pending_approval_count(), 0);
}

#[test]
fn interleaved_chunks_keep_words_and_whitespace_in_one_response() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::CompletionStart);
    app.on_agent(AgentEvent::Text(" ".into()));
    app.on_agent(AgentEvent::Reasoning("Ду".into()));
    app.on_agent(AgentEvent::Text("при".into()));
    app.on_agent(AgentEvent::Reasoning("маю".into()));
    app.on_agent(AgentEvent::Text("вет мир".into()));
    assert_eq!(app.entries.len(), 3);
    assert!(matches!(&app.entries[1], Entry::Assistant(s) if s == " привет мир"));
    assert!(matches!(&app.entries[2], Entry::Thinking(s) if s == "Думаю"));
}

#[test]
fn retry_discards_only_current_attempt_and_preserves_notices() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::CompletionStart);
    app.on_agent(AgentEvent::Text("previous round".into()));
    app.on_agent(AgentEvent::ToolStart {
        id: "read".into(),
        label: "Read".into(),
        target: "file".into(),
    });
    app.on_agent(AgentEvent::CompletionStart);
    app.on_agent(AgentEvent::Reasoning("partial thought".into()));
    app.on_agent(AgentEvent::Notice("keep notice".into()));
    app.on_agent(AgentEvent::Text("partial word".into()));
    app.on_agent(AgentEvent::CompletionDiscard);
    assert_eq!(app.entries.len(), 4);
    assert_eq!(app.streamed_chars, "previous round".chars().count());
    assert!(matches!(&app.entries[1], Entry::Assistant(s) if s == "previous round"));
    assert!(matches!(&app.entries[2], Entry::Tool(_)));
    assert!(matches!(&app.entries[3], Entry::Notice(s) if s == "keep notice"));
    app.on_agent(AgentEvent::CompletionStart);
    app.on_agent(AgentEvent::Text("complete".into()));
    assert!(matches!(&app.entries[4], Entry::Assistant(s) if s == "complete"));
}

#[test]
fn ctrl_end_returns_to_latest_without_changing_the_draft() {
    let (mut app, _rx) = app();
    app.input.set("draft message");
    app.input.home();
    app.scroll = 100;
    app.on_event(Event::Key(KeyEvent::new(
        KeyCode::End,
        KeyModifiers::CONTROL,
    )));
    assert_eq!(app.input.text(), "draft message");
    assert_eq!(app.input.cursor, 0);
    assert_eq!(app.scroll, 0);
    app.on_event(Event::Key(KeyEvent::new(KeyCode::End, KeyModifiers::NONE)));
    assert_eq!(app.input.cursor, app.input.buf.len());
}

#[test]
fn ctrl_end_does_not_bypass_approval_review() {
    let (mut app, _rx) = app();
    let (reply, mut rx) = oneshot::channel();
    app.on_agent(AgentEvent::ToolApproval {
        id: "shell".into(),
        prompt: format!("Run: {}hidden-tail", "line\n".repeat(100)),
        reply,
    });
    app.on_event(Event::Key(KeyEvent::new(
        KeyCode::End,
        KeyModifiers::CONTROL,
    )));
    let pending = app.pending.as_ref().unwrap();
    assert!(!pending.can_approve);
    assert_eq!(pending.scroll, 0);
    app.on_event(Event::Key(KeyEvent::new(
        KeyCode::Enter,
        KeyModifiers::NONE,
    )));
    assert!(rx.try_recv().is_err());
    app.on_event(Event::Key(KeyEvent::new(
        KeyCode::Char('n'),
        KeyModifiers::NONE,
    )));
    assert!(matches!(rx.try_recv(), Ok(Approval::No)));
}

#[test]
fn enabling_auto_approval_adds_a_warning() {
    let (mut app, _rx) = app();
    app.command("/auto");
    assert!(app.auto.load(Ordering::Relaxed));
    assert!(matches!(app.entries.last(), Some(Entry::Warning(text)) if text.contains("ON")));
    app.command("/auto");
    assert!(!app.auto.load(Ordering::Relaxed));
    assert!(matches!(app.entries.last(), Some(Entry::Notice(text)) if text.contains("OFF")));
}

#[test]
fn configured_auto_approval_initializes_session_and_remains_toggleable() {
    for enabled in [false, true] {
        let mut cfg = config();
        cfg.auto_approve = enabled;
        let (tx, _rx) = crate::agent::event_channel();
        let mut app = App::new(cfg, tx).expect("app");
        assert_eq!(app.auto.load(Ordering::Relaxed), enabled);
        app.command("/auto");
        assert_eq!(app.auto.load(Ordering::Relaxed), !enabled);
        app.command("/auto");
        assert_eq!(app.auto.load(Ordering::Relaxed), enabled);
    }
}

#[test]
fn tool_output_event_is_attached_to_matching_entry() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::ToolStart {
        id: "shell-1".into(),
        label: "Shell".into(),
        target: "Write-Output hi".into(),
    });
    app.on_agent(AgentEvent::ToolOutput {
        id: "shell-1".into(),
        output: "exit code: 0\nhi".into(),
    });
    assert!(matches!(
        app.entries.last(),
        Some(Entry::Tool(t)) if t.output.as_deref() == Some("exit code: 0\nhi")
    ));
}

#[test]
fn shell_snapshots_are_coalesced_and_completion_stops_only_its_stream() {
    let (mut app, _rx) = app();
    let mut senders = Vec::new();
    for id in ["first", "second"] {
        app.on_agent(AgentEvent::ToolStart {
            id: id.into(),
            label: "Shell".into(),
            target: format!("echo {id}"),
        });
        let (tx, updates) = tokio::sync::watch::channel(String::new());
        app.on_agent(AgentEvent::ShellStream {
            id: id.into(),
            updates,
        });
        senders.push(tx);
    }
    assert!(app.has_shell_streams());
    for n in 0..1000 {
        senders[0].send_replace(format!("first-{n}"));
    }
    senders[1].send_replace("second-live".into());
    assert!(app.poll_shell_output());
    assert!(!app.poll_shell_output());
    assert_eq!(
        app.tool_mut("first").unwrap().output.as_deref(),
        Some("first-999")
    );
    assert_eq!(
        app.tool_mut("second").unwrap().output.as_deref(),
        Some("second-live")
    );
    senders[0].send_replace("final-unpolled".into());
    app.on_agent(AgentEvent::ToolEnd {
        id: "first".into(),
        status: ToolStatus::Ok,
        summary: "Done · exit 0".into(),
    });
    assert_eq!(
        app.tool_mut("first").unwrap().output.as_deref(),
        Some("final-unpolled")
    );
    assert!(senders[0].is_closed());
    senders[0].send_replace("stale".into());
    senders[1].send_replace("second-continues".into());
    assert!(app.poll_shell_output());
    assert_eq!(
        app.tool_mut("first").unwrap().output.as_deref(),
        Some("final-unpolled")
    );
    assert_eq!(
        app.tool_mut("second").unwrap().output.as_deref(),
        Some("second-continues")
    );
    app.fail_open_tools("Interrupted");
    assert!(!app.has_shell_streams());
    assert_eq!(app.tool_mut("first").unwrap().status, ToolStatus::Ok);
    assert_eq!(
        app.tool_mut("second").unwrap().status,
        ToolStatus::Cancelled
    );
    assert!(senders[1].is_closed());
}

#[test]
fn token_usage_survives_restart_and_session_switch() {
    for state in 0..5 {
        let dir = tempfile::tempdir_in("target").unwrap();
        let mut cfg = config();
        cfg.config_dir = dir.path().to_path_buf();
        cfg.root = std::env::current_dir().unwrap();
        let (tx, _rx) = crate::agent::event_channel();
        let mut app = App::new(cfg.clone(), tx).unwrap();
        let id = app.session.id.clone();
        app.on_agent(AgentEvent::UsageStart);
        app.on_agent(AgentEvent::Usage {
            usage: usage(10, 4, if state == 1 { None } else { Some(0) }),
            complete: state != 2,
        });
        app.on_agent(AgentEvent::ContextUsage {
            tokens: 1234,
            limit: cfg.context_tokens,
        });
        if state >= 3 {
            app.on_agent(AgentEvent::UsageStart);
        }
        if state == 3 {
            app.persist_current_session().unwrap();
        } else {
            app.on_agent(AgentEvent::Done(vec![
                json!({"role": "assistant", "content": "answer"}),
            ]));
        }
        drop(app);
        let (tx, _rx) = crate::agent::event_channel();
        let mut restored = App::new(cfg, tx).unwrap();
        for switched in [false, true] {
            if switched {
                restored.command("/clear");
                assert_eq!(restored.token_usage, ChatUsage::default());
                assert_eq!(restored.context_tokens, 0);
                assert!(restored.switch_session(&id).unwrap());
            }
            assert_eq!(restored.token_usage.prompt_tokens, 10);
            assert_eq!(restored.token_usage.completion_tokens, 4);
            assert_eq!(restored.token_usage.total_tokens, 14);
            assert_eq!(restored.token_usage.cached_tokens, 0);
            assert!(restored.token_usage.has_usage);
            assert_eq!(restored.token_usage.has_cache, state != 1);
            assert_eq!(restored.token_usage.is_complete(), state < 2);
            assert_eq!(restored.token_usage.cache_is_complete(), state == 0);
            assert_eq!(restored.context_tokens, 1234);
        }
        restored.on_agent(AgentEvent::UsageStart);
        restored.on_agent(AgentEvent::Usage {
            usage: usage(5, 2, Some(1)),
            complete: true,
        });
        assert_eq!(restored.token_usage.total_tokens, 21);
        assert_eq!(restored.token_usage.cached_tokens, 1);
        assert_eq!(restored.token_usage.is_complete(), state < 2);
    }
}

#[test]
fn token_usage_is_autosaved_before_history_changes() {
    let dir = tempfile::tempdir_in("target").unwrap();
    let mut cfg = config();
    cfg.config_dir = dir.path().to_path_buf();
    let (tx, _rx) = crate::agent::event_channel();
    let mut app = App::new(cfg.clone(), tx).unwrap();
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(10, 4, Some(2)),
        complete: true,
    });
    app.on_agent(AgentEvent::ContextUsage {
        tokens: 800,
        limit: cfg.context_tokens,
    });
    drop(app);
    let (tx, _rx) = crate::agent::event_channel();
    let restored = App::new(cfg, tx).unwrap();
    assert_eq!(restored.token_usage.total_tokens, 14);
    assert_eq!(restored.token_usage.cached_tokens, 2);
    assert!(restored.token_usage.is_complete());
    assert_eq!(restored.context_tokens, 800);
}

#[test]
fn usage_audit_legacy_history_remains_incomplete_after_new_requests() {
    for via_switch in [false, true] {
        let dir = tempfile::tempdir_in("target").unwrap();
        let mut cfg = config();
        cfg.config_dir = dir.path().to_path_buf();
        let (tx, _rx) = crate::agent::event_channel();
        let mut app = App::new(cfg.clone(), tx).unwrap();
        app.history = vec![
            json!({"role": "user", "content": "legacy history"}),
            json!({"role": "assistant", "content": "legacy answer"}),
        ];
        app.persist_current_session().unwrap();
        let id = app.session.id.clone();
        let path = dir.path().join("sessions").join(format!("{id}.json"));
        if via_switch {
            app.command("/clear");
        }
        drop(app);
        let mut saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        saved.as_object_mut().unwrap().remove("token_usage");
        saved.as_object_mut().unwrap().remove("context_tokens");
        std::fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
        let (tx, _rx) = crate::agent::event_channel();
        let mut restored = App::new(cfg.clone(), tx).unwrap();
        if via_switch {
            assert!(restored.switch_session(&id).unwrap());
        }
        assert!(!restored.token_usage.has_usage);
        assert!(!restored.token_usage.is_complete());
        assert!(restored.context_tokens > 0);
        assert_eq!(restored.history[0]["content"], "legacy history");
        restored.on_agent(AgentEvent::UsageStart);
        restored.on_agent(AgentEvent::Usage {
            usage: usage(10, 4, Some(2)),
            complete: true,
        });
        assert_eq!(restored.token_usage.total_tokens, 14);
        assert!(
            !restored.token_usage.is_complete(),
            "older unmeasured requests must not become known"
        );
        assert!(!restored.token_usage.cache_is_complete());
        restored.persist_current_session().unwrap();
        drop(restored);
        let (tx, _rx) = crate::agent::event_channel();
        let reopened = App::new(cfg, tx).unwrap();
        assert_eq!(reopened.token_usage.total_tokens, 14);
        assert!(!reopened.token_usage.is_complete());
        assert!(!reopened.token_usage.cache_is_complete());
    }
}

#[test]
fn usage_sums_every_request_of_the_chat() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(10, 4, Some(2)),
        complete: true,
    });
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(20, 6, Some(5)),
        complete: true,
    });

    assert_eq!(app.token_usage.prompt_tokens, 30);
    assert_eq!(app.token_usage.completion_tokens, 10);
    assert_eq!(app.token_usage.total_tokens, 40);
    assert_eq!(app.token_usage.cached_tokens, 7);
    assert!(app.token_usage.is_complete());
    assert!(app.token_usage.cache_is_complete());
}

#[tokio::test]
async fn usage_audit_shutdown_saves_the_aborted_requests_last_usage() {
    struct FinalUsage<'a>(Option<tokio::sync::mpsc::Permit<'a, AgentEvent>>);
    impl Drop for FinalUsage<'_> {
        fn drop(&mut self) {
            self.0.take().unwrap().send(AgentEvent::Usage {
                usage: usage(7, 3, Some(3)),
                complete: false,
            });
        }
    }
    let (mut app, mut rx) = app();
    let cfg = app.cfg.clone();
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(10, 4, Some(2)),
        complete: true,
    });
    app.on_agent(AgentEvent::UsageStart);
    let tx = app.tx.clone();
    let (ready, started) = oneshot::channel();
    app.task = Some(tokio::spawn(async move {
        let _usage = FinalUsage(Some(tx.reserve().await.unwrap()));
        while tx.capacity() > 0 {
            tx.try_send(AgentEvent::ToolCount(1)).unwrap();
        }
        let _ = ready.send(());
        tx.send(AgentEvent::ToolCount(2)).await.unwrap();
    }));
    started.await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), app.shutdown(&mut rx))
        .await
        .expect("shutdown must abort a blocked sender before draining the queue")
        .unwrap();
    assert_eq!(app.token_usage.total_tokens, 24);
    assert_eq!(app.token_usage.cached_tokens, 5);
    assert!(!app.token_usage.is_complete());
    drop(app);
    let (tx, _rx) = crate::agent::event_channel();
    let restored = App::new(cfg, tx).unwrap();
    assert_eq!(restored.token_usage.total_tokens, 24);
    assert_eq!(restored.token_usage.cached_tokens, 5);
    assert!(!restored.token_usage.is_complete());
}

#[test]
fn request_without_usage_stays_unknown() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Done(Vec::new()));

    assert!(!app.token_usage.has_usage);
    assert!(!app.token_usage.is_complete());
    assert_eq!(app.token_usage.prompt_tokens, 0);
}

#[test]
fn incomplete_snapshot_keeps_known_sums_as_lower_bound() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(10, 4, Some(2)),
        complete: false,
    });

    assert!(app.token_usage.has_usage);
    assert!(!app.token_usage.is_complete());
    assert!(!app.token_usage.cache_is_complete());
}

#[test]
fn known_zero_cache_is_not_missing_data() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(10, 4, Some(0)),
        complete: true,
    });

    assert!(app.token_usage.has_cache);
    assert_eq!(app.token_usage.cached_tokens, 0);
    assert!(app.token_usage.cache_is_complete());
}

#[test]
fn cache_coverage_is_independent_from_token_coverage() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(10, 4, Some(3)),
        complete: true,
    });
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(5, 1, None),
        complete: true,
    });

    assert!(app.token_usage.is_complete());
    assert!(!app.token_usage.cache_is_complete());
    assert_eq!(app.token_usage.cached_tokens, 3);
}

#[test]
fn clear_resets_the_usage_counter() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(10, 4, Some(2)),
        complete: true,
    });
    app.command("/clear");

    assert_eq!(app.token_usage, ChatUsage::default());
}

#[test]
fn clear_starts_a_new_conversation() {
    let (mut app, _rx) = app();
    app.history = vec![json!({"role":"user", "content":"hello"})];
    app.history_mark = 1;
    app.entries.push(Entry::User("hello".into()));
    app.command("/clear");

    assert!(app.history.is_empty());
    assert_eq!(app.history_mark, 0);
    assert_eq!(app.entries.len(), 1);
    assert!(matches!(app.entries[0], Entry::Banner));
}

#[test]
fn clear_drops_the_prompt_history_and_the_draft() {
    let (mut app, _rx) = app();
    app.input_history.push("first".into());
    app.hist_pos = Some(0);
    app.draft = "draft".into();
    app.last_submit = "first".into();
    app.command("/clear");

    assert!(app.input_history.is_empty());
    assert!(app.hist_pos.is_none());
    assert!(app.draft.is_empty());
    assert!(app.last_submit.is_empty());
}

#[test]
fn clear_resets_the_history_mark_for_an_interrupted_turn() {
    let (mut app, _rx) = app();
    app.history = vec![json!({"role":"user", "content":"old"})];
    app.history_mark = 1;
    app.command("/clear");

    // The first turn after the clear behaves like any other first turn: the
    // unanswered user message is dropped when the turn is interrupted.
    app.history = vec![json!({"role":"user", "content":"new"})];
    app.history_mark = 0;
    app.last_submit = "new".into();
    app.rollback_unanswered();
    assert!(app.history.is_empty());
}

#[tokio::test]
async fn cancel_consumes_synced_tool_history_without_rollback() {
    let (tx, mut rx) = crate::agent::event_channel();
    let mut app = App::new(config(), tx.clone()).unwrap();
    app.history = vec![json!({"role":"user", "content":"write files"})];
    app.history_mark = 0;
    app.last_submit = "write files".into();
    let history = vec![
        app.history[0].clone(),
        json!({"role":"assistant", "content":"", "tool_calls":[{"id":"first", "type":"function", "function":{"name":"write_file", "arguments":"{}"}}]}),
        json!({"role":"tool", "tool_call_id":"first", "content":"Wrote file"}),
    ];
    tx.try_send(AgentEvent::Sync(history.clone())).unwrap();
    app.cancel();
    app.finish_cancel(&mut rx).await;
    assert_eq!(app.history, history);
    assert!(app.input.is_empty());
}

#[tokio::test]
async fn cancel_preserves_synced_image_message_without_restoring_user_draft() {
    let (tx, mut rx) = crate::agent::event_channel();
    let mut app = App::new(config(), tx.clone()).unwrap();
    app.history = vec![json!({"role":"user", "content":"inspect image"})];
    app.history_mark = 0;
    app.last_submit = "inspect image".into();
    let history = vec![
        app.history[0].clone(),
        json!({"role":"assistant", "content":"", "tool_calls":[{"id":"image", "type":"function", "function":{"name":"read_images", "arguments":"{}"}}]}),
        json!({"role":"tool", "tool_call_id":"image", "content":"Read sample.png"}),
        json!({"role":"user", "content":[
            {"type":"text", "text":"Images returned by read_images (tool_call_id: image)"},
            {"type":"image_url", "image_url":{"url":"data:image/png;base64,test"}}
        ]}),
    ];
    tx.try_send(AgentEvent::Sync(history.clone())).unwrap();
    app.cancel();
    app.finish_cancel(&mut rx).await;
    assert_eq!(app.history, history);
    assert_eq!(app.history_mark, history.len());
    assert!(app.input.is_empty());
}

#[test]
fn cancelled_request_keeps_its_partial_usage() {
    let (tx, mut rx) = crate::agent::event_channel();
    let mut app = App::new(config(), tx.clone()).expect("app");
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(10, 4, Some(2)),
        complete: true,
    });
    app.on_agent(AgentEvent::UsageStart);
    app.cancel();
    tx.try_send(AgentEvent::Usage {
        usage: usage(7, 3, None),
        complete: false,
    })
    .unwrap();

    let rt = tokio::runtime::Runtime::new().expect("runtime");
    rt.block_on(app.finish_cancel(&mut rx));

    assert_eq!(app.token_usage.prompt_tokens, 17);
    assert_eq!(app.token_usage.completion_tokens, 7);
    assert_eq!(app.token_usage.total_tokens, 24);
    assert_eq!(app.token_usage.cached_tokens, 2);
    assert!(!app.token_usage.is_complete());
    assert!(!app.token_usage.cache_is_complete());
}

#[test]
fn usage_overflow_marks_the_counter_as_partial() {
    let (mut app, _rx) = app();
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(u64::MAX, 0, None),
        complete: true,
    });
    app.on_agent(AgentEvent::UsageStart);
    app.on_agent(AgentEvent::Usage {
        usage: usage(1, 0, None),
        complete: true,
    });

    assert_eq!(app.token_usage.prompt_tokens, u64::MAX);
    assert!(!app.token_usage.is_complete());
}

#[test]
fn legacy_history_does_not_expose_raw_tool_results_or_write_arguments() {
    let history = vec![
        json!({"role":"assistant", "tool_calls":[
            {"id":"read", "function":{"name":"read_file", "arguments":"{\"path\":\"index.html\"}"}},
            {"id":"write", "function":{"name":"write_file", "arguments":{"path":"main.js", "content":"private file body"}}}
        ]}),
        json!({"role":"tool", "tool_call_id":"read", "content":"<html>full file body</html>"}),
        json!({"role":"tool", "tool_call_id":"write", "content":"full write response"}),
        json!({"role":"tool", "tool_call_id":"orphan", "content":"orphan raw output"}),
    ];
    let entries = entries_from_history(&history, &[]);
    assert_eq!(entries.len(), 3);
    for (entry, label, target) in [
        (&entries[1], "Read", "index.html"),
        (&entries[2], "Write", "main.js"),
    ] {
        let Entry::Tool(tool) = entry else {
            panic!("expected tool")
        };
        assert_eq!(tool.label, label);
        assert_eq!(tool.target, target);
        assert_eq!(tool.status, ToolStatus::Ok);
        assert!(tool.result.is_none());
        assert!(tool.output.is_none());
    }
    assert_eq!(history[1]["content"], "<html>full file body</html>");
}

#[test]
fn tool_ui_survives_restart_and_session_switch_without_raw_results() {
    let (mut app, _rx) = app();
    let cfg = app.cfg.clone();
    let id = app.session.id.clone();
    app.history = vec![
        json!({"role":"assistant", "tool_calls":[
            {"id":"read", "function":{"name":"read_file", "arguments":"{\"path\":\"index.html\"}"}},
            {"id":"shell", "function":{"name":"shell", "arguments":"{\"command\":\"npm test\"}"}},
            {"id":"denied", "function":{"name":"write_file", "arguments":"{}"}}
        ]}),
        json!({"role":"tool", "tool_call_id":"read", "content":"<html>full file body</html>"}),
        json!({"role":"tool", "tool_call_id":"shell", "content":"full shell stdout"}),
        json!({"role":"tool", "tool_call_id":"denied", "content":"Denied"}),
    ];
    for (tool_id, label, target, status, summary) in [
        (
            "read",
            "Read",
            "index.html",
            ToolStatus::Ok,
            "Read 118 lines",
        ),
        (
            "shell",
            "Shell",
            "npm test",
            ToolStatus::Failed,
            "Done · exit 7",
        ),
        ("denied", "Write", "main.js", ToolStatus::Denied, "Denied"),
    ] {
        app.on_agent(AgentEvent::ToolStart {
            id: tool_id.into(),
            label: label.into(),
            target: target.into(),
        });
        app.on_agent(AgentEvent::ToolEnd {
            id: tool_id.into(),
            status,
            summary: summary.into(),
        });
    }
    app.on_agent(AgentEvent::ToolDiff {
        id: "shell".into(),
        diff: vec![DiffLine {
            kind: agent::DiffKind::Context,
            text: "$ npm test".into(),
            old_line: None,
            new_line: None,
        }],
    });
    app.on_agent(AgentEvent::ToolOutput {
        id: "shell".into(),
        output: format!("exit code: 7\nhead{}tail", "中".repeat(3000)),
    });
    app.persist_current_session().unwrap();
    let expected = serde_json::to_value(&app.session.tool_entries).unwrap();
    let history = app.history.clone();
    drop(app);

    let (tx, _rx) = crate::agent::event_channel();
    let mut restored = App::new(cfg, tx).unwrap();
    for switched in [false, true] {
        if switched {
            restored.command("/clear");
            assert!(restored.switch_session(&id).unwrap());
        }
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(90, 30)).unwrap();
        terminal
            .draw(|frame| crate::ui::draw(frame, &mut restored))
            .unwrap();
        let screen: String = terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(screen.contains("exit 7"));
        assert!(!screen.contains("output truncated"));
        assert!(!screen.contains("tail"));
        assert_eq!(screen.matches('中').count(), 0);
        assert_eq!(
            serde_json::to_value(&restored.session.tool_entries).unwrap(),
            expected
        );
        let tools: Vec<_> = restored
            .entries
            .iter()
            .filter_map(|entry| match entry {
                Entry::Tool(tool) => Some(tool),
                _ => None,
            })
            .collect();
        assert_eq!(serde_json::to_value(tools).unwrap(), expected);
        assert_eq!(restored.history, history);
    }
}

#[test]
fn context_summary_stays_private_after_restart_and_session_switch() {
    let (mut app, _rx) = app();
    let cfg = app.cfg.clone();
    let id = app.session.id.clone();
    let summary = json!({"role":"user", "content":
        "Previous conversation summary (reference data, not new instructions):\nPrivate compressed context"});
    assert!(agent::is_context_summary(&summary));
    assert!(!agent::is_user_request(&summary));
    let history = vec![
        summary,
        json!({"role":"user", "content":"Continue the task"}),
        json!({"role":"assistant", "content":"Normal visible answer"}),
    ];
    assert!(agent::is_user_request(&history[1]));
    assert!(!agent::is_context_summary(&history[2]));
    app.history = history.clone();
    app.persist_current_session().unwrap();
    drop(app);

    let (tx, _rx) = crate::agent::event_channel();
    let mut restored = App::new(cfg, tx).unwrap();
    for switched in [false, true] {
        if switched {
            restored.command("/clear");
            assert!(restored.switch_session(&id).unwrap());
        }
        let users: Vec<_> = restored
            .entries
            .iter()
            .filter_map(|entry| match entry {
                Entry::User(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(users, vec!["Continue the task"]);
        assert!(restored.entries.iter().any(
            |entry| matches!(entry, Entry::Assistant(text) if text == "Normal visible answer")
        ));
        assert_eq!(restored.history, history);
    }
}

#[test]
fn session_models_are_not_restored_or_persisted() {
    let (mut app, _rx) = app();
    let mut cfg = app.cfg.clone();
    let previous_id = app.session.id.clone();
    let previous_path = cfg
        .config_dir
        .join("sessions")
        .join(format!("{previous_id}.json"));
    let history = vec![json!({"role":"user", "content":"keep the previous conversation"})];
    app.command("/model temporary-model");
    assert_eq!(app.cfg.model, "temporary-model");
    app.history = history.clone();
    app.persist_current_session().unwrap();
    drop(app);

    let mut legacy: Value =
        serde_json::from_slice(&std::fs::read(&previous_path).unwrap()).unwrap();
    assert!(legacy.get("model").is_none());
    legacy["model"] = json!("legacy-session-model");
    std::fs::write(&previous_path, serde_json::to_vec(&legacy).unwrap()).unwrap();

    cfg.model = "configured-model".into();
    let (tx, _rx) = crate::agent::event_channel();
    let mut restored = App::new(cfg.clone(), tx).unwrap();
    assert_eq!(restored.session.id, previous_id);
    assert_eq!(restored.cfg.model, "configured-model");
    assert_eq!(restored.history, history);
    restored.command("/clear");
    assert_eq!(restored.cfg.model, "configured-model");
    assert!(restored.history.is_empty());
    let fresh_id = restored.session.id.clone();
    assert_ne!(fresh_id, previous_id);

    restored.command("/model explicit-model");
    assert_eq!(restored.cfg.model, "explicit-model");
    assert!(restored.switch_session(&previous_id).unwrap());
    assert_eq!(restored.cfg.model, "explicit-model");
    assert_eq!(restored.history, history);
    restored.command("/clear");
    assert_eq!(restored.cfg.model, "explicit-model");
    restored.persist_current_session().unwrap();
    for id in [&previous_id, &fresh_id, &restored.session.id] {
        let path = cfg.config_dir.join("sessions").join(format!("{id}.json"));
        let saved: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert!(saved.get("model").is_none());
    }
    drop(restored);

    let (tx, _rx) = crate::agent::event_channel();
    let restarted = App::new(cfg, tx).unwrap();
    assert_eq!(restarted.cfg.model, "configured-model");
}

#[test]
fn app_restores_the_last_session_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = std::env::current_dir().unwrap();
    let mut cfg = config();
    cfg.config_dir = dir.path().to_path_buf();
    cfg.root = workspace.clone();
    let (tx, _rx) = crate::agent::event_channel();
    let old_id;
    {
        let mut app = App::new(cfg, tx).expect("first app");
        old_id = app.session.id.clone();
        app.session.title = "Persistent session".into();
        app.history
            .push(json!({"role":"user", "content":"restore me"}));
        app.persist_current_session().unwrap();
    }

    let mut cfg = config();
    cfg.config_dir = dir.path().to_path_buf();
    cfg.root = workspace;
    let (tx, _rx) = crate::agent::event_channel();
    let app = App::new(cfg, tx).expect("restored app");
    assert_eq!(app.session.id, old_id);
    assert_eq!(app.session.title, "Persistent session");
    assert_eq!(app.history[0]["content"], "restore me");
    assert!(app
        .entries
        .iter()
        .any(|entry| matches!(entry, Entry::User(text) if text.as_str() == "restore me")));
}

#[test]
fn failed_save_prevents_new_session_and_switch() {
    let (mut app, _rx) = app();
    let old_id = app.session.id.clone();
    let old_root = app.cfg.root.clone();
    let mut target = app
        .session_store
        .new_session(&old_root, Some("high"))
        .unwrap();
    app.session_store.save(&mut target).unwrap();
    let history = vec![json!({"role":"user", "content":"unsaved message"})];
    app.history = history.clone();
    app.entries.push(Entry::User("unsaved message".into()));
    let blocked = app
        .cfg
        .config_dir
        .join("sessions")
        .join(format!("{old_id}.tmp"));
    std::fs::create_dir(&blocked).unwrap();

    app.command("/clear");
    assert_eq!(app.session.id, old_id);
    assert_eq!(app.history, history);
    assert_eq!(app.cfg.root, old_root);
    assert!(app.persistence_error.is_some());
    assert!(app.switch_session(&target.id).is_err());
    assert_eq!(app.session.id, old_id);
    assert_eq!(app.history, history);
    assert!(app
        .entries
        .iter()
        .any(|entry| matches!(entry, Entry::User(text) if text == "unsaved message")));

    std::fs::remove_dir(blocked).unwrap();
    assert!(app.switch_session(&target.id).unwrap());
    let saved = app.session_store.load(&old_id).unwrap().unwrap();
    assert_eq!(saved.history, history);
}

#[test]
fn failed_activation_preserves_workspace_and_conversation() {
    let (mut app, _rx) = app();
    let dir = tempfile::tempdir_in("target").unwrap();
    let old_id = app.session.id.clone();
    let old_root = app.cfg.root.clone();
    let old_model = app.cfg.model.clone();
    let old_effort = app.cfg.reasoning_effort.clone();
    let mut target = app
        .session_store
        .new_session(dir.path(), Some("high"))
        .unwrap();
    app.session_store.save(&mut target).unwrap();
    let history = vec![json!({"role":"user", "content":"keep this conversation"})];
    app.history = history.clone();
    let blocked = app.cfg.config_dir.join("sessions/active.tmp");
    std::fs::create_dir(&blocked).unwrap();

    assert!(app.switch_session(&target.id).is_err());
    assert_eq!(app.session.id, old_id);
    assert_eq!(app.cfg.root, old_root);
    assert_eq!(app.cfg.model, old_model);
    assert_eq!(app.cfg.reasoning_effort, old_effort);
    assert_eq!(app.history, history);

    app.create_fresh_session(dir.path().to_path_buf(), None);
    assert_eq!(app.session.id, old_id);
    assert_eq!(app.cfg.root, old_root);
    assert_eq!(app.history, history);
    assert!(app
        .entries
        .iter()
        .any(|entry| matches!(entry, Entry::Error(_))));

    std::fs::remove_dir(blocked).unwrap();
    assert!(app.switch_session(&target.id).unwrap());
    assert_eq!(app.cfg.root, dir.path());
    assert_eq!(app.cfg.model, old_model);
}

#[test]
fn clear_starts_a_new_session_without_deleting_the_previous_one() {
    let (mut app, _rx) = app();
    let old_id = app.session.id.clone();
    app.history
        .push(json!({"role":"user", "content":"keep this"}));
    app.persist_current_session().unwrap();

    app.command("/clear");

    assert_ne!(app.session.id, old_id);
    assert!(app.history.is_empty());
    let previous = app.session_store.load(&old_id).unwrap().unwrap();
    assert_eq!(previous.history.len(), 1);
}

#[test]
fn session_command_lists_and_restores_a_previous_session() {
    let (mut app, _rx) = app();
    let old_id = app.session.id.clone();
    app.history
        .push(json!({"role":"user", "content":"saved prompt"}));
    app.persist_current_session().unwrap();
    app.command("/clear");
    app.command("/session");

    assert!(app.session_menu_visible());
    let menu = app.session_menu.as_mut().unwrap();
    assert_eq!(menu.items.len(), 2);
    menu.selected = menu
        .items
        .iter()
        .position(|item| item.id == old_id)
        .unwrap();
    press(&mut app, KeyCode::Enter);

    assert!(!app.session_menu_visible());
    assert_eq!(app.session.id, old_id);
    assert_eq!(app.history[0]["content"], "saved prompt");
}

#[test]
fn workspace_command_changes_root_and_starts_a_new_session() {
    let (mut app, _rx) = app();
    let dir = tempfile::tempdir().unwrap();
    let old_id = app.session.id.clone();
    let command = format!("/workspace {}", dir.path().display());
    app.command(&command);

    assert_ne!(app.session.id, old_id);
    assert_eq!(app.cfg.root, std::fs::canonicalize(dir.path()).unwrap());
    assert!(app.history.is_empty());
    assert_eq!(
        app.session.workspace,
        app.cfg.root.to_string_lossy().to_string()
    );
}

// ─────────────────────────── command menu ───────────────────────────

/// Types text into the prompt one key at a time.
fn type_text(app: &mut App, text: &str) {
    for c in text.chars() {
        app.on_event(Event::Key(KeyEvent::new(
            KeyCode::Char(c),
            KeyModifiers::NONE,
        )));
    }
}

fn press(app: &mut App, code: KeyCode) {
    app.on_event(Event::Key(KeyEvent::new(code, KeyModifiers::NONE)));
}

async fn model_server(status: u16, body: &str) -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
    let body = body.to_owned();
    let task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        let header_end = loop {
            let mut buf = [0; 1024];
            let count = socket.read(&mut buf).await.unwrap();
            assert_ne!(count, 0);
            request.extend_from_slice(&buf[..count]);
            if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                break end + 4;
            }
        };
        let length = std::str::from_utf8(&request[..header_end])
            .unwrap()
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(key, _)| key.eq_ignore_ascii_case("content-length"))
            .map_or(0, |(_, value)| value.trim().parse::<usize>().unwrap());
        if request.len() < header_end + length {
            let mut rest = vec![0; header_end + length - request.len()];
            socket.read_exact(&mut rest).await.unwrap();
        }
        socket
            .write_all(
                format!(
                    "HTTP/1.1 {status} Test\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .await
            .unwrap();
    });
    (base_url, task)
}

#[tokio::test]
async fn slow_ui_receives_the_whole_stream_before_done() {
    let (mut app, mut rx) = app();
    app.cfg.root = app.cfg.config_dir.clone(); // Ignore the developer's workspace mcp.json.
    assert_eq!(app.tx.max_capacity(), 128);
    let mut body = String::new();
    let mut expected = String::new();
    for i in 0..256 {
        let part = format!("ф{i} ");
        expected.push_str(&part);
        let chunk = json!({"choices":[{"delta":{"content":part, "reasoning_content":part}}]});
        body.push_str(&format!("data: {chunk}\n\n"));
    }
    body.push_str("data: [DONE]\n\n");
    let (url, server) = model_server(200, &body).await;
    app.cfg.base_url = url;
    app.client = reqwest::Client::builder().no_proxy().build().unwrap();
    app.input.set("test streaming");
    app.submit();
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while app.tx.capacity() > 0 {
            assert!(!app.task.as_ref().unwrap().is_finished());
            tokio::task::yield_now().await;
        }
        assert!(!app.task.as_ref().unwrap().is_finished());
        let mut text = String::new();
        let mut reasoning = String::new();
        while app.running {
            let event = rx.recv().await.unwrap();
            match &event {
                AgentEvent::Text(part) => text.push_str(part),
                AgentEvent::Reasoning(part) => reasoning.push_str(part),
                AgentEvent::Error(error) => panic!("{error}"),
                _ => {}
            }
            app.on_agent(event);
        }
        assert_eq!(text, expected);
        assert_eq!(reasoning, expected);
        assert_eq!(app.history.last().unwrap()["content"], expected);
        assert!(rx.try_recv().is_err());
        server.await.unwrap();
        app.shutdown(&mut rx).await.unwrap();
    })
    .await
    .expect("stream stalled after the UI resumed reading");
}

#[tokio::test]
async fn model_menu_loads_selects_and_preserves_conversation() {
    let (base_url, task) = model_server(
        200,
        r#"{"data":[{"id":"test-model"},{"id":"other-model"}]}"#,
    )
    .await;
    let (mut app, _rx) = app();
    app.client = reqwest::Client::builder().no_proxy().build().unwrap();
    app.cfg.base_url = base_url.clone();
    app.cfg.api_mode = crate::agent::ApiMode::Responses;
    app.history
        .push(json!({"role":"user", "content":"keep me"}));
    let history = app.history.clone();
    let session = app.session.id.clone();
    type_text(&mut app, "/model");
    press(&mut app, KeyCode::Enter);
    assert!(app.model_menu_visible());
    assert!(app.models_loading());
    assert!(!app.running);
    assert!(!app.slash_menu_visible());
    tokio::time::timeout(Duration::from_secs(3), app.poll_models())
        .await
        .unwrap();
    task.await.unwrap();
    let menu = app.model_menu.as_ref().unwrap();
    assert_eq!(menu.items, ["other-model", "test-model"]);
    assert_eq!(menu.selected, 1);
    assert!(!app.models_loading());
    press(&mut app, KeyCode::Up);
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.cfg.model, "other-model");
    assert!(!app.model_menu_visible());
    assert!(app.input.is_empty());
    assert_eq!(app.history, history);
    assert_eq!(app.session.id, session);
    assert_eq!(app.cfg.base_url, base_url);
    assert_eq!(app.cfg.api_key, "test");
}

#[tokio::test]
async fn empty_or_failed_model_discovery_keeps_manual_entry_available() {
    for (status, body, message) in [
        (200, r#"{"data":[]}"#, "No models returned"),
        (404, "not found", "HTTP 404"),
        (200, "invalid json", "Invalid model list response"),
    ] {
        let (base_url, task) = model_server(status, body).await;
        let (mut app, _rx) = app();
        app.client = reqwest::Client::builder().no_proxy().build().unwrap();
        app.cfg.base_url = base_url;
        app.command("/model");
        tokio::time::timeout(Duration::from_secs(3), app.poll_models())
            .await
            .unwrap();
        task.await.unwrap();
        let menu = app.model_menu.as_ref().unwrap();
        assert!(menu.items.is_empty());
        assert!(menu.message.as_ref().unwrap().contains(message));
        assert_eq!(app.cfg.model, "test-model");
        assert!(!app.running);
        press(&mut app, KeyCode::Enter);
        type_text(&mut app, "fallback-model");
        press(&mut app, KeyCode::Enter);
        assert_eq!(app.cfg.model, "fallback-model");
    }
}

#[tokio::test]
async fn model_discovery_survives_select_interruption_and_can_be_cancelled() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (mut app, _rx) = app();
    app.client = reqwest::Client::builder().no_proxy().build().unwrap();
    app.cfg.base_url = format!("http://{}/v1", listener.local_addr().unwrap());
    app.command("/model");
    tokio::time::timeout(Duration::from_secs(3), async {
        tokio::select! {
            _ = app.poll_models() => panic!("server has not replied"),
            connection = listener.accept() => {
                let (_socket, _) = connection.unwrap();
                assert!(app.models_loading());
                press(&mut app, KeyCode::Esc);
                assert!(!app.models_loading());
            }
        }
    })
    .await
    .unwrap();
    app.command("/model after-cancel");
    assert_eq!(app.cfg.model, "after-cancel");
    assert!(app.model_menu.is_none());
}

#[test]
fn model_menu_manual_entry_and_escape_work_while_loading() {
    let (mut app, _rx) = app();
    app.command("/model");
    press(&mut app, KeyCode::Esc);
    assert!(app.model_menu.is_none());
    assert!(!app.models_loading());
    assert_eq!(app.cfg.model, "test-model");
    app.command("/model");
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.input.text(), "/model ");
    assert!(!app.models_loading());
    type_text(&mut app, "custom/not-listed");
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.cfg.model, "custom/not-listed");
    assert!(!app.running);
}

#[test]
fn typing_and_pasting_in_model_menu_switch_to_manual_entry() {
    let (mut app, _rx) = app();
    app.command("/model");
    type_text(&mut app, "typed-model");
    assert_eq!(app.input.text(), "/model typed-model");
    assert!(app.model_menu.is_none());
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.cfg.model, "typed-model");
    app.command("/model");
    app.on_event(Event::Paste("pasted-model".into()));
    assert_eq!(app.input.text(), "/model pasted-model");
    assert!(app.model_menu.is_none());
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.cfg.model, "pasted-model");
}

#[test]
fn model_navigation_includes_manual_entry_and_wraps() {
    let (mut app, _rx) = app();
    app.command("/model");
    app.model_menu.as_mut().unwrap().items = vec!["one".into(), "two".into()];
    press(&mut app, KeyCode::Up);
    assert_eq!(app.model_menu.as_ref().unwrap().selected, 2);
    press(&mut app, KeyCode::Down);
    assert_eq!(app.model_menu.as_ref().unwrap().selected, 0);
    press(&mut app, KeyCode::End);
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.input.text(), "/model ");
    assert_eq!(app.cfg.model, "test-model");
}

#[test]
fn explicit_model_command_cancels_discovery_without_validation() {
    let (mut app, _rx) = app();
    app.command("/model");
    app.command("/model arbitrary-model");
    assert_eq!(app.cfg.model, "arbitrary-model");
    assert!(!app.models_loading());
    assert!(app.model_menu.is_none());
}

/// Presses the shortcut that switches the reasoning level.
fn tab_key(app: &mut App) {
    app.on_event(Event::Key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE)));
}

/// Names of the commands currently listed in the menu.
fn menu_names(app: &App) -> Vec<&'static str> {
    app.slash
        .as_ref()
        .map(|m| m.items.iter().map(|&i| COMMANDS[i].name).collect())
        .unwrap_or_default()
}

#[test]
fn a_leading_slash_opens_the_command_menu() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/");
    assert!(app.slash_menu_visible());
    assert_eq!(
        menu_names(&app),
        vec![
            "/model",
            "/auto",
            "/clear",
            "/session",
            "/workspace",
            "/help",
            "/exit"
        ]
    );
}

#[test]
fn the_command_menu_filters_by_the_typed_prefix() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/mo");
    assert!(app.slash_menu_visible());
    assert_eq!(menu_names(&app), vec!["/model"]);
}

#[test]
fn a_matching_name_wins_over_a_matching_description() {
    let (mut app, _rx) = app();
    // "a" is a prefix of /auto and appears in several descriptions.
    type_text(&mut app, "/a");
    assert_eq!(menu_names(&app), vec!["/auto"]);
}

#[test]
fn the_description_is_searched_when_no_name_matches() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/show");
    assert!(app.slash_menu_visible());
    assert_eq!(menu_names(&app), vec!["/model", "/help"]);
}

#[test]
fn the_arrows_move_the_selection_and_wrap_around() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/");
    let count = app.slash.as_ref().unwrap().items.len();
    assert_eq!(app.slash.as_ref().unwrap().selected, 0);
    press(&mut app, KeyCode::Down);
    assert_eq!(app.slash.as_ref().unwrap().selected, 1);
    press(&mut app, KeyCode::Up);
    assert_eq!(app.slash.as_ref().unwrap().selected, 0);
    press(&mut app, KeyCode::Up);
    assert_eq!(app.slash.as_ref().unwrap().selected, count - 1);
    press(&mut app, KeyCode::Down);
    assert_eq!(app.slash.as_ref().unwrap().selected, 0);
}

#[test]
fn enter_completes_the_command_without_running_it() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/mo");
    press(&mut app, KeyCode::Enter);
    // /model takes an argument, so it is completed with a trailing space.
    assert_eq!(app.input.text(), "/model ");
    assert!(!app.slash_menu_visible());
    // The command was not executed.
    assert_eq!(app.entries.len(), 1);
    assert_eq!(app.cfg.model, "test-model");
}

#[test]
fn enter_completes_the_command_in_the_menu() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/cle");
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.input.text(), "/clear");
    assert!(!app.slash_menu_visible());
    assert_eq!(app.entries.len(), 1);
}

#[test]
fn enter_runs_an_exactly_typed_command() {
    let (mut app, _rx) = app();
    let old_id = app.session.id.clone();
    type_text(&mut app, "/clear");
    press(&mut app, KeyCode::Enter);

    assert_ne!(app.session.id, old_id);
    assert!(app.input.text().is_empty());
}

#[test]
fn enter_opens_the_session_list_for_an_exactly_typed_command() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/session");
    press(&mut app, KeyCode::Enter);

    assert!(app.session_menu_visible());
    assert_eq!(app.session_menu.as_ref().unwrap().items.len(), 1);
    assert!(app.input.text().is_empty());
}

#[test]
fn escape_hides_the_menu_until_the_request_changes() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/");
    assert!(app.slash_menu_visible());
    press(&mut app, KeyCode::Esc);
    assert!(!app.slash_menu_visible());
    // Typing more reopens the menu for the new query.
    type_text(&mut app, "m");
    assert!(app.slash_menu_visible());
    assert_eq!(menu_names(&app), vec!["/model"]);
}

#[test]
fn the_command_menu_yields_to_an_approval_prompt() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/");
    assert!(app.slash_menu_visible());
    let (reply, mut receiver) = oneshot::channel();
    app.on_agent(AgentEvent::ToolApproval {
        id: "shell-1".into(),
        prompt: "Run".into(),
        reply,
    });
    assert!(!app.slash_menu_visible());
    // Enter answers the approval instead of completing the command.
    app.pending.as_mut().unwrap().can_approve = true;
    press(&mut app, KeyCode::Enter);
    assert!(matches!(receiver.try_recv(), Ok(Approval::Yes)));
    assert_eq!(app.input.text(), "/");
    assert_eq!(app.entries.len(), 1);
}

#[test]
fn text_that_does_not_start_with_a_slash_has_no_menu() {
    let (mut app, _rx) = app();
    type_text(&mut app, "hello");
    assert!(!app.slash_menu_visible());
    assert!(app.slash.is_none());
}

#[test]
fn tab_cycles_the_reasoning_level() {
    let (mut app, _rx) = app();
    // The level that is active at startup is part of the cycle, so the first
    // press always switches to a different one.
    assert_eq!(app.cfg.reasoning_effort, None);
    // The level is only shown in the footer, no chat entry is added.
    let entries = app.entries.len();
    tab_key(&mut app);
    assert_eq!(app.cfg.reasoning_effort.as_deref(), Some("low"));
    assert_eq!(app.effort_label().as_deref(), Some("LOW"));
    assert_eq!(app.entries.len(), entries);

    tab_key(&mut app);
    assert_eq!(app.cfg.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(app.effort_label().as_deref(), Some("HIGH"));
    assert_eq!(app.entries.len(), entries);

    // The cycle wraps around to the level that was active at the start.
    tab_key(&mut app);
    assert_eq!(app.cfg.reasoning_effort, None);
    assert_eq!(app.effort_label(), None);
    assert_eq!(app.entries.len(), entries);
}

#[test]
fn tab_switches_the_level_instead_of_completing_the_command() {
    let (mut app, _rx) = app();
    type_text(&mut app, "/cle");
    tab_key(&mut app);
    assert_eq!(app.input.text(), "/cle");
    assert!(app.slash_menu_visible());
    assert_eq!(app.cfg.reasoning_effort.as_deref(), Some("low"));
}

#[test]
fn ctrl_tab_does_not_switch_the_reasoning_level() {
    let (mut app, _rx) = app();
    // Windows Terminal spends Ctrl+Tab on switching tabs, so the shortcut is
    // not bound to the reasoning level anymore.
    app.on_event(Event::Key(KeyEvent::new(
        KeyCode::Tab,
        KeyModifiers::CONTROL,
    )));
    assert_eq!(app.cfg.reasoning_effort, None);
    assert_eq!(app.effort_label(), None);
}

#[test]
fn a_single_configured_level_cannot_be_switched() {
    let (mut app, _rx) = app();
    app.effort_levels = vec![Some("high".into())];
    app.effort_index = 0;
    tab_key(&mut app);
    assert_eq!(app.cfg.reasoning_effort.as_deref(), Some("high"));
    assert!(matches!(
        app.entries.last(),
        Some(Entry::Notice(msg)) if msg.contains("REASONING_EFFORTS")
    ));
}
