import json
import struct
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import main
from native_runtime import NativeRuntime, gguf_context_length, server_command


class ModelDiscoveryTests(unittest.TestCase):
    def test_finds_gguf_recursively_and_excludes_mmproj(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b.gguf").touch()
            (root / "nested").mkdir()
            (root / "nested" / "a.gguf").touch()
            (root / "mmproj-model.gguf").touch()
            self.assertEqual(
                main.find_gguf_models(directory),
                [str(root / "b.gguf"), str(root / "nested" / "a.gguf")],
            )

    def test_split_models_expose_only_complete_first_part(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                "complete-00001-of-00003.gguf", "complete-00002-of-00003.gguf",
                "complete-00003-of-00003.gguf", "missing-00001-of-00002.gguf",
                "orphan-00002-of-00002.gguf", "ordinary.gguf",
            ):
                (root / name).touch()
            models, warnings = main.discover_gguf_models(directory)
            self.assertEqual(models, [str(root / "complete-00001-of-00003.gguf"), str(root / "ordinary.gguf")])
            self.assertEqual(len(warnings), 2)
            self.assertTrue(any("missing-00002-of-00002.gguf" in warning for warning in warnings))
            self.assertTrue(any("orphan-00001-of-00002.gguf" in warning for warning in warnings))

    def test_explicit_split_path_requires_first_and_all_parts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "model-00001-of-00002.gguf"
            second = root / "model-00002-of-00002.gguf"
            first.touch()
            with self.assertRaisesRegex(ValueError, "missing parts"):
                main.validate_gguf_model(first)
            second.touch()
            main.validate_gguf_model(first)
            with self.assertRaisesRegex(ValueError, "first part"):
                main.validate_gguf_model(second)


class GgufMetadataTests(unittest.TestCase):
    def test_reads_context_after_string_array_without_loading_tensors(self) -> None:
        def gguf_string(value: str) -> bytes:
            data = value.encode("utf-8")
            return struct.pack("<Q", len(data)) + data

        document = (b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
                    + gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
                    + gguf_string("uno") + gguf_string("due")
                    + gguf_string("qwen4exp.context_length") + struct.pack("<II", 4, 1048576))
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            model.write_bytes(document)
            self.assertEqual(gguf_context_length(str(model)), 1048576)


class ConfigTests(unittest.TestCase):
    def test_invalid_types_fall_back_and_numbers_are_clamped(self) -> None:
        payload = {
            "models_dir": 123,
            "model": 456,
            "temperature": 99,
            "top_p": "0.5",
            "num_predict": -1,
            "num_ctx": 999999,
            "n_threads": 0,
            "n_gpu_layers": 5000,
            "gpu_mode": "invalid",
            "flash_attention": "true",
            "kv_cache_type": "invalid",
            "thinking": "false",
            "chat_font_size": 2,
        }
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(json.dumps(payload), encoding="utf-8")
            with patch.object(main, "CONFIG_PATH", config_path):
                config = main.load_config()
        self.assertEqual(config.models_dir, main.DEFAULT_MODELS_DIR)
        self.assertEqual(config.model, "")
        self.assertEqual(config.temperature, 2.0)
        self.assertEqual(config.top_p, 0.9)
        self.assertEqual(config.num_predict, 16)
        self.assertEqual(config.num_ctx, 262144)
        self.assertEqual(config.n_threads, 1)
        self.assertEqual(config.n_gpu_layers, 999)
        self.assertEqual(config.gpu_mode, "auto")
        self.assertTrue(config.flash_attention)
        self.assertEqual(config.kv_cache_type, "q8_0")
        self.assertFalse(config.thinking)
        self.assertEqual(config.chat_font_size, 8)

    def test_non_object_json_uses_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text("[]", encoding="utf-8")
            with patch.object(main, "CONFIG_PATH", config_path):
                self.assertEqual(main.load_config(), main.AppConfig())

    def test_save_config_persists_system_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            with patch.object(main, "CONFIG_PATH", config_path):
                main.save_config(main.AppConfig(system_prompt="persistente"))
            data = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(data["system_prompt"], "persistente")

    def test_gpu_modes(self) -> None:
        model = "/models/gemma-4-E2B-it-Q4_K_M.gguf"
        self.assertEqual(main.effective_gpu_layers(main.AppConfig(model=model)), "auto")
        self.assertEqual(
            main.effective_gpu_layers(main.AppConfig(model=model, gpu_mode="manual", n_gpu_layers=17)),
            17,
        )
        self.assertEqual(main.effective_gpu_layers(main.AppConfig(model=model, gpu_mode="cpu")), 0)


class ServerCommandTests(unittest.TestCase):
    def test_auto_manual_and_cpu_modes(self) -> None:
        config = main.AppConfig(model="model.gguf")
        for layers, fit, expected in (("auto", "on", "auto"), (17, "off", "17"),
                                      (-1, "off", "all"), (0, "off", "0")):
            with self.subTest(layers=layers):
                command = server_command("llama-server", config, "/tmp/server.sock", layers)
                self.assertEqual(command[command.index("--fit") + 1], fit)
                self.assertEqual(command[command.index("--n-gpu-layers") + 1], expected)
                self.assertEqual("--no-kv-offload" in command, layers == 0)
                self.assertEqual("--no-op-offload" in command, layers == 0)


class StoreTests(unittest.TestCase):
    def test_invalid_chat_store_is_backed_up_before_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store_path = Path(directory) / "chats.json"
            store_path.write_bytes(b'{"damaged":')
            with patch.object(main, "CHAT_STORE_PATH", store_path):
                store = main.load_chat_store()
                self.assertEqual(len(store["conversations"]), 1)
                backup, = Path(directory).glob("chats.json.invalid-*.bak")
                self.assertEqual(backup.read_bytes(), b'{"damaged":')
                self.assertIn(str(backup), store["warning"])
                main.save_chat_store(store["current_id"], store["conversations"])
                self.assertEqual(backup.read_bytes(), b'{"damaged":')

    def test_backup_failure_marks_store_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store_path = Path(directory) / "chats.json"
            store_path.write_bytes(b'[]')
            with patch.object(main, "CHAT_STORE_PATH", store_path), patch.object(main.os, "open", side_effect=PermissionError("no")):
                store = main.load_chat_store()
            self.assertTrue(store["read_only"])
            self.assertEqual(store_path.read_bytes(), b'[]')

    def test_unreadable_store_is_read_only(self) -> None:
        with patch.object(main.Path, "read_bytes", side_effect=PermissionError("no")):
            store = main.load_chat_store()
        self.assertTrue(store["read_only"])

    def test_read_only_window_never_writes_store(self) -> None:
        window = main.LlamaCppGui.__new__(main.LlamaCppGui)
        window.chat_store_read_only = True
        with patch.object(main, "save_chat_store") as save:
            window._save_chat_store()
        save.assert_not_called()

    def test_atomic_write_replaces_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "data.json"
            target.write_text('{"old": true}', encoding="utf-8")
            main.atomic_write_json(target, {"new": "à"})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"new": "à"})
            self.assertEqual(list(target.parent.glob(f".{target.name}.*.tmp")), [])


class ThreadLifecycleTests(unittest.TestCase):
    @staticmethod
    def window():
        window = main.LlamaCppGui.__new__(main.LlamaCppGui)
        window._update_buttons = lambda: None
        return window

    def test_generation_stays_busy_until_thread_finishes(self) -> None:
        window = self.window()
        thread, worker = object(), object()
        window.is_generating = True
        window.generate_thread, window.generate_worker = thread, worker
        window._finish_generation_thread(thread, worker)
        self.assertFalse(window.is_generating)
        self.assertIsNone(window.generate_thread)
        self.assertIsNone(window.generate_worker)

    def test_stale_thread_cannot_clear_new_generation(self) -> None:
        window = self.window()
        thread, worker = object(), object()
        window.is_generating = True
        window.generate_thread, window.generate_worker = thread, worker
        window._finish_generation_thread(object(), object())
        self.assertTrue(window.is_generating)
        self.assertIs(window.generate_thread, thread)
        self.assertIs(window.generate_worker, worker)


class GenerateWorkerTests(unittest.TestCase):
    def run_worker(self, stream: bool):
        class FakeRuntime:
            def chat(self, messages, **kwargs):
                self.stream = kwargs["stream"]
                chunks = ["ciao ", "mondo"] if self.stream else ["ciao mondo"]
                for chunk in chunks:
                    kwargs["on_chunk"](chunk)
                return "ciao mondo", {"prompt_tokens": 7, "completion_tokens": 2}

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.gguf"
            model_path.touch()
            worker = main.GenerateWorker(main.AppConfig(model=str(model_path), stream=stream), "domanda")
            chunks, stats, errors = [], [], []
            worker.chunk.connect(chunks.append)
            worker.stats.connect(stats.append)
            worker.failed.connect(errors.append)
            runtime = FakeRuntime()
            with patch.object(main.LLAMA_RUNTIME, "session", return_value=self.runtime_session(runtime)):
                worker.run()
        self.assertEqual(errors, [])
        return runtime, chunks, stats

    @staticmethod
    @contextmanager
    def runtime_session(runtime):
        yield runtime

    def test_non_streaming_returns_single_chunk(self) -> None:
        runtime, chunks, stats = self.run_worker(stream=False)
        self.assertFalse(runtime.stream)
        self.assertEqual(chunks, ["ciao mondo"])
        self.assertEqual(stats[0].prompt_tokens, 7)
        self.assertEqual(stats[0].response_tokens, 2)

    def test_streaming_returns_server_chunks_and_usage(self) -> None:
        runtime, chunks, stats = self.run_worker(stream=True)
        self.assertTrue(runtime.stream)
        self.assertEqual(chunks, ["ciao ", "mondo"])
        self.assertEqual(stats[0].response_tokens, 2)

    def test_server_speed_and_phases_are_reported_separately(self) -> None:
        class FakeRuntime:
            def chat(self, _messages, **kwargs):
                kwargs["on_chunk"]("Ciao")
                return "Ciao", {"prompt_tokens": 9, "completion_tokens": 2,
                                "timings": {"predicted_per_second": 42.5}}

        @contextmanager
        def session(_config, _layers, _stopped, on_status):
            on_status("Loading model…")
            yield FakeRuntime()

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.gguf"
            model_path.touch()
            worker = main.GenerateWorker(main.AppConfig(model=str(model_path)), "domanda")
            phases, stats = [], []
            worker.phase.connect(phases.append)
            worker.stats.connect(stats.append)
            with patch.object(main.LLAMA_RUNTIME, "session", side_effect=session):
                worker.run()
        self.assertEqual(phases, ["Loading model…", "Processing prompt…", "Generating response…"])
        self.assertEqual(stats[0].tokens_per_second, 42.5)
        self.assertIsNotNone(main.GenerationStats.from_dict(stats[0].to_dict()).generation_tps)


class ContextWarningTests(unittest.TestCase):
    def test_estimate_counts_system_history_and_draft(self) -> None:
        self.assertEqual(main.estimated_context_tokens("abcd", [{"content": "abcdefgh"}], "abcd"), 4)

    def test_warning_appears_and_disappears_with_context_size(self) -> None:
        window = main.LlamaCppGui.__new__(main.LlamaCppGui)
        visibility, messages = [], []
        window.prompt_edit = types.SimpleNamespace(toPlainText=lambda: "a" * 1700)
        window.system_prompt_edit = types.SimpleNamespace(toPlainText=lambda: "")
        window.conversation_history = []
        window.pending_user_prompt = ""
        window.is_generating = False
        window.context_warning_label = types.SimpleNamespace(setText=messages.append, setVisible=visibility.append)
        window.num_ctx_spin = types.SimpleNamespace(value=lambda: 512)
        window._update_context_warning()
        window.num_ctx_spin = types.SimpleNamespace(value=lambda: 1024)
        window._update_context_warning()
        self.assertEqual(visibility, [True, False])
        self.assertIn("approximate estimate", messages[0])

    def test_legacy_speed_is_not_presented_as_generation_speed(self) -> None:
        stats = main.GenerationStats.from_dict({"response_tokens": 20, "eval_duration_ns": 1_000_000_000})
        self.assertEqual(stats.tokens_per_second, 0)

    def test_warning_considers_the_last_server_token_count(self) -> None:
        window = main.LlamaCppGui.__new__(main.LlamaCppGui)
        visibility = []
        window.prompt_edit = types.SimpleNamespace(toPlainText=lambda: "ciao")
        window.system_prompt_edit = types.SimpleNamespace(toPlainText=lambda: "")
        window.conversation_history = [{"content": "breve"}]
        window.last_generation_stats = main.GenerationStats(prompt_tokens=410, response_tokens=10)
        window.pending_user_prompt = ""
        window.is_generating = False
        window.context_warning_label = types.SimpleNamespace(setText=lambda _: None, setVisible=visibility.append)
        window.num_ctx_spin = types.SimpleNamespace(value=lambda: 512)
        window._update_context_warning()
        self.assertEqual(visibility, [True])


class PendingTurnTests(unittest.TestCase):
    def test_discard_pending_turn_removes_user_attachment_and_assistant(self) -> None:
        window = main.LlamaCppGui.__new__(main.LlamaCppGui)
        window.chat_messages = [
            {"sender": "llama.cpp", "text": "precedente"},
            {"sender": "Tu", "text": "domanda"},
            {"sender": "Immagine", "text": "file.png"},
            {"sender": "llama.cpp", "text": ""},
        ]
        window.pending_user_message_index = 1
        window.render_chat = lambda: None
        window._discard_pending_turn()
        self.assertEqual(
            window.chat_messages,
            [{"sender": "llama.cpp", "text": "precedente"}],
        )

    def test_error_restores_prompt_and_preserves_partial_response(self) -> None:
        window = main.LlamaCppGui.__new__(main.LlamaCppGui)
        draft = []
        window.prompt_edit = types.SimpleNamespace(toPlainText=lambda: "bozza", setPlainText=draft.append)
        window.pending_user_prompt = "domanda"
        window.pending_user_message_index = 0
        window.pending_assistant_message_index = 1
        window.chat_messages = [{"sender": "Tu", "text": "domanda"}, {"sender": "llama.cpp", "text": "parziale"}]
        window.render_chat = lambda: None
        window.save_current_conversation = lambda: None
        window._update_buttons = lambda: None
        window._update_context_warning = lambda: None
        window.status = types.SimpleNamespace(showMessage=lambda _message: None)
        with patch.object(main.QMessageBox, "critical"):
            window._handle_error("Connessione interrotta")
        self.assertEqual(draft, ["domanda\n\nbozza"])
        self.assertIn("parziale", window.chat_messages[1]["text"])
        self.assertIn("Incomplete response", window.chat_messages[1]["text"])


class ThinkingDisplayTests(unittest.TestCase):
    def test_empty_thinking_tags_are_hidden(self) -> None:
        self.assertEqual(main.assistant_text_to_html("<think>\n\n</think>\nRisposta"), "Risposta")

    def test_reasoning_is_separate_and_html_escaped(self) -> None:
        result = main.assistant_text_to_html("<think>idea <b>sicura</b></think>Risposta")
        self.assertIn("Reasoning", result)
        self.assertIn("&lt;b&gt;sicura&lt;/b&gt;", result)
        self.assertIn("Risposta", result)
        self.assertNotIn("&lt;think&gt;", result)

    def test_partial_tag_is_hidden_while_streaming(self) -> None:
        self.assertEqual(main.assistant_text_to_html("Risposta<thi"), "Risposta")

    def test_speech_uses_labels_without_think_tags(self) -> None:
        window = main.LlamaCppGui.__new__(main.LlamaCppGui)
        window.chat_messages = [{"sender": "llama.cpp", "text": "<think>idea</think>Risposta"}]
        self.assertEqual(window._chat_text_for_speech(), "ZamproBot: Reasoning: idea Risposta")


class StreamTests(unittest.TestCase):
    def test_truncated_stream_raises_after_delivering_partial_text(self) -> None:
        class Response:
            status = 200
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"parziale"}}]}\n'

        class Connection:
            def __init__(self, _path): pass
            def request(self, *args, **kwargs): pass
            def getresponse(self): return Response()
            def close(self): pass

        runtime = NativeRuntime()
        runtime._directory = types.SimpleNamespace(name="/tmp")
        chunks = []
        with patch("native_runtime.UnixConnection", Connection):
            with self.assertRaisesRegex(RuntimeError, "ended"):
                runtime.chat([], 0.7, 0.9, 10, True, on_chunk=chunks.append)
        self.assertEqual(chunks, ["parziale"])


if __name__ == "__main__":
    unittest.main()
