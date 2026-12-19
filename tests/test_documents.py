import base64
import tempfile
import types
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import main
from documents import document_prompt, image_data_url, read_document
from native_runtime import server_command


class DocumentTests(unittest.TestCase):
    def test_reads_utf8_and_rejects_binary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'note.txt'
            path.write_text('Salve, città', encoding='utf-8')
            self.assertEqual(read_document(str(path)), 'Salve, città')
            path.write_bytes(b'\xff\xfe')
            with self.assertRaisesRegex(ValueError, 'UTF-8'):
                read_document(str(path))

    def test_oversized_extracted_text_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'note.txt'
            path.write_text('a' * 200001)
            with self.assertRaisesRegex(ValueError, '200.000'):
                read_document(str(path))

    def test_pdf_null_glyph_does_not_make_document_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'note.pdf'
            path.touch()
            reader = types.SimpleNamespace(is_encrypted=False, pages=[
                types.SimpleNamespace(extract_text=lambda: 'Formula A\x00B')
            ])
            with patch('pypdf.PdfReader', return_value=reader):
                self.assertEqual(read_document(str(path)), 'Formula A\ufffdB')

    def test_pdf_attachment_extracts_real_text(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'note.pdf'
            writer = PdfWriter()
            page = writer.add_blank_page(width=200, height=200)
            font = DictionaryObject({
                NameObject('/Type'): NameObject('/Font'),
                NameObject('/Subtype'): NameObject('/Type1'),
                NameObject('/BaseFont'): NameObject('/Helvetica'),
            })
            page[NameObject('/Resources')] = DictionaryObject({
                NameObject('/Font'): DictionaryObject({NameObject('/F1'): font}),
            })
            stream = DecodedStreamObject()
            stream.set_data(b'BT /F1 12 Tf 36 100 Td (ZamproBot test PDF) Tj ET')
            page.replace_contents(stream)
            writer.write(path)

            self.assertEqual(read_document(str(path)).strip(), 'ZamproBot test PDF')
            attachment, = main.prepare_attachments([str(path)])
            self.assertEqual(attachment['kind'], 'document')
            self.assertEqual(attachment['content'].strip(), 'ZamproBot test PDF')

    def test_null_in_plain_text_is_still_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'note.txt'
            path.write_bytes(b'abc\x00def')
            with self.assertRaisesRegex(ValueError, 'valid text'):
                read_document(str(path))

    def test_image_encoding_and_unsupported_format(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'test.png'
            image.write_bytes(b'example')
            self.assertEqual(image_data_url(image), 'data:image/png;base64,' + base64.b64encode(b'example').decode())
            with self.assertRaisesRegex(ValueError, 'format'):
                image_data_url(Path(directory) / 'test.svg')

    def test_video_frames_are_sent_without_storing_base64_in_history(self):
        class Runtime:
            def chat(self, messages, **kwargs):
                self.messages = messages
                kwargs['on_chunk']('risposta')
                return 'risposta', {'completion_tokens': 1}
        runtime = Runtime()
        @contextmanager
        def session(*_args):
            yield runtime
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, projector, video = root / 'model.gguf', root / 'mmproj.gguf', root / 'film.mp4'
            for path in (model, projector, video): path.touch()
            config = main.AppConfig(model=str(model), mmproj_path=str(projector))
            worker = main.GenerateWorker(config, 'Analizza', document_path=str(video))
            prepared, errors = [], []
            worker.prepared.connect(prepared.append)
            worker.failed.connect(errors.append)
            with patch.object(main, 'video_content', return_value=('parlato', ['data:image/jpeg;base64,abc'])), patch.object(main.LLAMA_RUNTIME, 'session', side_effect=session):
                worker.run()
            self.assertEqual(errors, [])
            self.assertIn('parlato', prepared[0])
            self.assertNotIn('base64', prepared[0])
            content = runtime.messages[-1]['content']
            self.assertEqual(content[1]['image_url']['url'], 'data:image/jpeg;base64,abc')

    def test_projector_is_forwarded_to_server(self):
        config = main.AppConfig(model='model.gguf', mmproj_path='/tmp/mmproj.gguf')
        command = server_command('llama-server', config, '/tmp/server.sock', 'auto')
        self.assertEqual(command[command.index('--mmproj') + 1], '/tmp/mmproj.gguf')

    def test_image_requires_a_projector(self):
        worker = main.GenerateWorker(main.AppConfig(model='model.gguf'), 'Analizza', image_path='immagine.png')
        errors = []
        worker.failed.connect(errors.append)
        worker.run()
        self.assertIn('mmproj', errors[0])

    def test_document_prompt_contains_original_request_and_text(self):
        result = document_prompt('Riassumi', 'nota.txt', 'contenuto')
        self.assertIn('Riassumi', result)
        self.assertIn('nota.txt', result)
        self.assertIn('contenuto', result)

    def test_multiple_attachments_are_passed_together(self):
        class Runtime:
            def chat(self, messages, **kwargs):
                self.messages = messages
                kwargs['on_chunk']('risposta')
                return 'risposta', {'completion_tokens': 1}
        runtime = Runtime()
        @contextmanager
        def session(*_args):
            yield runtime
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, projector = root / 'model.gguf', root / 'mmproj.gguf'
            first, second, image = root / 'a.txt', root / 'b.txt', root / 'c.png'
            model.touch(); projector.touch(); image.write_bytes(b'image')
            first.write_text('testo uno'); second.write_text('testo due')
            config = main.AppConfig(model=str(model), mmproj_path=str(projector))
            worker = main.GenerateWorker(config, 'Confronta', attachments=[str(first), str(image), str(second)])
            prepared, errors = [], []
            worker.prepared.connect(prepared.append); worker.failed.connect(errors.append)
            with patch.object(main.LLAMA_RUNTIME, 'session', side_effect=session):
                worker.run()
            self.assertEqual(errors, [])
            self.assertIn('testo uno', prepared[0])
            self.assertIn('testo due', prepared[0])
            self.assertNotIn('base64', prepared[0])
            self.assertEqual(len(runtime.messages[-1]['content']), 2)

    def test_count_worker_uses_template_count_and_marks_visual_tokens(self):
        class Runtime:
            def count_chat_tokens(self, messages):
                self.messages = messages
                return 42
        runtime = Runtime()
        @contextmanager
        def session(*_args):
            yield runtime
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, image = root / 'model.gguf', root / 'c.png'
            model.touch(); image.write_bytes(b'image')
            worker = main.TokenCountWorker(main.AppConfig(model=str(model)), 'Descrivi', [], [str(image)], ('key',))
            results, errors = [], []
            worker.finished.connect(results.append); worker.failed.connect(errors.append)
            with patch.object(main.LLAMA_RUNTIME, 'session', side_effect=session):
                worker.run()
            self.assertEqual(errors, [])
            self.assertEqual(results[0]['count'], 42)
            self.assertEqual(results[0]['visual'], 1)
            self.assertIsInstance(runtime.messages[-1]['content'], str)

    def test_visual_count_is_explicitly_a_partial_estimate(self):
        window = main.LlamaCppGui.__new__(main.LlamaCppGui)
        labels = []
        window._token_count_key = lambda: ('key',)
        window.num_ctx_spin = types.SimpleNamespace(value=lambda: 4096)
        window.num_predict_spin = types.SimpleNamespace(value=lambda: 512)
        window.token_preview_label = types.SimpleNamespace(setText=labels.append)
        window.status = types.SimpleNamespace(showMessage=lambda _text: None)
        window._handle_token_count_done({'count': 100, 'visual': 4, 'prepared': [],
                                         'fingerprint': (), 'key': ('key',)})
        self.assertIn('Text-only estimate', labels[0])
        self.assertIn('excluding visual tokens', labels[0])

    def test_count_result_is_discarded_when_inputs_change(self):
        window = main.LlamaCppGui.__new__(main.LlamaCppGui)
        labels = []
        window._token_count_key = lambda: ('new',)
        window.token_preview_label = types.SimpleNamespace(setText=labels.append)
        window._handle_token_count_done({'count': 100, 'visual': 0, 'prepared': [],
                                         'fingerprint': (), 'key': ('old',)})
        self.assertIn('count tokens again', labels[0])


if __name__ == '__main__':
    unittest.main()
