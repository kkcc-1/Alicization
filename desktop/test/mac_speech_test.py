"""Offline adapter tests. Run with the Mac Live interpreter on either host OS."""
import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch


project = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(project / 'desktop/resources'), str(project / 'src')]
import mac_speech as speech
from alicization.config import controller_config_from, load_pipeline_config
from alicization.ipc.framing import FLAG_FINAL


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    @patch.dict('os.environ', DESK_DEPLOY='/tmp/desk', ALICE_LIVE_MODELS='/tmp/models',
                DESK_AGENT_CWD='/tmp/desk', DESK_VERSION='test')
    def test_mac_turn_guard(self):
        cfg = load_pipeline_config(str(project / 'configs/pipeline/desktop_live_mac.yaml'))
        self.assertGreater(cfg['controller']['incomplete_probe_timeout_ms'], 1000)
        self.assertTrue(cfg['controller']['incomplete_probe_reuse_vote'])
        self.assertTrue(cfg['controller']['harness']['client_agents']['enabled'])
        self.assertEqual(cfg['style_director']['type'], 'rules')
        self.assertEqual(cfg['controller']['harness']['memory']['kwargs']['embed']['model'], 'none')

    def test_presets(self):
        for name in ("desktop_live", "desktop_live_mac"):
            with patch.dict("os.environ", DESK_DEPLOY="/tmp/desk", ALICE_LIVE_MODELS="/tmp/models",
                            DESK_AGENT_CWD="/tmp/desk", DESK_VERSION="test"):
                cfg = load_pipeline_config(str(project / f"configs/pipeline/{name}.yaml"))
                controller = controller_config_from(cfg)
                refs = {"ja": controller.reference_audio, **{
                    lang: controller.voices[lang]["reference_audio"] for lang in ("zh", "en")}}
                for lang, folder in (("ja", ""), ("zh", "zh"), ("en", "en")):
                    self.assertEqual(Path(refs[lang]).resolve(), project / "voices/test_voice" / folder / "ref.wav")

    async def test_voice_route_and_cancellation(self):
        refs = {lang: {"reference_audio": lang + ".wav", "reference_text": lang}
                for lang in ("zh", "en", "ja")}
        voice = speech.MacVoice({**refs["ja"], "voices": refs}, project)
        self.addCleanup(voice.pool.shutdown)
        ctx = AsyncMock()
        ctx.req = {'op': 'synthesize', 'text': 'English inside Japanese', 'epoch': 1, 'reference_audio': 'ja.wav'}
        ctx.cancelled = asyncio.Event()
        ctx.audio_handle = 8
        def generate(text, lang):
            self.assertEqual(lang, "ja")
            yield bytes(11400)
        voice.generate = generate
        await voice.handle(ctx)
        first, last = [c.args[0] for c in ctx.emit_pcm.await_args_list]
        self.assertEqual((first.epoch, first.audio_handle, first.sample_rate), (1, 8, 44100))
        self.assertEqual((first.n_samples, last.start_sample, last.n_samples), (4410, 4410, 1290))
        self.assertTrue(last.flags & FLAG_FINAL)
        self.assertEqual(ctx.done.await_args.kwargs["frames"], 2)
        ctx.cancelled.set()
        await voice.handle(ctx)
        self.assertEqual(ctx.emit_pcm.await_count, 2)
        self.assertTrue(ctx.done.await_args.kwargs['cancelled'])


if __name__ == '__main__':
    unittest.main()
