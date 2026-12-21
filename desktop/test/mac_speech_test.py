"""Offline adapter tests. Run with the Mac Live interpreter on either host OS."""
import asyncio
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
import soundfile as sf

project = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(project / 'desktop/resources'), str(project / 'src')]
import mac_speech as speech
from alicization.config import load_pipeline_config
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

    def test_aiff_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'voice.aiff'
            sf.write(path, np.ones((2205, 2)) * .05, 22050, format='AIFF')
            pcm = speech.read_pcm(path)
            self.assertEqual(len(pcm), 8820)
            self.assertGreater(np.frombuffer(pcm, '<i2').max(), 100)

    async def test_voice_route_and_cancellation(self):
        listing = 'Mei-Jia   zh_TW # hello\nTingting   zh_CN # hello\nKyoko   ja_JP # hi\nSamantha   en_US # hi\nZarvox en_US # hi'
        with patch.object(speech.subprocess, 'check_output', return_value=listing):
            voice = speech.MacVoice({'reference_audio': 'ja.wav', 'voices': {'zh': {'reference_audio': 'zh.wav'}}})
        self.assertEqual(voice.voices, {'zh': 'Tingting', 'ja': 'Kyoko', 'en': 'Samantha'})
        ctx = AsyncMock()
        ctx.req = {'op': 'synthesize', 'text': '今日は', 'epoch': 1, 'reference_audio': 'ja.wav'}
        ctx.cancelled = asyncio.Event()
        ctx.audio_handle = 8
        voice.render = AsyncMock(return_value=b'\x00\x00' * 5700)
        await voice.handle(ctx)
        voice.render.assert_awaited_once_with('今日は', 'ja', ctx.cancelled)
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
