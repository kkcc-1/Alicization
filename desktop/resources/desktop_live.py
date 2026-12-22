"""Desktop V28 host. Workers share a loop, not public ports."""
import asyncio
import gc
import json
import os
from pathlib import Path
import socket
import sys
import threading

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'v28' if (HERE / 'v28').is_dir() else HERE.parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(HERE)]
MAC = sys.platform == 'darwin'
CONFIG = ROOT / 'configs/pipeline' / ('desktop_live_mac.yaml' if MAC else 'desktop_live.yaml')
FLASH = ROOT / 'configs/pipeline/brains/b3_deepseek_flash.yaml'
protocol = sys.stdout
sys.stdout = sys.stderr
stage = 'runtime'
stopping = threading.Event()


def report(step, **fields):
    global stage
    stage = step
    print(json.dumps(dict(stage=step, **fields)), file=protocol, flush=True)


def configure(models, state):
    os.chdir(ROOT)
    state.mkdir(parents=True, exist_ok=True)
    (state / 'workspace').mkdir(exist_ok=True)
    os.environ.update(
        DESK_DEPLOY=state.as_posix(), ALICE_LIVE_MODELS=models.as_posix(),
        ALICE_LIVE_VOICES=(models/"test_voice").as_posix(),
        DESK_AGENT_CWD=str(state / 'workspace'), DESK_VERSION='desktop-v28',
        HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
        SILERO_VAD_ONNX=str(models/'vad-silero/silero_vad.onnx'),
        SMART_TURN_ONNX=str(models/'turn-smart-turn-v3/smart-turn-v3.2-cpu.onnx'),
        ALICIZATION_DISABLE_VOICE_UPLOAD='1',
    )


async def windows_speech(models, paths, start):
    import torch
    from alicization.tts import alicization_worker as tts
    from alicization.tts.client import TtsClient
    from fast_asr import live_backend

    torch.set_num_threads(4)
    report("gpu")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    free, total = torch.cuda.mem_get_info()
    if total < 22 * 1024**3 or free < 15 * 1024**3:
        report("memory", free=free//2**20, total=total//2**20)
        raise RuntimeError("insufficient VRAM")
    report("fish", free=free//2**20)
    alice = models/'Alice-Live'
    refs = models/'test_voice'
    args = tts.build_parser().parse_args([
        '--socket', paths['tts'], '--multilingual-socket', paths['tts_multilingual'],
        '--code-dir', str(ROOT/'src'), '--base-dir', str(models/'s2-pro'),
        '--model-dir', str(alice/'tts-ja'), '--model-dir-zh', str(alice/'tts-zh'),
        '--model-dir-en', str(alice/'tts-en'), '--unified', '--ar-dtype', 'bf16',
        '--unified-fast-ja-dtype', 'bf16', '--fast-ar', '--codec-stream',
        # warm_up already captures common prompts in all voice modes. Avoid keeping
        # every long-window graph resident alongside ASR on a 24 GiB Windows GPU.
        '--no-precapture', '--offload-codec-encoder', '--max-seq-len', '2048',
        '--prefix-slots', '4', '--warm-refs-from-config', str(CONFIG),
        '--warm-ref', str(refs/'ref.wav'), '--warm-ref-text', str(refs/'ref.txt'),
        '--warm-multi-ref', str(refs/'ref.wav'), '--warm-multi-ref-text', str(refs/'ref.txt'),
    ])
    await start(tts.serve(args), paths['tts_multilingual'])
    client = TtsClient(paths['tts_multilingual'])
    await client.connect()
    info = await client.info()
    client.close()
    if not (info.get('unified') and info.get('sample_rate') == 44100
            and set(info.get('lora_modes', [])) >= {'ja', 'en', 'zh'}
            and info['paths']['ar_dtype'] == 'bf16' and info['paths']['codec_stream']):
        raise RuntimeError("missing Alice-TTS adapter or streaming codec")
    torch.cuda.empty_cache()
    report("asr", adapters=info['lora_modes'], free=torch.cuda.mem_get_info()[0]//2**20)
    # Capture on startup, before the microphone opens or Fish can synthesize concurrently.
    backend = live_backend(str(models/'Qwen3-ASR-1.7B'))
    await backend.warmup()
    gc.collect()
    torch.cuda.empty_cache()
    report("asr", graph=backend.decoder is not None, free=torch.cuda.mem_get_info()[0]//2**20)
    return backend


async def start_workers(models, tasks):
    from alicization.ipc import uds
    from alicization.config import load_pipeline_config
    from alicization.asr import worker as asr
    from alicization.brain import openai_worker as brain

    uds.enable_embedded_workers()
    cfg = load_pipeline_config(str(CONFIG))
    paths = cfg["sockets"]

    async def start(coro, path):
        task = asyncio.create_task(coro)
        tasks.append(task)
        while not uds.embedded_ready(path):
            if task.done():
                await task
                raise RuntimeError("unexpected worker exit")
            await asyncio.sleep(.05)

    if MAC:
        from mac_speech import MacVoice, SenseVoice
        report('voice')
        voice = MacVoice(cfg['tts'], models)
        await asyncio.get_running_loop().run_in_executor(voice.pool, voice.load)
        for path in dict.fromkeys([paths['tts'], paths['tts_multilingual']]):
            server = uds.UdsServer(path, voice.handle)
            await server.start()
            tasks.append(asyncio.create_task(server.serve_forever()))
        report('asr')
        backend = SenseVoice(models/'sensevoice')
    else:
        backend = await windows_speech(models, paths, start)
    service = asr.AsrService(dict.fromkeys(asr.OPS, backend), language_default='zh',
                            language_policy='hint', coalesce=True)
    speech = uds.UdsServer(paths['understand_overlap'], service.handle)
    await speech.start()
    tasks.append(asyncio.create_task(speech.serve_forever()))
    report("flash")
    flash = cfg['brains']['items'][0]
    if cfg['brains']['default'] != 'flash' or flash['id'] != 'flash':
        raise RuntimeError('Unexpected brain')
    spec = brain.BrainConfig.load(str(FLASH))
    if spec.backend.model != 'deepseek-flash' or spec.backend.base_url.rstrip('/') != 'https://api.deepseek.com':
        raise RuntimeError('Unexpected Flash endpoint')
    spec.asr_socket = paths['understand_overlap']
    spec.japanese_turns = True
    worker = brain.OpenAIBrainWorker(spec)
    # Electron has already validated the key. Avoid a second billable warm-up.
    server = uds.UdsServer(flash['socket'], worker.handle, on_activity=worker.keepwarm.touch)
    worker.keepwarm.attached = lambda: server.connections
    await server.start()
    tasks.append(asyncio.create_task(server.serve_forever()))
    return cfg


async def run(models, state, password):
    configure(models, state)
    tasks = []
    await start_workers(models, tasks)
    report('companion')
    import uvicorn
    from alicization.serving.app import create_app
    os.environ['ALICIZATION_ACCESS_PASSWORD'] = password
    try:
        app = create_app(str(CONFIG))
    finally:
        os.environ.pop('ALICIZATION_ACCESS_PASSWORD', None)
    with socket.socket() as sock:
        if sys.platform == 'win32':
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        host = uvicorn.Server(uvicorn.Config(app, log_level='warning', access_log=False,
            host='127.0.0.1', port=port, ws_max_size=8*1024*1024, proxy_headers=False))
        serving = asyncio.create_task(host.serve(sockets=[sock]))
        while not host.started:
            if serving.done():
                await serving
                raise RuntimeError('V28 startup failed')
            await asyncio.sleep(.1)
        report('ready', port=port)
        # On normal stop let the WebSocket close, session events flush and
        # the companion persist memory before tearing down shared workers.
        while not stopping.is_set():
            if serving.done() or any(task.done() for task in tasks):
                raise RuntimeError('V28 worker exited')
            await asyncio.sleep(.1)
        host.should_exit = True
        await serving


if __name__ == '__main__':
    try:
        credentials = json.loads(sys.stdin.buffer.readline(16384))
        if not credentials['key'] or not credentials['password']:
            raise ValueError('Missing credentials')
        from alicization.net_utils import desktop_deepseek_key
        desktop_deepseek_key.set(credentials.pop('key'))
        # A crashed parent must not leave a microphone service or GPU workers behind.
        def watch():
            # Keep stdin nonblocking while native libraries initialize on
            # Windows. A pending synchronous read can stall DLL loading.
            if sys.platform == 'win32':
                import ctypes
                import msvcrt
                handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
                import time
                while ctypes.windll.kernel32.PeekNamedPipe(handle, None, 0, None, None, None):
                    time.sleep(.5)
            else:
                sys.stdin.buffer.read(1)
            if stage == 'ready':
                stopping.set()
                threading.Event().wait(15)
            os._exit(0)
        threading.Thread(target=watch, daemon=True).start()
        report('runtime')
        asyncio.run(run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), credentials.pop('password')))
    except BaseException as exc:
        report('failed', component=stage, error=type(exc).__name__)
        raise
