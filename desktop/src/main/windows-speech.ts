// Offline Windows speech. Scripts are constant. Only PCM16 or UTF-8 text crosses stdin.
import { spawn } from 'node:child_process';
import { join } from 'node:path';

const common = `
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$zh = [Globalization.CultureInfo]::GetCultureInfo("zh-CN")
$raw = [IO.MemoryStream]::new()
[Console]::OpenStandardInput().CopyTo($raw)
$raw.Position = 0
$out = [Console]::OpenStandardOutput()
`;
const listen = `
$s = [System.Speech.Recognition.SpeechRecognitionEngine]::new($zh)
try {
  $s.LoadGrammar([System.Speech.Recognition.DictationGrammar]::new())
  $fmt = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,16,1)
  $s.SetInputToAudioStream($raw,$fmt)
  while ($null -ne ($r = $s.Recognize())) {
    $bytes = [Text.Encoding]::UTF8.GetBytes($r.Text)
    $out.Write($bytes,0,$bytes.Length)
  }
} finally { $s.Dispose() }
`;
const speak = `
$s = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
  $voice = $s.GetInstalledVoices($zh) | Where-Object Enabled | Select-Object -First 1
  if (!$voice) { throw 'missing voice' }
  $s.SelectVoice($voice.VoiceInfo.Name)
  $wave = [IO.MemoryStream]::new()
  $s.SetOutputToWaveStream($wave)
  $s.Speak([Text.Encoding]::UTF8.GetString($raw.ToArray()))
  $s.SetOutputToNull()
  $wave.WriteTo($out)
} finally { $s.Dispose() }
`;

export function offlineSpeech(input: string | Uint8Array, signal: AbortSignal): Promise<Buffer> {
  if (process.platform !== 'win32') throw Error('需要 Windows 中文语音包。');
  const tts = typeof input === 'string';
  if (tts ? !input.trim() || input.length > 1500 : !(input instanceof Uint8Array) || !input.length || input.length > 32_000 * 32 || input.length % 2) {
    throw Error('语音内容为空或过长。');
  }
  const script = Buffer.from(common + (tts ? speak : listen), 'utf16le').toString('base64');
  const exe = join(process.env.SystemRoot!, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
  return new Promise((resolve, reject) => {
    const child = spawn(exe, ['-NoProfile', '-NonInteractive', '-EncodedCommand', script], {
      windowsHide: true, signal, stdio: ['pipe', 'pipe', 'ignore'],
    });
    const chunks: Buffer[] = [];
    const fail = () => reject(Error('本机语音不可用，请检查 Windows 简体中文语音包。'));
    child.on('error', fail);
    child.stdin.on('error', fail);
    child.stdout.on('data', (data: Buffer) => chunks.push(data));
    child.on('close', code => code === 0 ? resolve(Buffer.concat(chunks)) : fail());
    child.stdin.end(input);
  });
}
