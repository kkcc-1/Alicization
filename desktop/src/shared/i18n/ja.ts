import type { ZhDict } from './zh';

export const ja: ZhDict = {
  app: { name: 'ALICE', tagline: 'デスクトップの音声パートナー', characterName: 'ALICE' },
  common: {
    next: '次へ', back: '戻る', start: '開始', cancel: 'キャンセル', retry: '再試行', save: '保存', saved: '保存済み', test: 'テスト', testing: 'テスト中…', close: '閉じる', open: '開く', remove: '削除', pause: '一時停止', resume: '再開', allow: '許可', deny: '拒否', alwaysAllow: '常に許可', unknown: '不明', none: 'なし', yes: 'はい', no: 'いいえ', copy: 'コピー', copied: 'コピー済み', seconds: n => `${n} 秒`, ms: n => `${Math.round(n)} ms`, serverDefault: 'サーバーの既定値',
  },
  status: { idle: '待機中', listening: '聞いています', user: 'あなたが話しています', thinking: '考え中', speaking: '話しています', tool: 'ツールを使用中', error: 'エラー', offline: '切断済み', muted: 'マイクはオフ', reconnectIn: s => `${s} 秒後に再接続`, reconnecting: '再接続中…', connected: '接続済み', notConnected: '未接続' },
  wizard: {
    progress: ['ようこそ', '利用方法', '設定', 'ダウンロード', 'PC 操作', '完了'], stepSkipped: '不要',
    bubble: {
      welcome: 'こんにちは、ALICE です。デスクトップで何ができるか、見てみませんか？', mode: 'まず、利用方法を選んでください。', server: 'サーバーの場所を教えてください。接続を確認します。', local: 'この PC で動かせるモデルを確認しましょう。', api: '対話モデルの接続を確認すればチャットできます。Windows ではローカルの中国語音声入力と読み上げが使えます。', download: '必要なファイルをダウンロードします。少しお待ちください。', tools: 'アプリの起動や音楽の再生など、許可する操作を選んでください。', doneServer: '準備できました！「開始」を押すとデスクトップに表示されます。', doneLocal: '「モデルとハードウェア」でローカルのテキストモデルをダウンロードして試せます。',
    },
    welcome: {
      title: 'ALICE へようこそ', intro: '自然に割り込んで話せる音声パートナー。デスクトップの片隅であなたの声を聞き、話しかけると発話を止めます。', privacyTitle: 'プライバシーについて',
      privacyItems: ['サーバーモードでは、設定したサーバーにのみ音声を送信します。', 'API モードでは、音声認識・対話・音声合成を設定した各 API サービスに送信します。', 'モデルのダウンロードには Hugging Face または選択したミラーを使用します。', 'ログはこの PC に保存され、自動送信されません。会話の記録は既定でオフです。'], logsAt: 'ログの保存先',
    },
    mode: {
      title: '利用方法を選ぶ', subtitle: '後から設定で変更できます。', server: { title: 'サーバーに接続', desc: '構築済みの ALICE サーバーを使う', needs: ['サーバーアドレス', '接続パスワード'] }, local: { title: 'ローカルで実行', desc: 'モデルをダウンロードしてテキスト対話を試す', needs: ['NVIDIA GPU', 'VRAM 20 GB 以上'] }, api: { title: 'API を使う', desc: 'クラウド API を設定して個別にテスト', needs: ['API キー', 'ネット接続'] }, pickHint: '利用方法を選んでください',
    },
    server: { title: 'サーバーに接続', url: 'サーバーアドレス', urlPlaceholder: 'http://127.0.0.1:18880', password: '接続パスワード', passwordPlaceholder: 'パスワードがない場合は空欄', passwordSaved: '保存済み（入力すると置き換え）', test: '接続テスト', supports: 'サーバーの機能', brains: '対話モデル', personas: 'ペルソナ', clientTools: 'PC 操作', clientToolsYes: '対応', clientToolsNo: 'このサーバーは未対応（チャットのみ）', needTest: '接続テストがすべて成功すると次に進めます' },
    local: {
      title: 'ローカルで実行', hardware: 'ハードウェアの確認', detect: '再確認', gpu: 'GPU', vram: 'VRAM', ram: 'メモリ', disk: '空き容量', noGpu: 'NVIDIA GPU が見つかりません', pick: 'モデルを選ぶ', recommended: 'おすすめ', total: 'ダウンロード総量', license: 'ライセンス', dir: 'モデルの保存先', changeDir: '変更',
      tierNote: { none: '全モデルの実行には VRAM が不足しています（TTS だけで約 12 GB 必要）。設定は続けられますが、API またはサーバーモードをおすすめします。', small: 'VRAM 20～24 GB 向けの小型モデルを推奨します。', medium: 'VRAM 24～32 GB 向けの中型モデルを推奨します。', large: 'VRAM に余裕があるため、大型モデルを推奨します。' },
      vramEstimate: gb => `VRAM 約 ${gb} GB（推定）`, components: { asr: '音声認識（ASR）', llm: '対話モデル（LLM）', tts: '音声合成（TTS）' },
    },
    api: { title: 'API を使う', subtitle: '対話モデルのテストで次に進めます。音声 API は任意で、個別にテストできます。', llm: '対話モデル（LLM）', asr: '音声認識（ASR）', tts: '音声合成（TTS）', provider: 'サービス', baseUrl: 'Base URL', key: 'API キー', keySaved: '保存済み（入力すると置き換え）', model: 'モデル', voice: '音声', referenceId: 'reference_id', test: 'テスト', ttsPlay: 'テスト音声を再生', latency: ms => `接続成功：${Math.round(ms)} ms`, smallModels: 'クラウド音声 API は個別テスト用です。ワークスペースの音声入力と読み上げには Windows の中国語音声パックを使用します。', custom: 'カスタム' },
    download: {
      title: 'モデルのダウンロード', list: 'ダウンロードするファイル', total: '合計サイズ', free: '空き容量', files: 'ファイル数', enough: '空き容量は十分です', notEnough: '空き容量が不足しています', source: 'ダウンロード元', sources: { hf: 'Hugging Face', 'hf-mirror': 'hf-mirror.com（中国ミラー）', custom: 'カスタム' }, customBase: 'カスタム URL', hfToken: 'HF トークン（任意）', hfTokenHint: 'huggingface.co にのみ送信します。非公開・承認制モデルには権限のあるアカウントのトークンが必要です。', licenses: '同意が必要なライセンス', accept: name => `${name} を読み、同意します`, startBtn: 'ダウンロード開始', allDone: 'すべてのダウンロードと検証が完了しました', skip: 'スキップして後から設定でダウンロード', needsToken: '認証が必要', speed: s => `${s}/s`, eta: s => `残り ${s}`, state: { queued: '待機中', downloading: 'ダウンロード中', verifying: '検証中', paused: '一時停止', done: '完了', error: '失敗', cancelled: 'キャンセル済み' },
    },
    tools: { title: 'PC 操作', subtitle: 'この PC で許可する操作を選びます。各操作は用途が固定されており、任意のコマンドは実行しません。', checkAll: 'すべて確認', serverFeature: 'サーバーは PC 操作に対応', tryIt: '試す' },
    done: { title: '準備完了', mode: '利用方法', target: '接続先', models: 'モデル', modelInstalled: 'ダウンロード済み', modelMissing: '未ダウンロード', tools: '利用できる PC 操作', start: '開始', notReadyTitle: '完全な音声対話にはサーバー接続が必要です', notReady: '設定とモデルは保存されています。完全な音声対話を使うには、接続ページでサーバーモードに切り替えてください。' },
  },
  settings: {
    nav: { connection: '接続', conversation: '会話', pet: 'キャラクター', tools: 'PC 操作', models: 'モデル', shortcuts: 'ショートカット', logs: 'ログと診断', about: 'このアプリについて' },
    connection: { title: '接続', mode: '現在の利用方法', rerunWizard: '初期設定をやり直す', serverUrl: 'サーバーアドレス', lastCheck: '前回の確認', connect: '接続', disconnect: '切断', modeNames: { server: 'サーバー接続', local: 'ローカル実行', api: 'API' }, engineNotReady: '完全な音声対話にはサーバー接続が必要です。設定とモデルは保存されています。' },
    conversation: { title: '会話', replyLanguage: '応答言語', inputLanguage: '入力言語', persona: 'ペルソナ', brain: 'モデル', translate: '中国語訳を表示', translateHint: 'サーバーから返された中国語訳を表示します。吹き出しを展開すると原文が見られます。', languages: { '': 'サーバーの既定値', ja: '日本語', zh: '中国語', en: '英語', auto: '自動検出' }, notConnected: 'サーバーに接続するとペルソナとモデルを表示できます。' },
    pet: { title: 'キャラクター', size: 'サイズ', sizes: { s: '小', m: '中', l: '大' }, alwaysOnTop: '最前面に表示', clickThrough: 'クリックを透過', clickThroughHint: 'クリックがキャラクターの背後のウィンドウに届きます。キャラクターにマウスを重ねるとツールバーを操作できます。', resetPosition: '位置をリセット', launchAtLogin: 'ログイン時に起動', show: 'キャラクターを表示', hide: 'キャラクターを隠す' },
    tools: { title: 'PC 操作', policy: { allow: '許可', ask: '毎回確認', off: 'オフ' }, selfTest: 'すべて確認', recent: '最近の呼び出し 50 件', noCalls: '呼び出し履歴はありません', cols: { time: '時刻', tool: 'ツール', decision: '選択', status: '結果', ms: '所要時間' } },
    models: { title: 'モデル', installed: 'ダウンロード済み', available: 'ダウンロード可能', used: '使用容量', dir: '保存先', download: 'ダウンロード', remove: '削除', removed: '削除済み', notInstalled: '未ダウンロード', partial: '未完了' },
    shortcuts: { title: 'ショートカット', togglePet: 'キャラクターの表示切替', toggleMute: 'ミュート', interrupt: '発話を止める', record: '新しいキーの組み合わせを押してください…', temporary: '既定のキーが空くまで一時的に使用', conflict: '別のアプリが使用しています。他の組み合わせを選んでください。', invalid: 'Ctrl / Alt / Shift のいずれかと別のキーを組み合わせてください。', reset: '既定値に戻す' },
    logs: {
      title: 'ログと診断', logTranscript: '会話をローカルに記録', logTranscriptHint: '既定ではオフです。有効にすると、あなたの発言と応答をローカルのセッションログに保存します。', uploadToServer: '開発・デバッグ：詳細ログをサーバーに送信', uploadToServerHint: '既定ではオフです。会話内容、発話時刻、再生時間、割り込みの遅延、マイクの実際の設定とデバイス名、停止操作、エラーを記録して送信します。送信先は設定したサーバーのみで、パスワードは含みません。ローカルにも保存します。サーバーが非対応の場合はローカルにのみ記録します。有効にすると会話内容もローカルに記録されます。',
      uploadStatus: s => s.supported === false ? 'サーバーはログ受信に非対応：ローカルに保存' : `送信済み ${s.uploaded} 件${s.queued ? `、待機 ${s.queued} 件` : ''}${s.dropped ? `、破棄 ${s.dropped} 件` : ''}${s.lastError ? `；前回のエラー：${s.lastError}` : ''}${s.supported === null ? '（サーバー未接続）' : ''}`,
      openFolder: 'ログフォルダーを開く', export: '診断情報をエクスポート', exportHint: 'ログ、秘密情報を除いた設定、システム情報、前回の自己診断結果、バージョンを含みます。不具合報告に添付してください。', exported: p => `エクスポート済み：${p}`, recentErrors: '最近のエラー', noErrors: 'エラーの記録はありません', clear: '一覧をクリア', stack: 'スタック', context: 'コンテキスト',
    },
    about: { title: 'このアプリについて', version: 'バージョン', license: 'ライセンス', licenseValue: 'オープンソースライセンス未選択（UNLICENSED）', thirdParty: 'サードパーティー表記', character: 'キャラクター素材', characterCredit: 'Kujira · LivLiv 2.5D、CC BY-NC-SA 4.0（表示・非営利・継承）。', livliv: 'Kujira: 上善无形, ZipZipPipe (CC BY-NC-SA 4.0); model by LivLiv · AI 補助制作。', runtime: '実行環境' },
  },
  server: {
    step: { health: 'サーバー稼働中', login: 'ログイン', info: 'サーバー情報を取得', ws: '音声接続を開始', healthDetail: n => `${n} セッション稼働中`, loginOk: '認証成功', loginNotRequired: 'パスワード不要', infoDetail: (proto, brains, personas) => `プロトコル ${proto ?? '不明'}、モデル ${brains} 件、ペルソナ ${personas} 件`, wsDetail: tools => tools ? 'セッション受信、PC 操作に対応' : 'セッション受信', olderServer: '旧サーバー：PC 操作に非対応', wsSkipped: '設定の確認では音声セッションを開始しません' },
    err: { badUrl: 'アドレスの形式が不正です', network: 'サーバーに接続できません', timeout: 'サーバーがタイムアウトしました', health: 'サーバーの応答が異常です', badPassword: 'パスワードが違います', passwordRequired: 'パスワードが必要です', noCookie: 'サーバーから認証情報が返されませんでした', http: 'サーバー応答', unauthorized: '認証に失敗しました', info: 'サーバー情報を取得できません', wsTimeout: '8 秒以内にセッションを受信できませんでした', wsUnauthorized: '音声接続が拒否されました（認証失敗）', wsClosed: '音声接続が閉じられました' },
  },
  pet: { toolbar: { mute: 'ミュート', unmute: 'ミュート解除', interrupt: '発話を止める', settings: '設定', hide: '隠す' }, usingTool: name => `使用中：${name}`, notReady: '完全な音声対話にはサーバー接続が必要です', micDenied: 'マイクの使用が許可されていません', startFailed: '起動できませんでした' },
  confirm: { wants: 'ALICE の操作リクエスト', timeoutHint: s => `${s} 秒後に自動で拒否` },
  toolNames: { agent_codex: 'Codex · 権限リクエスト', agent_claude: 'Claude Code · 権限リクエスト', agent_agy: 'AGY · 権限リクエスト', agent_deepseek: 'DeepSeek · 権限リクエスト', agent_workbuddy: 'WorkBuddy Code · 権限リクエスト', agent_custom: 'Custom ACP · 権限リクエスト', desktop_open_url: 'URL を開く', desktop_open_app: 'アプリを開く', desktop_open_folder: 'フォルダーを開く', desktop_media: 'メディア操作', desktop_notify: '通知', desktop_reminder: 'リマインダー', desktop_clipboard_read: 'クリップボードを読む', desktop_clipboard_write: 'クリップボードに書く', desktop_system_info: 'システム情報', desktop_find_files: 'ファイル検索' },
  selfTest: { names: { powershell: 'PowerShell', server_feature: 'サーバーの PC 操作対応', desktop_open_url: 'URL を開く', desktop_open_app: 'アプリを開く（スタートメニュー）', desktop_open_folder: 'フォルダーを開く', desktop_media: 'メディアキー', desktop_notify: '通知', desktop_reminder: 'リマインダー', desktop_clipboard_read: 'クリップボードを読む', desktop_clipboard_write: 'クリップボードに書く', desktop_system_info: 'システム情報', desktop_find_files: 'ファイル検索' }, status: { ok: '利用可能', warn: '要確認', fail: '利用不可', unavailable: 'この PC は非対応', running: '確認中' }, availability: { available: '利用可能', needs_confirm: '確認が必要', unavailable: '利用不可', off: 'オフ' } },
  secrets: { unavailable: 'システムのキーストアがないため、パスワードとキーは今回の実行中のみメモリに保存されます。再起動後は再入力が必要です。', basic: 'システムのキーストアがないため、パスワードとキーは簡易的な難読化のみでローカルに保存されます。' },
  errors: { generic: '問題が発生しました', copyDetail: '詳細をコピー' },
};
