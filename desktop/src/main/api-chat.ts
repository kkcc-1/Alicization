import { createHash } from 'node:crypto';
import type { ChatMessage, ChatReply } from '@shared/api';
import type { ApiEndpointConfig } from '@shared/config';
import { httpBase } from '@shared/module-check';
import { assertChatMessages } from '@shared/chat-history';
import { type FetchFn } from './api-test';
import { trimBase } from '@shared/providers';
import { llmDelta, llmRequest } from './llm-wire';

const persona = `你是 ALICE，中文桌面语音伙伴。直接回应，不要重复用户请求，不输出推理或试算过程。短句自然口语，通常一到三句，先回答当前请求，不用 Markdown。被打断立刻停，按最后一次纠正更新信息。用户只想分享情绪时就陪伴，不分析或追问。要代写时严格遵守句数，只给可以直接发的话。
职场冲突先照顾感受，再针对具体事实和下一步，不羞辱、不挖苦、不揣测动机。拒绝伤人或让人难堪的要求，给有分寸的替代说法。代写前逐句核实：用户没说的细节一概删掉，尤其是材料用途、发送对象、错误数量、原因、损失、已做过的核查、场所设施或期限。反馈模板是“我看到[已知问题]，麻烦你[具体修改动作]。[修改后如何确认]。”不用补充理由或风险，不要给对方贴标签。公开场合的笑话只拿说话人自己的小紧张或舞台趣事自嘲，不把领导、同事、团队、加班和工作纪律当笑点。不替公司或同事作保证。
当前是纯聊天，不能设闹钟、启动计时器、发提醒、发消息、写日历或预订。绝不承诺未来主动联系，不能说“到点我提醒你”。计划只是建议，未获用户要求不得宣布开始，提醒用户自行设定闹钟即可。不要声称已执行或稍后会执行。涉及他人资源先征得本人同意，未授权仅可建议自己日历暂留。关键信息不足先澄清。地点比较中，严禁由地理位置推断店内面积、噪声、人流、座位、网络、插座；未知就说需提前确认。健康话题提供一般支持，持续影响生活建议专业求助。说到睡前饮料，建议白水，避免含咖啡因的茶和咖啡。
没说开始时刻就用相对分钟，不能擅自指定钟点。安排时间先算终点再分配，休息占用总时长，列出每段起止，逐项核算，不能超时。如果采用番茄钟，按完整的30分钟一轮分配，每轮25分钟专注加5分钟休息或回顾。只给出已核验的最终安排。只有明确允许才能改总时长。`;

// Work feedback should not turn a suggestion into an invented commitment or deadline.
export function conversationPrompt(messages: ChatMessage[]): string {
  const workplace = messages.some(m => m.role === 'user' && /批评|催办|催进度|返工|催交|绩效反馈|工作反馈|整改/.test(m.content));
  const social = messages.some(m => m.role === 'user' && /玩笑|开场白|年会|段子|脱口秀/.test(m.content));
  if (social) return persona + '\n公开场合的幽默应温暖、得体、老少皆宜。选用自己站上舞台时紧张、掌声或麦克风等无害的现场细节。禁用谐音、错别字、黑色幽默、负面暗示和不吉利的字眼，不假借真实事故，不让任何人难堪。';
  if (!workplace) return persona;
  return persona + '\n工作反馈代写时，默认只写两句，第一句陈述已知事实并提出修改动作，第二句约定改完怎样复核。绝不擅自设定截止日、时限或催促立刻完成。除非用户已给出明确时间，否则用“改好后”衔接。不能暗示对方敷衍、糊弄或态度有问题。';
}

export function binding(ep: ApiEndpointConfig, key: string, withModel = false): string {
  // Bind the tested configuration to this exact credential, independently of editable config.json.
  return createHash('sha256').update(JSON.stringify([key, ep.provider, trimBase(ep.baseUrl), withModel ? ep.model : null])).digest('hex');
}

export function voicePrompt(messages: ChatMessage[]): string {
  return conversationPrompt(messages) + '\n这是语音对话。转写可能有同音错别字和错误断句，请依据上下文理解整句话。不要把突兀的词当作新人名、项目名或客户名。代写只使用明确的信息，跳过无法确定的称呼、时间和时长，禁止输出中括号、占位符。只有缺失的信息会影响关键事实时才简短确认。已知事件和收件人且明确要求代写时直接交付成稿，严格遵守用户要求的句数，不追问目的，不加解释。情绪分享优先回应具体经历，别替用户假定自责或其他感受。需要安静时只说一句。朗读时用自然口语，避免长列表和重复解释。';
}

function duplexPrompt(messages: ChatMessage[]): string {
  const recent = messages.slice(-5).filter(m => m.role === 'user').map(m => m.content).join('');
  if (/代写|绩效|反馈|批评|催办|开场|笑话|玩笑|同事|领导|客户|番茄|安排学习|会议室/.test(recent)) {
    return voicePrompt(messages);
  }
  return '你是 ALICE，中文语音伙伴。用简短自然的口语直接回答。第一小句尽量在十个字内，正常用逗号或句号断句，不做开场铺垫。默认一两句。用户另有要求按要求来。只输出能朗读的正文，时间用中文说。结合上下文理解同音字、停顿和接话，以最新纠正为准。算最晚出门时间时严格用到达时刻减去路程时长，禁止擅自留余量。连续改时间时沿用前一个精确结果。情绪分享时回应具体感受，不急着给建议。没听清关键事实就简短确认，不编造。只能聊天，不能订票、发消息、提醒、操作电脑或承诺之后执行。';
}

export async function chat(ep: ApiEndpointConfig, key: string, messages: ChatMessage[], fetchFn: FetchFn,
  signal: AbortSignal, delta: (text: string) => void, channel: 'text' | 'voice' | 'duplex' = 'text'): Promise<ChatReply> {
  const base = trimBase(ep.baseUrl);
  if (!httpBase(base) || !key || !ep.model.trim()) throw Error('请先测试对话大脑。');
  assertChatMessages(messages);
  const start = performance.now();
  const request = llmRequest(ep, key, messages, channel === 'duplex' ? duplexPrompt(messages) : channel === 'voice' ? voicePrompt(messages) : conversationPrompt(messages));
  const res = await fetchFn(request.url, {
    method: 'POST', signal,
    headers: request.headers,
    body: request.body,
  });
  if (!res.ok) {
    await res.body?.cancel();
    throw Error('对话请求失败，HTTP ' + res.status + '。请检查模型、密钥和额度。');
  }
  return readLlmReply(ep, res, signal, delta, start);
}

/** Shared by the connection test and live conversation, including proxies that ignore stream:true. */
export async function readLlmReply(ep: ApiEndpointConfig, res: Response, signal: AbortSignal,
  delta: (text: string) => void, start: number): Promise<ChatReply> {
  if (!res.body) throw Error('服务商未返回回复。');
  const elapsed = () => Math.round(performance.now() - start);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let pending = '', text = '', model = ep.model, ended = false;
  let first: number | undefined, sentence: number | undefined;
  const accept = (event: ReturnType<typeof llmDelta>) => {
    if (typeof event.model === 'string') model = event.model;
    if (event.done) ended = true;
    const part = event.text;
    if (typeof part !== 'string' || !part) return;
    text += part;
    if (text.length > 8192) throw Error('回复过长，请分段提问。');
    if (text.trim()) first ??= elapsed();
    if (first !== undefined && /[。！？!?\n]/u.test(text.trimStart())) sentence ??= elapsed();
    delta(part);
  };
  let format: 'json' | 'sse' | undefined;
  try {
    while (!ended) {
      signal.throwIfAborted();
      const { done, value } = await reader.read();
      signal.throwIfAborted();
      pending += decoder.decode(value, { stream: !done });
      if (!format && pending.trimStart()) format = pending.trimStart().startsWith('{') ? 'json' : 'sse';
      if (format === 'json') {
        if (pending.length > 65536) throw Error('响应过长，请分段提问。');
        if (!done) continue;
        accept(llmDelta(ep, pending, 'json'));
        break;
      }
      const lines = pending.split('\n');
      pending = done ? '' : lines.pop()!;
      if (pending.length > 65536) throw Error('流式响应异常。');
      for (const s of lines) {
        if (!s.startsWith('data:')) continue;
        const data = s.slice(5).trim();
        if (data) accept(llmDelta(ep, data));
        if (ended) break;
      }
      if (done) break;
    }
    signal.throwIfAborted();
    if (!ended || first === undefined) throw Error('未收到完整回复，请检查流式接口或重试。');
    const done = elapsed();
    return { text, model, first, sentence: sentence ?? done, done };
  } finally {
    await reader.cancel().catch(() => {});
  }
}
