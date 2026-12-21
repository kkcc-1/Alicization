import { tr } from '@/i18n';
// Browser-only preview hub (npm run dev:web): links to every window and state with the mock bridge.
import { boot } from './boot';
import { Logo } from '../components/brand';

const LINKS = (): [string, string][] => ([
  [tr("向导（全新开始）"), './settings.html?reset=1'],
  [tr("设置（服务器模式）"), './settings.html?setup=done&mode=server'],
  [tr("设置 · 电脑操作"), './settings.html?setup=done&page=tools'],
  [tr("设置 · 日志与诊断"), './settings.html?setup=done&page=logs'],
  [tr("桌宠 · 在听"), './pet.html?demo=listening'],
  [tr("桌宠 · 在想"), './pet.html?demo=thinking'],
  [tr("桌宠 · 她在说"), './pet.html?demo=speaking'],
  [tr("桌宠 · 在用工具"), './pet.html?demo=tool'],
  [tr("桌宠 · 出错"), './pet.html?demo=error'],
  [tr("桌宠 · 断线"), './pet.html?demo=offline'],
  [tr("确认浮层"), './confirm.html?confirm=1&confirm2=1'],
]);

function Hub() {
  return (
    <div className="mx-auto max-w-xl p-10">
      <div className="mb-6 flex items-center gap-3">
        <Logo size={40} />
        <div>
          <h1 className="text-xl font-semibold">{tr("ALICE · 界面预览")}</h1>
          <p className="text-sm text-muted-foreground">{tr("浏览器模拟模式：所有能力都是假数据（src/renderer/src/bridge/mock.ts）。")}</p>
        </div>
      </div>
      <ul className="divide-y rounded-2xl border bg-card">
        {LINKS().map(([l, h]) => (
          <li key={h}>
            <a className="flex justify-between px-4 py-3 text-sm hover:bg-muted" href={h}>
              {l}
              <span className="font-mono text-xs text-muted-foreground">{h}</span>
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}

boot('settings', <Hub />);
