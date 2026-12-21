import { tr } from '@/i18n';
import '@/styles/settings.css';
import { useEffect, useRef, useState } from 'react';
import {
  TerminalSquare,
  AudioLines,
  Bot,
  Cable,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  FileJson2,
  FileText,
  HardDrive,
  Info,
  Keyboard,
  LayoutDashboard,
  MessagesSquare,
  PanelLeftClose, PanelLeftOpen,
  PanelsTopLeft,
} from 'lucide-react';
import type { AppInfo, ConfigFeedback, EngineStartResult, PetStatus } from '@shared/api';
import { Tooltip, TooltipTrigger, TooltipContent, TooltipProvider } from '@/components/ui/tooltip';
import { Logo } from '@/components/brand';
import { UpdatePrompt } from '@/components/updates';
import { ConfigPage, feedbackLabel } from '@/components/config-feedback';
import { TitleBar } from '@/components/title-bar';
import { alice } from '@/bridge';
import { t } from '@/i18n';
import { useConfig } from '@/lib/use-config';
import { Wizard } from './wizard/Wizard';
import { OverviewPage } from './pages/OverviewPage';
import { AudioPage } from './pages/AudioPage';
import { ConnectionPage } from './pages/ConnectionPage';
import { ConversationPage } from './pages/ConversationPage';
import { PetPage } from './pages/PetPage';
import { AgentsPage } from './pages/AgentsPage';
import { ToolsPage } from './pages/ToolsPage';
import { ModelsPage } from './pages/ModelsPage';
import { ShortcutsPage } from './pages/ShortcutsPage';
import { LogsPage } from './pages/LogsPage';
import { AboutPage } from './pages/AboutPage';
import { LanguageButton, LanguageScreen } from './LanguageScreen';

const getPages = () => ({
  overview: { name: tr("工作台"), icon: LayoutDashboard },
  connection: { name: t.settings.nav.connection, icon: Cable },
  audio: { name: tr("声音设置"), icon: AudioLines },
  conversation: { name: t.settings.nav.conversation, icon: MessagesSquare },
  pet: { name: t.settings.nav.pet, icon: PanelsTopLeft },
  agents: { name: tr("本机代理"), icon: TerminalSquare },
  tools: { name: t.settings.nav.tools, icon: Bot },
  models: { name: tr("模型与硬件"), icon: HardDrive },
  config: { name: tr("配置文件"), icon: FileJson2 },
  shortcuts: { name: t.settings.nav.shortcuts, icon: Keyboard },
  logs: { name: t.settings.nav.logs, icon: FileText },
  about: { name: t.settings.nav.about, icon: Info },
} as const);
type Page = keyof ReturnType<typeof getPages>;
const getGroups = (): { label: string; ids: Page[] }[] => [
  { label: tr("工作区"), ids: ['overview', 'connection', 'audio', 'conversation', 'pet', 'tools', 'agents'] },
  { label: tr("管理"), ids: ['models', 'config', 'shortcuts', 'logs'] },
];
const isPage = (p: string | null): p is Page => !!p && Object.hasOwn(getPages(), p);
const params = new URLSearchParams(location.search);

export function SettingsApp() {
  const pages = getPages();
  const groups = getGroups();
  const [choosingLanguage, setChoosingLanguage] = useState(false);
  const [compact, setCompact] = useState(() => localStorage.getItem('compact-sidebar') === 'true');
  const toggleLabel = compact ? tr('展开侧栏') : tr('收起侧栏');
  const [cfg, update] = useConfig();
  const [page, setPage] = useState<Page>(() => {
    const p = params.get('page');
    return isPage(p) ? p : 'overview';
  });
  const [wizardOpen, setWizardOpen] = useState<boolean | null>(params.get('wizard') === '1' ? true : null);
  const [status, setStatus] = useState<{ status: PetStatus; detail?: string } | null>(null);
  const [info, setInfo] = useState<AppInfo | null>(null);
  const [feedback, setFeedback] = useState<ConfigFeedback | null>(null);
  const previousSetup = useRef<boolean | undefined>(undefined);
  const localFinish = useRef(false);
  const [inspect, setInspect] = useState(false);

  useEffect(
    () =>
      alice().windows.onNavigate((p) => {
        if (p === 'wizard') setWizardOpen(true);
        else if (isPage(p)) {
          setWizardOpen(false);
          setPage(p);
        }
      }),
    [],
  );
  useEffect(() => alice().pet.onStatus(setStatus), []);
  useEffect(() => {
    let current = true;
    let received = false;
    const off = alice().config.onStatus((s) => {
      received = true;
      setFeedback(s);
    });
    void alice()
      .app.info()
      .then((v) => {
        if (current) setInfo(v);
      });
    void alice()
      .config.status()
      .then((s) => {
        if (current && !received) setFeedback(s);
      });
    return () => {
      current = false;
      off();
    };
  }, []);
  useEffect(() => {
    if (!cfg) return;
    const completedExternally = previousSetup.current === false && cfg.setupComplete && !localFinish.current;
    previousSetup.current = cfg.setupComplete;
    if (completedExternally) setWizardOpen(false);
    else if (wizardOpen === null) setWizardOpen(!cfg.setupComplete);
    else if (!cfg.setupComplete && !wizardOpen) setWizardOpen(true);
  }, [cfg, wizardOpen]);

  if (!cfg || wizardOpen === null) return null;
  const closeLanguage = () => setChoosingLanguage(false);
  const languageScreen = (
    <LanguageScreen current={cfg.general.language} update={update} onDone={closeLanguage}
      onCancel={cfg.general.language ? closeLanguage : undefined} />
  );
  if (!cfg.general.language) return languageScreen;
  const onFinished = (r: EngineStartResult | null) => {
    setWizardOpen(false);
    if (cfg.mode === 'api') setPage('overview');
    if (cfg.mode === 'local') setPage('models');
    if (cfg.mode === 'server' && !r && !alice().isMock) void alice().windows.close();
  };
  const stLabel = cfg.mode === 'api' ? tr("API 对话") : cfg.mode === 'local' ? tr("本机文本试跑") : status ? t.status[status.status] : t.status.notConnected;
  const rejected = !!feedback && (feedback.state === 'rejected' || feedback.errors.length > 0);
  const feedbackIcon = rejected ? <CircleAlert size={14} /> : <CircleCheck size={14} />;
  if (wizardOpen)
    return (
      <TooltipProvider>
        {rejected && (
          <div className="wizard-config-error">
            <button onClick={() => setInspect(!inspect)} aria-expanded={inspect}>
              <CircleAlert size={15} />
              {tr("配置文件有错误 ·")}{inspect ? tr("收起详情") : tr("查看详情")}
            </button>
            {inspect && (
              <div className="max-h-[50vh] overflow-y-auto p-4">
                <ConfigPage info={info} status={feedback} />
              </div>
            )}
          </div>
        )}
        <Wizard
          onChooseLanguage={() => setChoosingLanguage(true)}
          cfg={cfg}
          update={update}
          onFinishing={(value) => {
            localFinish.current = value;
          }}
          onFinished={onFinished}
        />
        {choosingLanguage && languageScreen}
      </TooltipProvider>
    );

  return (
    <TooltipProvider>
      <div className="studio-shell" data-compact={compact}>
        <aside className="studio-sidebar">
          <div className="drag h-8 shrink-0" />
          <div className="studio-brand">
            <Logo size={36} />
            {!compact && <b>ALICE</b>}
          </div>
          <nav aria-label={tr("设置导航")}>
            {groups.map((group) => (
              <div key={group.label} className="nav-group" role="group" aria-label={group.label}>
                {group.ids.map((id) => {
                  const { icon: Icon, name } = pages[id];
                  const item = (
                    <button
                      key={id}
                      aria-label={name}
                      aria-current={page === id ? 'page' : undefined}
                      data-testid={`nav-${id}`}
                      onClick={() => setPage(id)}
                    >
                      <Icon size={compact ? 18 : 16} />
                      {!compact && name}
                    </button>
                  );
                  return compact ? <Tooltip key={id}>
                    <TooltipTrigger asChild>{item}</TooltipTrigger>
                    <TooltipContent side="right" sideOffset={8}>{name}</TooltipContent>
                  </Tooltip> : item;
                })}
              </div>
            ))}
          </nav>
          <UpdatePrompt />
          <LanguageButton onClick={() => setChoosingLanguage(true)} />
          <button type="button" className="language-switch" data-testid="nav-about" onClick={() => setPage('about')}
            aria-label={pages.about.name} title={pages.about.name + ' · ' + tr('版权说明')} aria-current={page === 'about' ? 'page' : undefined}>
            <Info size={18} />
          </button>
          <div className="sidebar-foot" data-testid="status-dot" title={stLabel}>
            <span className={`status-beacon ${cfg.mode === 'server' && status ? 'state-' + status.status : ''}`} />
            {!compact && <>{stLabel}<small>{info ? 'v' + info.version : ''}</small></>}
          </div>
        </aside>
        <div className="studio-main">
          <TitleBar
            className="crumb-bar"
            left={
              <div className="breadcrumbs">
                <button type="button" aria-label={toggleLabel} title={toggleLabel} aria-expanded={!compact}
                  data-testid="sidebar-toggle" onClick={() => {
                    localStorage.setItem('compact-sidebar', String(!compact));
                    setCompact(!compact);
                  }}>
                  {compact ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
                </button>
                {pages[page].name}
              </div>
            }
          />
          <main key={page} className="studio-scroll">
            <div className="studio-content">
              {page === 'overview' && <OverviewPage cfg={cfg} navigate={setPage} status={stLabel} />}
              {page === 'config' && <ConfigPage info={info} status={feedback} />}
              {page === 'audio' && <AudioPage cfg={cfg} update={update} />}
              {page === 'connection' && <ConnectionPage cfg={cfg} />}
              {page === 'conversation' && <ConversationPage cfg={cfg} update={update} />}
              {page === 'pet' && <PetPage cfg={cfg} update={update} />}
              {page === 'tools' && <ToolsPage />}
              {page === 'agents' && <AgentsPage cfg={cfg} update={update} />}
              {page === 'models' && <ModelsPage cfg={cfg} update={update} />}
              {page === 'shortcuts' && <ShortcutsPage cfg={cfg} />}
              {page === 'logs' && <LogsPage cfg={cfg} update={update} />}
              {page === 'about' && <AboutPage />}
            </div>
          </main>
          <button
            type="button"
            className={`sync-strip ${rejected ? 'invalid' : ''}`}
            onClick={() => setPage('config')}
            data-testid="config-feedback"
          >
            {feedbackIcon}
            <span role="status">{feedbackLabel(feedback)}</span>
            {rejected && <span className="truncate">{feedback.errors[0]?.path}</span>}
            <code>config.json</code>
            <ChevronRight size={13} />
          </button>
        </div>
      </div>
      {choosingLanguage && languageScreen}
    </TooltipProvider>
  );
}
