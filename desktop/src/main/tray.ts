// Tray icon + menu: show / hide the character, mute, interrupt her, persona and model (lists from the server),
// settings, log folder, quit. The icon follows the pet status (idle / listening / speaking / error / offline ...).
import { Menu, nativeImage, Tray, type MenuItemConstructorOptions, type NativeImage } from 'electron';
import type { BrainItem, PersonaItem, PetStatus } from '@shared/api';
import { dictionary } from '@shared/i18n';
import type { UiLanguage } from '@shared/config';

export interface TrayDeps {
  iconPath: (name: string) => string | null;
  petVisible: () => boolean;
  muted: () => boolean;
  togglePet: () => void;
  toggleMute: () => void;
  interrupt: () => void;
  pickBrain: (id: string) => void;
  pickPersona: (id: string) => void;
  openSettings: () => void;
  openLogs: () => void;
  quit: () => void;
  isServerMode: () => boolean;
  language: () => UiLanguage | null;
  shortcut?: (key: 'togglePet' | 'toggleMute' | 'interrupt') => string | undefined;
}

const ICON_FOR: Record<PetStatus, string> = {
  idle: 'idle',
  listening: 'listening',
  user: 'listening',
  thinking: 'thinking',
  speaking: 'speaking',
  tool: 'tool',
  error: 'error',
  offline: 'offline',
  muted: 'idle',
};

export class AppTray {
  private tray: Tray | null = null;
  private status: PetStatus = 'idle';
  private detail?: string;
  private lists: { brains: BrainItem[]; personas: PersonaItem[]; brain: string; persona: string } = { brains: [], personas: [], brain: '', persona: '' };
  private cache = new Map<string, NativeImage>();

  constructor(private readonly d: TrayDeps) {}

  create(): boolean {
    try {
      this.tray = new Tray(this.image('idle'));
      this.tray.setToolTip(dictionary(this.d.language()).app.name);
      this.tray.on('click', () => this.d.togglePet());
      this.rebuild();
      return true;
    } catch {
      this.tray = null;
      return false;
    }
  }

  private image(state: string): NativeImage {
    const hit = this.cache.get(state);
    if (hit) return hit;
    const p = this.d.iconPath(`tray-${state}.png`);
    let img = p ? nativeImage.createFromPath(p) : nativeImage.createEmpty();
    const p2 = this.d.iconPath(`tray-${state}@2x.png`);
    if (p2 && !img.isEmpty()) {
      const hi = nativeImage.createFromPath(p2);
      if (!hi.isEmpty()) img.addRepresentation({ scaleFactor: 2, buffer: hi.toPNG() });
    }
    if (img.isEmpty()) img = nativeImage.createEmpty();
    this.cache.set(state, img);
    return img;
  }

  setStatus(s: PetStatus, detail?: string): void {
    if (!this.tray) return;
    this.detail = detail;
    if (s !== this.status) {
      this.status = s;
      this.tray.setImage(this.image(ICON_FOR[s] ?? 'idle'));
    }
    const t = dictionary(this.d.language());
    this.tray.setToolTip(`${t.app.name} · ${t.status[s]}${detail ? ` · ${detail}` : ''}`);
  }

  setLists(l: { brains: BrainItem[]; personas: PersonaItem[]; brain: string; persona: string }): void {
    this.lists = l;
    this.rebuild();
  }

  rebuild(): void {
    if (!this.tray) return;
    const t = dictionary(this.d.language());
    this.setStatus(this.status, this.detail);
    const server = this.d.isServerMode();
    const items: MenuItemConstructorOptions[] = [
      { label: this.d.petVisible() ? t.settings.pet.hide : t.settings.pet.show, accelerator: this.d.shortcut?.('togglePet'), registerAccelerator: false, click: () => this.d.togglePet() },
      { label: t.pet.toolbar.mute, accelerator: this.d.shortcut?.('toggleMute'), registerAccelerator: false, type: 'checkbox', checked: this.d.muted(), click: () => this.d.toggleMute(), enabled: server },
      { label: t.settings.shortcuts.interrupt, accelerator: this.d.shortcut?.('interrupt'), registerAccelerator: false, click: () => this.d.interrupt(), enabled: server },
      { type: 'separator' },
      {
        label: t.settings.conversation.persona,
        enabled: server && this.lists.personas.length > 0,
        submenu: this.lists.personas.map((p) => ({
          label: p.label || p.id,
          type: 'radio' as const,
          checked: p.id === this.lists.persona,
          click: () => this.d.pickPersona(p.id),
        })),
      },
      {
        label: t.settings.conversation.brain,
        enabled: server && this.lists.brains.length > 0,
        submenu: this.lists.brains.map((b) => ({
          label: `${b.label || b.id}${b.available === false ? ` (${t.status.offline})` : ''}`,
          type: 'radio' as const,
          enabled: b.available !== false,
          checked: b.id === this.lists.brain,
          click: () => this.d.pickBrain(b.id),
        })),
      },
      { type: 'separator' },
      { label: t.pet.toolbar.settings, click: () => this.d.openSettings() },
      { label: t.settings.logs.openFolder, click: () => this.d.openLogs() },
      { type: 'separator' },
      { label: this.d.language() === 'ja' ? '終了' : this.d.language() === 'en' ? 'Quit' : '退出', click: () => this.d.quit() },
    ];
    this.tray.setContextMenu(Menu.buildFromTemplate(items));
  }

  destroy(): void {
    this.tray?.destroy();
    this.tray = null;
  }
}
