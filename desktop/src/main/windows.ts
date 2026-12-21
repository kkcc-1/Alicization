// The three windows: settings / wizard (frameless, native caption buttons through titleBarOverlay on Windows),
// the desk pet (transparent, always on top, not in the taskbar, manual drag, optional click-through) and the
// confirmation overlay next to the pet.
import { BrowserWindow, nativeTheme, screen, type Rectangle } from 'electron';
import { PET_DEFAULT, PET_MAX, PET_MIN, type AppConfig } from '@shared/config';

export interface WindowDeps {
  preload: string;
  /** 'settings' | 'pet' | 'confirm' -> URL */
  url: (page: 'settings' | 'pet' | 'confirm', query?: Record<string, string>) => string;
  icon: string | undefined;
  config: () => AppConfig;
  savePet: (b: Rectangle) => void;
  hookWebContents: (wc: Electron.WebContents, source: 'settings' | 'pet' | 'confirm') => void;
  platform: NodeJS.Platform;
}

const CONFIRM_W = 320;

const overlayColors = () =>
  nativeTheme.shouldUseDarkColors ? { color: '#00000000', symbolColor: '#e8e6e1', height: 40 } : { color: '#00000000', symbolColor: '#3a3833', height: 40 };

export class Windows {
  settings: BrowserWindow | null = null;
  pet: BrowserWindow | null = null;
  confirm: BrowserWindow | null = null;
  private drag: { timer: ReturnType<typeof setInterval>; dx: number; dy: number; stop: ReturnType<typeof setTimeout> } | null = null;
  private saveTimer: ReturnType<typeof setTimeout> | null = null;
  private hoverCapture = false;

  constructor(private readonly d: WindowDeps) {
    nativeTheme.on('updated', () => {
      if (this.settings && this.d.platform === 'win32') {
        try {
          this.settings.setTitleBarOverlay(overlayColors());
        } catch {
          /* not supported */
        }
      }
    });
  }

  private webPreferences(): Electron.WebPreferences {
    return {
      preload: this.d.preload,
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      webSecurity: true,
      spellcheck: false,
      backgroundThrottling: false,
    };
  }

  openSettings(page?: string, wizard = false): BrowserWindow {
    if (this.settings && !this.settings.isDestroyed()) {
      if (page) this.settings.webContents.send('alice:event', 'windows.navigate', page);
      if (this.settings.isMinimized()) this.settings.restore();
      this.settings.show();
      this.settings.focus();
      return this.settings;
    }
    // Windows: native caption buttons over our title bar (titleBarOverlay); macOS: inset traffic lights; Linux: no
    // frame and our own buttons (WCO on Linux is GTK-dependent and crashes headless test runs)
    const win32 = this.d.platform === 'win32';
    const mac = this.d.platform === 'darwin';
    const win = new BrowserWindow({
      width: 1080,
      height: 720,
      minWidth: 880,
      minHeight: 600,
      show: false,
      frame: win32 || mac,
      titleBarStyle: mac ? 'hiddenInset' : win32 ? 'hidden' : undefined,
      titleBarOverlay: win32 ? overlayColors() : undefined,
      backgroundColor: nativeTheme.shouldUseDarkColors ? '#1c1b19' : '#fbfaf8',
      title: 'ALICE',
      icon: this.d.icon,
      webPreferences: this.webPreferences(),
    });
    this.d.hookWebContents(win.webContents, 'settings');
    const q: Record<string, string> = {};
    if (page) q.page = page;
    if (wizard) q.wizard = '1';
    void win.loadURL(this.d.url('settings', q));
    win.once('ready-to-show', () => win.show());
    win.on('closed', () => {
      this.settings = null;
    });
    this.settings = win;
    return win;
  }

  private petBounds(): Rectangle {
    const p = this.d.config().pet;
    const width = Math.min(PET_MAX.width, Math.max(PET_MIN.width, p.width || PET_DEFAULT.width));
    const height = Math.min(PET_MAX.height, Math.max(PET_MIN.height, p.height || PET_DEFAULT.height));
    if (p.x !== null && p.y !== null) {
      const r = { x: p.x, y: p.y, width, height };
      // keep it only if most of it is on a connected display
      const wa = screen.getDisplayMatching(r).workArea;
      const visibleW = Math.min(r.x + r.width, wa.x + wa.width) - Math.max(r.x, wa.x);
      const visibleH = Math.min(r.y + r.height, wa.y + wa.height) - Math.max(r.y, wa.y);
      if (visibleW > width * 0.5 && visibleH > height * 0.5) return this.fitPet(r, width, height, wa);
    }
    return this.defaultPetBounds(width, height);
  }

  defaultPetBounds(width = PET_DEFAULT.width, height = PET_DEFAULT.height): Rectangle {
    const wa = screen.getPrimaryDisplay().workArea;
    return this.fitPet({ x: wa.x + wa.width - width - 24, y: wa.y + wa.height - height - 12, width, height }, width, height, wa);
  }

  private fitPet(b: Rectangle, w: number, h: number, wa: Rectangle): Rectangle {
    // Keep the feet anchored and the resize grip accessible even after a change of display.
    const scale = Math.min(1, wa.width / w, wa.height / h);
    const width = Math.max(PET_MIN.width, Math.floor(w * scale));
    const height = Math.max(PET_MIN.height, Math.floor(h * scale));
    const x = Math.max(wa.x, Math.min(b.x + b.width - width, wa.x + wa.width - width));
    const y = Math.max(wa.y, Math.min(b.y + b.height - height, wa.y + wa.height - height));
    return { x, y, width, height };
  }

  openPet(): BrowserWindow {
    if (this.pet && !this.pet.isDestroyed()) {
      this.pet.showInactive();
      return this.pet;
    }
    const cfg = this.d.config();
    const b = this.petBounds();
    const win = new BrowserWindow({
      ...b,
      minWidth: PET_MIN.width,
      minHeight: PET_MIN.height,
      maxWidth: PET_MAX.width,
      maxHeight: PET_MAX.height,
      show: false,
      frame: false,
      transparent: true,
      backgroundColor: '#00000000',
      hasShadow: false,
      resizable: true,
      maximizable: false,
      minimizable: false,
      fullscreenable: false,
      skipTaskbar: true,
      alwaysOnTop: cfg.pet.alwaysOnTop,
      title: 'ALICE',
      icon: this.d.icon,
      webPreferences: this.webPreferences(),
    });
    if (cfg.pet.alwaysOnTop) win.setAlwaysOnTop(true, 'floating');
    win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: false });
    this.d.hookWebContents(win.webContents, 'pet');
    void win.loadURL(this.d.url('pet'));
    win.once('ready-to-show', () => {
      // Transparent Windows frames can acquire an extra border on creation, especially with fractional DPI.
      if (this.d.platform === 'win32') win.setBounds(this.petBounds());
      if (this.d.config().pet.visible) win.showInactive();
      this.applyClickThrough();
    });
    let userSized = false;
    win.on('will-resize', () => { userSized = true; });
    const save = () => {
      if (this.saveTimer) clearTimeout(this.saveTimer);
      this.saveTimer = setTimeout(() => {
        if (!win.isDestroyed()) this.savePosition(win, userSized);
        userSized = false;
        this.repositionConfirm();
      }, 400);
    };
    win.on('moved', save);
    win.on('resized', save);
    win.on('closed', () => {
      this.pet = null;
    });
    this.pet = win;
    return win;
  }

  applyClickThrough(): void {
    const win = this.pet;
    if (!win || win.isDestroyed()) return;
    const on = this.d.config().pet.clickThrough && !this.hoverCapture;
    win.setIgnoreMouseEvents(on, on ? { forward: true } : undefined);
  }

  setHoverCapture(on: boolean): void {
    this.hoverCapture = on;
    this.applyClickThrough();
  }

  applyAlwaysOnTop(): void {
    const win = this.pet;
    if (!win || win.isDestroyed()) return;
    const on = this.d.config().pet.alwaysOnTop;
    win.setAlwaysOnTop(on, on ? 'floating' : undefined);
  }

  applyPetSize(): void {
    const win = this.pet;
    if (!win || win.isDestroyed()) return;
    const p = this.d.config().pet;
    const b = win.getBounds();
    if (Math.abs(b.width - p.width) > 2 || Math.abs(b.height - p.height) > 2) {
      const wa = screen.getDisplayMatching(b).workArea;
      const next = this.fitPet(b, p.width, p.height, wa);
      if (Math.abs(next.width - b.width) > 2 || Math.abs(next.height - b.height) > 2) {
        win.setBounds(next);
        this.schedulePetSave(win);
      }
      this.repositionConfirm();
    }
  }

  resetPetPosition(): void {
    const win = this.pet;
    const { width, height } = this.d.config().pet;
    const b = this.defaultPetBounds(width, height);
    if (win && !win.isDestroyed()) win.setBounds(b);
    this.d.savePet(b);
  }

  dragStart(): void {
    const win = this.pet;
    if (!win || win.isDestroyed()) return;
    this.dragEnd();
    const c = screen.getCursorScreenPoint();
    const [x, y] = win.getPosition();
    const dx = c.x - x;
    const dy = c.y - y;
    const timer = setInterval(() => {
      if (win.isDestroyed()) return this.dragEnd();
      const p = screen.getCursorScreenPoint();
      win.setPosition(Math.round(p.x - dx), Math.round(p.y - dy));
    }, 16);
    // safety: never keep following the cursor if the pointer-up got lost
    const stop = setTimeout(() => this.dragEnd(), 30_000);
    this.drag = { timer, dx, dy, stop };
  }

  private schedulePetSave(win: BrowserWindow) {
    if (this.saveTimer) clearTimeout(this.saveTimer);
    this.saveTimer = setTimeout(() => {
      if (!win.isDestroyed()) this.savePosition(win, false);
    }, 400);
  }

  private savePosition(win: BrowserWindow, userSized: boolean) {
    const b = win.getBounds();
    const p = this.d.config().pet;
    // Rounding native pixels back to DIPs must never change the requested size after a drag or relaunch.
    if (!userSized && this.d.platform === 'win32') {
      b.width = p.width;
      b.height = p.height;
    }
    if (b.x !== p.x || b.y !== p.y || b.width !== p.width || b.height !== p.height) this.d.savePet(b);
  }

  dragEnd(): void {
    if (!this.drag) return;
    clearInterval(this.drag.timer);
    clearTimeout(this.drag.stop);
    this.drag = null;
    if (this.pet && !this.pet.isDestroyed()) this.savePosition(this.pet, false);
    this.repositionConfirm();
  }

  /** Confirmation overlay: shown next to the pet while requests are pending. */
  showConfirm(count: number): void {
    if (count <= 0) {
      if (this.confirm && !this.confirm.isDestroyed()) this.confirm.hide();
      return;
    }
    if (!this.confirm || this.confirm.isDestroyed()) {
      const win = new BrowserWindow({
        width: CONFIRM_W,
        height: 180,
        show: false,
        frame: false,
        transparent: true,
        backgroundColor: '#00000000',
        hasShadow: false,
        resizable: false,
        skipTaskbar: true,
        alwaysOnTop: true,
        focusable: true,
        title: 'ALICE',
        webPreferences: this.webPreferences(),
      });
      win.setAlwaysOnTop(true, 'pop-up-menu');
      this.d.hookWebContents(win.webContents, 'confirm');
      void win.loadURL(this.d.url('confirm'));
      win.on('closed', () => {
        this.confirm = null;
      });
      this.confirm = win;
      win.once('ready-to-show', () => {
        this.repositionConfirm();
        win.showInactive();
      });
      return;
    }
    this.repositionConfirm();
    if (!this.confirm.isVisible()) this.confirm.showInactive();
  }

  setConfirmHeight(h: number): void {
    if (!this.confirm || this.confirm.isDestroyed()) return;
    const b = this.confirm.getBounds();
    // always restate the width: a resize must never narrow the card column
    this.confirm.setBounds({ x: b.x, y: b.y, width: CONFIRM_W, height: Math.max(120, Math.min(560, Math.round(h))) });
    this.repositionConfirm();
  }

  private repositionConfirm(): void {
    const c = this.confirm;
    if (!c || c.isDestroyed()) return;
    const cb = c.getBounds();
    const anchor = this.pet && !this.pet.isDestroyed() && this.pet.isVisible() ? this.pet.getBounds() : null;
    const wa = screen.getDisplayMatching(anchor ?? cb).workArea;
    let x: number;
    let y: number;
    if (anchor) {
      // left of the pet if there is room, otherwise right of it; bottom-aligned with her
      x = anchor.x - cb.width - 8 >= wa.x ? anchor.x - cb.width - 8 : Math.min(anchor.x + anchor.width + 8, wa.x + wa.width - cb.width);
      y = Math.min(Math.max(wa.y, anchor.y + anchor.height - cb.height - 24), wa.y + wa.height - cb.height);
    } else {
      x = wa.x + wa.width - cb.width - 24;
      y = wa.y + wa.height - cb.height - 24;
    }
    c.setPosition(Math.round(x), Math.round(y));
  }

  all(): BrowserWindow[] {
    return [this.settings, this.pet, this.confirm].filter((w): w is BrowserWindow => !!w && !w.isDestroyed());
  }

  broadcast(name: string, payload: unknown): void {
    for (const w of this.all()) w.webContents.send('alice:event', name, payload);
  }
}
