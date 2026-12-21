import { PreviewButton } from '@/pet/AssistantPreview';
import { CharacterLibrary } from '@/components/character-library';
import { Eye, EyeOff, LocateFixed } from 'lucide-react';
import { PET_DEFAULT, petSize, type AppConfig, type DeepPartial } from '@shared/config';
import { tr } from '@/i18n';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { Card, Row, SectionTitle } from '@/components/brand';
import { Segmented } from '@/components/segmented';
import { alice } from '@/bridge';
import { t } from '@/i18n';

const SIZES = {
  s: { width: 260, height: 360 },
  m: { width: PET_DEFAULT.width, height: PET_DEFAULT.height },
  l: { width: 400, height: 550 },
} as const;

export function PetPage({ cfg, update }: { cfg: AppConfig; update: (p: DeepPartial<AppConfig>) => Promise<AppConfig> }) {
  const size = Object.entries(SIZES).find(([, v]) => v.width === cfg.pet.width && v.height === cfg.pet.height)?.[0] ?? '';
  const percent = Math.round(cfg.pet.width / PET_DEFAULT.width * 100);
  return (
    <div className="space-y-5" data-testid="page-pet">
      <SectionTitle
        right={
          <Button variant="outline" size="sm" onClick={() => void (cfg.pet.visible ? alice().pet.hide() : alice().pet.show())}>
            {cfg.pet.visible ? <EyeOff /> : <Eye />}
            {cfg.pet.visible ? t.settings.pet.hide : t.settings.pet.show}
          </Button>
        }
      >
        {t.settings.pet.title}
      </SectionTitle>
      <div className="flex flex-wrap gap-3">
        <CharacterLibrary />
        <PreviewButton />
      </div>
      <Card className="divide-y py-2">
        <Row label={t.settings.pet.size} help={tr('拖动角色左上角，或在角色上按住 Ctrl 滚动。鼠标穿透时请使用这里的滑块。')}>
          <div className="flex flex-wrap items-center justify-end gap-3">
          <input type="range" aria-label={t.settings.pet.size} data-testid="pet-scale" min={69} max={218} value={percent}
            className="w-32 cursor-pointer accent-[var(--studio-action)]" onChange={e => void update({ pet: petSize(e.target.valueAsNumber) })} />
          <output className="w-11 text-right text-sm tabular-nums">{percent}%</output>
          <Segmented
            layoutId="pet-size"
            value={size}
            onChange={(v) => void update({ pet: SIZES[v as keyof typeof SIZES] })}
            options={[
              { value: 's', label: t.settings.pet.sizes.s },
              { value: 'm', label: t.settings.pet.sizes.m },
              { value: 'l', label: t.settings.pet.sizes.l },
            ]}
          />
          </div>
        </Row>
        <Row label={t.settings.pet.alwaysOnTop}>
          <Switch checked={cfg.pet.alwaysOnTop} onCheckedChange={(v) => void update({ pet: { alwaysOnTop: v } })} />
        </Row>
        <Row label={t.settings.pet.clickThrough} help={t.settings.pet.clickThroughHint}>
          <Switch checked={cfg.pet.clickThrough} onCheckedChange={(v) => void alice().pet.setClickThrough(v)} data-testid="click-through" />
        </Row>
        <Row label={t.settings.pet.launchAtLogin}>
          <Switch checked={cfg.general.launchAtLogin} onCheckedChange={(v) => void update({ general: { launchAtLogin: v } })} />
        </Row>
        <Row label={t.settings.pet.resetPosition}>
          <Button variant="outline" size="sm" onClick={() => void alice().pet.resetPosition()}>
            <LocateFixed />
            {t.settings.pet.resetPosition}
          </Button>
        </Row>
      </Card>
    </div>
  );
}
