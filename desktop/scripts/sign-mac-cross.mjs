// electron-builder uses the native signing identity on macOS. Cross-built test
// bundles need new resource seals after Electron and its helpers are renamed.
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';

export default async function signMacCross(context) {
  if (context.electronPlatformName !== 'darwin' || process.platform === 'darwin') return;
  const app = join(context.appOutDir, context.packager.appInfo.productFilename + '.app');
  execFileSync(process.env.RCODESIGN || 'rcodesign', ['sign', app], { stdio: 'inherit' });
}
