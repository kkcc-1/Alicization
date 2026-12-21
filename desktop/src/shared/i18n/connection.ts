import type { ConnectionStep } from '../api';
import { zh, type ZhDict } from './zh';

export function connectionDetail({ id, result, code, detail }: ConnectionStep, { step, err }: ZhDict['server']): string {
  switch (result?.kind) {
    case 'health': return step.healthDetail(result.sessions);
    case 'login': return result.required ? step.loginOk : step.loginNotRequired;
    case 'info': return step.infoDetail(result.protocol, result.brains, result.personas) + (result.older ? ' · ' + step.olderServer : '');
    case 'ws': return step.wsDetail(result.clientTools);
    case 'wsSkipped': return step.wsSkipped;
  }
  // Preserve transport diagnostics such as HTTP status, socket close code and server reason.
  const withDetail = (key: keyof typeof err) => {
    const prefix = zh.server.err[key];
    return err[key] + (detail?.startsWith(prefix) ? detail.slice(prefix.length) : '');
  };
  switch (code) {
    case 'bad_url': return err.badUrl;
    case 'network': return withDetail('network');
    case 'timeout': return id === 'ws' ? err.wsTimeout : err.timeout;
    case 'bad_password': return err.badPassword;
    case 'password_required': return err.passwordRequired;
    case 'no_cookie': return err.noCookie;
    case 'http': return withDetail('http');
    case 'unauthorized': return id === 'ws' ? err.wsUnauthorized : err.unauthorized;
  }
  if (code?.startsWith('http_')) return withDetail(id === 'health' ? 'health' : 'info');
  if (code?.startsWith('close_')) return withDetail('wsClosed');
  return detail ?? '';
}
